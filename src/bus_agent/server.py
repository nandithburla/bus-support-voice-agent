"""Web server: the webhooks Twilio calls, the audio WebSocket and the demo pages."""

import base64
import contextlib
import hashlib
import hmac
import json
import logging
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from importlib import resources
from xml.sax.saxutils import quoteattr

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .config import Settings
from .conversation import Conversation, Model
from .db import Database
from .phone_line import PhoneLine
from .rules import TIMEZONE

log = logging.getLogger("bus_agent")

TICKET_SECONDS = 60


@dataclass(frozen=True)
class Services:
    db: Database
    model: Model
    transcribe: Callable[[np.ndarray, bool], str]
    speak: Callable[[str], np.ndarray]
    clock: Callable[[], datetime] = lambda: datetime.now(TIMEZONE)


@dataclass(frozen=True)
class Ticket:
    call_id: str
    phone: str
    demo: bool
    expires: float


class Tickets:
    """One-time passes that connect the audio WebSocket to a call we accepted.

    The WebSocket carries no signature. Without this, anybody could open one and claim
    to be calling from any number.
    """

    def __init__(self):
        self._open: dict[str, Ticket] = {}

    def issue(self, call_id: str, phone: str, demo: bool = False) -> str:
        now = time.monotonic()
        self._open = {key: t for key, t in self._open.items() if t.expires > now}
        key = secrets.token_urlsafe(24)
        self._open[key] = Ticket(call_id, phone, demo, now + TICKET_SECONDS)
        return key

    def use(self, key: str) -> Ticket | None:
        ticket = self._open.pop(key, None)
        return ticket if ticket and ticket.expires > time.monotonic() else None


def twilio_signature(token: str, url: str, form: dict[str, str]) -> str:
    """https://www.twilio.com/docs/usage/security#validating-requests"""
    payload = url + "".join(key + form[key] for key in sorted(form))
    digest = hmac.new(token.encode(), payload.encode(), hashlib.sha1).digest()
    return base64.b64encode(digest).decode()


def _twiml(body: str) -> Response:
    xml = f'<?xml version="1.0" encoding="UTF-8"?><Response>{body}</Response>'
    return Response(xml, media_type="application/xml")


class DemoCall(BaseModel):
    phone: str


def create_app(settings: Settings, services: Services) -> FastAPI:
    app = FastAPI(title="Northstar Coaches phone agent", docs_url=None, redoc_url=None)
    tickets = Tickets()

    async def twilio_form(request: Request) -> dict[str, str]:
        if not settings.twilio_auth_token or not settings.public_url:
            raise HTTPException(503, "Twilio is not configured")
        form = {key: str(value) for key, value in (await request.form()).items()}
        url = settings.public_url.rstrip("/") + request.url.path
        expected = twilio_signature(settings.twilio_auth_token, url, form)
        if not hmac.compare_digest(expected, request.headers.get("X-Twilio-Signature", "")):
            raise HTTPException(403, "Invalid signature")
        return form

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/twilio/voice")
    async def incoming_call(request: Request) -> Response:
        """Twilio asks what to do with a new call. Answer: stream its audio to us."""
        form = await twilio_form(request)
        key = tickets.issue(form["CallSid"], form.get("From", ""))
        host = settings.public_url.rstrip("/").replace("https://", "wss://", 1)
        return _twiml(
            '<Connect action="/twilio/after"><Stream url='
            f'{quoteattr(host + "/media")}><Parameter name="ticket" value={quoteattr(key)}/>'
            "</Stream></Connect>"
        )

    @app.post("/twilio/after")
    async def after_stream(request: Request) -> Response:
        """The conversation is over: connect a person if one is needed, or hang up."""
        form = await twilio_form(request)
        handoff = services.db.handoff(form["CallSid"])
        if handoff and not handoff["callback"] and settings.staff_phone:
            return _twiml(f"<Dial>{settings.staff_phone}</Dial>")
        return _twiml("<Hangup/>")

    @app.websocket("/media")
    async def media(socket: WebSocket) -> None:
        await socket.accept()
        with contextlib.suppress(WebSocketDisconnect):
            message = {}
            while message.get("event") != "start":
                message = json.loads(await socket.receive_text())
            start = message["start"]
            ticket = tickets.use(start.get("customParameters", {}).get("ticket", ""))
            if ticket is None:
                await socket.close(1008)
                return
            conversation = Conversation(
                services.db, services.model, ticket.call_id, ticket.phone, services.clock
            )
            line = PhoneLine(
                socket,
                start["streamSid"],
                conversation,
                services.transcribe,
                services.speak,
                show_transcript=ticket.demo,
            )
            await line.run()
            log.info("Call %s ended: %s", ticket.call_id, conversation.outcome)
            await socket.close()

    if settings.demo_mode:
        _add_demo(app, services, tickets)
    return app


def _add_demo(app: FastAPI, services: Services, tickets: Tickets) -> None:
    """A phone in the browser and the staff view, for trying the agent without Twilio."""

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return resources.files("bus_agent").joinpath("demo.html").read_text("utf-8")

    @app.post("/demo/call")
    def call(body: DemoCall) -> dict:
        call_id = f"demo-{secrets.token_hex(6)}"
        return {"call_id": call_id, "ticket": tickets.issue(call_id, body.phone, demo=True)}

    @app.post("/demo/reset")
    def reset() -> dict:
        services.db.reset_demo_data(services.clock())
        return {"status": "ok"}

    @app.get("/demo/handoffs")
    def handoffs() -> list[dict]:
        return services.db.recent_handoffs()
