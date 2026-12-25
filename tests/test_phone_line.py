import asyncio
import base64
import json

import numpy as np
import pytest
from conftest import PRIYA, payouts, tool
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from bus_agent.audio import FRAME, PHONE_RATE, SpeechDetector, mulaw_decode, mulaw_encode
from bus_agent.config import Settings
from bus_agent.phone_line import PhoneLine
from bus_agent.server import Services, Tickets, create_app, twilio_signature

SILENCE = np.zeros(PHONE_RATE, np.float32)


def tone(seconds: float) -> np.ndarray:
    return 0.3 * np.sin(np.arange(int(PHONE_RATE * seconds)) * 0.3).astype(np.float32)


def test_mulaw_keeps_the_sound():
    samples = np.linspace(-0.99, 0.99, 5000).astype(np.float32)
    assert np.abs(mulaw_decode(mulaw_encode(samples)) - samples).max() < 0.02
    assert mulaw_encode(np.zeros(2, np.float32)) == b"\xff\xff"  # silence, by the standard


def test_detector_finds_each_utterance():
    found = SpeechDetector().feed(np.concatenate([SILENCE, tone(1), SILENCE, tone(0.5), SILENCE]))
    assert len(found) == 2
    assert 1.0 < len(found[0]) / PHONE_RATE < 2.2


def test_detector_hears_a_caller_who_talks_from_the_first_moment():
    assert len(SpeechDetector().feed(np.concatenate([tone(1), SILENCE]))) == 1


def test_detector_ignores_clicks_and_steady_noise():
    noise = np.random.default_rng(0).normal(0, 0.02, PHONE_RATE * 4).astype(np.float32)
    assert SpeechDetector().feed(noise) == []
    assert SpeechDetector().feed(np.concatenate([SILENCE, tone(0.04), SILENCE])) == []


class FakeSocket:
    """The far end of the line. It plays replies instantly unless `slow` is set."""

    def __init__(self, slow: bool = False):
        self.slow = slow
        self.inbox: asyncio.Queue[str] = asyncio.Queue()
        self.sent: list[dict] = []

    async def receive_text(self) -> str:
        return await self.inbox.get()

    async def send_text(self, data: str) -> None:
        message = json.loads(data)
        self.sent.append(message)
        if message["event"] == "mark" and not self.slow:
            self.put({"event": "mark", "mark": message["mark"]})

    def put(self, message: dict) -> None:
        self.inbox.put_nowait(json.dumps(message))

    def say(self, seconds: float = 0.5) -> None:
        audio = mulaw_encode(np.concatenate([tone(seconds), SILENCE]))
        for start in range(0, len(audio), FRAME):
            payload = base64.b64encode(audio[start : start + FRAME]).decode()
            self.put({"event": "media", "media": {"payload": payload}})

    def said(self) -> list[str]:
        return [m["text"] for m in self.sent if m["event"] == "transcript" and m["who"] == "agent"]

    async def until(self, words: str) -> None:
        """Wait until the agent has said this to the end."""
        async with asyncio.timeout(5):
            while True:
                said = [i for i, m in enumerate(self.sent) if words in m.get("text", "")]
                if said and any(m["event"] == "mark" for m in self.sent[said[-1] :]):
                    break
                await asyncio.sleep(0.01)
            while not self.inbox.empty():
                await asyncio.sleep(0.01)


def line(socket, conversation, words=(), **options) -> PhoneLine:
    heard = iter(words)
    return PhoneLine(
        *(
            socket,
            "stream",
            conversation,
            lambda audio, digits: next(heard),
            lambda text: tone(0.1),
        ),
        show_transcript=True,
        **options,
    )


def test_call_with_voice_and_keypad(call, db):
    async def scenario():
        socket = FakeSocket()
        conversation = call(PRIYA, tool("cancel_trip"), tool("end_call"))
        phone = line(socket, conversation, ["cancel my trip", "yes", "bye"])
        running = asyncio.create_task(phone.run())
        await socket.until("How can I help")
        socket.say()
        await socket.until("four digits")
        for digit in "4271":
            socket.put({"event": "dtmf", "dtmf": {"digit": digit}})
        await socket.until("Shall I cancel it?")
        socket.say()
        await socket.until("Done")
        socket.say()
        await asyncio.wait_for(running, 5)

    asyncio.run(scenario())
    assert payouts(db) == [("cancellation", 108000)]


def test_talking_over_the_offer_stops_it_and_does_not_count_as_yes(call, db):
    async def scenario():
        socket = FakeSocket()
        conversation = call(PRIYA, tool("cancel_trip"))
        phone = line(socket, conversation, ["cancel my trip", "4271", "yes"])
        running = asyncio.create_task(phone.run())
        await socket.until("How can I help")
        socket.say()
        await socket.until("four digits")
        socket.slow = True  # from now on, replies are still playing when the caller talks
        socket.say()
        await socket.until("Shall I cancel it?")
        socket.say()
        await socket.until("Just to be sure")
        assert any(m["event"] == "clear" for m in socket.sent)
        socket.put({"event": "stop"})
        await asyncio.wait_for(running, 5)

    asyncio.run(scenario())
    assert payouts(db) == []


def test_silent_caller_is_asked_and_then_the_call_ends(call):
    async def scenario():
        socket = FakeSocket()
        await asyncio.wait_for(line(socket, call(PRIYA), silence_seconds=0.1).run(), 10)
        return socket.said()

    said = asyncio.run(scenario())
    assert said.count("Are you still there?") == 2
    assert "Goodbye" in said[-1]


# -- Web server --------------------------------------------------------------

LIVE = Settings(
    public_url="https://bus.example.com", twilio_auth_token="secret", staff_phone="+914000000000"
)


@pytest.fixture
def services(db):
    return Services(
        db, model=None, transcribe=lambda audio, digits: "", speak=lambda text: tone(0.1)
    )


def post(client, path, form, token="secret"):
    signature = twilio_signature(token, LIVE.public_url + path, form)
    return client.post(path, data=form, headers={"X-Twilio-Signature": signature})


def test_signature_matches_the_example_in_twilios_documentation():
    form = {
        "CallSid": "CA1234567890ABCDE",
        "Caller": "+14158675309",
        "Digits": "1234",
        "From": "+14158675309",
        "To": "+18005551212",
    }
    url = "https://mycompany.com/myapp.php?foo=1&bar=2"
    assert twilio_signature("12345", url, form) == "RSOYDt4T1cUTdK1PDd93/VVr8B8="


def test_only_twilio_can_start_a_call(services):
    client = TestClient(create_app(LIVE, services))
    form = {"CallSid": "CA1", "From": PRIYA}
    assert client.post("/twilio/voice", data=form).status_code == 403
    assert post(client, "/twilio/voice", form, token="wrong").status_code == 403
    reply = post(client, "/twilio/voice", form)
    assert '<Stream url="wss://bus.example.com/media">' in reply.text


def test_audio_needs_a_ticket_and_a_ticket_works_once(services):
    client = TestClient(create_app(LIVE, services))
    start = {"event": "start", "start": {"streamSid": "s", "customParameters": {"ticket": "x"}}}
    with client.websocket_connect("/media") as socket:
        socket.send_json(start)
        with pytest.raises(WebSocketDisconnect):
            socket.receive_json()
    tickets = Tickets()
    key = tickets.issue("CA1", PRIYA)
    assert tickets.use(key).phone == PRIYA
    assert tickets.use(key) is None


def test_caller_is_connected_to_staff_only_after_a_handoff(services, db):
    client = TestClient(create_app(LIVE, services))
    db.start_call("CA1", PRIYA)
    assert "<Hangup/>" in post(client, "/twilio/after", {"CallSid": "CA1"}).text
    db.add_handoff("CA1", "complaint", "summary", callback=False)
    assert "<Dial>+914000000000</Dial>" in post(client, "/twilio/after", {"CallSid": "CA1"}).text


def test_demo_pages_are_off_unless_asked_for(services):
    client = TestClient(create_app(LIVE, services))
    assert client.get("/").status_code == 404
    assert client.post("/demo/call", json={"phone": PRIYA}).status_code == 404
    demo = TestClient(create_app(Settings(demo_mode=True), services))
    assert "browser phone" in demo.get("/").text
