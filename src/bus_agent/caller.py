"""A test caller that phones the running agent and really speaks.

It uses the same WebSocket protocol as Twilio, sends audio in real time with line
noise, and "hears" replies at playing speed, so timing is realistic.
"""

import asyncio
import base64
import json
import time
import urllib.request
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import FRAME, FRAME_MS, PHONE_RATE, mulaw_decode, mulaw_encode

NOISE = 0.003
INTERRUPT = "interrupt:"  # a line with this prefix is spoken over the agent
INTERRUPT_AFTER = 75  # frames, so 1.5 seconds into the agent's sentence


@dataclass
class CallResult:
    call_id: str
    transcript: list[tuple[str, str]] = field(default_factory=list)
    waits: list[float] = field(default_factory=list)  # seconds from last word to first answer
    interruptions: int = 0


def _post(url: str, body: dict) -> dict:
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=10) as reply:
        return json.loads(reply.read())


class TestCaller:
    __test__ = False

    def __init__(self, url: str, phone: str, lines: list[str], speak, seed: int = 0):
        self.url, self.phone, self.lines, self.speak = url, phone, lines, speak
        self._noise = np.random.default_rng(seed)
        self._to_play = b""  # agent audio not yet "heard"
        self._marks: list[tuple[int, str]] = []  # (audio left in front of it, name)
        self._last_spoke: float | None = None
        self._replies_heard = 0
        self._recording: list[np.ndarray] = []

    async def call(self, recording: Path | None = None) -> CallResult:
        from websockets.asyncio.client import connect

        ticket = _post(f"{self.url}/demo/call", {"phone": self.phone})
        self.result = CallResult(ticket["call_id"])
        async with connect(self.url.replace("http", "ws", 1) + "/media") as self.socket:
            parameters = {"ticket": ticket["ticket"]}
            start = {"streamSid": ticket["call_id"], "customParameters": parameters}
            await self._send({"event": "start", "start": start})
            receiver = asyncio.create_task(self._receive())
            talker = asyncio.create_task(self._live())
            await receiver
            talker.cancel()
        if recording:
            self._save(recording)
        return self.result

    async def _receive(self) -> None:
        async for raw in self.socket:
            message = json.loads(raw)
            if message["event"] == "media":
                if self._last_spoke is not None:
                    self.result.waits.append(time.monotonic() - self._last_spoke)
                    self._last_spoke = None
                self._to_play += base64.b64decode(message["media"]["payload"])
            elif message["event"] == "mark":
                self._marks.append((len(self._to_play), message["mark"]["name"]))
            elif message["event"] == "clear":
                self.result.interruptions += 1
                self._to_play = b""
                self._marks = [(0, name) for _, name in self._marks]
            elif message["event"] == "transcript":
                self.result.transcript.append((message["who"], message["text"]))

    async def _live(self) -> None:
        """Send one frame every 20 ms: speech when it is our turn, otherwise line noise."""
        lines = list(self.lines)
        speech = np.empty(0, np.float32)
        quiet_frames = heard_frames = 0
        next_frame = time.monotonic()
        while True:
            heard_frames = heard_frames + 1 if self._to_play else 0
            interrupts = bool(lines) and lines[0].startswith(INTERRUPT)
            if not len(speech) and self._replies_heard and not self._to_play:
                quiet_frames += 1
            # Answer half a second after the agent finished, or talk over it when asked to.
            ready = heard_frames >= INTERRUPT_AFTER if interrupts else quiet_frames >= 25
            if lines and ready and not len(speech):
                speech = await self._start_line(lines.pop(0).removeprefix(INTERRUPT))
                quiet_frames = heard_frames = 0
                next_frame = time.monotonic()
            voice, speech = speech[:FRAME], speech[FRAME:]
            if len(voice) and not len(speech):
                self._last_spoke = time.monotonic()
                self._replies_heard, quiet_frames = 0, 0
            await self._exchange_frame(voice)
            next_frame += FRAME_MS / 1000
            await asyncio.sleep(max(0, next_frame - time.monotonic()))

    async def _start_line(self, line: str) -> np.ndarray:
        if line.startswith("keys:"):
            self._last_spoke = time.monotonic()
            self._replies_heard = 0
            for digit in line.removeprefix("keys:"):
                await self._send({"event": "dtmf", "dtmf": {"digit": digit}})
            return np.empty(0, np.float32)
        return await asyncio.to_thread(self.speak, line)

    async def _exchange_frame(self, voice: np.ndarray) -> None:
        frame = self._noise.normal(0, NOISE, FRAME).astype(np.float32)
        frame[: len(voice)] += voice
        heard, self._to_play = self._to_play[:FRAME], self._to_play[FRAME:]
        self._marks = [(max(0, left - len(heard)), name) for left, name in self._marks]
        while self._marks and self._marks[0][0] == 0:
            await self._send({"event": "mark", "mark": {"name": self._marks.pop(0)[1]}})
            self._replies_heard += 1
        payload = base64.b64encode(mulaw_encode(frame)).decode()
        await self._send({"event": "media", "media": {"payload": payload}})
        agent = np.zeros(FRAME, np.float32)
        agent[: len(heard)] = mulaw_decode(heard) if heard else 0
        self._recording.append(np.stack([frame, agent], axis=1))

    async def _send(self, message: dict) -> None:
        await self.socket.send(json.dumps(message))

    def _save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as file:
            file.setnchannels(2)
            file.setsampwidth(2)
            file.setframerate(PHONE_RATE)
            samples = np.clip(np.concatenate(self._recording), -1, 1) * 32767
            file.writeframes(samples.astype("<i2").tobytes())
