"""One live call over a Twilio Media Stream.

Twilio sends the caller's audio as small base64 frames over a WebSocket and plays
whatever audio is sent back. The browser phone and the test caller speak the same
protocol, so all three use exactly this code.
"""

import asyncio
import base64
import contextlib
import json
import logging
import re
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from .audio import FRAME, SpeechDetector, mulaw_decode, mulaw_encode
from .conversation import After, Conversation, Reply

log = logging.getLogger("bus_agent")

KEYPAD_DIGITS = 4
KEYPAD_PAUSE = 2.0
SILENCE_SECONDS = 10.0
MAX_SILENCES = 2
FRAMES_PER_MESSAGE = 10


class Socket(Protocol):
    async def receive_text(self) -> str: ...
    async def send_text(self, data: str) -> None: ...


class PhoneLine:
    def __init__(
        self,
        socket: Socket,
        stream_id: str,
        conversation: Conversation,
        transcribe: Callable[[np.ndarray, bool], str],
        speak: Callable[[str], np.ndarray],
        show_transcript: bool = False,
        silence_seconds: float = SILENCE_SECONDS,
    ):
        self.socket = socket
        self.stream_id = stream_id
        self.conversation = conversation
        self.transcribe = transcribe
        self.speak = speak
        self.show_transcript = show_transcript
        self.silence_seconds = silence_seconds
        self.after = After.LISTEN
        self._detector = SpeechDetector()
        self._heard: asyncio.Queue[np.ndarray | str] = asyncio.Queue()
        self._keys = ""
        self._last_key = 0.0
        self._reply_number = 0
        self._playing = False  # the caller can still hear our last reply
        self._cut_off = False  # the caller interrupted it
        self._played = asyncio.Event()
        self._last_activity = time.monotonic()

    async def run(self) -> None:
        """Hold the conversation until someone hangs up or the call is handed over."""
        listener = asyncio.create_task(self._listen())
        talker = asyncio.create_task(self._talk())
        try:
            done, _ = await asyncio.wait({listener, talker}, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in (listener, talker):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            await asyncio.to_thread(self.conversation.finish)

    # -- Listening -----------------------------------------------------------

    async def _listen(self) -> None:
        while True:
            message = json.loads(await self.socket.receive_text())
            match message.get("event"):
                case "media":
                    await self._on_audio(base64.b64decode(message["media"]["payload"]))
                case "dtmf":
                    await self._on_key(message["dtmf"]["digit"])
                case "mark":
                    self._on_mark(message["mark"]["name"])
                case "stop":
                    return
            await self._flush_keys()

    async def _on_audio(self, data: bytes) -> None:
        utterances = self._detector.feed(mulaw_decode(data))
        if self._detector.talking:
            self._last_activity = time.monotonic()
            await self._interrupt()
        for utterance in utterances:
            self._heard.put_nowait(utterance)

    async def _on_key(self, digit: str) -> None:
        self._last_activity = self._last_key = time.monotonic()
        await self._interrupt()
        if digit.isdigit():
            self._keys += digit
        if len(self._keys) >= KEYPAD_DIGITS or digit == "#":
            self._last_key = 0.0

    async def _flush_keys(self) -> None:
        if self._keys and time.monotonic() - self._last_key > KEYPAD_PAUSE:
            keys, self._keys = self._keys, ""
            self._heard.put_nowait(keys)

    def _on_mark(self, name: str) -> None:
        """Twilio returns our mark once everything before it was played."""
        if name == str(self._reply_number):
            self._playing = False
            self._last_activity = time.monotonic()
            self._played.set()

    async def _interrupt(self) -> None:
        """Stop talking as soon as the caller talks, but never cut off a goodbye."""
        if self._playing and not self._cut_off and self.after is After.LISTEN:
            self._cut_off = True
            await self._send({"event": "clear"})

    # -- Talking -------------------------------------------------------------

    async def _talk(self) -> None:
        reply = await asyncio.to_thread(self.conversation.greet)
        await self._say(reply)
        silences = 0
        while self.after is After.LISTEN:
            heard = await self._next_words()
            if heard is None:
                silences += 1
                if silences > MAX_SILENCES:
                    await self._say(Reply("I'll hang up now. Please call again. Goodbye!"))
                    break
                reply = await asyncio.to_thread(self.conversation.silence)
            elif heard:
                silences = 0
                if self.show_transcript:
                    await self._show("caller", heard)
                if self._cut_off:
                    self.conversation.interrupted()
                reply = await asyncio.to_thread(self.conversation.hear, heard)
            elif not self._cut_off:
                continue  # a noise while nobody was talking
            # Otherwise a noise cut the last sentence off, so say it again.
            self.after = reply.after
            await self._say(reply)
        with contextlib.suppress(TimeoutError):  # let the goodbye finish
            await asyncio.wait_for(self._played.wait(), 20)

    async def _next_words(self) -> str | None:
        """The caller's next words. "" means only noise, None means they stayed silent."""
        while True:
            try:
                heard = await asyncio.wait_for(self._heard.get(), 0.5)
            except TimeoutError:
                quiet = time.monotonic() - self._last_activity
                if not self._playing and not self._keys and quiet > self.silence_seconds:
                    self._last_activity = time.monotonic()
                    return None
                continue
            if isinstance(heard, str):
                return heard
            return await asyncio.to_thread(self.transcribe, heard, self.conversation.expects_digits)

    async def _say(self, reply: Reply) -> None:
        self._reply_number += 1
        self._played.clear()
        self._playing, self._cut_off = True, False
        if self.show_transcript:
            await self._show("agent", reply.text)
        # Sending sentence by sentence lets the first one start playing sooner.
        for sentence in re.split(r"(?<=[.!?])\s+", reply.text):
            audio = await asyncio.to_thread(self.speak, sentence)
            if self._cut_off:
                break
            await self._play(audio)
        await self._send({"event": "mark", "mark": {"name": str(self._reply_number)}})

    async def _play(self, audio: np.ndarray) -> None:
        data = mulaw_encode(audio)
        step = FRAME * FRAMES_PER_MESSAGE
        for start in range(0, len(data), step):
            payload = base64.b64encode(data[start : start + step]).decode()
            await self._send({"event": "media", "media": {"payload": payload}})

    async def _show(self, who: str, text: str) -> None:
        await self._send({"event": "transcript", "who": who, "text": text})

    async def _send(self, message: dict) -> None:
        await self.socket.send_text(json.dumps({"streamSid": self.stream_id, **message}))
