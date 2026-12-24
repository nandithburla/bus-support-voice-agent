"""Telephone audio: 8 kHz mu-law, and finding where the caller starts and stops talking."""

from collections import deque

import numpy as np
import soxr

PHONE_RATE = 8000
FRAME_MS = 20
FRAME = PHONE_RATE * FRAME_MS // 1000  # samples, and also bytes, in one frame

_BIAS, _CLIP = 132, 32635


def mulaw_decode(data: bytes) -> np.ndarray:
    """mu-law bytes to float samples between -1 and 1 (ITU-T G.711)."""
    code = ~np.frombuffer(data, np.uint8)
    exponent = (code >> 4) & 7
    size = ((((code & 15).astype(np.int32) << 3) + _BIAS) << exponent) - _BIAS
    return np.where(code & 128, -size, size).astype(np.float32) / 32768


def mulaw_encode(samples: np.ndarray) -> bytes:
    pcm = np.clip(samples * 32768, -_CLIP, _CLIP).astype(np.int32)
    size = np.abs(pcm) + _BIAS
    exponent = np.floor(np.log2(size)).astype(np.int32) - 7
    code = (np.where(pcm < 0, 128, 0)) | (exponent << 4) | ((size >> (exponent + 3)) & 15)
    return (~code & 255).astype(np.uint8).tobytes()


def resample(samples: np.ndarray, source: int, target: int) -> np.ndarray:
    return samples if source == target else soxr.resample(samples, source, target)


class SpeechDetector:
    """Splits incoming audio into utterances by loudness.

    The threshold follows the background noise of the line, so it works on a quiet
    line and in a bus station. Whisper filters out anything that was not speech.
    """

    def __init__(self, end_silence_ms: int = 700, min_speech_ms: int = 160):
        self._end_frames = end_silence_ms // FRAME_MS
        self._min_frames = min_speech_ms // FRAME_MS
        self._recent: deque[float] = deque(maxlen=150)  # loudness over the last 3 seconds
        self._before: deque[np.ndarray] = deque(maxlen=15)  # keeps the start of the first word
        self._speech: list[np.ndarray] = []
        self._loud = 0
        self._quiet = 0
        self._buffer = np.empty(0, np.float32)

    @property
    def talking(self) -> bool:
        """The caller has been loud long enough that it is not a click or a cough."""
        return self._loud >= self._min_frames

    def feed(self, samples: np.ndarray) -> list[np.ndarray]:
        """Add audio of any length. Returns the utterances that ended in it."""
        self._buffer = np.concatenate([self._buffer, samples])
        done = []
        while len(self._buffer) >= FRAME:
            frame, self._buffer = self._buffer[:FRAME], self._buffer[FRAME:]
            if (utterance := self._frame(frame)) is not None:
                done.append(utterance)
        return done

    def _frame(self, frame: np.ndarray) -> np.ndarray | None:
        level = float(np.sqrt(np.mean(frame**2)))
        self._recent.append(level)
        noise = float(np.percentile(self._recent, 10))
        # The upper limit matters when a caller talks from the first moment: with no silence
        # to compare with, their own voice would otherwise count as background noise.
        loud = level > min(max(0.010, 3 * noise), 0.08)

        if not self._speech:
            self._before.append(frame)
            if loud:
                self._speech = list(self._before)
                self._before.clear()
                self._loud, self._quiet = 1, 0
            return None

        self._speech.append(frame)
        if loud:
            self._loud += 1
            self._quiet = 0
        else:
            self._quiet += 1
            if not self.talking and self._quiet > 10:  # only a click
                self._reset()
        if self._speech and self._quiet >= self._end_frames:
            utterance = np.concatenate(self._speech)
            self._reset()
            return utterance
        return None

    def _reset(self) -> None:
        self._speech, self._loud, self._quiet = [], 0, 0
