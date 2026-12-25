"""Speech-to-text (Whisper) and text-to-speech (Piper). Both run locally on the CPU."""

import threading
from pathlib import Path

import numpy as np

from .audio import PHONE_RATE, resample

WHISPER_RATE = 16000
# Helps Whisper spell names it would otherwise guess at.
VOCABULARY = (
    "A call to Northstar Coaches about a bus booking. Hyderabad, Bengaluru, Chennai,"
    " Vijayawada, Pune, Mumbai, Goa. Refund, cancel, wallet credit."
)
# Used while waiting for a booking code, so "two, two" is not written down as "Tu, Tu".
DIGITS = "The booking code is 5, 5, 0, 3. The booking code is 2, 9, 9, 1."


class Transcriber:
    def __init__(self, model_dir: Path):
        from faster_whisper import WhisperModel
        from faster_whisper.vad import get_speech_timestamps

        self._speech_parts = get_speech_timestamps
        self._model = WhisperModel(str(model_dir), device="cpu", compute_type="int8", cpu_threads=6)
        self._lock = threading.Lock()

    def __call__(self, phone_audio: np.ndarray, expect_digits: bool = False) -> str:
        audio = resample(phone_audio, PHONE_RATE, WHISPER_RATE).astype(np.float32)
        # The voice filter only decides whether this is speech at all. Letting it also trim the
        # audio (vad_filter=True) sometimes cut digits out of a booking code.
        if not self._speech_parts(audio):
            return ""
        with self._lock:
            segments, _ = self._model.transcribe(
                audio,
                language="en",
                beam_size=1,
                condition_on_previous_text=False,
                initial_prompt=DIGITS if expect_digits else VOCABULARY,
                # By default Whisper retries with random sampling when it is unsure, and
                # then the same audio gives different digits every time.
                temperature=0,
            )
            # Whisper invents words on noise, but it also reports that it doubts them.
            return " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.6).strip()


class Voice:
    def __init__(self, model_file: Path):
        from piper import PiperVoice

        self._voice = PiperVoice.load(str(model_file))
        self._lock = threading.Lock()

    def __call__(self, text: str) -> np.ndarray:
        """Speak a text as 8 kHz samples, ready for the phone line."""
        with self._lock:
            chunks = list(self._voice.synthesize(text))
        if not chunks:
            return np.empty(0, np.float32)
        audio = np.concatenate([chunk.audio_float_array for chunk in chunks])
        return resample(audio, chunks[0].sample_rate, PHONE_RATE).astype(np.float32)
