"""The real speech models. Skipped until `bus-agent setup` has downloaded them."""

import numpy as np
import pytest

from bus_agent.audio import PHONE_RATE, SpeechDetector, mulaw_decode, mulaw_encode
from bus_agent.cli import CALLER_VOICE
from bus_agent.config import Settings
from bus_agent.speech_text import is_no, is_yes, spoken_digits

SETTINGS = Settings()

pytestmark = pytest.mark.skipif(
    not SETTINGS.whisper_dir.exists(), reason="speech models are not downloaded"
)


@pytest.fixture(scope="module")
def hear():
    """Say a text over a noisy phone line and return what was understood."""
    from bus_agent.speech import Transcriber, Voice

    voice = Voice(SETTINGS.voice_file(CALLER_VOICE))
    transcribe = Transcriber(SETTINGS.whisper_dir)

    def over_the_phone(text: str, expect_digits: bool = False) -> str:
        pause = np.zeros(PHONE_RATE, np.float32)
        audio = np.concatenate([pause, voice(text), pause])
        audio += np.random.default_rng(0).normal(0, 0.003, len(audio)).astype(np.float32)
        heard = SpeechDetector().feed(mulaw_decode(mulaw_encode(audio)))
        return " ".join(transcribe(utterance, expect_digits) for utterance in heard)

    return over_the_phone


def test_booking_codes_survive_the_phone_line(hear):
    """The voice sounds a little different every time, and a wrong code is simply asked again,
    so this checks the rate: 57 of 60 random codes were understood when it was measured."""
    names = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    codes = ["4271", "5830", "8046", "9517", "2222"] * 4
    understood = [
        spoken_digits(hear(", ".join(names[int(d)] for d in code), expect_digits=True)) == code
        for code in codes
    ]
    assert sum(understood) >= 16


def test_answers_survive_the_phone_line(hear):
    assert is_yes(hear("Yes, please."))
    assert not is_yes(hear("No, leave it."))
    assert is_no(hear("No.", expect_digits=True))
    assert "cancel" in hear("I want to cancel my trip to Bengaluru.").lower()


def test_noise_is_not_turned_into_words(hear):
    assert hear("") == ""
