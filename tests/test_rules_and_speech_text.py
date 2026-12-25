from datetime import datetime, timedelta

import pytest

from bus_agent.rules import (
    TIMEZONE,
    Booking,
    DelayOffer,
    cancellation_refund,
    delay_offer,
    staff_available,
)
from bus_agent.speech_text import for_speech, is_no, is_yes, rupees, spoken_digits

NOW = datetime(2027, 1, 12, 12, 0, tzinfo=TIMEZONE)


def booking(**changes) -> Booking:
    values = {
        **{"id": 1, "reference": "NS1", "origin": "A", "destination": "B", "seat": "1A"},
        **{"departs_at": NOW, "boarding_at": "Stand", "delay_minutes": 0, "delay_exempt": False},
        **{"trip_status": "scheduled", "fare": 99999, "fee": 4000, "status": "confirmed"},
    }
    return Booking(**(values | changes))


@pytest.mark.parametrize(
    ("hours", "percent"),
    [(72, 90), (48.01, 90), (48, 75), (24, 75), (23.9, 50), (6, 50), (5.9, 0), (-1, 0)],
)
def test_cancellation_refund_follows_the_policy(hours, percent):
    refund = cancellation_refund(booking(departs_at=NOW + timedelta(hours=hours)), NOW)
    assert (refund.percent, refund.amount) == (percent, 99999 * percent // 100)


def test_trip_cancelled_by_the_company_also_returns_the_fee():
    refund = cancellation_refund(booking(trip_status="cancelled"), NOW)
    assert refund.amount == 99999 + 4000


@pytest.mark.parametrize(
    ("minutes", "exempt", "offer"),
    [
        (120, False, DelayOffer(None, None)),
        (121, False, DelayOffer(24999, None)),
        (240, False, DelayOffer(24999, None)),
        (241, False, DelayOffer(49999, 99999)),
        (600, True, DelayOffer(None, None)),
    ],
)
def test_delay_offer_follows_the_policy(minutes, exempt, offer):
    assert delay_offer(booking(delay_minutes=minutes, delay_exempt=exempt)) == offer


@pytest.mark.parametrize(("hour", "open_"), [(6, False), (7, True), (22, True), (23, False)])
def test_staff_hours(hour, open_):
    assert staff_available(NOW.replace(hour=hour)) is open_


@pytest.mark.parametrize(
    "said",
    ["4271", "42 71", "4-2-7-1.", "four two seven one", "Forty-two, seventy one", "it's 4271"],
)
def test_digits_are_understood_however_they_are_said(said):
    assert spoken_digits(said) == "4271"


def test_doubles_zeros_and_teens():
    assert spoken_digits("double five oh one") == "5501"
    assert spoken_digits("nineteen eighty") == "1980"


def test_words_that_sound_like_digits_count_only_among_digits():
    assert spoken_digits("Tu, to, for, ate.") == "2248"
    assert spoken_digits("I want to ask for help") == ""


@pytest.mark.parametrize(
    "said", ["Yes.", "yes please", "Yeah, go ahead", "OK", "Sure.", "please do it"]
)
def test_clear_yes(said):
    assert is_yes(said)


@pytest.mark.parametrize(
    "said",
    [
        *("", "No", "yes but not today", "Yes, wait", "is it yes?", "maybe", "I don't know"),
        *("yes what happens to my luggage", "okay how long does it take", "not sure"),
        "yes I was asking about the other trip and whether I can bring my dog",
    ],
)
def test_anything_unclear_is_not_a_yes(said):
    assert not is_yes(said)


def test_no():
    assert is_no("No, leave it.")
    assert is_no("never mind")
    assert not is_no("November")


def test_money_is_exact():
    assert rupees(108000) == "1,080 rupees"
    assert rupees(93750) == "937 rupees and 50 paise"


def test_speech_has_no_symbols():
    text = for_speech("**Sure!**\n- Pay \u20b91,080 (90%)")
    assert text == "Sure! Pay 1,080 rupees (90 percent)"
