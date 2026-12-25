"""One phone conversation.

The language model only decides what the caller wants. Everything that touches
money or personal data is ordinary code in this file:

    request -> check identity -> say the exact amount -> clear "yes" -> pay

The model has no tool that pays anything, so nothing a caller says to it can
skip a step.
"""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Protocol

from .db import BookingChanged, Database
from .llm import Choice
from .prompts import POLICIES, SYSTEM, TOOL_NAMES, caller_context
from .rules import TIMEZONE, Booking, cancellation_refund, delay_offer, staff_available
from .speech_text import for_speech, is_no, is_yes, rupees, spoken_digits, spoken_time

log = logging.getLogger("bus_agent")

CODE_LENGTH = 4
MAX_CODE_ATTEMPTS = 3
MAX_CONFUSED_TURNS = 3
HISTORY_TURNS = 12


class After(Enum):
    LISTEN = "listen"
    HANG_UP = "hang_up"
    HAND_OFF = "hand_off"


@dataclass(frozen=True)
class Reply:
    text: str
    after: After = After.LISTEN


class Model(Protocol):
    def choose(self, messages: list[dict]) -> Choice: ...


@dataclass
class Pending:
    """A change that is waiting for the caller: first their code, then their answer."""

    kind: str  # "cancellation", "delay" (still choosing), "delay_refund" or "delay_credit"
    booking_id: int
    amount: int | None = None  # set once the caller has been told the amount


# The model must never claim that it did something. Only the code below can say that.
_CLAIMS_ACTION = re.compile(
    r"\b(?:i(?:'ve| have)|has been|have been|is now|was|successfully)\s+(?:\w+\s+)?"
    r"(?:cancell?ed|refunded|credited|processed|rescheduled|booked|changed|transferred)\b",
    re.IGNORECASE,
)
# Internal words a caller should never hear.
_INTERNAL = re.compile(
    r"\btools?\b|trip_?status|cancel_?trip|delay_?compensation|transfer_?to_?human|end_?call",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d[\d,]*")


def _local(trip: Booking) -> datetime:
    return trip.departs_at.astimezone(TIMEZONE)


def _numbers(text: str) -> set[str]:
    return {number.replace(",", "").lstrip("0") for number in _NUMBER.findall(text)}


class Conversation:
    def __init__(
        self,
        db: Database,
        model: Model,
        call_id: str,
        phone: str,
        clock: Callable[[], datetime],
    ):
        self.db = db
        self.model = model
        self.call_id = call_id
        self.phone = phone
        self.clock = clock
        self.transcript: list[dict] = []
        self.verified = False
        self.pending: Pending | None = None
        self.outcome = "no change"
        self._code_attempts = 0
        self._partial_code = ""
        self._confused = 0
        self._offer_is_fresh = False

    # -- Turns ---------------------------------------------------------------

    def greet(self) -> Reply:
        self.db.start_call(self.call_id, self.phone)
        self.name = self.db.customer_name(self.phone)
        hello = f"Hello {self.name.split()[0]}, thank" if self.name else "Hello, thank"
        return self._say(Reply(f"{hello} you for calling Northstar Coaches. How can I help you?"))

    def hear(self, text: str) -> Reply:
        """Answer one thing the caller said (or typed on the keypad)."""
        self.transcript.append({"who": "caller", "text": text})
        try:
            reply = self._respond(text)
        except Exception:
            # Whatever breaks, a caller must reach a person and not a silent line.
            log.exception("Call %s failed", self.call_id)
            self.pending = None
            reply = self._hand_off(
                "technical problem", "I'm sorry, I'm having a technical problem."
            )
        return self._say(reply)

    def interrupted(self) -> None:
        """The caller spoke before the last sentence ended, so they may have missed the amount."""
        self._offer_is_fresh = False

    @property
    def expects_digits(self) -> bool:
        return self.pending is not None and not self.verified

    def silence(self) -> Reply:
        return self._say(Reply("Are you still there?"))

    def finish(self) -> None:
        self.db.end_call(self.call_id, self.outcome, self.transcript)

    def _say(self, reply: Reply) -> Reply:
        reply = Reply(for_speech(reply.text), reply.after)
        self.transcript.append({"who": "agent", "text": reply.text})
        return reply

    def _respond(self, text: str) -> Reply:
        # A "yes" only counts straight after the offer. Later it may answer another question,
        # such as "is there anything else?".
        offer_is_fresh, self._offer_is_fresh = self._offer_is_fresh, False
        if self.pending:
            reply = self._continue_pending(text, offer_is_fresh)
            if reply:
                return reply
        choice = self.model.choose(self._messages())
        if choice.tool in TOOL_NAMES:
            self._confused = 0
            return self._use_tool(choice)
        return self._answer(choice.text, text)

    def _messages(self) -> list[dict]:
        roles = {"caller": "user", "agent": "assistant"}
        recent = self.transcript[-HISTORY_TURNS:]
        context = caller_context(self.name, self._trips(), self.clock())
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "system", "content": context},
            *({"role": roles[turn["who"]], "content": turn["text"]} for turn in recent),
        ]

    # -- What the model says -------------------------------------------------

    def _answer(self, answer: str, question: str) -> Reply:
        """Pass on the model's own words, unless they contain a claim it cannot make."""
        if not answer.strip():
            self._confused += 1
            if self._confused >= MAX_CONFUSED_TURNS:
                return self._hand_off("could not understand the caller", "I'm sorry about this.")
            return Reply("Sorry, I didn't catch that. Could you say it again?")
        self._confused = 0
        if _CLAIMS_ACTION.search(answer):
            log.warning("Blocked an action the model only claimed: %s", answer)
            return Reply("I haven't changed anything yet. What would you like me to do?")
        if _INTERNAL.search(answer):
            log.warning("Blocked internal wording: %s", answer)
            return Reply(
                "I can check on your bus, cancel a trip, or connect you to a colleague."
                " What would you like?"
            )
        known = _numbers(POLICIES + question + self._messages()[1]["content"])
        if _numbers(answer) - known:
            log.warning("Blocked a number that is in no source: %s", answer)
            return Reply(
                "I'm not certain of the exact figure, and I don't want to give you a wrong one."
                " Would you like to speak to a person?"
            )
        return Reply(answer)

    def _use_tool(self, choice: Choice) -> Reply:
        if choice.tool == "transfer_to_human":
            return self._hand_off(str(choice.arguments.get("reason", "caller asked for a person")))
        if choice.tool == "end_call":
            return Reply(
                "Thank you for calling Northstar Coaches. Have a safe trip!", After.HANG_UP
            )

        trips = self._trips()
        if not trips:
            return self._no_trips()
        trip = self._pick(trips, choice.arguments.get("trip"))
        if trip is None:
            options = " or ".join(f"{t.origin} to {t.destination} on {_local(t):%A}" for t in trips)
            return Reply(f"Which trip do you mean: {options}?")
        if choice.tool == "trip_status":
            return Reply(self._status(trip))
        kind = "cancellation" if choice.tool == "cancel_trip" else "delay"
        return self._start(kind, trip)

    # -- Money: identity, then amount, then a clear yes ------------------------

    def _start(self, kind: str, trip: Booking) -> Reply:
        self.pending = Pending(kind, trip.id)
        if self.verified:
            return self._offer()
        return Reply(
            "I can help with that. To confirm it's you, please say or type the four digits"
            " of your booking reference."
        )

    def _continue_pending(self, text: str, offer_is_fresh: bool) -> Reply | None:
        """Handle the answer we are waiting for. None means the caller changed the subject."""
        if not self.verified:
            return self._check_code(text)
        if self.pending.kind == "delay":
            return self._choose_compensation(text)
        if is_yes(text):
            if not offer_is_fresh:
                return self._offer("Just to be sure. ")
            return self._pay()
        if is_no(text):
            self.pending = None
            return Reply("No problem, I haven't changed anything. Is there anything else?")
        return None  # keep the offer open, and let the model answer the question

    def _check_code(self, text: str) -> Reply | None:
        digits = spoken_digits(text)
        # "One moment, please" also contains a digit, so part of a code must be said on its own.
        extra_words = 8 if len(digits) >= CODE_LENGTH else 1
        if not digits or len(text.split()) > len(digits) + extra_words:
            if is_no(text):
                self.pending = None
                return Reply("That's fine, I haven't changed anything. Is there anything else?")
            return None
        if len(digits) < CODE_LENGTH:  # a pause in the middle of the code splits it in two
            digits = self._partial_code + digits
            if len(digits) < CODE_LENGTH:
                self._partial_code = digits
                return Reply("Go on, please.")
        self._partial_code = ""
        # Any of the caller's own bookings proves they hold a ticket from this account.
        if any(digits == trip.reference[-CODE_LENGTH:] for trip in self._trips()):
            self.verified = True
            return self._offer("Thank you. ")
        self._code_attempts += 1
        if self._code_attempts >= MAX_CODE_ATTEMPTS:
            self.pending = None
            return self._hand_off("identity check failed", "I couldn't match that number.")
        return Reply(
            "That doesn't match. Please say the four digits of your booking reference one by one,"
            " or type them on your keypad."
        )

    def _offer(self, opening: str = "") -> Reply:
        """Say exactly what the caller would get, and wait for their answer."""
        trip = self.db.booking(self.pending.booking_id)
        route = f"{trip.origin} to {trip.destination}"
        if trip.payout is not None or trip.status == "cancelled":
            self.pending = None
            return Reply(f"{opening}Your {route} trip has already been settled, so nothing is due.")
        if self.pending.kind == "delay":
            return self._delay_offer(opening, trip, route)
        if self.pending.kind != "cancellation":
            return self._confirm_compensation(opening)

        refund = cancellation_refund(trip, self.clock())
        self.pending.amount = refund.amount
        self._offer_is_fresh = True
        if trip.trip_status == "cancelled":
            return Reply(
                f"{opening}We cancelled your {route} trip, so you get everything back:"
                f" {rupees(refund.amount)}. Shall I send the refund?"
            )
        if refund.amount == 0:
            return Reply(
                f"{opening}Your {route} trip leaves in less than 6 hours, so there would be"
                " no refund. Do you still want to cancel it?"
            )
        return Reply(
            f"{opening}If you cancel {route} now, you get {refund.percent} percent of the fare"
            f" back, which is {rupees(refund.amount)}. Shall I cancel it?"
        )

    def _delay_offer(self, opening: str, trip: Booking, route: str) -> Reply:
        offer = delay_offer(trip)
        if offer.credit is None:
            self.pending = None
            reason = (
                "delays caused by road closures or natural disasters are not covered"
                if trip.delay_exempt
                else "compensation starts when a bus is more than 2 hours late"
            )
            return Reply(f"{opening}I'm sorry, nothing is due for {route}, because {reason}.")
        if offer.refund is None:
            self.pending.kind = "delay_credit"
            return self._confirm_compensation(opening)
        return Reply(
            f"{opening}I'm sorry about the delay. You can have a full refund of"
            f" {rupees(offer.refund)} and give up your seat, or keep your seat and get"
            f" {rupees(offer.credit)} of wallet credit. Which would you like?"
        )

    def _choose_compensation(self, text: str) -> Reply | None:
        words = text.lower()
        refund = "refund" in words or "money" in words
        credit = any(word in words for word in ("credit", "wallet", "keep", "seat"))
        if refund == credit:  # neither, or both
            if is_no(text):
                self.pending = None
                return Reply("Okay, I haven't changed anything. Is there anything else?")
            return None
        self.pending.kind = "delay_refund" if refund else "delay_credit"
        return self._confirm_compensation()

    def _confirm_compensation(self, opening: str = "") -> Reply:
        offer = delay_offer(self.db.booking(self.pending.booking_id))
        self._offer_is_fresh = True
        if self.pending.kind == "delay_refund":
            self.pending.amount = offer.refund
            return Reply(
                f"{opening}That's a full refund of {rupees(offer.refund)}, and your seat is"
                " released. Shall I go ahead?"
            )
        self.pending.amount = offer.credit
        return Reply(
            f"{opening}You keep your seat and get {rupees(offer.credit)} of wallet credit."
            " Shall I add it?"
        )

    def _pay(self) -> Reply:
        pending = self.pending
        try:
            self.db.pay_out(
                pending.booking_id, pending.kind, pending.amount, self.call_id, self.clock()
            )
        except BookingChanged:
            return self._offer("Something changed while we were talking. ")
        self.pending = None
        self.outcome = pending.kind
        amount = rupees(pending.amount)
        if pending.kind == "delay_credit":
            done = f"Done. {amount} is in your Northstar wallet, and your seat is still yours."
        elif pending.amount == 0:
            done = "Done. Your trip is cancelled."
        elif self.db.booking(pending.booking_id).trip_status == "cancelled":
            done = f"Done. {amount} will reach your account within 3 working days."
        else:
            done = (
                f"Done. Your trip is cancelled, and {amount} will reach your account"
                " within 5 to 7 working days."
            )
        return Reply(f"{done} Is there anything else?")

    # -- Helpers -------------------------------------------------------------

    def _trips(self) -> list[Booking]:
        return self.db.bookings(self.phone, self.clock()) if self.name else []

    def _pick(self, trips: list[Booking], number) -> Booking | None:
        """Which trip the caller means, or None if it has to be asked.

        With several trips the model likes to guess the first one, so its choice only
        counts if the caller said something that points to a single trip.
        """
        if len(trips) == 1:
            return trips[0]
        said = " ".join(t["text"].lower() for t in self.transcript[-6:] if t["who"] == "caller")
        names = [
            {trip.origin.lower(), trip.destination.lower(), f"{_local(trip):%A}".lower()}
            for trip in trips
        ]
        matches = []
        for i, trip in enumerate(trips):
            others = set().union(*names[:i], *names[i + 1 :])
            if any(name in said for name in names[i] - others):
                matches.append(trip)
        if len(matches) == 1:
            return matches[0]
        if isinstance(number, str) and number.isdigit():
            number = int(number)
        pointed = re.search(r"\b(first|second|third|last|next|today|tomorrow)\b", said)
        if pointed and isinstance(number, int) and 0 < number <= len(trips):
            return trips[number - 1]
        return None

    def _no_trips(self) -> Reply:
        if self.name is None:
            return self._hand_off(
                "caller's number is not registered",
                "I can't find any booking for the number you're calling from.",
            )
        return Reply("I don't see any upcoming trips for your number. Can I help otherwise?")

    def _status(self, trip: Booking) -> str:
        route = f"{trip.origin} to {trip.destination}"
        when = spoken_time(trip.departs_at)
        if trip.trip_status == "cancelled":
            due = (
                "" if trip.payout is not None else " You can have a full refund. Would you like it?"
            )
            return f"I'm sorry, we had to cancel your {route} bus on {when}.{due}"
        if trip.status == "cancelled":
            return f"Your {route} trip on {when} is cancelled, as you asked."
        where = f"You board at {trip.boarding_at}, seat {trip.seat}."
        if trip.delay_minutes:
            hours, minutes = divmod(trip.delay_minutes, 60)
            late = " and ".join(
                f"{value} {unit}{'s' if value > 1 else ''}"
                for value, unit in ((hours, "hour"), (minutes, "minute"))
                if value
            )
            return (
                f"Your {route} bus is running {late} late. It should now leave on"
                f" {spoken_time(trip.expected_departure)}. {where}"
            )
        return f"Your {route} bus is on time. It leaves on {when}. {where}"

    def _hand_off(self, reason: str, opening: str = "") -> Reply:
        """Give the call to a person, with a summary so the caller need not repeat themselves."""
        self.outcome = "handed to a person"
        on_shift = staff_available(self.clock())
        said = [turn["text"] for turn in self.transcript if turn["who"] == "caller"]
        summary = (
            f"{self.name or 'Unknown caller'}, identity {'' if self.verified else 'not '}checked."
            f" Caller said: {' / '.join(said[-4:])}"
        )
        self.db.add_handoff(self.call_id, reason, summary, callback=not on_shift)
        if on_shift:
            text = "I'll connect you to a colleague now, and I've passed on what you told me."
            return Reply(f"{opening} {text}", After.HAND_OFF)
        text = (
            "Our team is available from 7 in the morning until 11 at night. I've asked them to"
            " call you back first thing. Goodbye."
        )
        return Reply(f"{opening} {text}", After.HANG_UP)
