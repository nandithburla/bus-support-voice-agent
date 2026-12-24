"""Company rules for money. Plain code: the language model is never asked to calculate."""

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

TIMEZONE = ZoneInfo("Asia/Kolkata")
STAFF_START, STAFF_END = time(7), time(23)

# (minimum notice before departure, percent of the fare refunded), best first.
CANCELLATION_REFUNDS = [
    (timedelta(hours=48), 90),
    (timedelta(hours=24), 75),
    (timedelta(hours=6), 50),
]


@dataclass(frozen=True)
class Booking:
    id: int
    reference: str
    origin: str
    destination: str
    departs_at: datetime
    boarding_at: str
    delay_minutes: int
    delay_exempt: bool
    trip_status: str
    seat: str
    fare: int
    fee: int
    status: str
    payout: int | None = None

    @property
    def expected_departure(self) -> datetime:
        return self.departs_at + timedelta(minutes=self.delay_minutes)


@dataclass(frozen=True)
class Refund:
    percent: int
    amount: int


@dataclass(frozen=True)
class DelayOffer:
    """What a delayed passenger may choose. None means the option is not available."""

    credit: int | None
    refund: int | None


def cancellation_refund(booking: Booking, now: datetime) -> Refund:
    if booking.trip_status == "cancelled":  # cancelled by the company: everything back
        return Refund(100, booking.fare + booking.fee)
    notice = booking.departs_at - now
    for minimum, percent in CANCELLATION_REFUNDS:
        # The policy says "more than 48 hours", but "between 24 and 48", so only
        # the 90% tier excludes its exact limit.
        if notice > minimum or (percent != 90 and notice == minimum):
            return Refund(percent, booking.fare * percent // 100)
    return Refund(0, 0)


def delay_offer(booking: Booking) -> DelayOffer:
    if booking.delay_exempt or booking.delay_minutes <= 120:
        return DelayOffer(None, None)
    if booking.delay_minutes <= 240:
        return DelayOffer(booking.fare * 25 // 100, None)
    return DelayOffer(booking.fare * 50 // 100, booking.fare)


def staff_available(now: datetime) -> bool:
    return STAFF_START <= now.astimezone(TIMEZONE).time() < STAFF_END
