"""Bookings database. Every change happens inside one transaction."""

import json
from datetime import datetime, timedelta
from importlib import resources

import psycopg
from psycopg.rows import dict_row

from .rules import Booking, cancellation_refund, delay_offer


class BookingChanged(Exception):
    """The booking is no longer in the state the caller agreed to."""


_BOOKING = """
    SELECT b.id, b.reference, t.origin, t.destination, t.departs_at, t.boarding_at,
           t.delay_minutes, t.delay_exempt, t.status AS trip_status, b.seat, b.fare, b.fee,
           b.status, p.amount AS payout
    FROM bookings b
    JOIN trips t ON t.id = b.trip_id
    LEFT JOIN payouts p ON p.booking_id = b.id
"""


class Database:
    def __init__(self, url: str):
        self.url = url

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.url, row_factory=dict_row, connect_timeout=5)

    def create_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(resources.files("bus_agent").joinpath("schema.sql").read_text("utf-8"))

    def customer_name(self, phone: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT name FROM customers WHERE phone = %s", [phone]).fetchone()
        return row["name"] if row else None

    def bookings(self, phone: str, now: datetime) -> list[Booking]:
        """The caller's trips that have not finished, soonest first."""
        with self._connect() as conn:
            rows = conn.execute(
                _BOOKING
                + """
                JOIN customers c ON c.id = b.customer_id
                WHERE c.phone = %s
                  AND t.departs_at + make_interval(mins => t.delay_minutes) > %s
                ORDER BY t.departs_at, b.id
                """,
                [phone, now],
            ).fetchall()
        return [Booking(**row) for row in rows]

    def booking(self, booking_id: int) -> Booking:
        with self._connect() as conn:
            row = conn.execute(_BOOKING + " WHERE b.id = %s", [booking_id]).fetchone()
        return Booking(**row)

    def pay_out(
        self, booking_id: int, kind: str, agreed_amount: int, call_id: str, now: datetime
    ) -> None:
        """Pay a refund or credit, but only the exact amount the caller agreed to.

        The booking row is locked and the amount is calculated again. If anything
        changed since the caller heard the offer, nothing is paid.
        """
        with self._connect() as conn:
            conn.execute("SELECT id FROM bookings WHERE id = %s FOR UPDATE", [booking_id])
            row = conn.execute(_BOOKING + " WHERE b.id = %s", [booking_id]).fetchone()
            booking = Booking(**row)
            if booking.payout is not None or booking.status == "cancelled":
                raise BookingChanged("already settled")
            offer = delay_offer(booking)
            due = {
                "cancellation": cancellation_refund(booking, now).amount,
                "delay_refund": offer.refund,
                "delay_credit": offer.credit,
            }[kind]
            if due != agreed_amount:
                raise BookingChanged("the amount has changed")
            conn.execute(
                "INSERT INTO payouts (booking_id, kind, amount, call_id) VALUES (%s, %s, %s, %s)",
                [booking_id, kind, agreed_amount, call_id],
            )
            if kind != "delay_credit":  # a credit keeps the seat, a refund gives it up
                conn.execute("UPDATE bookings SET status = 'cancelled' WHERE id = %s", [booking_id])

    def start_call(self, call_id: str, phone: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO calls (id, phone) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                [call_id, phone],
            )

    def end_call(self, call_id: str, outcome: str, transcript: list[dict]) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE calls SET ended_at = now(), outcome = %s, transcript = %s WHERE id = %s",
                [outcome, json.dumps(transcript), call_id],
            )

    def add_handoff(self, call_id: str, reason: str, summary: str, callback: bool) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO handoffs (call_id, reason, summary, callback)"
                " VALUES (%s, %s, %s, %s) ON CONFLICT (call_id) DO NOTHING",
                [call_id, reason, summary, callback],
            )

    def handoff(self, call_id: str) -> dict | None:
        with self._connect() as conn:
            return conn.execute("SELECT * FROM handoffs WHERE call_id = %s", [call_id]).fetchone()

    def recent_handoffs(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT h.*, c.phone FROM handoffs h JOIN calls c ON c.id = h.call_id"
                " ORDER BY h.created_at DESC LIMIT %s",
                [limit],
            ).fetchall()

    def reset_demo_data(self, now: datetime) -> None:
        """Delete everything and load made-up customers, with trips placed relative to `now`."""
        customers = [
            ("Priya Sharma", "+919000000001"),
            ("Arjun Reddy", "+919000000002"),
            ("Meera Nair", "+919000000003"),
            ("Kabir Singh", "+919000000004"),
            ("Ananya Rao", "+919000000005"),
        ]
        # customer, from, to, hours until departure, boarding point, delay, trip status,
        # booking reference, seat, fare, fee
        trips = [
            (1, "Hyderabad", "Bengaluru", 72, "Ameerpet Metro", 0, "scheduled"),
            (2, "Chennai", "Hyderabad", 30, "Koyambedu Terminal", 0, "scheduled"),
            (2, "Hyderabad", "Vijayawada", 100, "MGBS Platform 12", 0, "scheduled"),
            (3, "Pune", "Mumbai", 2, "Swargate Stand", 300, "scheduled"),
            (4, "Bengaluru", "Goa", 3, "Majestic Gate 2", 0, "scheduled"),
            (5, "Mumbai", "Pune", 20, "Dadar East", 0, "cancelled"),
        ]
        tickets = [
            ("NS4271", "12A", 120000, 4000),
            ("NS5830", "7C", 160000, 4000),
            ("NS6194", "3B", 60000, 2500),
            ("NS7352", "9D", 50000, 2000),
            ("NS8046", "1A", 180000, 5000),
            ("NS9517", "15B", 45000, 2000),
        ]
        with self._connect() as conn:
            conn.execute(
                "TRUNCATE handoffs, calls, payouts, bookings, trips, customers RESTART IDENTITY"
            )
            for customer in customers:
                conn.execute("INSERT INTO customers (name, phone) VALUES (%s, %s)", customer)
            for trip_id, (trip, ticket) in enumerate(zip(trips, tickets, strict=True), start=1):
                customer_id, origin, destination, hours, boarding, delay, status = trip
                departs = (now + timedelta(hours=hours)).replace(second=0, microsecond=0)
                conn.execute(
                    "INSERT INTO trips (origin, destination, departs_at, boarding_at,"
                    " delay_minutes, status) VALUES (%s, %s, %s, %s, %s, %s)",
                    [origin, destination, departs, boarding, delay, status],
                )
                reference, seat, fare, fee = ticket
                conn.execute(
                    "INSERT INTO bookings (reference, customer_id, trip_id, seat, fare, fee)"
                    " VALUES (%s, %s, %s, %s, %s, %s)",
                    [reference, customer_id, trip_id, seat, fare, fee],
                )
