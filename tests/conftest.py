"""Tests use a real Postgres in its own database, and a scripted model instead of an LLM."""

import os
from datetime import datetime
from uuid import uuid4

import psycopg
import pytest

from bus_agent.conversation import Conversation
from bus_agent.db import Database
from bus_agent.llm import Choice
from bus_agent.rules import TIMEZONE

SERVER = os.environ.get("TEST_DATABASE_SERVER", "postgresql://bus:bus@127.0.0.1:55432")
NOON = datetime(2027, 1, 12, 12, 0, tzinfo=TIMEZONE)

PRIYA, ARJUN, MEERA, KABIR, ANANYA = (f"+91900000000{n}" for n in range(1, 6))


class ScriptedModel:
    """Returns the prepared choices in order and remembers what it was asked."""

    def __init__(self, *choices: Choice | str | Exception):
        self.choices = list(choices)
        self.asked: list[list[dict]] = []

    def choose(self, messages: list[dict]) -> Choice:
        self.asked.append(messages)
        choice = self.choices.pop(0)
        if isinstance(choice, Exception):
            raise choice
        return Choice(text=choice) if isinstance(choice, str) else choice


def tool(name: str, **arguments) -> Choice:
    return Choice(tool=name, arguments=arguments)


@pytest.fixture(scope="session")
def database():
    with psycopg.connect(f"{SERVER}/bus", autocommit=True) as conn:
        conn.execute("DROP DATABASE IF EXISTS bus_test WITH (FORCE)")
        conn.execute("CREATE DATABASE bus_test")
    db = Database(f"{SERVER}/bus_test")
    db.create_schema()
    return db


@pytest.fixture
def db(database):
    database.reset_demo_data(NOON)
    return database


def sql(db: Database, query: str, *values) -> list[dict]:
    with db._connect() as conn:
        cursor = conn.execute(query, values)
        return cursor.fetchall() if cursor.description else []


def payouts(db: Database) -> list[tuple[str, int]]:
    rows = sql(db, "SELECT kind, amount FROM payouts ORDER BY id")
    return [(row["kind"], row["amount"]) for row in rows]


@pytest.fixture
def call(db):
    """Start a call from a number, with a clock that tests can move."""

    def start(phone: str, *choices, now: datetime = NOON) -> Conversation:
        clock = {"now": now}
        conversation = Conversation(
            db, ScriptedModel(*choices), uuid4().hex, phone, lambda: clock["now"]
        )
        conversation.test_clock = clock
        conversation.greet()
        return conversation

    return start
