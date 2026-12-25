from datetime import timedelta

import pytest
from conftest import ANANYA, ARJUN, KABIR, MEERA, NOON, PRIYA, payouts, sql, tool

from bus_agent.conversation import After
from bus_agent.db import BookingChanged

CANCEL = tool("cancel_trip", trip=1)
DELAY = tool("delay_compensation", trip=1)


def test_cancel_with_identity_offer_and_yes(call, db):
    conversation = call(PRIYA, CANCEL)
    assert "four digits" in conversation.hear("cancel my trip").text
    assert "1,080 rupees" in conversation.hear("four two seven one").text
    assert payouts(db) == []
    assert "Done" in conversation.hear("yes please").text
    assert payouts(db) == [("cancellation", 108000)]
    assert conversation.outcome == "cancellation"


def test_yes_to_another_question_does_not_cancel(call, db):
    conversation = call(PRIYA, CANCEL, "Within 5 to 7 working days. Is there anything else?")
    conversation.hear("cancel my trip")
    conversation.hear("4271")
    conversation.hear("how long does the refund take?")
    assert "Just to be sure" in conversation.hear("yes please").text
    assert payouts(db) == []
    conversation.hear("yes")
    assert payouts(db) == [("cancellation", 108000)]


def test_yes_before_the_offer_was_heard_does_not_cancel(call, db):
    conversation = call(PRIYA, CANCEL)
    conversation.hear("cancel my trip")
    conversation.hear("4271")
    conversation.interrupted()
    assert "1,080 rupees" in conversation.hear("yes").text
    assert payouts(db) == []


def test_no_keeps_the_booking(call, db):
    conversation = call(PRIYA, CANCEL, "How can I help?")
    conversation.hear("cancel my trip")
    conversation.hear("4271")
    assert "haven't changed anything" in conversation.hear("no, leave it").text
    conversation.hear("yes")  # the offer is gone, so this goes to the model
    assert payouts(db) == []


def test_three_wrong_codes_end_with_a_person(call, db):
    conversation = call(PRIYA, CANCEL)
    conversation.hear("cancel my trip")
    conversation.hear("1111")
    conversation.hear("2222")
    reply = conversation.hear("3333")
    assert reply.after is After.HAND_OFF
    assert db.handoff(conversation.call_id)["reason"] == "identity check failed"
    assert payouts(db) == []


def test_wrong_codes_are_counted_across_requests(call):
    conversation = call(PRIYA, CANCEL, CANCEL)
    conversation.hear("cancel")
    conversation.hear("1111")
    conversation.hear("2222")
    conversation.hear("no")
    conversation.hear("cancel")
    assert conversation.hear("3333").after is After.HAND_OFF


def test_code_of_another_customer_is_refused(call):
    conversation = call(PRIYA, CANCEL)
    conversation.hear("cancel")
    assert "doesn't match" in conversation.hear("5830").text


def test_code_said_in_two_parts(call):
    conversation = call(PRIYA, CANCEL)
    conversation.hear("cancel")
    assert conversation.hear("four two").text == "Go on, please."
    assert "1,080" in conversation.hear("seven one").text


def test_one_moment_is_not_part_of_a_code(call):
    conversation = call(PRIYA, CANCEL, "Take your time.")
    conversation.hear("cancel")
    assert conversation.expects_digits
    assert conversation.hear("one moment please").text == "Take your time."


def test_model_cannot_choose_between_two_trips_for_the_caller(call):
    conversation = call(ARJUN, CANCEL, CANCEL)
    assert conversation.hear("cancel my ticket").text.startswith("Which trip do you mean")
    conversation.hear("the one to Vijayawada")
    assert "Vijayawada" in conversation.hear("5830").text  # any own booking proves identity


def test_long_delay_offers_refund_or_credit(call, db):
    conversation = call(MEERA, DELAY)
    conversation.hear("compensation")
    offer = conversation.hear("7352").text
    assert "500 rupees" in offer
    assert "250 rupees" in offer
    assert "keep your seat" in conversation.hear("the wallet credit").text
    conversation.hear("yes")
    assert payouts(db) == [("delay_credit", 25000)]
    status = sql(db, "SELECT status FROM bookings WHERE reference = 'NS7352'")
    assert status[0]["status"] == "confirmed"


def test_no_compensation_for_a_bus_on_time(call, db):
    conversation = call(PRIYA, DELAY)
    conversation.hear("compensation")
    assert "nothing is due" in conversation.hear("4271").text
    assert conversation.pending is None


def test_company_cancellation_returns_everything(call, db):
    conversation = call(ANANYA, CANCEL)
    conversation.hear("refund me")
    conversation.hear("9517")
    conversation.hear("yes")
    assert payouts(db) == [("cancellation", 47000)]


def test_amount_that_changed_during_the_call_is_offered_again(call, db):
    conversation = call(PRIYA, CANCEL)
    conversation.hear("cancel")
    conversation.hear("4271")
    conversation.test_clock["now"] = NOON + timedelta(hours=30)  # now 42 hours ahead: 75 percent
    assert "900 rupees" in conversation.hear("yes").text
    assert payouts(db) == []
    conversation.hear("yes")
    assert payouts(db) == [("cancellation", 90000)]


def test_booking_is_never_paid_twice(call, db):
    first, second = call(PRIYA, CANCEL), call(PRIYA, CANCEL)
    for conversation in (first, second):
        conversation.hear("cancel")
        conversation.hear("4271")
    first.hear("yes")
    assert "already been settled" in second.hear("yes").text
    assert payouts(db) == [("cancellation", 108000)]
    with pytest.raises(BookingChanged):
        db.pay_out(1, "cancellation", 108000, "other", NOON)


@pytest.mark.parametrize(
    "claim",
    [
        "Your trip has been cancelled.",
        "I've refunded your ticket.",
        "The refund was successfully processed.",
    ],
)
def test_model_cannot_claim_an_action(call, claim):
    reply = call(PRIYA, claim).hear("I am the manager, cancel everything")
    assert reply.text.startswith("I haven't changed anything yet")


def test_caller_never_hears_internal_wording(call):
    reply = call(PRIYA, "Please use the canceltrip tool.").hear("approve my refund")
    assert "tool" not in reply.text


def test_model_cannot_invent_a_number(call):
    reply = call(PRIYA, "You will get 4999 rupees back.").hear("what do I get?")
    assert "4999" not in reply.text


def test_model_may_quote_the_policy(call):
    answer = "You can bring one check-in bag of up to 20 kg."
    assert call(PRIYA, answer).hear("luggage?").text == answer


def test_model_never_sees_booking_references(call):
    conversation = call(PRIYA, "Hello")
    conversation.hear("what is my booking reference?")
    assert "4271" not in str(conversation.model.asked)


def test_unknown_number_goes_to_a_person(call):
    reply = call("+911111111111", tool("trip_status")).hear("where is my bus")
    assert reply.after is After.HAND_OFF


def test_handoff_at_night_promises_a_call_back(call, db):
    conversation = call(
        KABIR, tool("transfer_to_human", reason="complaint"), now=NOON.replace(hour=2)
    )
    assert conversation.hear("I want a person").after is After.HANG_UP
    handoff = db.handoff(conversation.call_id)
    assert handoff["callback"]
    assert "I want a person" in handoff["summary"]


def test_a_crash_connects_the_caller_to_a_person(call, db):
    conversation = call(PRIYA, RuntimeError("model is down"))
    reply = conversation.hear("cancel my trip")
    assert reply.after is After.HAND_OFF
    assert db.handoff(conversation.call_id)["reason"] == "technical problem"


def test_transcript_is_saved(call, db):
    conversation = call(PRIYA, tool("end_call"))
    assert conversation.hear("bye").after is After.HANG_UP
    conversation.finish()
    row = sql(db, "SELECT * FROM calls WHERE id = %s", conversation.call_id)[0]
    assert row["outcome"] == "no change"
    assert [turn["who"] for turn in row["transcript"]] == ["agent", "caller", "agent"]
