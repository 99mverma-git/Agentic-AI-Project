"""Suggested next questions: they fit the reply and never repeat what was asked."""

import pytest

from app import suggestions
from app.state import RouteDecision, TicketDraft
from app.suggestions import suggest
from fakes import ScriptedLLM

WHY_HIGH = "Why is my bill so high this month?"
BILL_REPLY = ("Your bill is higher this month due to extra data charges of Rs 250.00. Your plan charge is "
              "Rs 599.00, VAS charges are Rs 49.00, and the tax is Rs 161.64. There were no roaming charges "
              "this month. Please check your data usage to see where the extra charges might have come from. "
              "The total bill amount is Rs 1059.64, and it is due on 2026-11-25.")
USAGE_REPLY = "Your data usage is 55 GB, which is 10 GB over your plan limit of 45 GB. Extra data is Rs 250."


def test_high_bill_reply_offers_usage_and_complaint():
    result = suggest("C1001", "billing", [WHY_HIGH], BILL_REPLY)
    assert result == ["How much data did I use compared to my limit?",       # no roaming: not charged
                      "How can I avoid extra data charges?",
                      "Will I get a refund if a caller tune was activated without my consent?",
                      "Raise a complaint about the extra data charge"]


def test_answered_and_asked_questions_are_dropped():
    result = suggest("C1001", "billing", [WHY_HIGH, "How can I avoid extra data charges?"], USAGE_REPLY)
    assert "How much data did I use compared to my limit?" not in result     # the reply says it
    assert "How can I avoid extra data charges?" not in result               # already asked
    assert "Raise a complaint about the extra data charge" in result


def test_complaint_names_the_charge_the_customer_asked_about():
    result = suggest("C1001", "billing", ["What is this caller tune charge?"], BILL_REPLY)
    assert result[-1] == "Raise a complaint about the caller tune charge"


def test_paid_normal_bill_offers_no_complaint():
    result = suggest("C1003", "billing", ["Have I paid my last bill?"], "Yes, your bill of Rs 352.82 is paid.")
    assert result and not any("complaint" in text for text in result)


@pytest.mark.parametrize("late, offered", [(None, True), (True, True), (False, False)])
def test_network_complaint_follows_the_outage_policy(monkeypatch, late, offered):
    monkeypatch.setattr(suggestions, "_outage_is_late", lambda _: late)
    result = suggest("C1001", "network", ["No internet"], "There is an outage in Sector 62.")
    assert ("Raise a complaint about my network problem" in result) is offered


def test_suggestions_through_the_ticket_flow(make_service):
    service = make_service(ScriptedLLM(structured=[
        RouteDecision(route="ticket", reason="asked"),
        TicketDraft(category="billing", priority="P2", summary="Disputes Rs 250.")]))
    assert service.suggestions("C1001", "s1") == []                          # new chat

    assert not service.chat("C1001", "s1", "Raise a complaint").get("suggestions")
    assert service.suggestions("C1001", "s1") == []                          # the ticket needs a decision first

    done = service.approve("C1001", "s1", approved=True)
    assert "Do I pay a late fee on a disputed amount?" in done["suggestions"]
    assert service.suggestions("C1001", "s1") == done["suggestions"]         # same after a reload
