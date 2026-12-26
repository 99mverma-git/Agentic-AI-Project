"""
=========================================================
SUGGESTED NEXT QUESTIONS (shown under each reply)
=========================================================

WHAT
    suggest(...) returns up to 4 messages the customer is
    likely to send next, e.g. after "your bill is higher
    because of extra data":
        How much data did I use compared to my limit?
        How can I avoid extra data charges?
        Raise a complaint about the extra data charge

WHY rules and not the LLM
    - An extra LLM call would make every reply slower (seconds
      on a local model).
    - A small model suggests things we cannot answer. Every
      question below is one our tools or policies DO answer.

HOW
    1. Find the topics of the latest question and answer.
    2. Keep the questions about those topics, plus a few
       defaults for the agent that replied. What the customer
       asked about counts more than what the answer mentions.
    3. Drop questions already asked, or answered in this reply.
    4. Put one matching complaint last, built from real charges.

    Each text must make sense on its own, because the FAQ agent
    searches the policies with it.
=========================================================
"""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from app import database as db

MAX_QUESTIONS = 3          # plus at most one complaint
IST = timezone(timedelta(hours=5, minutes=30))      # outage times in the DB are Indian time
TICKET_AFTER_ETA = timedelta(hours=6)               # rule in network_and_outages.md

TOPICS = {
    "extra_data": r"extra data|data usage|data limit|over (your|my|the) (plan )?limit|booster",
    "roaming": r"roaming|abroad|travel",
    "vas": r"\bvas\b|caller tune|value-added|add-on",
    "payment": r"\bdue\b|unpaid|late fee|pay (it|my|the|your)|payment|auto-pay",
    "refund": r"refund|dispute",
    "plan": r"what plans|which plan|plans? (do|options)|upgrade|downgrade|chang\w+ (my |your )?plan",
    "sim": r"\be?sim\b",
    "outage": r"outage|no signal|no internet|network is down|compensation",
    "complaint": r"escalat|nodal|complaint|ticket",
}

# Bill column -> how a customer names the charge.
CHARGES = {"extra_data": "extra data", "roaming": "roaming", "vas": "caller tune"}


@dataclass(frozen=True)
class Question:
    text: str
    topic: str
    default_for: tuple[str, ...] = ()     # also offered after any reply from these routes
    answered: str | None = None           # regex: this reply already contains the answer


QUESTIONS = [
    Question("How much data did I use compared to my limit?", "extra_data", ("billing",),
             answered=r"\d ?GB.*\d ?GB"),
    Question("How can I avoid extra data charges?", "extra_data", answered=r"booster"),
    Question("Will I get a refund if a caller tune was activated without my consent?", "vas",
             answered=r"without (your|the customer's|my) consent"),
    Question("How much does a roaming pack cost?", "roaming", answered=r"599 for 7 days"),
    Question("How much is roaming without a pack?", "roaming", answered=r"650"),
    Question("What happens if I pay my bill late?", "payment", answered=r"late fee"),
    Question("How can I pay my bill?", "payment", answered=r"\bUPI\b"),
    Question("Is there a discount for auto-pay?", "payment", ("billing",), answered=r"Rs\.? ?20\b"),
    Question("How do I dispute a charge on my bill?", "refund", answered=r"30 days"),
    Question("How long does a billing dispute take?", "refund", answered=r"7 working days"),
    Question("What plans do you offer?", "plan", ("billing", "faq"), answered=r"Basic 299"),
    Question("Is there a fee for changing my plan?", "plan", answered=r"no fee"),
    Question("How do I replace a lost SIM?", "sim", answered=r"photo ID"),
    Question("How do I block a lost SIM?", "sim", answered=r"\b198\b"),
    Question("Is converting to eSIM free?", "sim", answered=r"eSIM is free"),
    Question("Do I get compensation for a long network outage?", "outage", ("network",),
             answered=r"24 continuous hours|one day's"),
    Question("Is there an outage in my area?", "outage", ("faq",), answered=r"outages? in|no (active |known )?outage"),
    Question("What if my complaint is not resolved in time?", "complaint", answered=r"Nodal"),
]

AFTER_BILLING_TICKET = ["Do I pay a late fee on a disputed amount?"]
AFTER_TICKET = ["What if my complaint is not resolved in time?", "Is there an outage in my area?"]
GENERAL = ["Explain my latest bill", "Is there an outage in my area?", "What plans do you offer?"]


def _topics(text: str) -> set[str]:
    return {topic for topic, pattern in TOPICS.items() if re.search(pattern, text, re.IGNORECASE)}


def _outage_is_late(customer_id: str) -> bool | None:
    """None: no active outage in the customer's city. Otherwise: is a ticket allowed yet?"""
    outages = db.get_outages(db.get_customer(customer_id)["city"])
    if not outages:
        return None
    now = datetime.now(IST)
    return any(now - datetime.fromisoformat(o["eta"]).replace(tzinfo=IST) > TICKET_AFTER_ETA
               for o in outages)


def suggest(customer_id: str, route: str | None, asked: list[str], answer: str,
            ticket_id: int | None = None) -> list[str]:
    """`asked`: the customer's messages in this chat, oldest first. `answer`: the latest reply."""
    already = {text.strip().casefold() for text in asked}

    def new(texts: list[str]) -> list[str]:
        return [t for t in texts if t.casefold() not in already]

    if route in ("blocked", "off_topic"):
        return new(GENERAL)

    if route == "ticket":
        if not ticket_id:
            return new(GENERAL)
        billing_ticket = "(billing," in answer
        return new((AFTER_BILLING_TICKET if billing_ticket else []) + AFTER_TICKET)

    bill = next(iter(db.get_bills(customer_id, limit=1)), {})
    charged = {topic for topic in CHARGES if bill.get(topic, 0) > 0}
    in_question = _topics(asked[-1]) if asked else set()
    in_answer = _topics(answer)
    if route == "billing":                # "there were no roaming charges" is not about roaming
        in_answer -= CHARGES.keys() - charged

    def score(q: Question) -> int:
        on_topic = 4 * (q.topic in in_question) + 2 * (q.topic in in_answer)
        return on_topic or int(route in q.default_for)

    fitting = [q for q in QUESTIONS
               if score(q) and not (q.answered and re.search(q.answered, answer, re.IGNORECASE | re.DOTALL))]
    fitting.sort(key=score, reverse=True)             # stable: equal scores keep the order above
    questions = new([q.text for q in fitting])[:MAX_QUESTIONS]

    complaint = []
    if route == "network":
        if _outage_is_late(customer_id) is not False:         # policy: no ticket before ETA + 6 hours
            complaint = ["Raise a complaint about my network problem"]
    else:
        disputable = charged & (in_question or in_answer) or charged & in_answer
        if disputable:
            biggest = max(disputable, key=lambda topic: bill[topic])
            complaint = [f"Raise a complaint about the {CHARGES[biggest]} charge"]
    return questions + new(complaint)
