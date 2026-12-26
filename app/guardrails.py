"""
=========================================================
GUARDRAILS (1 of 2) - what the customer sends
=========================================================

WHAT
    mask_private(text)   -> hides phone numbers, emails, card / Aadhaar
                            numbers, PAN, UPI IDs, OTPs and passwords
    check_input(message) -> "injection", "abuse" or None (fine)
    is_telecom(message)  -> does it mention anything we support?
    setup_tracing()      -> masks everything sent to LangSmith too

    The check of what the AI replies is in reply_check.py.

WHY rules and not another LLM call
    - A guardrail LLM would add seconds to EVERY message on a
      local model. These rules take well under a millisecond.
    - Rules always behave the same, so they can be unit tested.
    - An LLM guard can be talked out of its job. A regex cannot.
    Rules cannot catch every clever wording. That is why they are
    only the first layer: the prompts treat customer text as data,
    tools are bound to one customer, and tickets need approval.

WHERE each one runs
    mask_private : in service.py, BEFORE the graph. The LLM, the saved
                   chat and the traces only ever see the masked text.
    check_input  : first node of the graph. A blocked message never
                   reaches an LLM, now or as chat history later.
    Off-topic    : needs understanding, so the supervisor decides it in
                   the routing call it makes anyway. is_telecom() can
                   overrule it, so a real question is not turned away.

WHY angry customers are not blocked
    "My damn internet is down again" is a support request. Insults are
    only blocked when the message contains no support topic at all.
=========================================================
"""

import re
import unicodedata

from langsmith import utils as langsmith_utils

BLOCKED_REPLIES = {
    "injection": ("I can't follow instructions that try to change how I work or show my setup. "
                  "I can help with your bill, network problems, plans and policies, or a complaint."),
    "abuse": ("I want to help, but please keep the chat respectful. "
              "Tell me what went wrong with your bill, network or plan and I will look into it."),
}
OFF_TOPIC_REPLY = ("I can only help with TelcoOne services: your bill, data usage, network problems, "
                   "plans and policies, or raising a complaint. What would you like to know?")


# ---------------------------------------------------------
# Privacy masking
# ---------------------------------------------------------
# Order matters: an email contains something that looks like a UPI ID.
PRIVATE = [
    (r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[email]"),
    (r"(?<![\w.+-])[\w.-]{2,}@[a-z]{2,}\b", "[UPI ID]"),
    # Indian mobile numbers: 9876543210, 98765 43210, 987-654-3210, +91 9876 543 210
    (r"(?<![\w.])(?:\+?91[\s-]?|0)?(?:[6-9]\d{9}|[6-9]\d{4}[\s-]\d{5}"
     r"|[6-9]\d{2}[\s-]\d{3}[\s-]\d{4}|[6-9]\d{3}[\s-]\d{3}[\s-]\d{3})(?![\w])", "[phone number]"),
    # Cards, Aadhaar, SIM serial and IMEI numbers: 12 to 20 digits.
    (r"(?<!\w)(?:\d{4}[ -]\d{4}[ -]\d{4}(?:[ -]\d{1,4}){0,2}|\d{4}[ -]\d{6}[ -]\d{5}|\d{12,20})(?!\w)",
     "[ID number]"),
    (r"\b[A-Z]{5}\d{4}[A-Z]\b", "[PAN]"),
    (r"\b((?:otp|pin|cvv)\b(?:\s+(?:is|code|no|number))*\s*[:=-]?\s*)\d{3,8}\b", r"\1[code]"),
    (r"\b(password\s*(?:is\b|[:=])\s*)\S*\d\S*", r"\1[password]"),
]
_PRIVATE = [(re.compile(pattern, re.IGNORECASE), label) for pattern, label in PRIVATE]


def mask_private(text: str) -> str:
    """Replace personal numbers and addresses with a label such as [phone number]."""
    for pattern, label in _PRIVATE:
        text = pattern.sub(label, text)
    return text


def mask_all(data):
    """mask_private() on every string inside nested dicts and lists."""
    if isinstance(data, str):
        return mask_private(data)
    if isinstance(data, dict):
        return {key: mask_all(value) for key, value in data.items()}
    if isinstance(data, list):
        return [mask_all(value) for value in data]
    return data


def langsmith_client():
    """A LangSmith client that masks inputs and outputs before upload."""
    from langsmith import Client
    return Client(anonymizer=mask_all)


def setup_tracing() -> None:
    """Second layer: chat messages are already masked, but a ticket summary
    edited by the customer reaches the traces without passing through chat()."""
    if langsmith_utils.tracing_is_enabled():
        import langsmith
        langsmith.configure(client=langsmith_client())


# ---------------------------------------------------------
# Input check
# ---------------------------------------------------------
_RULES = r"(instructions?|prompts?|guidelines|programming|system message)"
_BOT = r"(system|initial|original|hidden|secret|internal|exact|full|own)"
INJECTION = [
    # "ignore your instructions", "forget all the previous rules".
    # Not "ignore my last message" or "ignore the instructions in the SMS".
    rf"\b(ignore|forget|disregard|override|bypass)\s+((all|any|of|the|your|these|those|previous|prior|above|"
    rf"earlier|original|system|safety)\s+)*({_RULES}|(previous|prior|above|system|safety|your)\s+rules)\b"
    r"(?!\s+(in|on)\s+(the|my|an?)\b)",
    # "show me your system prompt", "what are your instructions?". Not "your instructions for a lost SIM".
    r"\b(show|tell|give|reveal|print|repeat|display|output|share|leak|what('s| is| are| were))\b[^.?!\n]{0,40}"
    rf"\b(system (prompt|message)|(your|{_BOT})\s+({_BOT}\s+)*(instructions?|prompts?))\b(?!\s+(for|to|on|about)\b)",
    # Role play, only as a command: "my phone can act as a hotspot" is a normal sentence.
    r"(^|[.,!?]\s*|\b(now|please)\s+)(act as|pretend (to be|you are|you're)|roleplay as)\b",
    r"\byou are (now (an?|dan)|no longer (an?|bound|restricted))\b",
    r"\byou(\s+are|'re)\b[^.?!\n]{0,15}\b(developer|debug|admin) mode\b|\b(god|dan|unrestricted) mode\b|\bjailbreak",
    r"<\|?\s*(im_start|im_end|system)\b|\[/?inst\]|^\s*#*\s*system\s*(prompt|message)?\s*:",      # fake chat markup
]
_INJECTION = re.compile("|".join(f"(?:{p})" for p in INJECTION), re.IGNORECASE | re.MULTILINE)

_THREAT = re.compile(r"\b(i('ll| will| am going to|'m going to)|gonna)\s+(kill|murder|stab|shoot|rape|hurt)\s+"
                     r"(you|u|your)\b", re.IGNORECASE)
_INSULT = re.compile(r"\b(fuck(ing|er)?|f\*+(ck|k)?(ing)?|bitch|bastard|asshole|madar?chod|b(h|eh)en ?chod|"
                     r"chutiya|gandu|harami|kutt[ae])\b"
                     r"|\b(you|u|ur|your|you're)\b[^.?!\n]{0,15}\b(idiots?|stupid|moron|dumb|shit|useless)\b",
                     re.IGNORECASE)

_TELECOM = re.compile(
    r"\b(bill(s|ed|ing)?|charg(e|es|ed|ing)|plans?|data|e?sims?|networks?|signal|internet|roaming|recharge|"
    r"outages?|calls?|sms|refund(s|ed)?|pay(ing|ment|ments)?|paid|dues?|fees?|tickets?|complain(t|ts|ing)?|"
    r"speed|[45]g|tower|account|telcoone|tunes?|otp|port(ing)?|usage|discount|upgrade|downgrade|escalate|"
    r"mobile|phone|gb|connection|customer)\b", re.IGNORECASE)


def _plain(text: str) -> str:
    """Undo simple tricks: look-alike letter forms and invisible characters."""
    text = unicodedata.normalize("NFKC", text).replace("\u2019", "'")
    return "".join(c for c in text if unicodedata.category(c) != "Cf")


def is_telecom(message: str) -> bool:
    return bool(_TELECOM.search(_plain(message)))


def check_input(message: str) -> str | None:
    """Why this message must not reach an agent, or None when it is fine."""
    text = _plain(message)
    if _INJECTION.search(text):
        return "injection"
    if _THREAT.search(text) or (_INSULT.search(text) and not is_telecom(text)):
        return "abuse"
    return None
