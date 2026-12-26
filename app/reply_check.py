"""
=========================================================
GUARDRAILS (2 of 2) - what the AI replies
=========================================================

WHAT
    unsupported_figures(reply, facts, asked) lists the amounts,
    data volumes, dates and times in a reply that are NOT in the
    real data. An empty list means the reply passes.

WHY
    A model can read "Rs 250" from a tool and still write "Rs 520".
    Prompts lower that risk; only code can check it.

HOW
    1. Collect the true figures: Facts from the database, the tool
       results or the retrieved policy text.
    2. Find every figure in the reply and look it up in the facts.
       Simple arithmetic counts as true (see add_bills): "Rs 299 more"
       is right when the bill shows Rs 250 + Rs 49.
    3. graph.py / rag.py: if something is unsupported, the model gets
       ONE chance to rewrite. If that fails too, the customer gets a
       plain answer built by code from the real data.
    So a correct reply costs no extra LLM call.

LIMITS (know these)
    - It checks that a figure is real, not that it has the right label:
      "roaming Rs 250" passes when Rs 250 was the extra data charge.
    - Amounts are only seen with a currency (Rs, INR, rupees) or two
      decimals; durations such as "7 working days" are not checked.
=========================================================
"""

import re
from dataclasses import dataclass, field
from itertools import combinations

GST_RATE = 0.18

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|"
          r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?")
_NUM = r"(\d[\d,]*(?:\.\d+)?)"


def _re(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


MONEY = [_re(rf"(?:\brs\.?|\binr|₹|\brupees)\s*{_NUM}"),
         _re(rf"(?<![\w.,-]){_NUM}\s*(?:rs\b|inr\b|rupees\b|/-)"),
         _re(r"(?<![\w.,$-])(\d[\d,]*\.\d\d)(?![\d%]|\s*[GM]B)")]
DOLLARS = _re(rf"\$\s*{_NUM}")                       # every amount we have is in rupees
VOLUME = _re(rf"(?<![\w.]){_NUM}\s*(GB|MB)\b")
# Each date pattern names its parts, so one loop can read them all.
DATES = [_re(r"\b(?P<y>20\d\d)-(?P<m>\d\d)-(?P<d>\d\d)(?!\d)"),
         _re(r"\b(?P<d>\d{1,2})[/-](?P<m>\d{1,2})[/-](?P<y>20\d\d)\b"),
         _re(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<mon>{_MONTH})(?:,?\s+(?P<y>20\d\d)\b)?"),
         _re(rf"\b(?P<mon>{_MONTH})\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\b(?!\))(?:,?\s+(?P<y>20\d\d)\b)?"),
         _re(r"\b(?P<y>20\d\d)-(?P<m>\d\d)(?![\d-])"),
         _re(rf"\b(?P<mon>{_MONTH})\s+(?P<y>20\d\d)\b")]
TIMES = [_re(r"\b(?P<h>\d{1,2})(?::(?P<min>\d\d))?\s*(?P<ap>[ap])\.?m\b"),
         _re(r"(?<![\d:])(?P<h>\d{1,2}):(?P<min>\d\d)(?!:?\d)")]

# "I don't see a Rs 500 charge": repeating the customer's own figure to deny it is fine.
DENIAL = _re(r"\b(no|not|never|cannot|without|instead of|rather than|incorrect|unable)\b|n't\b")


@dataclass
class Facts:
    """The figures a reply is allowed to contain."""
    money: set[float] = field(default_factory=set)
    volume: set[tuple[float, str]] = field(default_factory=set)
    dates: set[tuple] = field(default_factory=set)            # (year, month, day); year or day can be None
    times: set[tuple[int, int]] = field(default_factory=set)

    def add_text(self, text: str) -> "Facts":
        for kind, value, _ in _figures(text):
            if kind != "dollars":
                getattr(self, kind).add(value)
        return self

    def add_bills(self, bills: list[dict]) -> "Facts":
        """Bill amounts, plus sums and differences a good answer may mention."""
        columns = ["plan_charge", "extra_data", "roaming", "vas", "tax"]
        for b in bills:
            lines = [b[c] for c in columns if b[c]]
            for size in range(1, len(lines) + 1):
                self.money.update(sum(c) for c in combinations(lines, size))
            # The same lines with GST, and the GST on them.
            before_tax = [b[c] for c in columns[:-1] if b[c]]
            for size in range(1, len(before_tax) + 1):
                for c in combinations(before_tax, size):
                    self.money.update((sum(c) * GST_RATE, sum(c) * (1 + GST_RATE)))
            self.money.update((0.0, b["total"]))
            self.add_text(f"{b['due_date']} {b['month']}")
        for a, b in combinations(bills, 2):                   # "Rs 352.82 more than October"
            self.money.update(abs(a[c] - b[c]) for c in columns + ["total"])
        return self

    def add_usage(self, usage: dict | None, extra_charge: float = 0) -> "Facts":
        if usage:
            used, limit = usage["data_gb"], usage["data_limit_gb"]
            self.volume.update({(used, "GB"), (limit, "GB"), (abs(used - limit), "GB")})
            if extra_charge and used > limit:
                self.money.add(extra_charge / (used - limit))          # the rate per GB
            self.add_text(usage["month"])
        return self

    def add_multiples(self, question: str) -> "Facts":
        """For "what do 4 extra GB cost?": the policy rate times the customer's number."""
        counts = {float(n) for n in re.findall(r"(?<![\w.])\d{1,3}(?![\w.]*\d)", question)}
        self.money.update({rate * n for rate in self.money for n in counts})
        self.volume.update((n, unit) for n in counts for unit in ("GB", "MB"))
        return self

    def supports(self, kind: str, value, written: str) -> bool:
        if kind == "dollars":
            return False
        if kind == "money":                                   # "Rs 1,060" may stand for 1059.64
            margin = 0.06 if re.search(r"\d\.\d", written) else 0.999
            return any(abs(value - known) < margin for known in self.money)
        if kind == "volume":
            return any(unit == value[1] and abs(value[0] - known) < 0.06 for known, unit in self.volume)
        if kind == "dates":                                   # parts left out by either side match
            return any(all(a is None or b is None or a == b for a, b in zip(value, known))
                       and (value[2] is None or known[2] is not None) for known in self.dates)
        return value in self.times


def _figures(text: str) -> list[tuple]:
    """Every (kind, value, text as written) in the text."""
    found = []

    def take(kind, pattern, read):
        """Read and blank out the matches, so later patterns do not see them again."""
        nonlocal text
        for m in pattern.finditer(text):
            value = read(m)
            if value is not None:
                found.append((kind, value, m.group().strip(" ,.")))
        text = pattern.sub(lambda m: " " * len(m.group()), text)

    number = lambda m: float(m.group(1).replace(",", ""))     # noqa: E731

    def date(m):
        parts = m.groupdict()
        month = MONTHS[parts["mon"][:3].lower()] if parts.get("mon") else int(parts["m"])
        year, day = parts.get("y"), parts.get("d")
        return (int(year) if year else None, month, int(day) if day else None)

    def time(m):
        hour, minute, ap = int(m["h"]), int(m["min"] or 0), m.groupdict().get("ap")
        if ap:
            hour = hour % 12 + (12 if ap.lower() == "p" else 0)
        return (hour, minute) if hour < 24 and minute < 60 else None

    for pattern in DATES:
        take("dates", pattern, date)
    for pattern in TIMES:
        take("times", pattern, time)
    take("dollars", DOLLARS, number)
    take("volume", VOLUME, lambda m: (number(m), m.group(2).upper()))
    for pattern in MONEY:
        take("money", pattern, number)
    return found


def _sentences(text: str) -> list[str]:
    return re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z*])", text.replace("**", "").replace("\u2019", "'"))


def stated_facts(replies: list[str]) -> str:
    """Earlier replies as a source of figures, without what they denied."""
    return "\n".join(s for reply in replies for s in _sentences(reply) if not DENIAL.search(s))


def unsupported_figures(reply: str, facts: Facts, asked: str = "", echo_ok: bool = False) -> list[str]:
    """Figures in `reply` that `facts` does not contain, as written.

    `asked` is what the customer wrote. Their times and volumes may be repeated,
    but an amount or a bill date only to deny it: agreeing with a wrong amount
    is exactly the mistake to catch. echo_ok allows all of them (a complaint
    ticket reports what the customer says)."""
    theirs = Facts().add_text(asked)
    bad = []
    for sentence in _sentences(reply):
        denied = bool(DENIAL.search(sentence))
        about_bill = bool(re.search(r"\b(due|bill|pay|paid)\b", sentence, re.IGNORECASE))
        for kind, value, written in _figures(sentence):
            if facts.supports(kind, value, written):
                continue
            strict = kind == "money" or (kind == "dates" and about_bill)
            if theirs.supports(kind, value, written) and (echo_ok or denied or not strict):
                continue
            if written not in bad:
                bad.append(written)
    return bad


def correction(bad: list[str]) -> str:
    """What the model is told when it gets its one chance to rewrite."""
    return (f"Your last answer contains figures that are not in the data: {', '.join(bad)}. "
            "Write the answer again. Use only amounts, dates and times that appear in the data you were given, "
            "in Indian Rupees (Rs). Leave a figure out if you cannot find it. "
            "Reply with the corrected answer only and do not mention this check.")
