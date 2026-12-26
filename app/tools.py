"""
=========================================================
STEP 4 - TOOLS (what the agents are allowed to DO)
=========================================================

WHAT
    Python functions wrapped with LangChain's @tool, so an
    LLM can call them. Two groups:
        billing tools -> used only by the Billing agent
        network tools -> used only by the Network agent

WHY each agent gets only its own tools
    An agent with 3 focused tools picks the right one far
    more often than an agent with 15 tools. Small tool sets
    = fewer mistakes. This is the main reason for using
    several specialist agents instead of one big agent.

HOW a tool call works
    1. @tool reads the function name, its docstring and its
       type hints, and builds a JSON schema like:
           {"name": "get_current_bill", "description": "...",
            "parameters": {...}}
    2. That schema is sent to the LLM with the conversation.
    3. The LLM replies with a "tool call" (name + arguments)
       instead of text.
    4. LangGraph runs the Python function and sends the
       result back to the LLM as a ToolMessage.
    5. The LLM reads the result and either calls another
       tool or writes the final answer.
    => The DOCSTRING is part of the prompt. Write it for the
       LLM: say clearly when to use the tool.

SECURITY: why customer_id is NOT a tool argument
    The tools are created inside make_billing_tools(customer_id),
    so customer_id is fixed by OUR code (from the logged-in
    user), not chosen by the LLM. Even if a user types
    "show me the bill of customer C1002", the agent has no
    way to ask for it. This blocks a whole class of prompt
    injection / data leak problems.
=========================================================
"""

import json
from datetime import datetime, timedelta, timezone

from langchain_core.tools import BaseTool, tool

from app import database as db


def _to_text(data) -> str:
    """Tools return strings. JSON is easy for an LLM to read."""
    return json.dumps(data, indent=1, default=str)


# ---------------------------------------------------------
# Billing tools
# ---------------------------------------------------------
def bills_with_usage(customer_id: str, limit: int) -> list[dict]:
    """Bills, newest first. A bill with extra data charges also carries that
    month's data usage. Small models often skip the second tool call and tell
    the customer to check their usage, so code adds it here."""
    bills = db.get_bills(customer_id, limit=limit)
    usage = db.get_usage(customer_id)                # latest month only
    for bill in bills:
        if usage and bill["extra_data"] > 0 and bill["month"] == usage["month"]:
            bill["data_usage"] = {
                "used_gb": usage["data_gb"], "plan_limit_gb": usage["data_limit_gb"],
                "over_limit_gb": round(usage["data_gb"] - usage["data_limit_gb"], 2)}
    return bills


def make_billing_tools(customer_id: str) -> list[BaseTool]:

    @tool
    def get_current_bill() -> str:
        """Get the customer's latest bill with a line-by-line breakdown
        (plan charge, extra data, roaming, value-added services, tax, total,
        due date, paid/unpaid). Use for any question about the current bill."""
        bills = bills_with_usage(customer_id, limit=1)
        return _to_text(bills[0]) if bills else "No bills found."

    @tool
    def get_bill_history(months: int = 3) -> str:
        """Get the last N bills (default 3). Use this to COMPARE bills,
        for example when the customer asks why the bill went up."""
        months = max(1, min(int(months), 12))       # never trust LLM input blindly
        return _to_text(bills_with_usage(customer_id, limit=months))

    @tool
    def get_data_usage() -> str:
        """Get this month's data (GB), voice minutes and SMS usage, and the
        plan's data limit. Use when the bill has extra data charges or the
        customer asks about usage."""
        usage = db.get_usage(customer_id)
        return _to_text(usage) if usage else "No usage data found."

    @tool
    def get_plan_details() -> str:
        """Get the customer's current plan name, monthly price and city."""
        customer = dict(db.get_customer(customer_id) or {})
        customer.pop("name", None)          # not needed for an answer, so the LLM and traces never see it
        return _to_text(customer)

    return [get_current_bill, get_bill_history, get_data_usage, get_plan_details]


# ---------------------------------------------------------
# Network tools
# ---------------------------------------------------------
IST = timezone(timedelta(hours=5, minutes=30))      # outage times in the DB are Indian time
TICKET_AFTER_ETA = timedelta(hours=6)               # rule in network_and_outages.md


def now_ist() -> datetime:
    return datetime.now(IST)


def outage_report(city: str) -> str:
    """Active outages, each with advice on raising a ticket. The LLM does not
    know the current time, so code compares it with the ETA, not the prompt."""
    outages = db.get_outages(city)
    for o in outages:
        eta = datetime.strptime(o["eta"], "%Y-%m-%d %H:%M").replace(tzinfo=IST)
        late = now_ist() - eta
        if late > TICKET_AFTER_ETA:
            o["ticket_advice"] = ("The expected fix time has passed by more than 6 hours. Apologise, and tell "
                                  "the customer they can say \"raise a complaint\" to open a network ticket.")
        elif late > timedelta(0):
            o["ticket_advice"] = ("The expected fix time has just passed and the team is still working on it. "
                                  "A ticket can be raised if it is not fixed within 6 hours of that time.")
        else:
            o["ticket_advice"] = "No ticket is needed: the team is already working on it."
    return _to_text({"city": city, "active_outages": outages})


def make_network_tools(customer_id: str) -> list[BaseTool]:

    @tool
    def check_my_area_outages() -> str:
        """Check for ACTIVE network outages in the customer's own city.
        Use first whenever the customer reports no signal, slow data or
        call drops."""
        customer = db.get_customer(customer_id)
        if not customer:
            return "Customer not found."
        return outage_report(customer["city"])

    @tool
    def check_city_outages(city: str) -> str:
        """Check for ACTIVE network outages in a specific city that the
        customer mentions (for example when they are travelling)."""
        return outage_report(city)

    @tool
    def basic_troubleshooting_steps() -> str:
        """Standard self-help steps for signal or data problems when there is
        NO outage in the area."""
        return _to_text([
            "Turn Airplane mode on for 10 seconds, then off.",
            "Restart the phone.",
            "Check that Mobile data and the correct APN are enabled.",
            "Remove and re-insert the SIM card.",
            "Try the SIM in another phone to rule out a handset problem.",
        ])

    return [check_my_area_outages, check_city_outages, basic_troubleshooting_steps]
