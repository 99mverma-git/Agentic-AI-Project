"""
=========================================================
STEP 7 - THE LANGGRAPH: supervisor + specialists + approval
=========================================================

THE PICTURE

                        START
                          |
                     [input_check]  rules, no LLM -> blocked message: fixed reply, END
                          |
                     [supervisor]   LLM with structured output
                          |         -> route = billing / network / faq / ticket
                          |            (off_topic: fixed reply from [off_topic], END)
        +---------+-------+---------+-------------+
        |         |                 |             |
   [billing]  [network]          [faq]      [draft_ticket]   LLM fills TicketDraft
    agent      agent           RAG chain          |
    + tools    + tools                     [human_approval]  interrupt() -> graph PAUSES
        |         |                 |          |        |
       END       END               END    approved   rejected
                                              |        |
                                       [create_ticket] END
                                              |
                                             END

HOW EACH PIECE WORKS
  Nodes      : plain Python functions (state) -> partial state update.
  Edges      : add_edge(a, b) = "after a, always run b".
  Conditional: add_conditional_edges("supervisor", pick_route)
               runs pick_route(state) and goes to the node it names.
  Command    : a node can return Command(goto="x", update={...})
               to update state AND choose the next node itself
               (used in human_approval).
  interrupt(): saves the state through the checkpointer and stops.
               The API returns the draft ticket to the user. When the
               user answers, graph.invoke(Command(resume=answer)) continues
               from the same node, with interrupt() returning the answer.
  Checkpointer: saves state after every node, per thread_id.
               Gives memory across turns and makes pause/resume possible.

WHERE replies are checked (reply_check.py)
  billing, network, faq and draft_ticket compare every amount and
  date they write with the real data before it leaves the node. Only
  a failed check costs an extra LLM call: one rewrite. If that fails
  too, code writes the answer from the data (the *_fallback functions).

WHY the specialist agents are built per request
  make_billing_tools(customer_id) binds the tools to the logged-in
  customer, so we create the agent inside the node where we know
  customer_id. create_agent is cheap (no network calls), so this
  costs nothing noticeable.

WHY only the specialist's FINAL answer goes into the main history
  The agent's internal tool calls/results are noisy. The main
  conversation keeps only user messages and final answers, which
  keeps prompts short (cheaper, faster). The full detail is still
  visible in LangSmith traces.
=========================================================
"""

import json
import logging
import sqlite3
from typing import Literal

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app import config
from app import database as db
from app.guardrails import BLOCKED_REPLIES, OFF_TOPIC_REPLY, check_input, is_telecom
from app.prompts import (BILLING_AGENT_PROMPT, NETWORK_AGENT_PROMPT, SUPERVISOR_PROMPT,
                         TICKET_DRAFT_PROMPT)
from app.rag import answer_question, standalone_question
from app.reply_check import Facts, correction, stated_facts, unsupported_figures
from app.state import RouteDecision, SupportState, TicketDraft
from app.tools import make_billing_tools, make_network_tools, outage_report

log = logging.getLogger(__name__)

HISTORY_WINDOW = 10        # how many recent messages the LLMs see
SLA = {"P1": "4 hours", "P2": "24 hours", "P3": "72 hours", "P4": "7 days"}
BILLING_DISPUTE_TIME = "7 working days"
GUARD = "guardrail"        # name of the fixed replies to blocked and off-topic messages


def recent_messages(state: SupportState, n: int = HISTORY_WINDOW) -> list[AnyMessage]:
    """Only the last n user/assistant messages: enough context, fewer tokens.
    A message that was turned away is left out, so it cannot work as history either."""
    kept = []
    for m in state["messages"]:
        if isinstance(m, AIMessage) and m.name == GUARD:
            if kept and isinstance(kept[-1], HumanMessage):
                kept.pop()
        elif isinstance(m, (HumanMessage, AIMessage)):
            kept.append(m)
    return kept[-n:]


def resolution_time(category: str, priority: str) -> str:
    """What the policies promise. Billing disputes have their own investigation
    time (refunds_and_disputes.md), whatever their priority."""
    return BILLING_DISPUTE_TIME if category == "billing" else SLA[priority]


def account_facts(customer_id: str) -> str:
    """Plan + latest bill as plain text, so the ticket drafter uses real numbers."""
    customer = db.get_customer(customer_id) or {}
    bills = db.get_bills(customer_id, limit=1)
    lines = [f"Customer ID: {customer_id}, city: {customer.get('city')}, "
             f"plan: {customer.get('plan_name')} (Rs {customer.get('plan_price')})"]
    if bills:
        b = bills[0]
        lines.append(f"Latest bill {b['month']}: plan Rs {b['plan_charge']}, extra data Rs {b['extra_data']}, "
                     f"roaming Rs {b['roaming']}, VAS (caller tunes etc.) Rs {b['vas']}, GST Rs {b['tax']}, "
                     f"total Rs {b['total']}, due {b['due_date']}, {b['status']}")
    return "\n".join(lines)


# ---------------------------------------------------------
# Reply check: the true figures, and answers built without an LLM
# ---------------------------------------------------------
def customer_words(messages: list[AnyMessage]) -> str:
    return "\n".join(m.text for m in messages if isinstance(m, HumanMessage))


def true_figures(customer_id: str, messages: list[AnyMessage]) -> Facts:
    """Figures from the customer's account, this turn's tool results and earlier (checked) replies."""
    bills = db.get_bills(customer_id, limit=12)
    customer = db.get_customer(customer_id) or {}
    facts = Facts().add_bills(bills).add_usage(db.get_usage(customer_id), bills[0]["extra_data"] if bills else 0)
    facts.money.add(customer.get("plan_price", 0.0))
    facts.add_text("\n".join(m.text for m in messages if isinstance(m, ToolMessage)))
    return facts.add_text(stated_facts([m.text for m in messages if isinstance(m, AIMessage)]))


def _rs(amount: float) -> str:
    return f"Rs {amount:,.2f}".removesuffix(".00")


def billing_fallback(customer_id: str) -> str:
    lines = ["I could not confirm every figure in my answer, so here is exactly what your account shows:"]
    names = [("plan_charge", "plan"), ("extra_data", "extra data"), ("roaming", "roaming"),
             ("vas", "add-on services such as caller tunes"), ("tax", "GST")]
    for b in db.get_bills(customer_id, limit=2):
        parts = ", ".join(f"{name} {_rs(b[column])}" for column, name in names if b[column])
        lines.append(f"- {b['month']} bill: {_rs(b['total'])} ({parts}). Due {b['due_date']}, {b['status'].lower()}.")
    if usage := db.get_usage(customer_id):
        lines.append(f"- Data used in {usage['month']}: {usage['data_gb']:g} GB of {usage['data_limit_gb']:g} GB.")
    return "\n".join(lines) + '\n\nIf a charge looks wrong, you can say "raise a complaint".'


def network_fallback(customer_id: str, messages: list[AnyMessage]) -> str:
    """The outages the agent looked up in this turn, or else those in the customer's city."""
    reports = []
    for m in messages:
        if isinstance(m, ToolMessage) and "active_outages" in m.text:
            reports.append(json.loads(m.text))
    if not reports:
        reports = [json.loads(outage_report((db.get_customer(customer_id) or {}).get("city", "")))]
    lines = ["I could not confirm every detail in my answer, so here is exactly what our network system shows:"]
    for report in reports:
        for o in report["active_outages"]:
            lines.append(f"- {o['area']}, {o['city']}: {o['issue']}. Expected fix: {o['eta']}.")
        if not report["active_outages"]:
            lines.append(f"- No active outage in {report['city']}.")
    return "\n".join(lines) + ('\n\nIf the problem continues more than 6 hours after an expected fix time, or there is '
                               'no outage in your area, you can say "raise a complaint".')


def build_graph(llm: BaseChatModel, vector_store, checkpointer=None):
    """Wire up all nodes and edges. Dependencies are passed in, so tests
    can use a fake LLM and an in-memory vector store."""

    # ------------------------------------------------- input check (rules, no LLM)
    def input_check(state: SupportState):
        problem = check_input(state["messages"][-1].text)
        if not problem:
            return {"route": None}
        log.warning("message blocked: %s", problem)
        return {"route": "blocked", "sources": [], "ticket_draft": None, "ticket_id": None,
                "messages": [AIMessage(content=BLOCKED_REPLIES[problem], name=GUARD)]}

    def off_topic(state: SupportState):
        return {"messages": [AIMessage(content=OFF_TOPIC_REPLY, name=GUARD)]}

    # ------------------------------------------------- supervisor
    router = llm.with_structured_output(RouteDecision)

    def supervisor(state: SupportState):
        try:
            decision = router.invoke([SystemMessage(SUPERVISOR_PROMPT), *recent_messages(state)])
            route = decision.route
            if route == "off_topic" and is_telecom(state["messages"][-1].text):
                route = "faq"                  # never turn away what may be a real question
            log.info("route=%s reason=%s", route, decision.reason)
        except Exception:                      # bad JSON from a small model, timeout...
            log.exception("Router failed, falling back to faq")
            route = "faq"                      # safest default: read-only answer
        # Reset the per-turn fields so nothing leaks from the previous turn.
        return {"route": route, "sources": [], "ticket_draft": None, "ticket_id": None}

    def pick_route(state: SupportState) -> str:
        return "draft_ticket" if state["route"] == "ticket" else state["route"]

    # ------------------------------------------------- specialists (ReAct agents)
    def run_specialist(state: SupportState, tools, prompt: str, name: str, fallback):
        agent = create_agent(llm, tools, system_prompt=prompt, name=name)
        limits = {"recursion_limit": config.AGENT_RECURSION_LIMIT}      # stops endless tool loops
        customer_id = state["customer_id"]

        def problems(messages):
            # The reply being checked is not a source for itself, so [:-1].
            return unsupported_figures(messages[-1].text, true_figures(customer_id, messages[:-1]), asked)

        history = recent_messages(state)
        asked = customer_words(history)
        messages = agent.invoke({"messages": history}, limits)["messages"]
        answer = messages[-1].text
        if bad := problems(messages):
            log.warning("%s: figures not in the data: %s", name, bad)
            answer = None
            before = messages[:-1]             # the wrong reply must not count as a source
            try:
                retry = agent.invoke({"messages": [*messages, HumanMessage(correction(bad))]}, limits)["messages"]
                new = retry[len(messages) + 1:]
                if not problems([*before, *new]):
                    answer = new[-1].text
                messages = [*before, *new]
            except Exception:                  # the customer still gets the real figures
                log.exception("%s: rewrite failed", name)
        return {"messages": [AIMessage(content=answer or fallback(customer_id, messages), name=name)]}

    def billing(state: SupportState):
        tools = make_billing_tools(state["customer_id"])
        return run_specialist(state, tools, BILLING_AGENT_PROMPT, "billing_agent",
                              lambda customer_id, _: billing_fallback(customer_id))

    def network(state: SupportState):
        tools = make_network_tools(state["customer_id"])
        return run_specialist(state, tools, NETWORK_AGENT_PROMPT, "network_agent", network_fallback)

    # ------------------------------------------------- FAQ (RAG chain, not an agent)
    def faq(state: SupportState):
        question = standalone_question(recent_messages(state), llm)
        result = answer_question(question, llm, vector_store)
        return {"messages": [AIMessage(content=result["answer"], name="faq_agent")],
                "sources": result["sources"]}

    # ------------------------------------------------- ticket flow
    drafter = llm.with_structured_output(TicketDraft)

    def draft_ticket(state: SupportState):
        # Ground the draft in REAL account data. Without this, the LLM only sees
        # the chat; if the chat never mentioned the amount, it invents one
        # (seen in testing: "$5 on 2023-10-15" instead of "Rs 49, Nov 2026").
        facts = account_facts(state["customer_id"])
        history = recent_messages(state)
        prompt = [SystemMessage(TICKET_DRAFT_PROMPT),
                  SystemMessage(f"Customer account facts (trusted data):\n{facts}"), *history]
        draft = drafter.invoke(prompt).model_dump()

        # A complaint may repeat what the customer claims, so their own figures are fine here.
        known, asked = true_figures(state["customer_id"], history), customer_words(history)
        if bad := unsupported_figures(draft["summary"], known, asked, echo_ok=True):
            log.warning("ticket draft: figures not in the data: %s", bad)
            summary = None
            try:
                retry = drafter.invoke([*prompt, HumanMessage(correction(bad))]).model_dump()
                if not unsupported_figures(retry["summary"], known, asked, echo_ok=True):
                    summary = retry["summary"]
            except Exception:
                log.exception("ticket draft: rewrite failed")
            # Last resort: the customer's own words. They can still edit them before raising it.
            last = [m.text for m in history if isinstance(m, HumanMessage)][-2:]
            draft["summary"] = summary or f"Customer wrote: \"{' / '.join(last)[:500]}\""
        return {"ticket_draft": draft}

    def human_approval(state: SupportState) -> Command[Literal["create_ticket", "__end__"]]:
        # Execution STOPS here. The value passed to interrupt() is returned
        # to the caller. On resume, interrupt() returns the human's answer.
        # Note: on resume this node runs again from the top, so a node with
        # an interrupt must have no side effects before the interrupt.
        answer = interrupt({"type": "ticket_approval",
                            "ticket": state["ticket_draft"],
                            "question": "Shall I raise this ticket?"})

        if isinstance(answer, dict) and answer.get("approved"):
            draft = dict(state["ticket_draft"])
            if answer.get("summary"):                 # the human may edit the text
                draft["summary"] = answer["summary"]
            return Command(goto="create_ticket", update={"ticket_draft": draft})

        msg = AIMessage(content="Okay, I have not raised a ticket. Is there anything else I can help with?",
                        name="ticket_agent")
        return Command(goto=END, update={"messages": [msg], "ticket_draft": None})

    def create_ticket(state: SupportState):
        # The ONLY place that writes data, and it runs only after approval.
        t = state["ticket_draft"]
        ticket_id = db.create_ticket(state["customer_id"], t["category"], t["priority"], t["summary"])
        msg = AIMessage(
            content=(f"Your complaint has been registered. Ticket number: TKT-{ticket_id} "
                     f"({t['category']}, priority {t['priority']}). "
                     f"Expected resolution time: {resolution_time(t['category'], t['priority'])}. "
                     "You will get updates by SMS."),
            name="ticket_agent")
        return {"messages": [msg], "ticket_id": ticket_id}

    # ------------------------------------------------- wiring
    g = StateGraph(SupportState)
    g.add_node("input_check", input_check)
    g.add_node("off_topic", off_topic)
    g.add_node("supervisor", supervisor)
    g.add_node("billing", billing)
    g.add_node("network", network)
    g.add_node("faq", faq)
    g.add_node("draft_ticket", draft_ticket)
    g.add_node("human_approval", human_approval)
    g.add_node("create_ticket", create_ticket)

    g.add_edge(START, "input_check")
    g.add_conditional_edges("input_check", lambda state: END if state["route"] == "blocked" else "supervisor",
                            ["supervisor", END])
    g.add_conditional_edges("supervisor", pick_route,
                            ["billing", "network", "faq", "draft_ticket", "off_topic"])
    g.add_edge("billing", END)
    g.add_edge("network", END)
    g.add_edge("faq", END)
    g.add_edge("off_topic", END)
    g.add_edge("draft_ticket", "human_approval")
    # human_approval chooses its next node itself with Command(goto=...)
    g.add_edge("create_ticket", END)

    return g.compile(checkpointer=checkpointer)


def get_sqlite_checkpointer(path=config.CHECKPOINT_DB_PATH):
    """Conversation memory that survives restarts (a file on disk).
    In production you would use PostgresSaver instead; the code is the same."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)   # FastAPI uses several threads
    return SqliteSaver(conn)
