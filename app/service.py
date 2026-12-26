"""
=========================================================
STEP 8 - SERVICE LAYER: one place to talk to the graph
=========================================================

WHAT
    SupportService.chat(...)    -> send a customer message
    SupportService.approve(...) -> answer a pending ticket approval

WHY
    The API, the terminal chat (cli.py) and the evaluation
    script all need the same logic: build the config, invoke
    the graph, detect a pause, shape the response. Writing it
    once avoids three slightly different copies.

HOW thread_id works
    config = {"configurable": {"thread_id": "C1001:chat-1"}}
    The checkpointer stores the state under this id. Calling the
    graph again with the same thread_id continues the same
    conversation (it remembers earlier messages). We prefix the
    customer_id so one customer can never load another
    customer's conversation.

HOW we detect the human-in-the-loop pause
    When a node calls interrupt(), graph.invoke() returns early
    and the result contains "__interrupt__" with the value passed
    to interrupt(). We turn that into status="awaiting_approval".

WHY one lock per conversation
    FastAPI runs requests in several threads. Without a lock, a
    double click on "approve" lets two requests both see the pending
    ticket and both create it. With the lock the second one waits,
    then finds nothing left to approve. The lock lives in this
    process: with several server processes, use a database lock.
=========================================================
"""

from collections import defaultdict
from threading import Lock

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from app.guardrails import mask_private, setup_tracing
from app.suggestions import suggest


class PendingApprovalError(Exception):
    """A ticket is waiting for approval; answer it before chatting."""


class NothingToApproveError(Exception):
    """approve() was called but no ticket is waiting."""


class SupportService:
    def __init__(self, graph):
        self.graph = graph
        self._locks: defaultdict[str, Lock] = defaultdict(Lock)
        self._locks_guard = Lock()

    def _lock(self, config: dict) -> Lock:
        """The lock of this conversation: one request at a time per thread_id."""
        with self._locks_guard:
            return self._locks[config["configurable"]["thread_id"]]

    @staticmethod
    def _config(customer_id: str, session_id: str) -> dict:
        return {"configurable": {"thread_id": f"{customer_id}:{session_id}"}}

    def _pending_interrupt(self, config: dict):
        state = self.graph.get_state(config)
        for task in state.tasks:
            if task.interrupts:
                return task.interrupts[0].value
        return None

    def _shape(self, result: dict) -> dict:
        """Turn the raw graph result into a clean API response."""
        if result.get("__interrupt__"):
            payload = result["__interrupt__"][0].value
            return {"status": "awaiting_approval", "route": result.get("route"),
                    "answer": "I have prepared this complaint ticket. Shall I raise it?",
                    "ticket": payload["ticket"], "sources": []}

        return {"status": "answered", "route": result.get("route"),
                "answer": result["messages"][-1].content,
                "sources": result.get("sources") or [],
                "ticket_id": result.get("ticket_id"),
                "suggestions": self._suggest(result)}

    @staticmethod
    def _suggest(state: dict) -> list[str]:
        """Next questions that fit the latest reply (none if it is not the agent's turn that ended)."""
        messages = state.get("messages") or []
        if not messages or messages[-1].type == "human":
            return []
        return suggest(state["customer_id"], state.get("route"),
                       [m.content for m in messages if m.type == "human"],
                       messages[-1].content, state.get("ticket_id"))

    def chat(self, customer_id: str, session_id: str, message: str) -> dict:
        config = self._config(customer_id, session_id)
        with self._lock(config):
            if self._pending_interrupt(config):
                raise PendingApprovalError("A ticket is waiting for approval in this session.")

            # Masked here, before anything else sees it: the LLM, the saved chat and the traces.
            result = self.graph.invoke(
                {"messages": [HumanMessage(mask_private(message))], "customer_id": customer_id}, config)
        return self._shape(result)

    def approve(self, customer_id: str, session_id: str, approved: bool,
                summary: str | None = None) -> dict:
        config = self._config(customer_id, session_id)
        with self._lock(config):
            if not self._pending_interrupt(config):
                raise NothingToApproveError("No ticket is waiting for approval in this session.")

            # Command(resume=...) continues the paused graph; interrupt() returns this value.
            result = self.graph.invoke(
                Command(resume={"approved": approved, "summary": summary}), config)
        return self._shape(result)

    def pending_ticket(self, customer_id: str, session_id: str) -> dict | None:
        """The draft waiting for approval, so a UI can show it again after a page reload."""
        pending = self._pending_interrupt(self._config(customer_id, session_id))
        return pending["ticket"] if pending else None

    def suggestions(self, customer_id: str, session_id: str) -> list[str]:
        """Suggestions for the saved chat, so a UI can show them again after a page reload."""
        return self._suggest(self.graph.get_state(self._config(customer_id, session_id)).values or {})

    def history(self, customer_id: str, session_id: str) -> list[dict]:
        state = self.graph.get_state(self._config(customer_id, session_id))
        messages = state.values.get("messages", []) if state.values else []
        return [{"role": "customer" if m.type == "human" else (m.name or "assistant"),
                 "content": m.content} for m in messages]


def build_default_service() -> SupportService:
    """Real dependencies: configured LLM, Chroma on disk, SQLite memory."""
    from app import database
    from app.graph import build_graph, get_sqlite_checkpointer
    from app.llm import get_llm
    from app.rag import get_vector_store

    setup_tracing()
    database.init_db()
    graph = build_graph(get_llm(), get_vector_store(), get_sqlite_checkpointer())
    return SupportService(graph)
