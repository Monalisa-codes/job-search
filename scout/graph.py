"""Graph assembly: nodes, edges, the two routing decisions, the checkpointer and the store."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from . import nodes
from .state import ScoutState


def build_graph(checkpointer=None, store=None):
    """Compile the agent.

    checkpointer: persists state at every step, which is what lets an interrupted run resume
                  on the same thread_id (MemorySaver = in-process; swap for SqliteSaver/Postgres to persist).
    store:        long-term memory shared across threads (remembers the user's preferred currency).
    """
    g = StateGraph(ScoutState)

    g.add_node("intake", nodes.intake)
    g.add_node("check_request", nodes.check_request)
    g.add_node("ask_user", nodes.ask_user)  # pause #1
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("approve_plan", nodes.approve_plan)  # optional pause #2
    g.add_node("fetch_postings", nodes.fetch_postings)
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("prepare_batches", nodes.prepare_batches)
    g.add_node("analyse_batch", nodes.analyse_batch)  # runs in parallel via Send
    g.add_node("merge_analysis", nodes.merge_analysis)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_request")

    # Decision 1: is the request clear?  no -> pause and ask, then re-check with the answers.
    g.add_conditional_edges("check_request", nodes.route_clarity,
                            {"ask_user": "ask_user", "plan_search": "plan_search", "write_brief": "write_brief"})
    g.add_edge("ask_user", "check_request")

    g.add_conditional_edges("plan_search", nodes.route_after_plan,
                            {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings", "write_brief": "write_brief"})
    g.add_conditional_edges("approve_plan", nodes.route_after_approval,
                            {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings", "write_brief": "write_brief"})

    # Decision 2: enough postings?  no -> broaden and fetch again (max 2), then continue with what we have.
    g.add_conditional_edges("fetch_postings", nodes.route_after_fetch,
                            {"broaden_search": "broaden_search", "prepare_batches": "prepare_batches", "write_brief": "write_brief"})
    g.add_edge("broaden_search", "fetch_postings")

    # Fan-out / fan-in: one analyse_batch worker per batch, then merge.
    g.add_conditional_edges("prepare_batches", nodes.dispatch_batches, ["analyse_batch"])
    g.add_edge("analyse_batch", "merge_analysis")
    g.add_edge("merge_analysis", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store or InMemoryStore())
