from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

from classifier import intent_classifier_node
from collection_agent import collection_agent_node
from data_guardian import data_guardian_node, data_guardian_router
from fire_agent import fire_agent_node
from health_agent import health_agent_node
from life_event_agent import life_event_agent_node
from mf_xray_agent import mf_xray_agent_node
from profile_extractor import profile_extractor_node
from state import GraphState
from supervisor import supervisor_node, supervisor_router
from tax_agent import tax_agent_node


def build_graph(checkpointer=None):
    builder = StateGraph(GraphState)

    builder.add_node("profile_extractor", profile_extractor_node)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("intent_classifier", intent_classifier_node)
    builder.add_node("data_guardian", data_guardian_node)
    builder.add_node("collection_agent", collection_agent_node)
    builder.add_node("fire_plan", fire_agent_node)
    builder.add_node("tax", tax_agent_node)
    builder.add_node("health_score", health_agent_node)
    builder.add_node("mf_xray", mf_xray_agent_node)
    builder.add_node("life_event", life_event_agent_node)

    builder.set_entry_point("profile_extractor")
    builder.add_edge("profile_extractor", "supervisor")

    builder.add_conditional_edges(
        "supervisor",
        supervisor_router,
        {
            "intent_classifier": "intent_classifier",
            "data_guardian": "data_guardian",
        },
    )

    builder.add_conditional_edges(
        "intent_classifier",
        lambda state: state.get("active_intent", "health_score") or "health_score",
        {
            "fire_plan": "data_guardian",
            "mf_xray": "data_guardian",
            "tax": "data_guardian",
            "health_score": "data_guardian",
            "life_event": "data_guardian",
        },
    )

    builder.add_conditional_edges(
        "data_guardian",
        data_guardian_router,
        {
            "collection_agent": "collection_agent",
            "fire_plan": "fire_plan",
            "mf_xray": "mf_xray",
            "tax": "tax",
            "health_score": "health_score",
            "life_event": "life_event",
        },
    )

    builder.add_edge("collection_agent", "data_guardian")
    builder.add_edge("fire_plan", END)
    builder.add_edge("tax", END)
    builder.add_edge("health_score", END)
    builder.add_edge("mf_xray", END)
    builder.add_edge("life_event", END)

    graph_checkpointer = checkpointer or InMemorySaver()
    return builder.compile(checkpointer=graph_checkpointer)
