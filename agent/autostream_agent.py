"""
agent/autostream_agent.py
AutoStream Conversational AI Agent — LangGraph + OpenRouter
"""
 
from __future__ import annotations
 
import os
import re
from typing import Annotated, Literal, TypedDict
 
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
 
from tools.lead_capture import mock_lead_capture
from utils.rag_retriever import retrieve_context
 
 
# ── 1. STATE ──────────────────────────────────────────────
 
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    intent: Literal["greeting", "inquiry", "high_intent", "unknown"]
    lead_name: str | None
    lead_email: str | None
    lead_platform: str | None
    collection_step: Literal["name", "email", "platform", "done"] | None
    lead_captured: bool
 
 
# ── 2. LLM via OpenRouter ─────────────────────────────────
 
llm = ChatOpenAI(
    model="anthropic/claude-3-haiku",
    temperature=0.3,
    max_tokens=512,
    openai_api_key=os.environ.get("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
)
 
 
# ── 3. HELPER ─────────────────────────────────────────────
 
def _history_to_langchain(messages: list) -> list:
    out = []
    for m in messages:
        if isinstance(m, (HumanMessage, AIMessage, SystemMessage)):
            out.append(m)
        elif isinstance(m, dict):
            role = m.get("role", "")
            content = m.get("content", "")
            if role == "human":
                out.append(HumanMessage(content=content))
            elif role == "ai":
                out.append(AIMessage(content=content))
    return out
 
 
# ── 4. NODE: classify_intent ──────────────────────────────
 
INTENT_SYSTEM = """You are an intent classifier for AutoStream, a SaaS video editing tool.
 
Classify the user's latest message into exactly one of these labels:
- greeting      : casual hello, hi, hey, how are you, etc.
- inquiry       : asking about features, pricing, plans, policies, comparisons
- high_intent   : showing desire to sign up, try, buy, get started, or subscribe
 
Reply with ONLY the label word — no punctuation, no explanation."""
 
 
def classify_intent(state: AgentState) -> AgentState:
    user_msg = state["messages"][-1]
    text = user_msg.content if hasattr(user_msg, "content") else user_msg.get("content", "")
 
    response = llm.invoke([
        SystemMessage(content=INTENT_SYSTEM),
        HumanMessage(content=text),
    ])
 
    raw = response.content.strip().lower()
    if "high" in raw:
        intent = "high_intent"
    elif "inquiry" in raw or "product" in raw or "pric" in raw:
        intent = "inquiry"
    elif "greeting" in raw or "greet" in raw:
        intent = "greeting"
    else:
        intent = "unknown"
 
    return {**state, "intent": intent}
 
 
# ── 5. NODE: greet ────────────────────────────────────────
 
GREET_SYSTEM = """You are AutoStream's friendly AI assistant.
AutoStream is a SaaS platform for automated video editing aimed at content creators.
Respond warmly to greetings and briefly invite the user to ask about plans or features.
Keep it under 3 sentences."""
 
 
def greet(state: AgentState) -> AgentState:
    history = _history_to_langchain(state["messages"])
    response = llm.invoke([SystemMessage(content=GREET_SYSTEM)] + history)
    return {**state, "messages": state["messages"] + [AIMessage(content=response.content)]}
 
 
# ── 6. NODE: rag_response ─────────────────────────────────
 
RAG_SYSTEM_TEMPLATE = """You are AutoStream's knowledgeable AI assistant.
Answer the user's question using ONLY the context below. Be helpful, concise, and accurate.
If the answer is not in the context, say you will connect them with the support team.
 
Context:
{context}
"""
 
 
def rag_response(state: AgentState) -> AgentState:
    user_msg = state["messages"][-1]
    query = user_msg.content if hasattr(user_msg, "content") else user_msg.get("content", "")
 
    context = retrieve_context(query)
    system_prompt = RAG_SYSTEM_TEMPLATE.format(context=context)
 
    history = _history_to_langchain(state["messages"])
    response = llm.invoke([SystemMessage(content=system_prompt)] + history)
 
    return {**state, "messages": state["messages"] + [AIMessage(content=response.content)]}
 
 
# ── 7. NODE: collect_lead ─────────────────────────────────
 
def _extract_field(text: str, field: str) -> str | None:
    if field == "email":
        match = re.search(r"[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}", text)
        return match.group(0) if match else None
    cleaned = text.strip().strip(".,!?\"'")
    if len(cleaned.split()) <= 5:
        return cleaned
    return None
 
 
def collect_lead(state: AgentState) -> AgentState:
    user_msg = state["messages"][-1]
    user_text = user_msg.content if hasattr(user_msg, "content") else user_msg.get("content", "")
 
    name     = state.get("lead_name")
    email    = state.get("lead_email")
    platform = state.get("lead_platform")
    step     = state.get("collection_step")
 
    if step == "name" and not name:
        name = _extract_field(user_text, "name")
    elif step == "email" and not email:
        email = _extract_field(user_text, "email")
    elif step == "platform" and not platform:
        platform = _extract_field(user_text, "platform")
 
    if not name:
        next_step = "name"
        ask = "Awesome! I'd love to get you set up with AutoStream Pro. Could I start with your full name?"
    elif not email:
        next_step = "email"
        ask = f"Great, {name}! What's your email address so we can reach you?"
    elif not platform:
        next_step = "platform"
        ask = "Almost there! Which creator platform are you primarily on? (e.g., YouTube, Instagram, TikTok, Twitch...)"
    else:
        next_step = "done"
        ask = ""
 
    new_state = {
        **state,
        "lead_name": name,
        "lead_email": email,
        "lead_platform": platform,
        "collection_step": next_step,
    }
 
    if ask:
        new_state["messages"] = state["messages"] + [AIMessage(content=ask)]
 
    return new_state
 
 
# ── 8. NODE: capture_lead ─────────────────────────────────
 
def capture_lead(state: AgentState) -> AgentState:
    result = mock_lead_capture(
        name=state["lead_name"],
        email=state["lead_email"],
        platform=state["lead_platform"],
    )
 
    if result["status"] == "success":
        reply = (
            f"You're all set, {state['lead_name']}! "
            f"We've captured your details (Lead ID: {result['lead_id']}). "
            f"Our team will reach out to {state['lead_email']} within 24 hours "
            f"to activate your AutoStream Pro account. "
            f"Get ready to take your {state['lead_platform']} content to the next level!"
        )
        captured = True
    else:
        reply = f"Something went wrong: {result['message']}. Could you double-check your details?"
        captured = False
 
    return {
        **state,
        "lead_captured": captured,
        "messages": state["messages"] + [AIMessage(content=reply)],
    }
 
 
# ── 9. ROUTING ────────────────────────────────────────────
 
def route_by_intent(state: AgentState) -> str:
    intent = state.get("intent", "unknown")
    if intent == "greeting":
        return "greet"
    elif intent == "inquiry":
        return "rag_response"
    elif intent == "high_intent":
        return "collect_lead"
    else:
        return "rag_response"
 
 
def route_after_collect(state: AgentState) -> str:
    if state.get("collection_step") == "done":
        return "capture_lead"
    return END
 
 
# ── 10. BUILD GRAPH ───────────────────────────────────────
 
def build_graph() -> StateGraph:
    builder = StateGraph(AgentState)
 
    builder.add_node("classify_intent", classify_intent)
    builder.add_node("greet", greet)
    builder.add_node("rag_response", rag_response)
    builder.add_node("collect_lead", collect_lead)
    builder.add_node("capture_lead", capture_lead)
 
    builder.set_entry_point("classify_intent")
 
    builder.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {"greet": "greet", "rag_response": "rag_response", "collect_lead": "collect_lead"},
    )
 
    builder.add_conditional_edges(
        "collect_lead",
        route_after_collect,
        {"capture_lead": "capture_lead", END: END},
    )
 
    builder.add_edge("greet", END)
    builder.add_edge("rag_response", END)
    builder.add_edge("capture_lead", END)
 
    return builder.compile()
 
 
# ── 11. AGENT CLASS ───────────────────────────────────────
 
class AutoStreamAgent:
    def __init__(self):
        self.graph = build_graph()
        self._state: AgentState = {
            "messages": [],
            "intent": "unknown",
            "lead_name": None,
            "lead_email": None,
            "lead_platform": None,
            "collection_step": None,
            "lead_captured": False,
        }
 
    def chat(self, user_input: str) -> str:
        if (
            self._state.get("collection_step") in ("name", "email", "platform")
            and not self._state.get("lead_captured")
        ):
            self._state["messages"] = self._state["messages"] + [HumanMessage(content=user_input)]
            new_state = collect_lead(self._state)
            if new_state.get("collection_step") == "done":
                new_state = capture_lead(new_state)
            self._state = new_state
        else:
            self._state["messages"] = self._state["messages"] + [HumanMessage(content=user_input)]
            new_state = self.graph.invoke(self._state)
            self._state = new_state
 
        for msg in reversed(self._state["messages"]):
            if isinstance(msg, AIMessage):
                return msg.content
 
        return "I'm sorry, I didn't understand that. Could you rephrase?"
 
    def reset(self):
        self.__init__()
 