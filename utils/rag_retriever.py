"""
utils/rag_retriever.py
RAG pipeline using the local JSON knowledge base.
"""

import json
import os
from typing import List

KB_PATH = os.path.join(os.path.dirname(__file__), "..", "knowledge_base", "autostream_kb.json")


def load_knowledge_base() -> dict:
    with open(KB_PATH, "r") as f:
        return json.load(f)


def build_chunks(kb: dict) -> List[dict]:
    chunks = []

    # Company overview
    chunks.append({
        "topic": "company overview autostream what is",
        "content": (
            f"{kb['company']['name']} – {kb['company']['tagline']}. "
            f"{kb['company']['description']}"
        )
    })

    # Basic Plan — many keyword variations
    bp = kb["plans"]["basic"]
    chunks.append({
        "topic": "basic plan price cost pricing 29 dollar per month videos resolution features",
        "content": (
            f"Basic Plan: ${bp['price_monthly']}/month. "
            f"Includes {bp['videos_per_month']} videos/month at {bp['resolution']} resolution. "
            f"Features: {', '.join(bp['features'])}. "
            f"Limitations: {', '.join(bp['limitations'])}."
        )
    })

    # Pro Plan — many keyword variations
    pp = kb["plans"]["pro"]
    chunks.append({
        "topic": "pro plan price cost pricing 79 dollar per month unlimited videos 4k resolution ai captions features upgrade",
        "content": (
            f"Pro Plan: ${pp['price_monthly']}/month. "
            f"Includes {pp['videos_per_month']} videos/month at {pp['resolution']} resolution. "
            f"Features: {', '.join(pp['features'])}."
        )
    })

    # Both plans together — for comparison queries
    chunks.append({
        "topic": "plans pricing price cost compare basic pro difference all plans",
        "content": (
            f"AutoStream has two plans:\n"
            f"1. Basic Plan: ${bp['price_monthly']}/month — {bp['videos_per_month']} videos/month, "
            f"{bp['resolution']} resolution, standard templates, email support (Mon-Fri).\n"
            f"2. Pro Plan: ${pp['price_monthly']}/month — unlimited videos/month, "
            f"{pp['resolution']} resolution, AI captions, premium templates, 24/7 priority support."
        )
    })

    # Policies
    pol = kb["policies"]
    chunks.append({
        "topic": "refund policy money back cancel cancellation return",
        "content": (
            f"Refund Policy: {pol['refund_policy']} "
            f"Cancellation: {pol['cancellation']}"
        )
    })
    chunks.append({
        "topic": "support policy 24/7 help customer service contact",
        "content": f"Support Policy: {pol['support_policy']}"
    })
    chunks.append({
        "topic": "trial free demo test",
        "content": f"Trial/Demo: {pol['trial']}"
    })

    # FAQs
    for faq in kb["faqs"]:
        chunks.append({
            "topic": faq["question"].lower(),
            "content": f"Q: {faq['question']} A: {faq['answer']}"
        })

    return chunks


def retrieve_context(query: str, top_k: int = 3) -> str:
    kb = load_knowledge_base()
    chunks = build_chunks(kb)

    query_lower = query.lower()
    query_words = set(query_lower.split())

    # Remove common stop words that hurt scoring
    stop_words = {"the", "a", "an", "is", "what", "how", "much", "does", "do", "i", "me", "my", "for", "of", "in", "on", "at", "to", "and", "or"}
    query_words = query_words - stop_words

    scored = []
    for chunk in chunks:
        combined = (chunk["topic"] + " " + chunk["content"]).lower()
        score = sum(1 for word in query_words if word in combined)
        scored.append((score, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_chunks = [c for s, c in scored[:top_k] if s > 0]

    if not top_chunks:
        # Fallback: return all plans + policies
        fallback = [chunks[0], chunks[1], chunks[2], chunks[3]]
        return "\n\n".join(c["content"] for c in fallback)

    return "\n\n".join(c["content"] for c in top_chunks)