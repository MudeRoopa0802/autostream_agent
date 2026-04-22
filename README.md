# AutoStream AI Agent 🎬

> **Social-to-Lead Agentic Workflow** — ML Intern Assignment | ServiceHive × Inflx

An AI-powered conversational agent for **AutoStream** — a fictional SaaS video editing platform. The agent understands user intent, answers product questions via RAG, detects high-intent users, and captures qualified leads through tool execution.

**Stack:** Python · LangGraph · OpenRouter (Llama 3 free) · Local JSON Knowledge Base

---

## Project Structure

```
autostream_agent/
├── main.py                        # CLI entry point
├── requirements.txt               # All dependencies
├── README.md
├── .env.example                   # API key template
├── .gitignore
├── agent/
│   ├── __init__.py
│   └── autostream_agent.py        # LangGraph state machine (core)
├── tools/
│   ├── __init__.py
│   └── lead_capture.py            # mock_lead_capture() tool
├── utils/
│   ├── __init__.py
│   └── rag_retriever.py           # RAG pipeline
└── knowledge_base/
    └── autostream_kb.json         # Pricing, policies, FAQs
```

---

## How to Run Locally

### Step 1 — Get a FREE OpenRouter API Key

1. Go to **https://openrouter.ai** and sign up (free)
2. Click your profile → **Keys** → **Create Key**
3. Copy the key — it starts with `sk-or-v1-...
4. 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`

> This project uses `meta-llama/llama-3-8b-instruct:free` — **completely free, no credits needed.**

### Step 2 — Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/autostream-agent.git
cd autostream-agent
```

### Step 3 — Create Virtual Environment

```bash
python -m venv venv

# Activate:
.\venv\Scripts\Activate.ps1     # Windows PowerShell

```

### Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5 — Set Your API Key

```powershell
# Windows PowerShell
$env:OPENROUTER_API_KEY="sk-or-v1-YOUR-KEY-HERE"
$env:OPENROUTER_API_KEY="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"

```

Or create a `.env` file:
```
OPENROUTER_API_KEY=sk-or-v1-YOUR-KEY-HERE
```

### Step 6 — Run the Agent

```bash
python main.py
```

### Demo Conversation (tests all features)

```
You: Hi!
→ Greeting response

You: What is the Pro plan price?
→ RAG answer: $79/month, unlimited videos, 4K, AI captions

You: I want to sign up for my YouTube channel
→ High-intent detected → starts lead collection

You: Mude Roopa
→ Asks for email

You: roopamude0802@gmail.com
→ Asks for platform

You: YouTube
→ mock_lead_capture() fires → Lead ID confirmed 
```

---

## Architecture Explanation

### Why LangGraph?

LangGraph was chosen over AutoGen because it provides **explicit, inspectable state machines** with a clear node-edge graph topology. Each conversation phase — greeting, inquiry, lead collection, lead capture — maps directly to a named graph node. This makes the system transparent, easy to debug, and straightforward to extend with new nodes (e.g., a scheduling node or a discount node) without touching unrelated logic. AutoGen's multi-agent model is better suited for collaborative agent networks, while LangGraph excels at single-agent workflows with deterministic conditional branching — exactly what a lead capture pipeline requires.

### How State is Managed

The agent maintains a typed `AgentState` dictionary that persists across every conversation turn:

- **`messages`** — full conversation history using LangGraph's `add_messages` reducer, which appends new messages without overwriting previous ones
- **`intent`** — LLM-classified label for the latest user turn: `greeting`, `inquiry`, or `high_intent`
- **`lead_name`, `lead_email`, `lead_platform`** — collected progressively, one field per turn, never reset mid-session
- **`collection_step`** — tracks which field to ask for next (`name → email → platform → done`)
- **`lead_captured`** — boolean flag that prevents `mock_lead_capture()` from being called more than once

The graph routes every message through `classify_intent` first, then branches to the appropriate node. During active lead collection, the agent bypasses intent classification entirely so user responses are not misclassified as new queries.

### RAG Pipeline

The knowledge base is stored in `knowledge_base/autostream_kb.json`. The `rag_retriever.py` converts it into keyword-rich text chunks, scores each chunk against the user query using word overlap (with stop-word filtering), and injects the top-3 most relevant chunks into the LLM system prompt — ensuring every answer is grounded in real company data.

---

## WhatsApp Deployment via Webhooks

### Architecture Overview

```
WhatsApp User
     │
     ▼
WhatsApp Business API (Meta Cloud API)
     │  POST /webhook  (inbound message)
     ▼
FastAPI Server (your backend)
     │
     ├── 1. Verify webhook token (GET /webhook)
     ├── 2. Parse inbound message JSON
     ├── 3. Load agent session by phone number
     ├── 4. agent.chat(user_text)  →  reply text
     └── 5. POST reply back to WhatsApp API
```

### Step-by-Step Integration

**1. Meta Developer Setup**
- Create a Meta App at developers.facebook.com
- Enable the WhatsApp product
- Get your Phone Number ID and Permanent Access Token
- Register your webhook URL (must be HTTPS)

**2. Webhook Verification Endpoint**
```python
from fastapi import FastAPI, HTTPException
app = FastAPI()

@app.get("/webhook")
def verify(hub_mode: str, hub_challenge: str, hub_verify_token: str):
    if hub_verify_token == os.getenv("WHATSAPP_VERIFY_TOKEN"):
        return int(hub_challenge)
    raise HTTPException(status_code=403, detail="Invalid verify token")
```

**3. Incoming Message Handler**
```python
import requests

@app.post("/webhook")
async def receive_message(payload: dict):
    message  = payload["entry"][0]["changes"][0]["value"]["messages"][0]
    phone    = message["from"]        # user's WhatsApp number
    text     = message["text"]["body"]

    # Each phone number gets its own persistent agent session
    agent = session_store.get_or_create(phone)
    reply = agent.chat(text)

    # Send reply back via WhatsApp Cloud API
    requests.post(
        f"https://graph.facebook.com/v19.0/{PHONE_NUMBER_ID}/messages",
        headers={"Authorization": f"Bearer {ACCESS_TOKEN}"},
        json={
            "messaging_product": "whatsapp",
            "to": phone,
            "text": {"body": reply}
        }
    )
    return {"status": "ok"}
```

**4. Session Management**
```python
# Simple in-memory store (use Redis in production)
sessions: dict[str, AutoStreamAgent] = {}

class SessionStore:
    def get_or_create(self, phone: str) -> AutoStreamAgent:
        if phone not in sessions:
            sessions[phone] = AutoStreamAgent()
        return sessions[phone]

session_store = SessionStore()
```

**5. Deployment**
- Host on **Railway**, **Render**, or **AWS EC2**
- Use **ngrok** for local testing: `ngrok http 8000`
- Add the ngrok HTTPS URL as your webhook in Meta dashboard

No changes needed to the core agent code — it works identically over WhatsApp as over CLI.

---

## Evaluation Checklist

| Criterion | Implementation |
|---|---|
| ✅ Agent Reasoning & Intent Detection | LLM classifier in `classify_intent` node → greeting / inquiry / high_intent |
| ✅ Correct use of RAG | JSON KB → text chunks → keyword scoring → top-3 context injected into prompt |
| ✅ Clean State Management | `AgentState` TypedDict + `add_messages` reducer, persists across 5–6+ turns |
| ✅ Proper Tool Calling Logic | `mock_lead_capture()` fires only after all 3 fields collected via `collection_step` gate |
| ✅ Code Clarity & Structure | Modular: agent / tools / utils / knowledge_base — each file has one responsibility |
| ✅ Real-World Deployability | Full WhatsApp webhook integration documented above with production notes |

---

