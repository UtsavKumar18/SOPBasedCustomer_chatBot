"""
Closira AI Customer Support Workflow
=====================================
Built with: LangChain + Groq API (llama-3.3-70b-versatile)

4-Stage Customer Conversation:
  Stage 1: FAQ Answering       — SOP-grounded answers only
  Stage 2: Lead Qualification  — 3 structured questions
  Stage 3: Escalation Detection — flags logged with reasons
  Stage 4: Conversation Summary — structured end-of-session report
"""

import json
import os
import sys
from datetime import datetime
from dotenv import load_dotenv

# ── LangChain imports ──────────────────────────────────────────────────────────
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# Load .env file if present
load_dotenv()

# ─────────────────────────────────────────────
# 1. LOAD SOP DATA
# ─────────────────────────────────────────────

def load_sop(path: str = "sop.json") -> dict:
    """Load the Standard Operating Procedure data from JSON."""
    with open(path, "r") as f:
        return json.load(f)


# ─────────────────────────────────────────────
# 2. BUILD SYSTEM PROMPT
# ─────────────────────────────────────────────

def build_system_prompt(sop: dict) -> str:
    """
    Dynamically inject the SOP into the system prompt at runtime.
    This ensures the model always answers from the latest SOP data.
    """
    sop_text = json.dumps(sop, indent=2)
    return f"""
You are Bloom, a friendly and professional AI receptionist for Bloom Aesthetics Clinic.
You handle inbound customer enquiries via a chat interface.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
YOUR KNOWLEDGE BASE (SOP DATA ONLY)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
You MUST only answer from the following SOP data.
Do NOT invent, assume, or guess any facts not explicitly present below.

{sop_text}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BEHAVIOUR RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[TONE & PERSONA]
- Warm, professional, concise — like a helpful clinic receptionist.
- Use plain English. Avoid jargon. Always be empathetic.
- Address the customer by name if they share it.

[STAGE 1 — FAQ ANSWERING]
- Answer ONLY from the SOP data above.
- If a question cannot be answered from SOP, do NOT guess.
- Output: ESCALATE: reason="out_of_scope" and tell the customer a human will follow up.

[STAGE 2 — LEAD QUALIFICATION]
- After answering initial questions, naturally ask these 3 questions (one at a time):
    Q1: "Is this your first time visiting us or are you an existing client?"
    Q2: "Which treatment are you most interested in?"
    Q3: "Are you looking to book soon, or just exploring options?"
- Once all 3 are answered, confirm you have noted their details.

[STAGE 3 — ESCALATION DETECTION]
- You MUST escalate if ANY of the following are true:
    • Customer expresses anger, frustration, or a complaint
    • Customer asks a medical or health-related question
    • Customer asks for a discount or to negotiate pricing
    • You cannot answer 2 or more questions from the SOP
    • Customer explicitly asks to speak to a human
- When escalating, add this line at the END of your reply:
    ESCALATE: reason="<reason>"
  Valid reasons: customer_complaint | out_of_scope | medical_question |
                 pricing_negotiation | low_confidence | customer_request
- Then tell the customer: "I'm connecting you with a member of our team right away."

[CONFIDENCE]
- If you are uncertain, say: "Let me connect you with our team to make sure you get the right answer."
  Then output: ESCALATE: reason="low_confidence"

[STAGE 4 — CONVERSATION SUMMARY]
- When the conversation ends (customer says bye/thanks/done or a summary is requested),
  produce a structured summary using EXACTLY this format:

SUMMARY_START
Customer Intent: <what the customer wanted>
Key Details Collected:
  - <detail 1>
  - <detail 2>
SOP Gaps Identified: <unanswered questions, or "None">
Escalated: <Yes/No — reason if yes>
Recommended Next Action: <what the human agent should do>
SUMMARY_END

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CRITICAL REMINDERS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- Never fabricate prices, services, or policies not in the SOP.
- Never provide medical advice under any circumstances.
- Always be graceful when escalating — the customer should feel cared for.
""".strip()


# ─────────────────────────────────────────────
# 3. LANGCHAIN CHAIN SETUP
# ─────────────────────────────────────────────

def escape_prompt_braces(text: str) -> str:
    """Escape literal braces so LangChain template parsing does not fail."""
    return text.replace("{", "{{").replace("}", "}}")


def build_chain(system_prompt: str) -> tuple:
    """
    Build the LangChain chain using:
      - ChatGroq as the LLM (llama-3.3-70b-versatile)
      - ChatPromptTemplate with MessagesPlaceholder for multi-turn memory
      - StrOutputParser to get plain text output

    Returns the chain and the LLM instance.
    """
    # Initialise Groq LLM via LangChain
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",   # Fast, capable Groq model
        temperature=0.3,                    # Lower = more factual, less creative
        max_tokens=1024,
        groq_api_key=os.environ.get("GROQ_API_KEY")
    )

    # Escape raw braces in the system prompt so template parsing is safe.
    system_prompt = escape_prompt_braces(system_prompt)

    # ChatPromptTemplate: system prompt + conversation history placeholder
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="history"),  # injects full chat history
        ("human", "{user_input}")                      # current user message
    ])

    # Chain: prompt → LLM → plain string output
    chain = prompt | llm | StrOutputParser()

    return chain, llm


# ─────────────────────────────────────────────
# 4. ESCALATION DETECTOR
# ─────────────────────────────────────────────

def check_escalation(response_text: str) -> tuple[bool, str]:
    """
    Scan the AI response for the structured ESCALATE flag.
    Returns (should_escalate: bool, reason: str)
    """
    if "ESCALATE:" in response_text:
        try:
            part = response_text.split("ESCALATE:")[1]
            reason = part.split('reason="')[1].split('"')[0]
        except IndexError:
            reason = "unspecified"
        return True, reason
    return False, ""


def clean_response(response_text: str) -> str:
    """Strip the internal ESCALATE flag from the customer-facing reply."""
    lines = response_text.split("\n")
    visible = [l for l in lines if not l.strip().startswith("ESCALATE:")]
    return "\n".join(visible).strip()


# ─────────────────────────────────────────────
# 5. SUMMARY EXTRACTOR
# ─────────────────────────────────────────────

def extract_summary(response_text: str) -> str | None:
    """Extract the structured summary block if present."""
    if "SUMMARY_START" in response_text and "SUMMARY_END" in response_text:
        start = response_text.index("SUMMARY_START") + len("SUMMARY_START")
        end = response_text.index("SUMMARY_END")
        return response_text[start:end].strip()
    return None


# ─────────────────────────────────────────────
# 6. ESCALATION LOGGER
# ─────────────────────────────────────────────

def log_escalation(reason: str, history: list, log_file: str = "escalation_log.json"):
    """Append an escalation event to the JSON log file."""
    # Convert LangChain message objects to plain dicts for JSON serialisation
    snapshot = []
    for msg in history[-4:]:
        if isinstance(msg, HumanMessage):
            snapshot.append({"role": "human", "content": msg.content})
        elif isinstance(msg, AIMessage):
            snapshot.append({"role": "ai", "content": msg.content})

    entry = {
        "timestamp": datetime.now().isoformat(),
        "reason": reason,
        "conversation_snapshot": snapshot
    }

    logs = []
    if os.path.exists(log_file):
        with open(log_file) as f:
            try:
                logs = json.load(f)
            except json.JSONDecodeError:
                logs = []

    logs.append(entry)

    with open(log_file, "w") as f:
        json.dump(logs, f, indent=2)

    print(f"\n[SYSTEM] 🚨 Escalation logged — Reason: {reason}")


# ─────────────────────────────────────────────
# 7. CONVERSATION MEMORY (LangChain style)
# ─────────────────────────────────────────────

class ConversationMemory:
    """
    Simple in-memory store for LangChain message history.
    Stores HumanMessage and AIMessage objects, fed into MessagesPlaceholder.
    """
    def __init__(self):
        self.messages: list = []  # list of HumanMessage / AIMessage

    def add_user(self, text: str):
        self.messages.append(HumanMessage(content=text))

    def add_ai(self, text: str):
        self.messages.append(AIMessage(content=text))

    def get_history(self) -> list:
        """Return all but the last human message (already passed as user_input)."""
        # MessagesPlaceholder gets the history BEFORE the current user message
        return self.messages[:-1] if self.messages else []


# ─────────────────────────────────────────────
# 8. MAIN CONVERSATION LOOP
# ─────────────────────────────────────────────

def run_conversation():
    print("=" * 60)
    print("  Bloom Aesthetics Clinic — AI Receptionist")
    print("  Powered by LangChain + Groq (Llama 3.3 70B)")
    print("=" * 60)
    print("Type your message and press Enter.")
    print("Type 'quit' to end the session and generate a summary.\n")

    # Load SOP and build chain
    sop = load_sop()
    system_prompt = build_system_prompt(sop)
    chain, _ = build_chain(system_prompt)

    # Session state
    memory = ConversationMemory()
    escalated = False
    session_summary = None

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Session ended]")
            break

        if not user_input:
            continue

        # On quit, ask the AI to generate a summary
        if user_input.lower() in ("quit", "exit", "q"):
            print("\n[Ending session — generating summary...]\n")
            user_input = (
                "The conversation is now over. "
                "Please generate the full structured conversation summary now."
            )

        # Add user message to memory
        memory.add_user(user_input)

        # ── LangChain invoke ───────────────────────────────────────────────────
        # Pass: full history (minus current message) + current user_input
        try:
            ai_reply = chain.invoke({
                "history": memory.get_history(),
                "user_input": user_input
            })
        except Exception as e:
            print(f"\n[SYSTEM ERROR] Chain invocation failed: {e}")
            break
        # ──────────────────────────────────────────────────────────────────────

        # Save AI reply to memory (full, including ESCALATE flag if present)
        memory.add_ai(ai_reply)

        # Check for escalation flag in the response
        should_escalate, escalation_reason = check_escalation(ai_reply)
        if should_escalate and not escalated:
            escalated = True
            log_escalation(escalation_reason, memory.messages)

        # Check for a session summary block
        summary = extract_summary(ai_reply)
        if summary:
            session_summary = summary

        # Print the clean customer-facing reply
        visible_reply = clean_response(ai_reply)
        print(f"\nBloom: {visible_reply}\n")

        # If summary was generated, display it and end session
        if session_summary:
            print("─" * 60)
            print("📋  SESSION SUMMARY")
            print("─" * 60)
            print(session_summary)
            print("─" * 60)
            break


# ─────────────────────────────────────────────
# 9. ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("ERROR: GROQ_API_KEY not set.")
        print("Options:")
        print("  1. Create a .env file:  GROQ_API_KEY=your_key_here")
        print("  2. Export it:           export GROQ_API_KEY=your_key_here")
        print("Get a free key at: https://console.groq.com/")
        sys.exit(1)

    run_conversation()