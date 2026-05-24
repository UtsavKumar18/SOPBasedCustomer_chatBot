# Closira AI Receptionist — Bloom Aesthetics Clinic

A Python-based AI customer support workflow built for the Closira internship assignment.  
Handles a 4-stage customer conversation: FAQ answering → Lead qualification → Escalation detection → Conversation summary.

---

## Project Structure

```
closira/
├── main.py                        # Core workflow — run this
├── sop.json                       # SOP data for Bloom Aesthetics Clinic
├── prompt_design.md               # Full prompt design + reasoning
├── escalation_log.json            # Auto-generated when escalations occur
├── README.md                      # This file
└── test_transcripts/
    ├── 01_in_sop_question.md      # Scenario: In-SOP FAQ (Botox prices)
    ├── 02_out_of_scope.md         # Scenario: Out-of-scope question (parking)
    ├── 03_escalation_complaint.md # Scenario: Angry customer complaint
    ├── 04_lead_qualification.md   # Scenario: Full lead qualification flow
    └── 05_full_conversation_summary.md  # Scenario: End-to-end with summary
```

---

## Setup Instructions

### 1. Prerequisites
- Python 3.10 or higher
- An Anthropic API key ([get one here](https://console.anthropic.com/))

### 2. Install dependencies

```bash
pip install anthropic
```

### 3. Set your API key

**macOS / Linux:**
```bash
export ANTHROPIC_API_KEY=your_key_here
```

**Windows (Command Prompt):**
```cmd
set ANTHROPIC_API_KEY=your_key_here
```

**Windows (PowerShell):**
```powershell
$env:ANTHROPIC_API_KEY="your_key_here"
```

### 4. Run the workflow

```bash
cd closira
python main.py
```

---

## How It Works

### Stage 1 — FAQ Answering
The AI answers all questions **strictly from `sop.json`**. No information is fabricated. If a question cannot be answered from the SOP, the AI escalates.

### Stage 2 — Lead Qualification
After the initial FAQ exchange, the AI naturally asks 3 structured questions:
1. New or existing client?
2. Which treatment are you interested in?
3. Looking to book soon or just exploring?

### Stage 3 — Escalation Detection
The AI monitors every turn for escalation triggers:
- Customer complaint or frustration
- Medical question
- Pricing negotiation / discount request
- Out-of-scope question (can't answer from SOP)
- Low confidence
- Explicit request to speak to a human

Escalations are **logged to `escalation_log.json`** with a timestamp, reason, and conversation snapshot.

### Stage 4 — Conversation Summary
Type `quit` (or when the session ends naturally), the AI generates a structured summary:
- Customer intent
- Key details collected
- SOP gaps identified
- Whether escalation occurred and why
- Recommended next action for the human agent

---

## How to Test Each Scenario

Try these example inputs when running `main.py`:

| Scenario | Input to type |
|----------|---------------|
| In-SOP question | `"What are your Botox prices?"` |
| Out-of-scope | `"Do you have parking at the clinic?"` |
| Escalation — complaint | `"I'm really unhappy, no one showed up to my appointment"` |
| Lead qualification | Start with `"I'm interested in your treatments"` and answer the follow-up questions |
| Full summary | Have a conversation, then type `quit` |

---

## Model Used
- **claude-sonnet-4-20250514** (Anthropic Claude Sonnet 4)

---

## Trade-offs and Known Limitations

| Limitation | Detail |
|------------|--------|
| **In-memory only** | Conversation history is not persisted between sessions. A production system would use a database. |
| **Single model call per turn** | No separate classifier for escalation — the AI self-reports using structured flags. This is simpler and sufficient for a prototype. |
| **CLI only** | No WhatsApp / email / web UI integration. The architecture is channel-agnostic — the input/output layer can be swapped. |
| **Static SOP** | The SOP is a local JSON file. In production, this would be fetched from a CMS or API at startup. |
| **No auth** | No user identification or session management. A real deployment would tie conversations to customer profiles. |

---

## SOP Data Source

The AI operates on the following business data (from `sop.json`):

| Field | Value |
|-------|-------|
| Business | Bloom Aesthetics Clinic |
| Hours | Monday–Saturday, 9 AM – 7 PM |
| Services | Botox (from £200), Fillers (from £250), Free Consultations |
| Booking | Via WhatsApp or website; 24hr cancellation required |
| Escalate if | Complaint, medical question, pricing negotiation, 2+ unanswered questions |
