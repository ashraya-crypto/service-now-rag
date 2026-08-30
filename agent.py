"""
agent.py — a minimal agent built from scratch: an LLM in a loop with tools.

No framework. The point is to see the raw mechanics that LangGraph,
UiPath agents, and every other orchestrator abstract away:
  1. the model receives tool SCHEMAS (it never executes anything)
  2. it replies with either text (done) or a structured tool CALL
  3. our loop executes the function, appends the result, and goes again

Test task that forces multi-step orchestration:
  "My email is down for my whole department. Raise an incident with the
   right priority."
The agent must FIRST search the docs to learn how priority is determined
(impact x urgency), THEN call create_incident with a justified priority.
"""

from dotenv import load_dotenv
from pathlib import Path
load_dotenv(Path(__file__).resolve().with_name(".env"))

import json

import ollama

# Reuse the entire traced RAG pipeline as a tool. Your Project-1 system
# is now a component inside a bigger system.
from answer import answer as rag_answer

MODEL = "llama3.2:3b"
MAX_TURNS = 5          # hard stop: agents must not loop forever

# ----------------------- the tools ------------------------------
# Each tool = a plain Python function + a schema describing it to the model.

def search_docs(question: str) -> str:
    """Ask the ServiceNow documentation RAG system."""
    text, _passages = rag_answer(question)
    return text


def create_incident(short_description: str, priority: str, justification: str) -> str:
    """Mock ServiceNow ticket creation. In real life: a REST call."""
    if priority not in {"P1", "P2", "P3", "P4"}:
        # Tools should validate and complain in words the model can act on
        return f"ERROR: priority must be P1-P4, got '{priority}'. Fix and retry."
    return json.dumps({
        "result": "created",
        "number": "INC0012345",
        "short_description": short_description,
        "priority": priority,
        "justification": justification,
    })


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": (
                "Search the ServiceNow ITSM documentation and get a cited "
                "answer. Use this to look up processes, definitions, and "
                "rules (e.g. how incident priority is determined)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "A clear natural-language question.",
                    }
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_incident",
            "description": (
                "Create a ServiceNow incident ticket. Only call this AFTER "
                "you know the correct priority based on impact and urgency."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "short_description": {"type": "string"},
                    "priority": {
                        "type": "string",
                        "description": "P1 (critical) to P4 (low).",
                    },
                    "justification": {
                        "type": "string",
                        "description": "Why this priority, citing the rules.",
                    },
                },
                "required": ["short_description", "priority", "justification"],
            },
        },
    },
]

# Dispatch table: tool name -> function. The model asks; THIS code acts.
REGISTRY = {"search_docs": search_docs, "create_incident": create_incident}

SYSTEM = """You are a ServiceNow service-desk agent. You have tools.
Think step by step. If you need to know a process or rule, use search_docs
BEFORE acting. When you have completed the user's request, reply with a
short plain-text summary of what you did and why."""


# ----------------------- the agent loop -------------------------
def run_agent(user_task: str):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_task},
    ]

    for turn in range(1, MAX_TURNS + 1):
        response = ollama.chat(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            options={"temperature": 0},
        )
        msg = response["message"]
        messages.append(msg)          # the conversation IS the agent's memory

        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            # No tool requested -> the model considers itself done.
            print(f"\n=== FINAL ANSWER (turn {turn}) ===\n{msg['content']}")
            return messages

        for call in tool_calls:
            name = call["function"]["name"]
            args = call["function"]["arguments"]
            print(f"\n[turn {turn}] model requests: {name}({json.dumps(args)})")

            func = REGISTRY.get(name)
            if func is None:
                result = f"ERROR: no tool named '{name}'."   # hallucinated tool
            else:
                try:
                    result = func(**args)
                except TypeError as e:
                    result = f"ERROR: bad arguments: {e}. Fix and retry."

            print(f"[turn {turn}] tool result: {str(result)[:200]}")
            messages.append({"role": "tool", "content": str(result)})

    print("\n=== STOPPED: hit MAX_TURNS without finishing ===")
    return messages


if __name__ == "__main__":
    run_agent(
       # "My email is down for my whole department. "
       "My mouse is occasionally laggy."
        "Raise an incident with the right priority."
    )