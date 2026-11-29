"""
ai.py - Level 1 grounded Q&A over the live model state.

The idea (and the part YOU own): we don't let the LLM freelance. On each question
we hand it a snapshot of the app's current numbers and tell it to answer ONLY from
those numbers - if the answer isn't in the snapshot, it says so. The model's job is
to read and explain the figures the app is already showing, in plain English; it is
NOT allowed to invent finance or claim the data is real.

None of the model's math runs through here - this layer only narrates the numbers
the regression + financials produced. That separation is the whole point: the
forecast is deterministic and yours to defend; the AI just talks about it.
"""

import json

MODEL = "claude-opus-5-5"   # swap to "claude-haiku-5-5" for a cheaper, faster demo

# USD per token (input, output). Lets the cost meter stay accurate if MODEL changes.
PRICING = {
    "claude-opus-5-5": (4.00 / 1e6, 20.00 / 1e6),
    "claude-sonnet-5-5": (2.00 / 1e6, 10.00 / 1e6),
    "claude-haiku-5-5": (0.10 / 1e6, 0.50 / 1e6),
}

SYSTEM = (
    "You are a finance analyst assistant embedded inside a revenue-forecasting app. "
    "Answer the user's question using ONLY the figures in the CONTEXT block below. "
    "Be concise and specific, and cite the actual number you used. "
    "If the answer cannot be derived from the CONTEXT, say so plainly - for example "
    "\"That's not in the model; try the relevant lever or tab\" - instead of guessing. "
    "Never invent figures. Never present this as real-company data; it is synthetic."
)


def answer(question, context_text, api_key, model=MODEL):
    """Send the question + grounded context snapshot to Claude.

    Returns (text, meta) where meta = {"in", "out", "cost"} - token counts and the
    dollar cost of THIS call, so the app can show a live cost meter.

    The anthropic import is lazy so the rest of the app runs even when the SDK isn't
    installed and no key is set.
    """
    from anthropic import Anthropic

    client = Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=model,
        max_tokens=1024,
        system=SYSTEM,
        messages=[{
            "role": "user",
            "content": f"CONTEXT (the app's current live numbers):\n{context_text}\n\n"
                       f"Question: {question}",
        }],
    )
    text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text").strip()

    in_tok = getattr(msg.usage, "input_tokens", 0) or 0
    out_tok = getattr(msg.usage, "output_tokens", 0) or 0
    in_rate, out_rate = PRICING.get(model, PRICING["claude-opus-5-5"])
    cost = in_tok * in_rate + out_tok * out_rate
    return text, {"in": in_tok, "out": out_tok, "cost": cost}


# ---------------------------------------------------------------------------
# Level 2 - the agentic layer. The model can CALL a tool to run a scenario and
# read the result, as many times as it needs, before answering. The tool itself
# (the model math) is injected by the app via `run_tool`, so this file still
# never touches the forecast - it only runs the Claude tool-use loop and keeps
# the token/cost tally. Human-in-the-loop by construction: the tool is READ-ONLY
# (it simulates; it never changes the app's live state).
# ---------------------------------------------------------------------------

AGENT_SYSTEM = (
    "You are an FP&A analyst agent embedded in a live revenue-forecasting app for "
    "Signaver, a FICTIONAL B2B SaaS - all data is synthetic and you must never present "
    "it as a real company's. You answer what-if questions by SIMULATING them, not "
    "guessing. Use the run_scenario tool to compute any scenario: pass ONLY the levers "
    "you want to change; every lever you omit holds at the current baseline you were "
    "given. The tool returns the resulting numbers. Call it as many times as you need "
    "to compare scenarios (e.g. baseline vs. the change). Then answer in plain English: "
    "lead with the concrete deltas (from baseline X to scenario Y), name which levers you "
    "moved, and keep it tight - a few sentences. Cite the numbers the tool returned; never "
    "invent figures. If a question needs a lever the tool does not expose, say so plainly. "
    "Money is USD; churn/expansion rates are monthly unless stated otherwise."
)


def agent_answer(question, baseline_text, tools, run_tool, api_key, model=MODEL, max_steps=6):
    """Run the tool-use loop. `tools` is the Anthropic tool schema; `run_tool(name, input)`
    executes a tool and returns a JSON-safe dict (the app owns that).

    Returns (text, meta, trace):
      meta  = {"in", "out", "cost"} summed across every round trip (for the meter)
      trace = [{"input": {...}, "result": {...}}, ...] of each scenario the agent ran,
              so the UI can show its work instead of a black box.
    """
    from anthropic import Anthropic

    client = Anthropic(api_key=api_key)
    messages = [{
        "role": "user",
        "content": f"BASELINE (the current live scenario):\n{baseline_text}\n\nQuestion: {question}",
    }]
    in_tok = out_tok = 0
    trace = []
    final = ""
    text = ""

    for _ in range(max_steps):
        msg = client.messages.create(
            model=model, max_tokens=1200, system=AGENT_SYSTEM, tools=tools, messages=messages,
        )
        in_tok += getattr(msg.usage, "input_tokens", 0) or 0
        out_tok += getattr(msg.usage, "output_tokens", 0) or 0

        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text").strip()
        tool_uses = [b for b in msg.content if getattr(b, "type", None) == "tool_use"]

        if not tool_uses:
            final = text
            break

        messages.append({"role": "assistant", "content": msg.content})
        results = []
        for tu in tool_uses:
            try:
                out = run_tool(tu.name, dict(tu.input))
                trace.append({"input": dict(tu.input), "result": out})
                results.append({
                    "type": "tool_result", "tool_use_id": tu.id,
                    "content": json.dumps(out, default=str),
                })
            except Exception as e:
                trace.append({"input": dict(getattr(tu, "input", {}) or {}), "result": {"error": str(e)}})
                results.append({
                    "type": "tool_result", "tool_use_id": tu.id,
                    "content": f"ERROR: {e}", "is_error": True,
                })
        messages.append({"role": "user", "content": results})
    else:
        # ran out of steps still wanting to call tools - answer with what we have
        final = text or "I ran out of simulation steps before finishing. Try narrowing the question."

    in_rate, out_rate = PRICING.get(model, PRICING["claude-opus-5-5"])
    cost = in_tok * in_rate + out_tok * out_rate
    return final, {"in": in_tok, "out": out_tok, "cost": cost}, trace
