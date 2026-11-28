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
