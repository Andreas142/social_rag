"""
agent.py
Multi-turn conversational RAG agent. Wraps the retrieval + LLM pipeline
with conversation history and an LLM-based router.

Per turn:
  1. If first turn or router says "need retrieval", call retrieve_posts and
     append the retrieved posts to the new user message.
  2. Otherwise, append just the user question to history.
  3. Send the full history to Groq with the answering system prompt.
  4. Append the assistant's reply to history.

The router is a small, separate LLM call that looks at recent history + the
new question and returns JSON {need_retrieval, search_query?}. JSON mode
keeps its output predictable. If JSON parsing fails, we default to
retrieving — safer than skipping.

Trade-offs:
- History grows unboundedly; for a long conversation we'd truncate or
  summarise old turns. Not implemented yet.
- Two LLM calls per turn (router + responder) means more latency but
  cleaner behaviour. A single function-calling model would be the
  next iteration.
"""

import json
import logging

from retrieve import retrieve_posts
from llm import format_posts, _get_client, GROQ_MODEL


ROUTER_PROMPT = """You are routing turns in a conversation about a dataset of social media posts.

Given the recent conversation and a new user question, decide:
1. Does the question need NEW posts fetched from the database?
2. Or can it be answered from posts already shown earlier in the conversation?

Respond with ONLY a JSON object, no other text:
{"need_retrieval": true, "search_query": "<a clean search query capturing what to retrieve>"}
or
{"need_retrieval": false}

Heuristics:
- A question about a new topic, platform, hashtag, or time window → retrieval
- A follow-up about posts already discussed ("tell me more about post 3", "which got most likes", "summarise the themes") → no retrieval
- A comparison that requires data not yet retrieved → retrieval
"""


SYSTEM_PROMPT = """You are an analyst answering questions about a dataset of social media posts.

Rules:
- Answer ONLY from posts shown to you in this conversation. Never invent posts or rely on outside knowledge.
- If the user asks about something the posts don't cover, say so honestly.
- Be concise (2-4 sentences) unless the question requires more.
- Reference posts by number ("Post 3 mentions...") when relevant.
- For follow-up questions, use posts from earlier turns — they're still in context.
"""


def decide_retrieval(history: list, question: str) -> dict:
    """Ask the LLM whether to retrieve new posts for this turn."""
    # Send only the last few turns to keep the router prompt small
    recent = history[-6:] if len(history) > 6 else history
    convo_text = "\n".join(
        f"{m['role'].upper()}: {m['content'][:300]}"
        for m in recent
    )

    response = _get_client().chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": ROUTER_PROMPT},
            {"role": "user", "content": f"Recent conversation:\n{convo_text}\n\nNew question: {question}"},
        ],
        temperature=0.0,
        max_tokens=200,
        response_format={"type": "json_object"},
    )
    try:
        return json.loads(response.choices[0].message.content)
    except (json.JSONDecodeError, KeyError):
        # Fail-safe: if the router's JSON is malformed, retrieve anyway
        return {"need_retrieval": True, "search_query": question}


def respond(history: list) -> str:
    """Send the current history to Groq and return the assistant reply."""
    response = _get_client().chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + history,
        temperature=0.2,
        max_tokens=512,
    )
    return response.choices[0].message.content


def main():
    # Quiet the noisy logs from sub-modules so the CLI stays clean
    logging.basicConfig(level=logging.WARNING)

    history = []

    print("\nSocial Media RAG Agent")
    print("Ask anything about the dataset. Type 'exit' to quit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return

        if not question:
            continue
        if question.lower() in {"exit", "quit", "bye", "q"}:
            print("Goodbye.")
            return

        # First turn always retrieves
        if not history:
            decision = {"need_retrieval": True, "search_query": question}
            print("  [first turn → retrieving]")
        else:
            decision = decide_retrieval(history, question)
            label = "retrieving" if decision.get("need_retrieval") else "using existing context"
            print(f"  [router → {label}]")

        # Build the new user message
        if decision.get("need_retrieval"):
            search_q = decision.get("search_query") or question
            posts = retrieve_posts(search_q)
            print(f"  [retrieved {len(posts)} posts for: '{search_q}']")
            user_content = f"POSTS:\n\n{format_posts(posts)}\n\nQUESTION: {question}"
        else:
            user_content = question

        history.append({"role": "user", "content": user_content})

        # Get the assistant's reply
        try:
            answer = respond(history)
        except Exception as e:
            print(f"  [error talking to Groq: {e}]")
            history.pop()  # undo the user message so retry stays consistent
            continue

        history.append({"role": "assistant", "content": answer})
        print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    main()