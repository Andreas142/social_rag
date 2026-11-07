"""
llm.py
Thin wrapper around the Groq API. One public function: ask(question, posts) -> answer.

Design notes:
- The system prompt strictly grounds the model in the retrieved posts. This is
  the whole point of RAG: the model must not invent facts or use outside knowledge.
- Posts are formatted as a numbered list so the model can reference them
  ("Post 3 mentions...") — gives the user a way to verify the answer.
- Temperature 0.2 → low-creativity, factual answers. Not 0 because a tiny bit
  of variation often produces cleaner prose.
- The Groq client is lazily created so importing this module doesn't fire a
  network call.
"""

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# Small, fast Groq model. If Groq retires this name, swap for whatever they
# currently offer on the free tier (see https://console.groq.com/docs/models).
GROQ_MODEL = "llama-3.1-8b-instant"

_client = None


def _get_client():
    """Lazy singleton — avoid creating the client at import time."""
    global _client
    if _client is None:
        _client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _client


SYSTEM_PROMPT = """You are an analyst answering questions about a dataset of social media posts.

Rules:
- Answer ONLY from the posts provided in the user message. Never invent posts or rely on outside knowledge.
- If the posts don't contain enough information to answer, say "The retrieved posts don't contain enough information to answer that."
- Be concise — 2-4 sentences unless the question genuinely requires more.
- When useful, reference specific posts by their number (e.g. "Post 3 mentions...") so the user can verify.
- Don't enumerate every post; summarise patterns, themes, and what's shared across them.
"""


def format_posts(posts: list) -> str:
    """Render posts as a numbered list for the prompt."""
    if not posts:
        return "(no posts retrieved)"

    lines = []
    for i, p in enumerate(posts, start=1):
        author = p.get("author_handle") or "anonymous"
        eng = (
            f"{p.get('likes', 0)} likes, "
            f"{p.get('shares', 0)} shares, "
            f"{p.get('comments', 0)} comments"
        )
        lines.append(
            f"Post {i} | {p['platform']} | {p['timestamp']} | @{author} | {eng}\n"
            f"  {p['text']}"
        )
    return "\n\n".join(lines)


def ask(question: str, posts: list) -> str:
    """Send the question + retrieved posts to Groq and return the answer text."""
    context = format_posts(posts)
    user_message = f"POSTS:\n\n{context}\n\nQUESTION: {question}"

    response = _get_client().chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
        max_tokens=512,
    )
    return response.choices[0].message.content