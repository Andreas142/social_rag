"""
rag.py
End-to-end RAG pipeline. Question goes in, retrieval runs, Groq answers.

Run this file directly:
    python3 rag.py                              # asks the 3 example questions
    python3 rag.py "your custom question"       # asks one custom question
"""

import sys
import logging

from retrieve import retrieve_posts
from llm import ask


def answer_question(question: str) -> dict:
    """
    Full pipeline for one question.
    Returns the question, retrieved posts (for transparency/debugging), and answer.
    """
    posts = retrieve_posts(question)
    answer = ask(question, posts)
    return {
        "question": question,
        "posts": posts,
        "answer": answer,
    }


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    # If a question was passed as a CLI argument, use it. Otherwise run the
    # three example questions below.
    if len(sys.argv) > 1:
        questions = [" ".join(sys.argv[1:])]
    else:
        questions = [
            "What topics were trending on Twitter last week?",
            "Which posts got the highest engagement and what did they have in common?",
            "Summarise the sentiment around #AI posts in the dataset.",
        ]

    for q in questions:
        result = answer_question(q)
        print(f"\n{'='*70}")
        print(f"Q: {q}")
        print(f"   (answered using {len(result['posts'])} retrieved posts)")
        print('='*70)
        print(f"A: {result['answer']}")


if __name__ == "__main__":
    main()