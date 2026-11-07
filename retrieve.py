"""
retrieve.py
Hybrid retrieval: structured filters first, semantic search as fallback.

Routing logic:
  - Hashtag in question  → SQL on hashtags table (exact match)
  - Sort/ranking intent  → SQL ORDER BY engagement
  - Anything else        → semantic similarity search using pre-computed
                           embeddings (with optional platform/time filter)

Why this split:
  Structured queries (sort, exact hashtag, time window) are deterministic
  and cheap. Semantic search handles fuzzy topic questions that don't map
  to any hashtag — e.g. "what are people saying about burnout?" has no
  #burnout hashtag in the dataset, so structured retrieval would fail.
"""

import re
import sqlite3
import logging
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).parent
DB_PATH = PROJECT_ROOT / "data" / "posts.db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

log = logging.getLogger(__name__)

# ---------- Constants ----------

PLATFORMS = ["Twitter", "LinkedIn", "Reddit", "Instagram", "Facebook"]

# The dataset is from 2024, so anchor relative time windows to the dataset's
# end-of-data rather than the real current date.
DATASET_NOW = datetime(2024, 12, 30, 23, 59, 59)

DEFAULT_LIMIT = 25


# ---------- Module-level caches (loaded lazily, once per process) ----------

_model = None
_embedding_matrix = None  # shape: (num_posts, 384)
_embedding_post_ids = None


def _get_model():
    """Lazy-load the embedding model. First call takes a couple of seconds."""
    global _model
    if _model is None:
        log.info(f"Loading embedding model '{EMBEDDING_MODEL}'...")
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def _load_all_embeddings(conn):
    """Load every post embedding into memory as one numpy matrix. Cached."""
    global _embedding_matrix, _embedding_post_ids
    if _embedding_matrix is None:
        log.info("Loading post embeddings into memory...")
        rows = conn.execute(
            "SELECT post_id, embedding FROM post_embeddings"
        ).fetchall()
        if not rows:
            raise RuntimeError(
                "No embeddings found. Run `python3 build_embeddings.py` first."
            )
        _embedding_post_ids = [r[0] for r in rows]
        _embedding_matrix = np.stack([
            np.frombuffer(r[1], dtype=np.float32) for r in rows
        ])
        log.info(f"Loaded {len(_embedding_post_ids)} embeddings into memory")
    return _embedding_matrix, _embedding_post_ids


# ---------- Query parsing ----------

def parse_query(question: str) -> dict:
    """Extract structured filters from the question."""
    q_lower = question.lower()

    filters = {
        "platform": None,
        "hashtags": [],
        "time_window": None,
        "sort_by": None,
        "limit": DEFAULT_LIMIT,
    }

    for p in PLATFORMS:
        if p.lower() in q_lower:
            filters["platform"] = p
            break

    filters["hashtags"] = [tag.lower() for tag in re.findall(r"#\w+", question)]
    filters["time_window"] = _detect_time_window(q_lower)

    sort_keywords = [
        "top", "most", "highest", "viral", "popular", "best",
        "engagement", "trending", "biggest",
    ]
    if any(k in q_lower for k in sort_keywords):
        filters["sort_by"] = "engagement"

    return filters


def _detect_time_window(q_lower: str):
    now = DATASET_NOW
    if "yesterday" in q_lower:
        return (now - timedelta(days=2), now - timedelta(days=1))
    if "today" in q_lower:
        return (now - timedelta(days=1), now)
    if "last week" in q_lower or "past week" in q_lower:
        return (now - timedelta(days=7), now)
    if "last month" in q_lower or "past month" in q_lower:
        return (now - timedelta(days=30), now)
    if "last quarter" in q_lower or "past 3 months" in q_lower:
        return (now - timedelta(days=90), now)
    if "this year" in q_lower or "in 2024" in q_lower:
        return (datetime(2024, 1, 1), now)
    return None


# ---------- Routing & retrieval ----------

def retrieve_posts(question: str) -> list:
    """Top-level retrieval. Routes to SQL or semantic based on parsed filters."""
    filters = parse_query(question)
    log.info(f"Filters: {filters}")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    try:
        if filters["hashtags"]:
            log.info("Path: SQL (hashtag filter)")
            posts = _sql_with_hashtags(conn, filters)
        elif filters["sort_by"]:
            log.info("Path: SQL (sort by engagement)")
            posts = _sql_posts_only(conn, filters)
        else:
            log.info("Path: semantic similarity search")
            posts = _semantic_search(conn, question, filters)
    finally:
        conn.close()

    log.info(f"Retrieved {len(posts)} posts")
    return posts


def _sql_posts_only(conn, filters):
    """SQL path: no hashtag join needed."""
    sql_parts = ["SELECT * FROM posts WHERE 1=1"]
    params = []
    if filters["platform"]:
        sql_parts.append("AND platform = ?")
        params.append(filters["platform"])
    if filters["time_window"]:
        start, end = filters["time_window"]
        sql_parts.append("AND timestamp >= ? AND timestamp <= ?")
        params.extend([start.isoformat(), end.isoformat()])
    if filters["sort_by"] == "engagement":
        sql_parts.append("ORDER BY (likes + shares + comments) DESC")
    else:
        sql_parts.append("ORDER BY timestamp DESC")
    sql_parts.append("LIMIT ?")
    params.append(filters["limit"])
    rows = conn.execute(" ".join(sql_parts), params).fetchall()
    return [dict(r) for r in rows]


def _sql_with_hashtags(conn, filters):
    """SQL path: join with hashtags table for exact-match hashtag filtering."""
    placeholders = ",".join("?" for _ in filters["hashtags"])
    sql_parts = [
        "SELECT DISTINCT p.* FROM posts p",
        "JOIN hashtags h ON p.post_id = h.post_id",
        f"WHERE h.hashtag IN ({placeholders})",
    ]
    params = list(filters["hashtags"])
    if filters["platform"]:
        sql_parts.append("AND p.platform = ?")
        params.append(filters["platform"])
    if filters["time_window"]:
        start, end = filters["time_window"]
        sql_parts.append("AND p.timestamp >= ? AND p.timestamp <= ?")
        params.extend([start.isoformat(), end.isoformat()])
    if filters["sort_by"] == "engagement":
        sql_parts.append("ORDER BY (p.likes + p.shares + p.comments) DESC")
    else:
        sql_parts.append("ORDER BY p.timestamp DESC")
    sql_parts.append("LIMIT ?")
    params.append(filters["limit"])
    rows = conn.execute(" ".join(sql_parts), params).fetchall()
    return [dict(r) for r in rows]


def _semantic_search(conn, question, filters):
    """
    Semantic similarity path: encode the question, dot-product against the
    pre-computed matrix of all post embeddings, take top-K matches.
    Respects platform/time filters by post-filtering the ranked candidates.
    """
    model = _get_model()
    matrix, post_ids = _load_all_embeddings(conn)

    # Both sides are unit-normalised, so dot product = cosine similarity
    q_emb = model.encode(question, normalize_embeddings=True)
    sims = matrix @ q_emb  # shape: (num_posts,)

    # Sort all posts by similarity, descending
    sorted_idx = np.argsort(sims)[::-1]

    needed = filters["limit"]
    results = []
    cursor = conn.cursor()

    # Over-fetch in chunks; some may be filtered out by platform/time filter
    chunk_size = max(needed * 4, 100)

    for start in range(0, len(sorted_idx), chunk_size):
        if len(results) >= needed:
            break
        chunk = sorted_idx[start:start + chunk_size]
        chunk_ids = [post_ids[i] for i in chunk]
        chunk_sims = {post_ids[i]: float(sims[i]) for i in chunk}

        placeholders = ",".join("?" for _ in chunk_ids)
        sql_parts = [
            f"SELECT * FROM posts WHERE post_id IN ({placeholders})"
        ]
        params = list(chunk_ids)
        if filters["platform"]:
            sql_parts.append("AND platform = ?")
            params.append(filters["platform"])
        if filters["time_window"]:
            t_start, t_end = filters["time_window"]
            sql_parts.append("AND timestamp >= ? AND timestamp <= ?")
            params.extend([t_start.isoformat(), t_end.isoformat()])

        rows = cursor.execute(" ".join(sql_parts), params).fetchall()
        post_dicts = [dict(r) for r in rows]

        # SQL IN clause doesn't preserve order — sort by similarity now
        post_dicts.sort(
            key=lambda p: chunk_sims.get(p["post_id"], 0),
            reverse=True,
        )
        results.extend(post_dicts)

    return results[:needed]


# ---------- Quick test ----------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    test_questions = [
        "What topics were trending on Twitter last week?",
        "Which posts got the highest engagement and what did they have in common?",
        "Summarise the sentiment around #AI posts in the dataset.",
        "What are people saying about burnout?",  # NEW: tests the semantic path
    ]

    for q in test_questions:
        print(f"\n{'='*70}")
        print(f"QUESTION: {q}")
        print('='*70)
        posts = retrieve_posts(q)
        print(f"\nFirst 3 retrieved:")
        for p in posts[:3]:
            print(f"  [{p['platform']}] ({p['likes']} likes) {p['text'][:90]}")