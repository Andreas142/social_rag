"""
build_embeddings.py
One-time, idempotent script that computes a vector embedding for every post
and stores it in the database. Run after ingest.py, before any semantic search.

Why this exists:
The retrieval layer uses these embeddings as a fallback for semantic questions
that don't match any structured filter — e.g., "what are people saying about
burnout?" (no #burnout hashtag exists in the dataset, so structured retrieval
returns nothing useful).

Design:
- Model: all-MiniLM-L6-v2 (~80MB download, 384-dim vectors). Standard
  small general-purpose semantic-search model. Cached locally after first use.
- Storage: float32 vectors stored as BLOBs in a post_embeddings table.
  ~1.5KB per post → ~15MB total for ~10K posts. Fine in SQLite.
- Vectors are unit-normalised at encode time, so cosine similarity at query
  time is just a dot product (cheaper than recomputing norms each time).
- Idempotent: only embeds posts that don't already have an embedding. Safe
  to re-run after adding more data with ingest.py.
"""

import sqlite3
import logging
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).parent
DB_PATH = PROJECT_ROOT / "data" / "posts.db"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


SCHEMA = """
CREATE TABLE IF NOT EXISTS post_embeddings (
    post_id    TEXT PRIMARY KEY,
    embedding  BLOB NOT NULL,
    FOREIGN KEY (post_id) REFERENCES posts(post_id) ON DELETE CASCADE
);
"""


def init_table(conn):
    conn.executescript(SCHEMA)
    conn.commit()


def get_unembedded_posts(conn):
    """Return (post_id, text) for posts that don't yet have an embedding."""
    return conn.execute("""
        SELECT p.post_id, p.text
        FROM posts p
        LEFT JOIN post_embeddings e ON p.post_id = e.post_id
        WHERE e.post_id IS NULL
    """).fetchall()


def main():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        init_table(conn)
        todo = get_unembedded_posts(conn)

        if not todo:
            log.info("All posts already embedded. Nothing to do.")
            return

        log.info(f"Need to embed {len(todo)} posts.")
        log.info(f"Loading model '{MODEL_NAME}' (first run downloads ~80MB)...")
        model = SentenceTransformer(MODEL_NAME)
        log.info("Model loaded. Encoding posts in batches...")

        cursor = conn.cursor()
        for i in range(0, len(todo), BATCH_SIZE):
            batch = todo[i:i + BATCH_SIZE]
            post_ids = [row[0] for row in batch]
            texts = [row[1] for row in batch]

            # normalize_embeddings=True → unit vectors. Cosine sim = dot product later.
            embeddings = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            for pid, emb in zip(post_ids, embeddings):
                cursor.execute(
                    "INSERT OR REPLACE INTO post_embeddings (post_id, embedding) VALUES (?, ?)",
                    (pid, emb.astype(np.float32).tobytes()),
                )

            log.info(f"  Embedded {i + len(batch)} / {len(todo)} posts")

        conn.commit()
        log.info("Done.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()