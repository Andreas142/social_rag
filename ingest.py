"""
ingest.py
Reads posts.json and loads it into a SQLite database.

Design choices:
- post_id is PRIMARY KEY → duplicates are caught by the database itself
- hashtags live in a separate table (one-to-many) for clean, indexed filtering
- engagement is flattened into 3 columns for trivial sorting/aggregation
- INSERT catches duplicate post_ids via IntegrityError → script is idempotent
- Records missing post_id / text / timestamp / platform are skipped and counted
"""

import json
import sqlite3
import logging
from pathlib import Path
from datetime import datetime

# ---------- Paths ----------
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "posts.db"
POSTS_JSON = PROJECT_ROOT / "posts.json"

# ---------- Logging ----------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ---------- Schema ----------

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    post_id        TEXT PRIMARY KEY,
    timestamp      TEXT NOT NULL,
    platform       TEXT NOT NULL,
    author_handle  TEXT,
    text           TEXT NOT NULL,
    likes          INTEGER NOT NULL DEFAULT 0,
    shares         INTEGER NOT NULL DEFAULT 0,
    comments       INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS hashtags (
    post_id  TEXT NOT NULL,
    hashtag  TEXT NOT NULL,
    PRIMARY KEY (post_id, hashtag),
    FOREIGN KEY (post_id) REFERENCES posts(post_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_posts_timestamp ON posts(timestamp);
CREATE INDEX IF NOT EXISTS idx_posts_platform  ON posts(platform);
CREATE INDEX IF NOT EXISTS idx_hashtags_tag    ON hashtags(hashtag);
"""


# ---------- Validation ----------

def validate(record):
    """
    Check that a record has the minimum fields needed to be useful.
    Returns (True, '') if valid, (False, reason) if not.
    """
    if not isinstance(record, dict):
        return False, "not a dict"
    if not record.get("post_id"):
        return False, "missing post_id"
    if not record.get("text"):
        return False, "missing text"
    if not record.get("timestamp"):
        return False, "missing timestamp"
    if not record.get("platform"):
        return False, "missing platform"
    try:
        datetime.fromisoformat(record["timestamp"])
    except (ValueError, TypeError):
        return False, "unparseable timestamp"
    return True, ""


# ---------- Database setup ----------

def init_db(conn):
    """Create tables and indexes if they don't already exist."""
    conn.executescript(SCHEMA)
    conn.commit()


# ---------- Main ingestion logic ----------

def ingest_records(conn, records):
    """
    Insert records into the database.
    Returns a stats dict summarising what happened.
    """
    stats = {
        "total": len(records),
        "inserted": 0,
        "skipped_invalid": 0,
        "skipped_duplicate": 0,
    }
    cursor = conn.cursor()

    for r in records:
        ok, reason = validate(r)
        if not ok:
            stats["skipped_invalid"] += 1
            log.debug(f"Skipping invalid record: {reason}")
            continue

        # Engagement object may be missing entirely → default everything to 0
        engagement = r.get("engagement") or {}
        likes = engagement.get("likes") or 0
        shares = engagement.get("shares") or 0
        comments = engagement.get("comments") or 0

        # Try to insert. Duplicates fail with IntegrityError (PRIMARY KEY clash).
        try:
            cursor.execute(
                """
                INSERT INTO posts
                  (post_id, timestamp, platform, author_handle, text, likes, shares, comments)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    r["post_id"],
                    r["timestamp"],
                    r["platform"],
                    r.get("author_handle"),   # nullable — 313 records have this missing
                    r["text"],
                    likes,
                    shares,
                    comments,
                ),
            )
            stats["inserted"] += 1
        except sqlite3.IntegrityError:
            stats["skipped_duplicate"] += 1
            continue

        # Insert hashtags. set() dedupes within a single record.
        # Lowercase so "#AI" and "#ai" merge — design choice, not free.
        hashtags = r.get("hashtags") or []
        if isinstance(hashtags, list):
            for tag in set(hashtags):
                if tag and isinstance(tag, str):
                    cursor.execute(
                        "INSERT OR IGNORE INTO hashtags (post_id, hashtag) VALUES (?, ?)",
                        (r["post_id"], tag.lower()),
                    )

    conn.commit()
    return stats


def main():
    DATA_DIR.mkdir(exist_ok=True)

    log.info(f"Reading {POSTS_JSON}")
    with POSTS_JSON.open() as f:
        records = json.load(f)
    log.info(f"Loaded {len(records)} records from JSON")

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")

    try:
        init_db(conn)
        stats = ingest_records(conn, records)
    finally:
        conn.close()

    log.info("Ingestion complete:")
    log.info(f"  Total records read:   {stats['total']}")
    log.info(f"  Inserted:             {stats['inserted']}")
    log.info(f"  Skipped (invalid):    {stats['skipped_invalid']}")
    log.info(f"  Skipped (duplicate):  {stats['skipped_duplicate']}")
    log.info(f"  Database written to:  {DB_PATH}")


if __name__ == "__main__":
    main()