# Social Media RAG

A small system that ingests 10,000 social-media posts, stores them in a
local SQLite database, and answers natural-language questions about them
using retrieval-augmented generation — without putting the full dataset
into the LLM prompt.

---

## Quick start

```bash
# 1. Enter the folder
cd social_rag

# 2. Set up the Python environment
python3 -m venv venv
source venv/bin/activate                 # macOS / Linux
# .\venv\Scripts\activate                # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your Groq API key (free tier from https://console.groq.com)
echo "GROQ_API_KEY=your_key_here" > .env

# 5. Load data into SQLite
python3 ingest.py

# 6. Build post embeddings (one-time, ~30 sec on Apple Silicon)
python3 build_embeddings.py

# 7. Ask a single question
python3 rag.py "What are people saying about climate change?"

# 8. Or start a multi-turn conversation
python3 agent.py
```

---

## Project structure

```
social_rag/
├── README.md
├── requirements.txt
├── .gitignore
├── posts.json              # source data (10,000 records)
├── ingest.py               # JSON -> SQLite, with validation
├── retrieve.py             # hybrid retrieval (SQL + semantic)
├── build_embeddings.py     # one-time vector index build
├── llm.py                  # Groq client wrapper
├── rag.py                  # end-to-end one-shot pipeline
├── agent.py                # multi-turn CLI agent
└── data/
    └── posts.db            # SQLite database (generated, gitignored)
```

---

## 1. Data ingestion

`ingest.py` reads `posts.json`, validates each record, and writes valid rows
into a local SQLite database at `data/posts.db`. Running it a second time
is a no-op — duplicates are caught by the database itself.

### Schema

- **`posts`** — one row per unique post. `post_id` is the `PRIMARY KEY`.
  The nested `engagement` object from the source JSON is flattened into
  three integer columns (`likes`, `shares`, `comments`).
- **`hashtags`** — a `(post_id, hashtag)` junction table. Modelling tags
  as their own rows (rather than a comma-separated string on `posts`)
  gives a fast indexed join for "all posts tagged X" and avoids accidental
  substring matches like `#AIart` matching `#AI`.
- **`post_embeddings`** — `post_id -> BLOB` of float32 vectors. 384-dim,
  ~1.5 KB per post. Added by `build_embeddings.py`.
- Indexes on `timestamp`, `platform`, and `hashtag` keep retrieval cheap.

### Data quality handling

Validation runs before insert. A record is skipped if:
- It is not a JSON object
- `post_id`, `text`, `timestamp`, or `platform` is missing/empty
- The timestamp cannot be parsed by `datetime.fromisoformat()`

Records missing `author_handle` are kept (the column is nullable) —
useful context but not essential for retrieval. Records missing the
`engagement` object are kept with all three metrics defaulted to 0.

### Idempotency

`post_id` is the PRIMARY KEY. Duplicate inserts raise
`sqlite3.IntegrityError`, which is caught and counted. Re-running
`ingest.py` results in:

```
Inserted:             0
Skipped (invalid):    304
Skipped (duplicate):  9696
```

### Stats on this dataset

| Outcome             | Count  |
| ------------------- | ------ |
| Total records read  | 10,000 |
| Inserted            | 9,648  |
| Skipped (invalid)   | 304    |
| Skipped (duplicate) | 48     |

The 304 invalid records split into 99 with missing/empty text and **205
with unparseable timestamps** (the literal string `"not-a-date"`).
Validating that the timestamp actually parses, rather than just checking
that the field is present, catches these — otherwise downstream date-range
queries would break.

### Trade-offs

- **Hashtags are lowercased on insert** so `#AI` and `#ai` merge. Right
  for analysis use cases, but lossy — the original casing is unrecoverable.
  Keeping a `lower_hashtag` column alongside the original would be cleaner.
- **Engagement is flattened, not stored as JSON.** Faster queries, but a
  new metric (e.g. `bookmarks`) requires a schema migration.
- **Single SQLite file** is fine for 10K rows but won't scale to millions.
  Postgres + Alembic migrations would be the next step.

---

## 2. Retrieval and answering

### The key design decision

Three typical questions about this data look at first like classic
semantic-similarity queries, but reading them carefully:

1. *"What topics were trending on Twitter last week?"* → platform filter
   + time window + sort by engagement = pure structured SQL.
2. *"Which posts got the highest engagement and what did they have in
   common?"* → ORDER BY (likes + shares + comments) DESC = pure SQL.
3. *"Summarise the sentiment around #AI posts in the dataset."* → exact
   hashtag match on an indexed column = pure SQL.

Throwing these at a vector database would actually hurt: a query for
"highest engagement" against an embedding store would return posts
*about engagement as a topic*, not the most-engaged posts.

So the primary retrieval strategy is **structured queries on the SQLite
schema**, with **embedding-based semantic search as a fallback** for
questions that don't map to a structured filter — like *"What are people
saying about burnout?"* when no `#burnout` hashtag exists in the dataset.

### Routing logic

`retrieve.py:retrieve_posts()` parses the question for structured signals
and routes accordingly:

```
parse_query(question)
  ├─ has_hashtag       → SQL JOIN on hashtags table
  ├─ has_sort_intent   → SQL ORDER BY engagement
  └─ otherwise         → semantic similarity search
                         (platform/time filters still applied)
```

The router logs which path it took on every query, which makes debugging
trivial.

### Query parsing

`parse_query()` extracts:
- **Platform** by case-insensitive substring match on a known list
- **Hashtags** via the regex `#\w+`, lowercased for DB lookup
- **Time window** from natural-language phrases (`last week`, `yesterday`,
  `this year`, ...). **Anchored to end of 2024 rather than real current
  date** — the dataset is from 2024, so "last week" needs to point inside
  the data, not at the empty 2026 region.
- **Sort intent** from keywords like "top", "most", "highest", "trending"

### Semantic search

`build_embeddings.py` is a one-time idempotent script that computes a
384-dim vector for every post text using
`sentence-transformers/all-MiniLM-L6-v2`, normalises to unit length, and
stores them as float32 BLOBs in SQLite. ~15 MB total for 9,648 posts. On
Apple Silicon the model uses MPS (Metal) automatically and the whole
build completes in ~30 seconds.

At query time `_semantic_search()` encodes the question, takes the dot
product against the full embedding matrix (cosine similarity since both
sides are unit-normalised), and returns the top-K posts. Any
platform/time filter from `parse_query()` is applied as a post-filter.
Embeddings are loaded into memory once per process and cached.

### Why not LLM-as-SQL-generator

A more "magical" design would ask the LLM to translate the question into
SQL on the fly. Deterministic Python parsing was a deliberate choice:
- Latency: no extra LLM call before retrieval
- Predictability: the parser is testable; prompt drift isn't
- Debuggability: when retrieval is wrong I can `print(filters)`

The LLM does appear in the agent's router (section 3), where the decision is about
conversation state rather than data shape.

### Strict grounding

`llm.py:SYSTEM_PROMPT` instructs the model to answer only from the
provided posts and to refuse if the data is insufficient. This is
deliberate — I prefer an honest "the retrieved posts don't contain
enough information" over a plausible-sounding fabrication. Demonstrated
during testing on questions the data can't actually answer (e.g.
"What are people saying about anxiety and depression?" — the 418
`#mentalhealth` posts in the dataset are about workplace wellness and
nutrition, not clinical mental health, and the LLM correctly refused
rather than synthesise a fake summary).

### Trade-offs and known limitations

- **Single-platform parsing.** "Compare Twitter and LinkedIn" only picks
  the first match. A small fix: return a list of platforms and use
  `IN (?, ?)`.
- **No relevance threshold on semantic search.** For domain-mismatch
  questions, top matches may be weakly related. A cosine-similarity
  floor would gate these.
- **`all-MiniLM-L6-v2` is a small general model.** It catches surface
  semantic similarity but misses domain context (it matches "burnout"
  → "streaming fatigue" because both contain the word "fatigue"). A
  larger or instruction-tuned model would help.
- **Hashtags aren't included in the LLM context.** They're used for
  retrieval but not shown to the answering model. Including them would
  help with "what they have in common"-type questions.
- **No deduplication of near-identical post texts.** The dataset
  contains the same opinion echoed across platforms; retrieval can
  return many copies of one viral take.

---

## 3. Multi-turn agent

`agent.py` wraps the RAG pipeline in a CLI loop that maintains
conversation history and decides per-turn whether to retrieve new posts.

### Architecture

Each turn:
1. **Router LLM call.** A small JSON-mode call to Groq with the recent
   conversation + the new user question, returning either
   `{"need_retrieval": true, "search_query": "..."}` or
   `{"need_retrieval": false}`.
2. **Conditional retrieval.** If yes, call `retrieve_posts()` with the
   router's search query; format the retrieved posts into the new
   user message. If no, the user message is just the question.
3. **Responder LLM call.** Send the full history (including any
   previously retrieved posts) to Groq with the answering system prompt.
4. **History update.** Append both the user message and the assistant
   reply to the history list.

Router and responder use the same model (`llama-3.1-8b-instant`). The
router runs at `temperature=0` with `response_format=json_object` for
predictable structured output. The responder runs at `temperature=0.2`
for slightly more natural prose.

### Example conversation

```
You: What were the top posts on Twitter last week?
  [first turn -> retrieving]
  [retrieved 25 posts]
Agent: Based on the number of likes, shares, and comments, the top posts on Twitter
last week were:
1. Post 1 | Twitter | 2024-12-27 | @techbro_2049 | 1827 likes, 123 shares, 307 comments
2. Post 2 | Twitter | 2024-12-25 | @jane_smith_x | 1691 likes, 427 shares, 42 comments
3. Post 3 | Twitter | 2024-12-28 | @weekend_hacker | 1705 likes, 112 shares, 229 comments

You: What about Reddit?
  [router -> retrieving]
  [retrieved 25 posts for: 'platform:Reddit']
Agent: Based on engagement, the top posts on Reddit were:
1. Post 25 | Reddit | 2024-02-01 | @techbro_2049 | 1459 likes, 201 shares, 104 comments
2. Post 14 | Reddit | 2024-11-20 | @quietobserver | 995 likes, 282 shares, 175 comments
3. Post 18 | Reddit | 2024-11-28 | @anonymous   | 1476 likes, 171 shares, 161 comments

You: Which of those Reddit posts got the most engagement?
  [router -> using existing context]
Agent: Post 18 got the most engagement with a total of 1808 (likes + shares + comments).

You: What themes do you see across both platforms?
  [router -> using existing context]
Agent: Across both Twitter and Reddit, I see several themes emerging:
1. Productivity and Technology
2. Climate Change and Sustainability
3. AI and Machine Learning
4. Personal Finance and Investing
5. Health and Wellness
These themes suggest users on both platforms are interested in technology,
sustainability, and personal growth.
```

Things to notice:
- **Turn 2** correctly triggered new retrieval because the platform
  changed (Twitter → Reddit).
- **Turn 3** correctly skipped retrieval and answered from the
  conversation context. The LLM computed the total engagement
  (1476 + 171 + 161 = 1808) from the visible data.
- **Turn 4** synthesised themes across the Twitter posts from turn 1
  AND the Reddit posts from turn 2 — both still in history.

### Trade-offs

- **History grows unboundedly.** For a long conversation we'd want
  truncation or summarisation of older turns. Out of scope here.
- **Two LLM calls per turn** (router + responder) means more latency.
  A single function-calling model could let the responder invoke
  retrieval as a tool — cleaner but pinned to function-calling-capable
  models.
- **The router's search query isn't always a clean natural-language
  question.** In the transcript above, turn 2 produced `platform:Reddit`
  rather than something more natural; the parser handled it fine
  because it just looks for substring matches. More degenerate router
  outputs could fall through though.

---

## What I'd do with more time

In rough priority order:

1. **Multi-platform parsing** so comparison questions
   ("Twitter vs LinkedIn") actually work.
2. **Include hashtags in the LLM context.** They're already retrieved;
   showing them to the answering model would meaningfully improve
   "what they had in common"-type answers.
3. **Relevance threshold for semantic search** — drop results below a
   cosine-similarity floor rather than padding the context with weakly-
   related posts.
4. **Aggregation paths** for trend-style questions ("What's trending?"
   really wants top hashtags by frequency, not top posts by engagement.)
5. **Near-duplicate dedup at retrieval time.** The dataset repeats the
   same opinion across platforms; one row per cluster would be cleaner.
6. **Unit tests** for `parse_query()` and integration tests on a small
   fixture DB. Currently relies on manual smoke tests.
7. **History truncation** for the agent so long conversations don't blow
   up token usage.

---

## Notes on AI assistance

I used Claude (claude.ai) throughout this project as a pair programmer
and design sounding board. Specifically:
- **Architecture and trade-off discussion** — when to use embeddings vs
  pure SQL, the routing logic, schema choices.
- **Code drafting for the larger files** (`retrieve.py`, `agent.py`).
- **Help understanding error output** during environment setup.

I reviewed every piece of code before running it, ran each step in
isolation to verify behaviour, and can explain each design decision in
my own words.

A few specific places where the design diverged from a "first pass" the
AI suggested:
- I anchored `DATASET_NOW` to the end of 2024 rather than using the real
  current date — needed because the dataset is from 2024 and "last week"
  has to point inside the data.
- I chose deterministic Python parsing for the retrieval router rather
  than LLM-as-SQL-generator, for latency, predictability, and
  testability.
- I deliberately tested the system on questions the data can't answer
  (burnout, anxiety/depression) to verify the LLM refuses to hallucinate.
  Both refusals are documented in section 2.
