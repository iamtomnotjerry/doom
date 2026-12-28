# doom - Knowledge-Base Delta Sync Worker

Containerized pipeline that scrapes all published Zendesk Help Center articles (`399` docs across `13` categories / `71` active sections), normalizes HTML into clean UTF-8 LF Markdown (`2.19 MiB`, `552k` tokens, `~962` client-side estimated chunks), and runs **stateless incremental delta sync** to an OpenAI Vector Store via API.

## Setup & Run Locally

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.sample .env   # set API_KEY=sk-... (LOG_GIST_ID / LOG_GIST_TOKEN / RUN_SOURCE are optional)

python main.py               # scrape -> clean -> delta sync once (exits 0 on success)
python main.py --dry-run     # read-only delta preview (creates/modifies nothing in OpenAI)
pytest -v                    # offline unit & edge-case tests (<1s, $0 API cost)

docker build -t doom .
docker run --rm -e API_KEY=sk-your-key doom main.py
```

## Cleaning, Chunking & Delta Strategy

- **HTML Normalization (`src/cleaner.py`)**: Preserves headings, relative links, multi-column GFM tables, `<pre>` newlines (normalizing `\xa0`), YouTube/Vimeo `<iframe>` embeds, and descriptive UI alt text; converts 1-col `TIP`/`NOTE` tables to blockquotes; strips `<nav>`/`<script>`/`<style>`, HTML comments, `Related Articles`, promotional footers, unsafe `javascript:` links, and URL tracking params (`utm_*`, `gclid`, `dib`). Prepends YAML frontmatter + `Article URL:`.
- **Chunking (`src/chunking.py`)**: Configures OpenAI Vector Store `static` chunking (`max_chunk_size_tokens=800`, `chunk_overlap_tokens=150`) to keep multi-step guides intact without losing boundary context. Local `tiktoken` (`cl100k_base`) logs client-side estimated chunk counts (`~962` chunks across `399` docs) alongside OpenAI's server-side `completed_files` and `usage_bytes`.
- **Stateless Delta Sync (`src/sync.py`, `src/vector_store.py`)**: Stores `article_id`, `content_hash` (deterministic SHA-256), `title`, `section`, `category`, and `html_url` in OpenAI Vector Store file `attributes`. Fresh containers reuse `kb-articles` by name (even without `VECTOR_STORE_ID`), upload only `added`/`updated` deltas in bounded-timeout batches with orphan cleanup, replace updated docs atomically (new version indexed before deleting old), prune upstream deletions on full runs with a `20%` blast-radius safety cap, and keep `--dry-run` strictly read-only.
- **Assistant Model**: Configured in OpenAI Playground with the verbatim 5-line system prompt (`src/config.py`) and **`gpt-6-luna`**, which satisfies `<= 5` steps, literal `Article URL:` citations, and strict doc-only grounding.

## Daily Scheduled Job & Public Logs

Scheduled daily at **`02:17 UTC`** on GitHub Actions Linux runners (`.github/workflows/daily-sync.yml`), executing `pytest -v` and our `Dockerfile` with public logs, downloadable `run_summary.json` artifact, and an auto-updated public Gist (chosen for reliable containerized scheduling with 1-click public auditability):

- **Daily Workflow Runs & Artifacts**: [Daily KB Delta Sync Workflow](https://github.com/iamtomnotjerry/doom/actions/workflows/daily-sync.yml)
- **Public Execution History & Last-Run JSON**: [Public Execution Log Gist](https://gist.github.com/iamtomnotjerry/b69be39afefc553821b0b7aa2668c93b)

## Assistant Sanity Check (`How do I add a YouTube video?`)

![Assistant answering How do I add a YouTube video with Article URL citation](docs/screenshot-youtube.png)
