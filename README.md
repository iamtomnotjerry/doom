# doom - Knowledge-Base Delta Sync Worker

Containerized pipeline that scrapes published Zendesk Help Center articles (`399` docs across `13` categories / `74` sections), normalizes HTML into clean Markdown, and performs **stateless incremental delta sync** to an OpenAI Vector Store via API (`399` files, `1,055` chunks, `2.73 MB`).

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.sample .env   # set API_KEY=sk-... (never commit .env)
```

## Run Locally & Docker

```bash
# 1. Run full scrape -> clean -> delta sync once (exits 0 on success)
python main.py

# 2. Optional dry-run (computes delta counts without mutating OpenAI)
python main.py --dry-run

# 3. Run offline unit & edge-case tests (28 tests, <1s, $0 API cost)
pytest -v

# 4. Run containerized (exact single-shot contract, stateless, exits 0)
docker build -t doom .
docker run --rm -e API_KEY=sk-your-key doom main.py
```

## Chunking & Stateless Delta Strategy

- **HTML Cleaning (`src/cleaner.py`)**: Converts 1-column `TIP`/`NOTE` callout tables to blockquotes, preserves multi-column GFM tables, code blocks (stripping `language-auto`), headings, relative links, YouTube/Vimeo `<iframe>` embeds, and descriptive UI screenshot alt text while stripping nav/scripts/marketing footers. Prepends YAML frontmatter + explicit `Article URL:` for reliable grounding.
- **Chunking (`src/chunking.py`)**: Uses OpenAI Vector Store `static` chunking with **`max_chunk_size_tokens=800`** and **`chunk_overlap_tokens=150`** (`cl100k_base`). `800` tokens keeps multi-step guides intact without diluting retrieval precision; `150` overlap preserves step continuity across chunk boundaries (`399` files -> `619k` tokens -> `1,055` chunks).
- **Stateless Delta Sync (`src/sync.py`)**: Computes deterministic SHA-256 `content_hash` over normalized content (ignoring volatile `updated_at`) and stores `article_id` + `content_hash` inside OpenAI Vector Store file `attributes`. Fresh containers compare remote metadata against scraped docs to upload only `added`/`updated` deltas. Updated articles upload and index the new version **before** deleting the old file (atomic-safe, zero downtime), and automatically reuse the existing `kb-articles` store by name even when `VECTOR_STORE_ID` is omitted.
- **Model Choice**: Empirically benchmarked across 7 OpenAI models using the verbatim system prompt; **`gpt-6-luna`** passed 100% of formatting/grounding checks (`<= 5` bullets, literal `Article URL:`, zero hallucinations, including Chunk-3 bottom-of-article and out-of-scope queries) at 20x lower cost than `gpt-6.2-sol`.

## Daily Scheduled Job & Public Logs

Scheduled daily at **`02:17 UTC`** via GitHub Actions building and executing our `Dockerfile` (`.github/workflows/daily-sync.yml`):

- **Live Workflow Runs & Artifacts**: [Daily KB Delta Sync Workflow](https://github.com/iamtomnotjerry/doom/actions/workflows/daily-sync.yml) (Latest verified run: [#52307362485](https://github.com/iamtomnotjerry/doom/actions/runs/52307362485))
- **Public Run History & Last-Run JSON**: [Public Execution Log Gist](https://gist.github.com/iamtomnotjerry/b69be39afefc553821b0b7aa2668c93b)

## Assistant Sanity Check (`How do I add a YouTube video?`)

Configured in OpenAI Playground (`gpt-6-luna`, verbatim system prompt, `File search` attached to API-populated `kb-articles`, `Web search` OFF):

![Assistant answering How do I add a YouTube video with Article URL citation](docs/screenshot-youtube.png)
