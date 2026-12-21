# inquisitive-chat

A small clone of a customer-support bot. It scrapes the OptiSigns help center into Markdown, indexes it in a Gemini File Search store, and answers questions in a chat page with links to the articles it used. A daily job on Railway uploads only the articles that changed.

Public link to the chat page: <https://chat-web-production-bcbc71df.up.railway.app/>

## Setup and run

Python 3.12. Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY`, `FILE_SEARCH_STORE_NAME` (printed by the first `uploader.py` run), `DATABASE_URL` (`postgresql://…`, for the job only), and optionally `GEMINI_MODEL` and `MAX_ARTICLES` (a cap for quick tests).

```bash
pip install -r requirements.txt
python scraper.py          # help center -> data/<id>-<slug>.md
python uploader.py         # data/*.md -> File Search store (new or changed files only)
python main.py             # daily job: scrape -> diff against Postgres -> upload delta -> log counts
uvicorn app:app --reload   # chat at http://127.0.0.1:8000/ (POST /chat, GET /health)
pytest                     # 54 tests, fake clients, no API calls
docker build -t job . && docker run --rm --env-file .env job   # runs once, exits 0
```

Inside Docker, `localhost` means the container itself, so point `DATABASE_URL` at `host.docker.internal` to reach a database on your machine.

## Scraping and chunking

The scraper pages through the Zendesk `articles.json` API (following `next_page`, skipping drafts). It strips scripts, styles, images and empty tags, then converts to Markdown with ATX headings and fenced code blocks. **Relative links are rewritten to absolute URLs**, so they still work once a chunk is shown outside the site. Each file starts with `# <title>`, `Article URL:` and `Updated:`; the chat reads its citations from `Article URL:`.

**Chunks are 450 tokens with 60 tokens of overlap.** Help articles are short and step-based (the median is about 1,100 tokens). Small chunks keep one procedure together, so a retrieved chunk answers one question, and the overlap stops a step from being split off its heading. The API doesn't report chunk counts, so this is an **estimate**: **399 articles → ~1,554 chunks**.

## Daily job and delta strategy

The change key is the **SHA-256 of each article's Markdown**. The cron container has no disk, so state is kept in **Postgres** (`articles`: hash, Gemini document name, last seen; `runs`: counts per run). For each article:

- **Unchanged:** skipped.
- **New or changed:** upload first, then write the row, then delete the old document. A failed upload is retried on the next run, and the chat never loses an article in the middle of a run.
- **No row, but a matching document already in the store:** reused instead of uploaded, so a fresh database doesn't cause a full re-upload.
- **Gone from the help center:** deleted, unless the scrape looks incomplete.

One failing article doesn't stop the run. The job logs `added=X updated=Y skipped=Z failed=N` and exits; the exit code is non-zero only if setup fails or more than 20% of articles fail.

On Railway, one Docker image runs as two services plus Postgres: **daily-job** (default `CMD`, cron `0 2 * * *` UTC) and **chat-web** (start command `/bin/sh -c "exec uvicorn app:app --host 0.0.0.0 --port $PORT"`). Railway logs can't be linked publicly, so a run's log is committed as [`docs/last_run.log`](docs/last_run.log):

```
2026-12-21 06:47:51,872 INFO scraped 399 articles
2026-12-21 06:48:01,443 INFO added=0 updated=0 skipped=399 failed=0
```

## Chat

`ask()` calls Gemini with the File Search tool and the required system prompt, word for word. It returns up to 3 de-duplicated source URLs, taken from articles that were actually retrieved. `/chat` rejects empty input and input over 1,000 characters, and rate-limits each IP to 10 requests a minute (60 a minute in total). The page renders Markdown without `innerHTML`, and the API key never reaches the browser.

| | |
|---|---|
| ![Answer with one cited article](https://screenshot.brakenull.dev/inquisitive-chat/01.png) | ![Answer with one cited article](https://screenshot.brakenull.dev/inquisitive-chat/02.png) |
| ![Answer with two cited articles](https://screenshot.brakenull.dev/inquisitive-chat/03.png) | ![Answer with three cited articles](https://screenshot.brakenull.dev/inquisitive-chat/04.png) |

## What was cut

- **Playground / AI Studio screenshot:** replaced by screenshots of this project's own chat page, which uses the same store and system prompt.
