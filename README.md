# ai_novel

AI-assisted serial fiction: story specifications, chapter generation, review and rewriting.

## Start

1. Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`.
2. Start Docker Desktop.
3. `docker compose up --build`
4. Open http://127.0.0.1:8000

The database is kept in the `novel-db` volume. `docker compose down` keeps it; `docker compose down -v` deletes it.

## Reading, hands off

- **Story** tab, **New story**: type an idea (or nothing) and press **Write it for me**. It designs the story and writes three chapters.
- **Keep writing ahead** (reading view, on by default): opening the newest chapter writes two more. This spends OpenRouter credit.
- The app reopens at the chapter you were on.

How it corrects itself, cheapest first: code fixes (dashes, stray text, unknown links); a short rewrite of only cliched sentences; up to two section rewrites when the check finds real problems; removal of repeated or cut-off lines; one fresh attempt if a chapter still fails. After that the run stops.

## Novels as inspiration

Put `.epub` files in `epub-data/` and run `docker compose restart app`, or upload them on the **References** tab. The writer copies their voice and pacing, not their plot or characters, and all automatic writing uses them. Short excerpts are sent to OpenRouter with each section. To remove a book for good, delete it on the tab and remove its file from the folder.

## Models

DeepSeek does everything by default; Cydonia and UnslopNemo can be set per role in `.env`:

| Stage | Model |
| --- | --- |
| All stages (default) | `deepseek/deepseek-v4.1-flash-1017` |
| Also allowed | `thedrummer/cydonia-24b-v4.1`, `thedrummer/unslopnemo-12b` |

The writer gets a small brief (this section's beats, the characters and places it names, the
last few paragraphs) instead of the whole story history. Fill in POV and Tense in the story
specification and the writer follows them.

Passage rewrite: edit a chapter, select text, choose a preset, **Rewrite selection**.
Its cost is not included in the story's generation total.

## Tests

The folder must be named `ai_novel`. From its parent folder, with `DATABASE_URL` set to any
well-formed `postgresql+asyncpg://` URL:

    python -m pytest ai_novel/tests

## Writing tools (no model calls)

- **Compendium** tab: add or correct characters, places, factions and powers. Locked entries are never overwritten by later chapters.
- **Check prose** (while editing a chapter): stock phrases, overused words, repeated openings, long sentences.
- **EPUB / Markdown** export of the whole story from the reading view.

## Reading on your phone

Open **Chapters** > **Save to phone**, tick chapters (or **New** for those not saved before), then **Download EPUB**. Copy the file from your Downloads folder to the phone over USB and open it in any EPUB reader.
