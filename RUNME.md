# Running ai_novel yourself

Everything runs on your PC in Docker. The only outside service is OpenRouter, which runs the two models and charges your OpenRouter credit.

## 1. One-time setup

1. Install **Docker Desktop** and start it. Wait until it says "Engine running".
2. Get an OpenRouter key at https://openrouter.ai/keys and add a few dollars of credit. A chapter costs about 1 cent.
3. In this folder, copy `.env.example` to `.env`. Open `.env` and put your key after `OPENROUTER_API_KEY=`. Never share this file.

## 2. Start and stop

Open a terminal in this folder (`C:\Users\USER\Documents\ai_novel`).

| To | Run |
| --- | --- |
| Start (first time, or after code changes) | `docker compose up -d --build` |
| Start (normal) | `docker compose up -d` |
| Stop | `docker compose down` |
| See what it is doing | `docker compose logs -f app` (Ctrl+C to stop watching) |

Then open http://127.0.0.1:8000 in your browser.

Your stories are kept in a Docker volume, so `docker compose down` and restarts keep them. **`docker compose down -v` deletes all your stories.**

The app is only reachable from this PC. It has no login, so don't expose it to the internet: anyone who reaches it can spend your credit.

## 3. Your own story (the dark cultivation prompt)

Your original prompt is already loaded as the story **Existing Novel**. If you ever start with an empty database, load it again:

    docker compose exec app python -m ai_novel.cli seed-legacy-story

This never overwrites an existing Existing Novel.

To change its rules (the main character, harem, world, tone, chapter length), choose the story and open **Story setup**. Save, and the next chapter uses them.

## 4. Getting chapters

- **Write a chapter:** choose the story at the top, then press **Generate chapter**. It takes about 5 to 10 minutes. You can close the tab; it keeps going.
- **Hands off:** in the reading view, leave **Keep writing ahead** on. Opening the newest chapter writes two more in the background. This spends credit.
- **New story from an idea:** **Story** tab, **New story**, type an idea (or nothing), then **Write it for me**. It designs the story and writes three chapters.

Most chapters publish by themselves. If the built-in checks find a real problem, the chapter waits under **Draft needs review**. You can then:

- press **Save and revalidate** to check it again
- edit it, or select a passage and use **Rewrite selection**
- press **Retry chapter** to write it again from scratch

## 5. Reading on your phone

1. Open **Chapters**, then **Save to phone**.
2. Tick the chapters you want (or **New** for the ones you haven't saved yet), then **Download EPUB**.
3. Plug the phone in over USB, copy the file from your Downloads folder onto it, and open it in any EPUB reader app.

## 6. Inspiration books

Put `.epub` files in the `epub-data` folder, then run:

    docker compose restart app

You can also upload them on the **References** tab. The writer copies their voice and pacing, not their plot or names. Each section uses passages from two books, rotating through the whole library. To stop using a book, delete it on the References tab and remove the file from `epub-data`.

## 7. Choosing the models

**DeepSeek V4.1 Flash 1017** (`deepseek/deepseek-v4.1-flash-1017`) plans, writes, checks and corrects. A 2,000-word chapter costs about half a cent to one cent.

Before a chapter is saved, a slip check compares it with the last five chapters and fixes small contradictions (eye color, where an object is kept, typos).

After each chapter, the app updates the relationship index: how each character privately stands toward the others (trust, affection, desire, respect, loyalty, fear, hatred, jealousy, control). The scores affect each other, and with each character's personality they decide which actions that character would take. It steers the next chapter, and you can read it at the bottom of the **Compendium** tab.

Two other models are allowed: **Cydonia** (`thedrummer/cydonia-24b-v4.1`) and **UnslopNemo** (`thedrummer/unslopnemo-12b`). To have Cydonia write the prose, set this line in `.env` and run `docker compose up -d`:

    OPENROUTER_WRITER_MODEL=thedrummer/cydonia-24b-v4.1

Other optional settings, with their defaults, are listed in `.env.example`. After changing `.env`, run `docker compose up -d`.

## 8. Where to change how it writes

- **One story's rules:** **Story setup** in the app.
- **Rules for every story** (style, adult content, dashes, paragraph length): `PROSE_STYLE_RULES` in `services/generation/prompts.py`. Rebuild afterwards with `docker compose up -d --build`.

## 9. Costs

- Each story shows the total spent on its chapters.
- Your overall balance is at https://openrouter.ai/credits.
- A chapter is about 4,000 words (change it in **Story setup**) and costs about 1 to 3 cents.

## 10. Backup

Save all stories to a file:

    docker compose exec -T db pg_dump -U novel novel > backup.sql

To restore into an empty database, start only the database, load the file, then start the app:

    docker compose up -d db
    docker compose exec -T db psql -U novel novel < backup.sql
    docker compose up -d

## 11. If something goes wrong

| Problem | Fix |
| --- | --- |
| The page won't open | Check Docker Desktop is running, then `docker compose up -d`. |
| "port is already allocated" | Something else uses port 8000. Add `APP_PORT=8001` to `.env`, run `docker compose up -d`, and open http://127.0.0.1:8001. |
| Chapters fail with an authentication or payment error | Check the key in `.env` and your OpenRouter credit, then `docker compose up -d`. |
| A chapter is stuck | Press **Cancel generation**, then **Generate chapter** again. Check `docker compose logs app` for errors. |

## 12. Tests (optional, for code changes)

The tests need Python 3.12 with the packages in `requirements.txt` and `pytest`, and they don't need Docker. Run them from the folder **above** this one (`C:\Users\USER\Documents`):

    set DATABASE_URL=postgresql+asyncpg://u:p@localhost:1/x
    python -m pytest ai_novel/tests
