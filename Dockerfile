FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The code is a package called ai_novel (it uses relative imports).
COPY . ./ai_novel/

RUN useradd --system app
USER app

EXPOSE 8000
CMD ["sh", "-c", "alembic -c ai_novel/alembic.ini upgrade head && exec uvicorn ai_novel.main:app --host 0.0.0.0 --port 8000"]
