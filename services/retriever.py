import numpy as np
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlmodel import select
from ..models.main import ChapterChunk
from typing import List



async def get_relevant_context(
    session: AsyncSession,
    universe_id: int,
    prompt: str,
    top_k: int = 5
) -> str:
    """
    Retrieve the most relevant chapter chunks for a query within a universe.
    Returns concatenated text to provide context to the AI.
    """
    # 1️⃣ Generate embedding for the query
    from ..llm.mistra import generate_embedding  # moved import here to avoid circular import
    query_embedding = await generate_embedding(prompt)

    # 2️⃣ Fetch all chunks for this universe
    result = await session.exec(
        select(ChapterChunk).where(ChapterChunk.universe_id == int(universe_id))
    )
    chunks: List[ChapterChunk] = result.all()

    if not chunks:
        return ""  # no context yet

    # 3️⃣ Compute similarity scores (cosine similarity)
    def cosine_similarity(vec1, vec2):
        dot = sum(a*b for a,b in zip(vec1, vec2))
        norm1 = sum(a*a for a in vec1) ** 0.5
        norm2 = sum(a*a for a in vec2) ** 0.5
        return dot / (norm1 * norm2 + 1e-10)

    scored_chunks = [(chunk, cosine_similarity(query_embedding, chunk.embedding)) for chunk in chunks]

    # 4️⃣ Sort by similarity and pick top_k
    scored_chunks.sort(key=lambda x: x[1], reverse=True)
    top_chunks = [c[0].text for c in scored_chunks[:top_k]]

    # 5️⃣ Concatenate for AI prompt
    context_text = "\n".join(top_chunks)
    return context_text
