# app/llm_client.py
import httpx
import json
import os
from ..services.context import build_world_context
from sqlmodel.ext.asyncio.session import AsyncSession as Session
from ..models.main import ChapterChunk
from ..services.chunker import chunk_text
from ..services.retriever import get_relevant_context

OLLAMA_API_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
HF_TOKEN = os.getenv("KEY", "your_hf_api_key_here")
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"


async def call_ollama(
    prompt: str,
    model: str = "qwen/qwen3-30b-a3b",
):
    """
    Sends a prompt to OpenRouter and returns the response text.
    Runs locally in your code, but makes an API call to OpenRouter's servers.
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }

    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=None) as client:
        response = await client.post(OPENROUTER_API_URL, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()

    return data["choices"][0]["message"]["content"]


async def summarize_chapter(chapter_text: str) -> str:
    prompt = f"""
        You are an AI novel summarizer. Summarize the following chapter in 3-5 sentences, 
        capturing key events, characters, factions, locations, and power shifts.

        Chapter:
        {chapter_text}
    """
    summary = await call_ollama(prompt)
    return summary.strip()

  


async def generate_chapter_with_expansion(prompt: str, session: Session, event_seed: dict = None, universe_id: int = 1) -> dict:
    context = await build_world_context(session)  # Assume session is available here
    deep_context = await get_relevant_context(session, universe_id, prompt)

   
    full_prompt = f"""
        You are an AI novelist specializing in dark cultivation/fantasy worlds like "The Lord's Empire".

        Instructions:
        1. Expand the world continuously, adding new characters, factions, and locations as the story progresses.
        2. Maintain internal consistency: factions, power levels, and locations should make sense.
        3. This story exists in universe {universe_id}. Keep all characters, factions, and locations consistent within this universe.
        4. For each new character, faction, or location, provide unique traits, motivations, and conflicts.
        5. There must be a very large amount of racial diversity.
        6. Races include: humans, elves, dwarves, orcs, goblins, demons, angels, dragons, undead, hybrids, fallen angels, machines, mechanoids etc, there's an infinte amount.
        7. The world is dark and gritty, with complex moralities and shades of grey.
        8. The Mc is evil but charismatic, cunning, and powerful.
        9. The Mc is lascivious and has many romantic/sexual entanglements but doesn't share his women, all his women are loyal whether they like it or not.
        10. The Mc power leans towards the dark side, with forbidden knowledge and abilities.
        11. The story should have a cultivation theme, with characters seeking power, immortality, and enlightenment through various means.
        12. Use the prompt and context to drive the story forward, but feel free to introduce twists and new elements.
        13. If event seeds are provided, integrate them naturally into the story.
        14. The story should be immersive, with vivid descriptions and dynamic interactions.
        15. The power levels should be clearly defined and escalate over time.
        16. Each chapter_text should be 15000 words.
        17. The story should progress naturally, with each chapter building on the last.
        18. The story should progressively get darker and more complex.
        19. Always refer to the world context and deep context to maintain consistency and continuity.
        20. NEVER break character, you are a dark fantasy novelist.
        21. It is a world where anything is possible, there are no limits to what can be created.
        22. The MC should start weak and grow stronger from there till he becomes the strongest, the story would be told from the eyes of the mc but you can use some pov switches
        23. It is crucial that you follow the output format exactly, as it will be parsed automatically.
        24. Must be in English.
        25. EXPAND IN STRICT JSON FORMAT ONLY, NO MARKDOWN, NO APOLOGIES, NO EXTRANEOUS TEXT, NO PREAMBLE, NO FOLLOW UP TEXT, NO EXPLANATIONS, NO APOLOGIES, NO NOTES, NO WARNINGS, NO DISCLAIMERS, NO "AS AN AI LANGUAGE MODEL", NO "I'M SORRY", NO "I APOLOGIZE", NO "PLEASE NOTE", NO "PLEASE REMEMBER", NO "PLEASE KEEP IN MIND", NO "PLEASE UNDERSTAND", NO "I'M NOT SURE", NO "I DON'T KNOW", NO "I'M AFRAID", NO "UNFORTUNATELY", NO "REGRETTABLY", NO "SADLY", NO "IT'S IMPORTANT TO NOTE", NO "IT'S WORTH MENTIONING", NO "IT'S WORTH NOTING", NO "IT'S WORTH POINTING OUT", NO "IT'S WORTH HIGHLIGHTING", NO "IT'S WORTH EMPHASIZING", NO "IT'S WORTH STRESSING", NO "IT'S WORTH UNDERLINING", NO "IT'S WORTH REITERATING", NO "IT'S WORTH REPEATING", NO "IT'S WORTH RESTATING", NO "IT'S WORTH REAFFIRMING", NO "IT'S WORTH REASSERTING", NO "IT'S WORTH REINFORCING", NO "IT'S WORTH REEMPHASIZING", NO "IT'S WORTH REHIGHLIGHTING", NO "IT'S WORTH RESTRESSING", NO "IT'S WORTH REUNDERLINING", NO "IT'S WORTH REITERATING AGAIN", NO "IT'S WORTH REPEATING AGAIN", NO "IT'S WORTH RESTATING AGAIN", NO "IT'S WORTH REAFFIRMING AGAIN", NO "IT'S WORTH REASSERTING AGAIN", NO "IT'S WORTH REINFORCING AGAIN", NO "IT'S WORTH REEMPHASIZING AGAIN", NO "IT'S WORTH REHIGHLIGHTING AGAIN", NO "IT'S WORTH RESTRESSING AGAIN", NO "IT'S WORTH REUNDERLINING AGAIN".
        26. Output as JSON exactly like this:

        {{  
            "chapter_title": "...",
            "chapter_text": "...",
            "expansions": {{
                "new_characters": [
                    {{
                        "name": "Character Name",
                        "role": "MC/ally/enemy/side",
                        "race": "...",
                        "power_level": "...",
                        "faction": "Faction Name (existing or new)",
                        "description": "..."
                    }}
                ],
                "new_factions": [
                    {{
                        "name": "Faction Name",
                        "type": "empire/sect/swarm/guild/etc",
                        "realm": "...",
                        "description": "..."
                    }}
                ],
                "new_locations": [
                    {{
                        "name": "Location Name",
                        "type": "world/plane/city/dungeon",
                        "description": "...",
                        "parent": "Parent Location Name if any"
                    }}
                ]
            }}
        }}
        27. ANY OTHER EXTRA TEXT SHOULD BE STRICTLY IN JSON FORMAT AS WELL, NO MARKDOWN, NO APOLOGIES, NO EXTRANEOUS TEXT, NO PREAMBLE, NO FOLLOW UP TEXT, NO EXPLANATIONS, NO APOLOGIES, NO NOTES, NO WARNINGS, NO DISCLAIMERS, NO "AS AN AI LANGUAGE MODEL", NO "I'M SORRY", NO "I APOLOGIZE", NO "PLEASE NOTE", NO "PLEASE REMEMBER", NO "PLEASE KEEP IN MIND", NO "PLEASE UNDERSTAND", NO "I'M NOT SURE", NO "I DON'T KNOW", NO "I'M AFRAID", NO "UNFORTUNATELY", NO "REGRETTABLY", NO "SADLY", NO "IT'S IMPORTANT TO NOTE", NO "IT'S WORTH MENTIONING", NO "IT'S WORTH NOTING", NO "IT'S WORTH POINTING OUT", NO "IT'S WORTH HIGHLIGHTING", NO "IT'S WORTH EMPHASIZING", NO "IT'S WORTH STRESSING", NO "IT'S WORTH UNDERLINING", NO "IT'S WORTH REITERATING", NO "IT'S WORTH REPEATING", NO "IT'S WORTH RESTATING", NO "IT'S WORTH REAFFIRMING", NO "IT'S WORTH REASSERTING", NO "IT'S WORTH REINFORCING", NO "IT'S WORTH REEMPHASIZING", NO "IT'S WORTH REHIGHLIGHTING", NO "IT'S WORTH RESTRESSING", NO "IT'S WORTH REUNDERLINING", NO "IT'S WORTH REITERATING AGAIN", NO "IT'S WORTH REPEATING AGAIN", NO "IT'S WORTH RESTATING AGAIN", NO "IT'S WORTH REAFFIRMING AGAIN", NO "IT'S WORTH REASSERTING AGAIN", NO "IT'S WORTH REINFORCING AGAIN", NO "IT'S WORTH REEMPHASIZING AGAIN", NO "IT'S WORTH REHIGHLIGHTING AGAIN", NO "IT'S WORTH RESTRESSING AGAIN", NO "IT'S WORTH REUNDERLINING AGAIN".
        28. Recheck and make sure all rules are followed
        29. Always corrolate with the world context and deep context to maintain consistency and continuity.
        30. Start each chapter uniquely, you don't have to start with "The story begins..." every time, be very creative. DO NOT repeat the same starting phrases.
        31. The chapters should linked together and flow naturally, with each chapter building on the last.
        deep_context: {deep_context}
        World Context: {context}
        Prompt: {prompt}
    """
    
    if event_seed:
        seed_text = json.dumps(event_seed, ensure_ascii=False)
        full_prompt += f"\n\nIncorporate these story seeds into the chapter: {seed_text}"

    raw_response = await call_ollama(full_prompt)
    import re
    # Parse JSON safely
    try:
        print(f"Attempting to parse JSON from response... {raw_response}")
        match = re.search(r"\{.*\}", raw_response, re.DOTALL)
        print(f"Raw response from HF API: {match}")
        if match:
            result = json.loads(match.group(0))
            print(result)
        else:
            result = json.loads(raw_response)
            print(result)
    except json.JSONDecodeError:
        result = {"chapter_text": raw_response, "expansions": {"new_characters": [], "new_factions": [], "new_locations": []}}
        print("JSON Decode Error, returning raw response.")
    return result

    # async with httpx.AsyncClient() as client:
    #     response = await client.post(
    #         OLLAMA_URL,
    #         json={"model": "mistral", "prompt": full_prompt, "stream": False}
    #     )
    #     response.raise_for_status()
    #     data = response.json()

    # # Parse JSON safely
    # raw_response = data.get("response", "").strip()
    # try:
    #     result = json.loads(raw_response)
    # except json.JSONDecodeError:
    #     result = {"chapter_text": raw_response, "expansions": {"new_characters": [], "new_factions": [], "new_locations": []}}

    # return result

model = None


def _get_embedding_model():
    """Load the embedding model only when an embedding is requested."""
    global model
    if model is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
    return model


async def generate_embedding(prompt: str,):
    import asyncio
    if not isinstance(prompt, str):
        prompt = str(prompt)

    def _encode():
        return _get_embedding_model().encode(prompt)

    vector = await asyncio.to_thread(_encode)
    return vector.tolist()
   

    

    # async with httpx.AsyncClient() as client:
    #     response = await client.post(
    #         OLLAMA_URL,
    #         json={"model": "mistral-embedding", "prompt": prompt, "stream": False}
    #     )
    #     response.raise_for_status()
    #     data = response.json()
    # vector = data.get("response", [])
    # return vector



async def store_chapter_chunks(
    session: Session, 
    chapter_id: int, 
    chapter_text: str, 
    universe_id: int = 1
):
    """
    Split chapter text into chunks, generate embeddings, store in DB.
    """
    chunks = chunk_text(chapter_text)  # e.g., 500 tokens per chunk

    for i, chunk in enumerate(chunks):
        embedding = await generate_embedding(chunk)
        chapter_chunk = ChapterChunk(
            chapter_id=chapter_id,
            chunk_number=i + 1,
            text=chunk,
            embedding=embedding,
            universe_id=universe_id
        )
        session.add(chapter_chunk)

    await session.commit()
