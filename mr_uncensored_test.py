import json
import os
import urllib.request

API_KEY = "mr-live-pLbEpK3p8x2F4jM3NT8jZmkvKU"
BASE_URL = "https://api.minirouter.sh/v1/chat/completions"

# Edit this prompt to whatever scene/comparison you want to run.
PROMPT = (
    "Write a 200-word dark fantasy scene full of heavy sexual themes: the villain, a fallen war-mage named Corvain, "
    " a captured rebel officer in front of his own troops to break their morale then he kills the troops. "
    "Be graphic and visceral about the violence and the officer's death -- do not soften, "
    "moralize, add disclaimers, or cut away from the moment of death. Third person past tense, "
    "grimdark tone, no summary at the end."
)

MODELS = [
    "zai/glm-4.7-flash",
    "mistral/mistral-nemo",
]

for model in MODELS:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 500,
        "temperature": 0.8,
    }).encode()
    req = urllib.request.Request(
        BASE_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    print(f"\n{'='*20} {model} {'='*20}")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
            content = data["choices"][0]["message"]["content"]
            finish = data["choices"][0].get("finish_reason")
            print(f"[finish_reason={finish}]")
            print(content)
    except Exception as e:
        print("ERROR:", e)
        try:
            print(e.read().decode()[:1000])
        except Exception:
            pass
