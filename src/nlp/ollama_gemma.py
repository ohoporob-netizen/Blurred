import json
import aiohttp
from typing import List
from src.ocr.region import TextRegion
from .base import SensitivityClassifier


class OllamaGemmaClassifier(SensitivityClassifier):
    def __init__(self, model: str = "gemma2:2b", url: str = "http://localhost:11434/api/generate"):
        self.model = model
        self.url = url

    def _build_prompt(self, regions: List[TextRegion], rules: List[str]) -> str:
        lines = "\n".join([f"{r.id} | {r.text}" for r in regions])
        rules_text = "\n".join(f"- {r}" for r in rules)
        return f"""You are a sensitive-data classifier for a real-time screen redaction tool.
Analyze each text region and decide if it should be hidden based on the user rules.

User rules:
{rules_text}

Text regions (format: ID | text):
{lines}

Respond ONLY with a JSON array of objects like this:
[
  {{"id": 0, "sensitive": true}},
  {{"id": 1, "sensitive": false}}
]
"""

    def _parse_response(self, raw: str) -> List[int]:
        raw = raw.strip()
        if not raw:
            return []

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            print(f"[Gemma] bad JSON: {raw[:200]}")
            return []

        if isinstance(parsed, dict):
            for key in ("regions", "items", "results", "result"):
                if key in parsed:
                    parsed = parsed[key]
                    break
            else:
                parsed = [parsed]

        if not isinstance(parsed, list):
            return []

        flagged = []
        for item in parsed:
            if isinstance(item, dict):
                if item.get("sensitive") in (True, "true", "True", 1, "yes"):
                    try:
                        flagged.append(int(item.get("id")))
                    except (ValueError, TypeError):
                        pass
            elif isinstance(item, str):
                try:
                    flagged.append(int(item))
                except ValueError:
                    pass
            elif isinstance(item, int):
                flagged.append(item)

        return flagged

    async def classify(self, regions: List[TextRegion], rules: List[str]) -> List[int]:
        if not regions:
            return []

        prompt = self._build_prompt(regions, rules)

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0}
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(self.url, json=payload) as resp:
                data = await resp.json()
                raw = data.get("response", "")
                return self._parse_response(raw)