import requests

from app.config.settings import settings


class OllamaClient:

    def __init__(self):
        self.base_url = settings.ollama_url.rstrip("/")
        self.model = settings.llm_model

    def generate(self, prompt: str) -> str:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
            },
            timeout=120,
        )

        response.raise_for_status()

        return response.json()["response"].strip()
    