import os
import httpx


class LLMClient:
    def __init__(self, model: str | None = None, base_url: str | None = None):
        # Read from the environment if set, otherwise fall back to local dev defaults.
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    def generate(self, prompt: str) -> str:
        response = httpx.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=180.0,
        )
        response.raise_for_status()
        return response.json()["response"]