"""
Thin LLM wrapper that can talk to two providers, chosen by configuration:

- "ollama": a local model on your own machine (free, offline). Used for dev.
- "groq":   a hosted open-weight model via Groq's free-tier API. Used for
            the deployed cloud demo, where your Mac's Ollama isn't reachable.

The rest of the app just calls generate(prompt) and never needs to know
which provider is behind it.
"""
import os
import httpx


class LLMClient:
    def __init__(self, provider: str | None = None):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "ollama")).lower()

        if self.provider == "ollama":
            self.model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
            self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        elif self.provider == "groq":
            self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
            self.base_url = "https://api.groq.com/openai/v1"
            self.api_key = os.getenv("GROQ_API_KEY")
            if not self.api_key:
                raise ValueError("LLM_PROVIDER is 'groq' but GROQ_API_KEY is not set")

        else:
            raise ValueError(f"Unknown LLM_PROVIDER: {self.provider!r} (use 'ollama' or 'groq')")

    def generate(self, prompt: str) -> str:
        if self.provider == "groq":
            return self._generate_groq(prompt)
        return self._generate_ollama(prompt)

    def _generate_ollama(self, prompt: str) -> str:
        response = httpx.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=180.0,
        )
        response.raise_for_status()
        return response.json()["response"]

    def _generate_groq(self, prompt: str) -> str:
        # Groq uses the OpenAI-style chat format: a list of role/content messages.
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60.0,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]