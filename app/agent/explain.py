"""
Takes a classification result and produces a plain-language explanation,
grounded in the retrieved disease info -- same RAG principle as before:
the LLM answers using ONLY the retrieved context, not its own memorized
(and potentially wrong or generic) knowledge.

If the LLM call fails (rate limit, outage, network), we fall back to the
retrieved reference text itself, so the user still gets useful information
instead of a server error.
"""
import logging

from app.agent.retriever import DiseaseRetriever
from app.agent.llm_client import LLMClient

logger = logging.getLogger(__name__)


class DiseaseExplainer:
    def __init__(self):
        self.retriever = DiseaseRetriever()
        self.llm = LLMClient()

    def explain(self, predicted_class: str, confidence: float, question: str | None = None) -> str:
        # Convert "Tomato___Late_blight" into a natural search query
        readable_name = predicted_class.replace("Tomato___", "").replace("_", " ")

        chunks = self.retriever.search(readable_name, k=2)
        context = "\n\n".join(c.text for c in chunks)

        base_question = question or f"What is {readable_name} and what should be done about it?"

        prompt = f"""A plant disease classifier identified this image as "{readable_name}" with {confidence*100:.1f}% confidence.

Use ONLY the context below to answer the question. Keep the answer concise and practical.

Context:
{context}

Question: {base_question}

Answer:"""

        try:
            return self.llm.generate(prompt)
        except Exception:
            # Log the full error for debugging, but don't crash the request.
            logger.exception("LLM call failed; returning retrieved reference text instead")
            return self._fallback(chunks)

    @staticmethod
    def _fallback(chunks) -> str:
        if not chunks:
            return "An AI explanation is temporarily unavailable, and no reference information was found."
        # Only the top match: the second chunk is often a different disease.
        return (
            "An AI explanation is temporarily unavailable. "
            "Here is the reference information for this disease:\n\n"
            + chunks[0].text
        )