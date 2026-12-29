"""
Takes a classification result and produces a plain-language explanation,
grounded in the retrieved disease info -- the RAG principle: the LLM answers
using ONLY the retrieved context, not its own memorized (and potentially
wrong or generic) knowledge.

If the LLM call fails (rate limit, outage, network), we fall back to the
retrieved reference text itself, so the user still gets useful information
instead of a server error.
"""
import logging

from app.agent.retriever import DiseaseRetriever
from app.agent.llm_client import LLMClient

logger = logging.getLogger(__name__)

LOW_CONFIDENCE = 0.8  # same threshold the web page uses for its caution note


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

        uncertainty_rule = ""
        if confidence < LOW_CONFIDENCE:
            uncertainty_rule = (
                "- The classifier is NOT confident about this image. Begin with one short sentence "
                "saying the identification is uncertain and should be confirmed.\n"
            )

        prompt = f"""A plant disease classifier identified a tomato leaf image as "{readable_name}" with {confidence*100:.1f}% confidence.

Answer the question using ONLY facts stated in the reference text below.

Rules:
- Use only information about "{readable_name}". The reference text may also describe other diseases; ignore those parts.
- Do not add any facts, treatments, product types, timelines, or advice that are not written in the reference text, even if you know them to be true.
- If the reference text does not say what to do, say that no specific guidance is available here and suggest asking a local agricultural extension office.
{uncertainty_rule}- Keep it short: one or two sentences on what it is, then the recommended actions as a short list.

Reference text:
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