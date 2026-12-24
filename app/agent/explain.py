"""
Takes a classification result and produces a plain-language explanation,
grounded in the retrieved disease info -- same RAG principle as before:
the LLM answers using ONLY the retrieved context, not its own memorized
(and potentially wrong or generic) knowledge.
"""
from app.agent.retriever import DiseaseRetriever
from app.agent.llm_client import LLMClient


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

        return self.llm.generate(prompt)