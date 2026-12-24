from app.agent.retriever import DiseaseRetriever

retriever = DiseaseRetriever()
count = retriever.ingest()
print(f"Ingested {count} disease entries")

results = retriever.search("What causes late blight?")
for r in results:
    print(f"\n{r.score:.3f}  {r.text[:100]}...")