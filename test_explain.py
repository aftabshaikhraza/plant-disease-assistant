from app.agent.explain import DiseaseExplainer

explainer = DiseaseExplainer()

explanation = explainer.explain(
    predicted_class="Tomato___Late_blight",
    confidence=1.0,
)
print(explanation)