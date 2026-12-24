from fastapi import APIRouter, UploadFile, File
from pydantic import BaseModel
from PIL import Image
import io

from app.vision.predict import PlantDiseaseClassifier
from app.agent.explain import DiseaseExplainer

router = APIRouter()

classifier = PlantDiseaseClassifier()
explainer = DiseaseExplainer()


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


class ClassifyResponse(BaseModel):
    predicted_class: str
    confidence: float
    explanation: str


@router.post("/classify", response_model=ClassifyResponse)
async def classify(file: UploadFile = File(...)) -> ClassifyResponse:
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))

    result = classifier.predict(image)
    explanation = explainer.explain(
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
    )

    return ClassifyResponse(
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        explanation=explanation,
    )