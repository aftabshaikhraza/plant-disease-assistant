from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from PIL import Image, UnidentifiedImageError
import io

from app.vision.predict import PlantDiseaseClassifier
from app.agent.explain import DiseaseExplainer

router = APIRouter()

classifier = PlantDiseaseClassifier()
explainer = DiseaseExplainer()

TOP_K = 3  # how many alternative predictions to return


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


class Prediction(BaseModel):
    label: str
    confidence: float


class ClassifyResponse(BaseModel):
    predicted_class: str
    confidence: float
    explanation: str
    top_predictions: list[Prediction]


@router.post("/classify", response_model=ClassifyResponse)
async def classify(file: UploadFile = File(...)) -> ClassifyResponse:
    image_bytes = await file.read()
    try:
        image = Image.open(io.BytesIO(image_bytes))
    except UnidentifiedImageError:
        # Not an image (or an unsupported format): a clear client error, not a crash.
        raise HTTPException(status_code=400, detail="The uploaded file isn't a supported image. Use a JPG or PNG.")

    result = classifier.predict(image)
    explanation = explainer.explain(
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
    )

    # all_scores is {class_name: probability} for all 10 classes; keep the best TOP_K.
    ranked = sorted(result["all_scores"].items(), key=lambda kv: kv[1], reverse=True)
    top_predictions = [Prediction(label=name, confidence=score) for name, score in ranked[:TOP_K]]

    return ClassifyResponse(
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        explanation=explanation,
        top_predictions=top_predictions,
    )