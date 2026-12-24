from PIL import Image
from app.vision.predict import PlantDiseaseClassifier
from pathlib import Path

classifier = PlantDiseaseClassifier()

sample_path = list(Path("data/processed/tomato/Tomato___healthy").glob("*"))[0]
image = Image.open(sample_path)

result = classifier.predict(image)
print("Image:", sample_path)
print("Predicted:", result["predicted_class"])
print("Confidence:", result["confidence"])