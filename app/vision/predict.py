"""
Loads the fine-tuned ResNet18 checkpoint and runs inference on a single
image. Wraps model loading + the same preprocessing transforms used
during training -- inference must match training preprocessing exactly,
or predictions will be subtly wrong.
"""
import torch
from PIL import Image

from app.vision.dataset import eval_transform
from app.vision.transfer_model import build_resnet

CLASS_NAMES = [
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy',
]

DEVICE = "cpu"


class PlantDiseaseClassifier:
    def __init__(self, checkpoint_path: str = "models/resnet_transfer.pt"):
        # pretrained=False: skip downloading ImageNet weights, because the
        # checkpoint loaded on the next line replaces every weight anyway.
        self.model = build_resnet(num_classes=len(CLASS_NAMES), pretrained=False)
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
        self.model.eval()

    def predict(self, image: Image.Image) -> dict:
        image = image.convert("RGB")
        tensor = eval_transform(image).unsqueeze(0)

        with torch.no_grad():
            outputs = self.model(tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]

        top_idx = probabilities.argmax().item()
        top_class = CLASS_NAMES[top_idx]
        confidence = probabilities[top_idx].item()

        all_scores = {CLASS_NAMES[i]: round(probabilities[i].item(), 4) for i in range(len(CLASS_NAMES))}

        return {
            "predicted_class": top_class,
            "confidence": round(confidence, 4),
            "all_scores": all_scores,
        }