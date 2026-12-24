import torch
from app.vision.model import SimpleCNN

model = SimpleCNN(num_classes=10)
dummy_input = torch.randn(4, 3, 128, 128)  # batch of 4 fake images
output = model(dummy_input)

print("Output shape:", output.shape)  # should be [4, 10] -- 4 images, 10 class scores each
print("Sample output:", output[0])