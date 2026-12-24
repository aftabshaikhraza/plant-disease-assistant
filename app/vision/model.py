"""
A small CNN built from scratch. Three convolutional blocks (conv -> relu ->
pool) extract increasingly abstract visual features, then two fully
connected layers make the final classification decision.
"""
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int, image_size: int = 128):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 3 input channels (RGB) -> 16 feature maps
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # halves spatial dimensions: 128 -> 64

            # Block 2: 16 -> 32 feature maps
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64 -> 32

            # Block 3: 32 -> 64 feature maps
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32 -> 16
        )

        # After 3 pooling layers, a 128x128 image becomes 16x16 with 64 channels
        flattened_size = 64 * (image_size // 8) * (image_size // 8)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),  # randomly zero 30% of activations during training -- reduces overfitting
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x