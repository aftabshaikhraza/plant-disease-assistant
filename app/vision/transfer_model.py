"""
ResNet18 pretrained on ImageNet, with its final layer swapped out for our
10 tomato classes. We freeze the early layers (they already detect generic
visual features like edges and textures) and only train the later layers +
the new classification head -- this is standard transfer learning practice.
"""
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


def build_resnet(
    num_classes: int,
    freeze_backbone: bool = True,
    pretrained: bool = True,
) -> nn.Module:
    # pretrained=True  -> start from ImageNet weights (needed for training).
    # pretrained=False -> random init, no download (fine for inference, since
    #                     the trained checkpoint overwrites every weight anyway).
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

        # Unfreeze the last residual block (layer4) so the model can adapt
        # its highest-level features specifically to leaf disease patterns,
        # rather than relying entirely on generic ImageNet features.
        for param in model.layer4.parameters():
            param.requires_grad = True

    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)

    return model