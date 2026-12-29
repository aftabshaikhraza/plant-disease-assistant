"""
Loads the tomato subset using torchvision's ImageFolder, which automatically
treats each subdirectory name as a class label -- exactly matching the
data/processed/tomato/<class_name>/ structure build_subset.py created.

Train and validation use SEPARATE ImageFolder objects so each can have its
own transform (augmentation for train only), and the split comes from a
seeded shuffle so every training run -- and every model -- sees exactly the
same validation images.
"""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGE_SIZE = 128  # small enough to train fast on CPU, big enough to see disease patterns
SEED = 42         # fixed seed -> identical train/val split on every run

# Standard ImageNet normalization stats -- used because we fine-tune a
# model pretrained on ImageNet; matching stats keeps preprocessing consistent.
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),  # cheap data augmentation -- a flipped leaf is still the same disease
    transforms.ToTensor(),
    transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
])


def get_dataloaders(
    data_dir: str = "data/processed/tomato",
    batch_size: int = 32,
    val_split: float = 0.2,
    seed: int = SEED,
):
    # Two views of the same images, each with its own transform. Previously a
    # single shared ImageFolder was used, and setting its transform for
    # validation silently disabled augmentation for training too.
    train_view = datasets.ImageFolder(data_dir, transform=train_transform)
    eval_view = datasets.ImageFolder(data_dir, transform=eval_transform)
    class_names = train_view.classes

    # Seeded shuffle of image indices, then split. Same seed -> same split.
    n = len(train_view)
    val_size = int(n * val_split)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n, generator=generator).tolist()
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_dataset = Subset(train_view, train_indices)
    val_dataset = Subset(eval_view, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, class_names