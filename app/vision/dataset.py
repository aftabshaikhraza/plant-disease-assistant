"""
Loads the tomato subset using torchvision's ImageFolder, which automatically
treats each subdirectory name as a class label -- exactly matching the
data/processed/tomato/<class_name>/ structure build_subset.py created.
"""
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

IMAGE_SIZE = 128  # small enough to train fast on CPU, big enough to see disease patterns

# Standard ImageNet normalization stats -- used because we'll fine-tune a
# model pretrained on ImageNet later (M3); matching stats now keeps things
# consistent if we swap in transfer learning without redoing this file.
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


def get_dataloaders(data_dir: str = "data/processed/tomato", batch_size: int = 32, val_split: float = 0.2):
    full_dataset = datasets.ImageFolder(data_dir, transform=train_transform)
    class_names = full_dataset.classes

    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Validation set should use eval_transform (no random flip) -- but
    # random_split doesn't let us swap transforms per-subset directly, so
    # we override it on the underlying dataset reference.
    val_dataset.dataset.transform = eval_transform

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, class_names