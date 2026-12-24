from app.vision.dataset import get_dataloaders

train_loader, val_loader, class_names = get_dataloaders()

print("Classes:", class_names)
print("Train batches:", len(train_loader))
print("Val batches:", len(val_loader))

images, labels = next(iter(train_loader))
print("Batch image shape:", images.shape)
print("Batch label shape:", labels.shape)
print("Sample labels:", labels[:10])