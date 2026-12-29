"""
Trains SimpleCNN on the tomato subset. Tracks train/val loss and accuracy
per epoch so we can see whether the model is actually learning (and catch
overfitting if val accuracy stalls while train accuracy keeps climbing).

Saves the BEST epoch by validation accuracy (not just the last epoch), the
same way train_transfer.py does, so the two models are compared fairly.
"""
import torch
import torch.nn as nn
import torch.optim as optim

from app.vision.dataset import get_dataloaders, SEED
from app.vision.model import SimpleCNN

DEVICE = "cpu"
EPOCHS = 10
LEARNING_RATE = 0.001


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main():
    torch.manual_seed(SEED)  # reproducible weight initialization and shuffling

    train_loader, val_loader, class_names = get_dataloaders()
    print(f"Classes: {class_names}")

    model = SimpleCNN(num_classes=len(class_names)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        print(f"Epoch {epoch+1}/{EPOCHS} | train_loss={train_loss:.3f} train_acc={train_acc:.3f} | val_loss={val_loss:.3f} val_acc={val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "models/simple_cnn.pt")
            print(f"  -> new best ({val_acc:.3f}), saved")

    print(f"Training complete. Best val accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()