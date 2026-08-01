# %%

"""Train a small convolutional network on MNIST.

This file uses notebook-style ``# %%`` cells, but it is also safe to import as a
regular Python module.
"""

# %%
# %%
import ssl

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ssl._create_default_https_context = ssl._create_unverified_context

EPOCHS = 1
BATCH_SIZE = 50
LEARNING_RATE = 0.001


class CNN(nn.Module):
    """A compact classifier for 28 x 28 grayscale images."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Linear(32 * 7 * 7, 10)

    def forward(self, images):
        features = self.features(images)
        return self.classifier(torch.flatten(features, start_dim=1))


def load_data(data_dir="mnist", batch_size=BATCH_SIZE):
    """Download MNIST when necessary and return train/test data loaders."""
    transform = transforms.ToTensor()
    train_data = datasets.MNIST(
        root=data_dir,
        train=True,
        transform=transform,
        download=True,
    )
    test_data = datasets.MNIST(
        root=data_dir,
        train=False,
        transform=transform,
        download=True,
    )
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=2000, shuffle=False)
    return train_loader, test_loader


def show_samples(train_loader, count=10):
    """Display a small batch of training images."""
    images, labels = next(iter(train_loader))
    figure, axes = plt.subplots(2, 5, figsize=(10, 4))
    for axis, image, label in zip(axes.flat, images[:count], labels[:count]):
        axis.imshow(image.squeeze(0), cmap="gray")
        axis.set_title(str(label.item()))
        axis.axis("off")
    figure.tight_layout()
    plt.show()


def evaluate(model, data_loader):
    """Return classification accuracy for a data loader."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.numel()
    model.train()
    return correct / total


def train(model, train_loader, test_loader, epochs=EPOCHS):
    """Train the model and print periodic loss and accuracy metrics."""
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        for step, (images, labels) in enumerate(train_loader):
            loss = loss_function(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 50 == 0:
                accuracy = evaluate(model, test_loader)
                print(
                    f"Epoch: {epoch} | train loss: {loss.item():.4f} "
                    f"| test accuracy: {accuracy:.2f}"
                )


def main():
    train_loader, test_loader = load_data()
    model = CNN()
    print(model)
    train(model, train_loader, test_loader)

    images, labels = next(iter(test_loader))
    predictions = model(images[:10]).argmax(dim=1)
    print(predictions.numpy(), "prediction number")
    print(labels[:10].numpy(), "real number")


if __name__ == "__main__":
    main()

# %%
