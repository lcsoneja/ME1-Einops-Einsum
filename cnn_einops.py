"""
3-Layer CNN for MNIST digit classification built entirely with
einops / einsum primitives.

No torch.nn.Conv2d, torch.nn.MaxPool2d, or torch.nn.Linear are used.
  * Convolutions  -> manual kernel sliding via unfold + einsum
  * Max pooling   -> einops.rearrange into windows + amax
  * Dense layers  -> einsum matrix multiplications

Architecture:
    Input:      (B, 1, 28, 28)
    Conv1:      1 -> 16 channels, 3x3 kernel, pad 1, ReLU   -> (B, 16, 28, 28)
    Pool1:      2x2 max pool                               -> (B, 16, 14, 14)
    Conv2:      16 -> 32 channels, 3x3 kernel, pad 1, ReLU -> (B, 32, 14, 14)
    Pool2:      2x2 max pool                               -> (B, 32, 7, 7)
    Flatten:    32 * 7 * 7 = 1568
    FC1:        1568 -> 128, ReLU                          (einsum)
    FC2:        128 -> 64, ReLU                            (einsum)
    FC3:        64 -> 10 (logits)                          (einsum)
"""

import torch
import torch.nn as nn
from einops import rearrange
from torchvision import datasets, transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# Manual building blocks
# --------------------------------------------------------------------------- #
class EinConv2d(nn.Module):
    """2D convolution implemented with explicit kernel sliding (unfold)
    and einsum over the spatial kernel dimensions."""

    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # weight layout: (out_ch, in_ch, kh, kw)
        self.weight = nn.Parameter(
            torch.empty(out_ch, in_ch, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(out_ch))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x):
        # x: (B, C_in, H, W)
        if self.padding > 0:
            x = torch.nn.functional.pad(x, (self.padding,) * 4)

        # Slide the kernel: produce every receptive field as a vector.
        # patches: (B, C_in, H_out, W_out, K, K)
        patches = x.unfold(2, self.kernel_size, self.stride).unfold(
            3, self.kernel_size, self.stride
        )
        patches = patches.contiguous()

        # w: (O, C_in, K, K)
        # Contract input channel and both kernel dims -> (B, O, H_out, W_out)
        out = torch.einsum("bchwkk,ockk->bohw", patches, self.weight)
        out = out + self.bias[None, :, None, None]
        return out


class EinMaxPool2d(nn.Module):
    """Max pooling via einops rearrange into non-overlapping windows."""

    def __init__(self, kernel_size=2, stride=2):
        super().__init__()
        assert kernel_size == stride, "only square stride==kernel pooling supported"
        self.k = kernel_size

    def forward(self, x):
        # x: (B, C, H, W)  ->  split H,W into (H/k, k) and (W/k, k)
        pooled = rearrange(
            x,
            "b c (h k1) (w k2) -> b c h w k1 k2",
            k1=self.k,
            k2=self.k,
        )
        return pooled.amax(dim=(-1, -2))  # max over the 2x2 window


class EinLinear(nn.Module):
    """Fully connected layer as a single einsum matrix product."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x):
        # x: (..., F_in)  ->  (..., F_out)
        return torch.einsum("...i,io->...o", x, self.weight) + self.bias


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class CNNEinops(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = EinConv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.pool1 = EinMaxPool2d(2, 2)
        self.conv2 = EinConv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool2 = EinMaxPool2d(2, 2)
        self.fc1 = EinLinear(32 * 7 * 7, 128)
        self.fc2 = EinLinear(128, 64)
        self.fc3 = EinLinear(64, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))      # (B, 16, 28, 28)
        x = self.pool1(x)                 # (B, 16, 14, 14)
        x = self.relu(self.conv2(x))      # (B, 32, 14, 14)
        x = self.pool2(x)                 # (B, 32, 7, 7)
        x = rearrange(x, "b c h w -> b (c h w)")  # (B, 1568)
        x = self.relu(self.fc1(x))        # (B, 128)
        x = self.relu(self.fc2(x))        # (B, 64)
        x = self.fc3(x)                   # (B, 10)
        return x


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def get_loaders(batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_set = datasets.MNIST(".", train=True, download=True, transform=transform)
    test_set = datasets.MNIST(".", train=False, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size, shuffle=False
    )
    return train_loader, test_loader


# --------------------------------------------------------------------------- #
# Train / evaluate
# --------------------------------------------------------------------------- #
def train(model, train_loader, epochs=5, lr=1e-3):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        total_loss, correct, seen = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += images.size(0)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"loss: {total_loss / seen:.4f} | "
            f"train acc: {100.0 * correct / seen:.2f}%"
        )


@torch.no_grad()
def evaluate(model, test_loader):
    model.eval()
    correct, seen = 0, 0
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        logits = model(images)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += images.size(0)
    acc = 100.0 * correct / seen
    print(f"Test accuracy: {acc:.2f}%  ({correct}/{seen})")
    return acc


@torch.no_grad()
def visualize_predictions(model, test_loader, n=16):
    """Sample 16 images from test set and show GT vs prediction in a 4x4 grid."""
    import matplotlib.pyplot as plt
    model.eval()
    images, labels = next(iter(test_loader))[:n]
    images, labels = images.to(DEVICE), labels.to(DEVICE)
    preds = model(images).argmax(dim=1)

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].cpu().squeeze(), cmap="gray")
        color = "green" if preds[i] == labels[i] else "red"
        ax.set_title(f"GT: {labels[i].item()} | Pred: {preds[i].item()}", color=color, fontsize=12)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    torch.manual_seed(0)
    train_loader, test_loader = get_loaders(batch_size=128)

    model = CNNEinops().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {DEVICE}")
    print(f"Model parameters: {n_params:,}")
    print("-" * 50)

    train(model, train_loader, epochs=5)
    print("-" * 50)
    evaluate(model, test_loader)
    print("-" * 50)
    visualize_predictions(model, test_loader, n=16)
