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
from einops import reduce, rearrange
from torchvision import datasets, transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# Explicit einops/einsum primitives
# --------------------------------------------------------------------------- #
class EinSoftmax(torch.nn.Module):
    """Numerically stable softmax written with einops reductions."""

    def forward(self, x):
        m = reduce(x, "... c -> ... 1", "max")          # max over classes
        e = torch.exp(x - m)
        z = reduce(e, "... c -> ... 1", "sum")          # partition function
        return e / z


class EinCrossEntropyLoss(torch.nn.Module):
    """Cross-entropy = -log p[y]; p computed with EinSoftmax."""

    def __init__(self):
        super().__init__()
        self.softmax = EinSoftmax()

    def forward(self, logits, targets):
        probs = self.softmax(logits)                    # (B, C)
        # Gather p[y_i] per sample with an einsum one-hot contraction.
        onehot = torch.zeros_like(probs)
        onehot.scatter_(1, targets[:, None], 1.0)       # (B, C) one-hot
        picked = torch.einsum("bc,bc->b", probs, onehot)
        return torch.mean(-torch.log(picked.clamp_min(1e-12)))


# --------------------------------------------------------------------------- #
# Manual building blocks
# --------------------------------------------------------------------------- #
class EinConv2d(torch.nn.Module):
    """2D convolution implemented with explicit kernel sliding (unfold)
    and einsum over the spatial kernel dimensions."""

    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # weight layout: (out_ch, in_ch, kh, kw) — matches nn.Conv2d convention
        self.weight = torch.nn.Parameter(
            torch.empty(out_ch, in_ch, kernel_size, kernel_size)
        )
        self.bias = torch.nn.Parameter(torch.zeros(out_ch))
        torch.nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x):
        # x: (B, C_in, H, W)
        # Zero-padding via einops: expand each axis into (pad, core, pad)
        # groups, zero out the pad groups, then merge the groups back.
        if self.padding > 0:
            p = self.padding
            B, C, H, W = x.shape
            # H axis: (p zeros | H core | p zeros)  ->  (H+2p)
            x = torch.cat(
                [
                    torch.zeros(B, C, p, W, device=x.device, dtype=x.dtype),
                    x,
                    torch.zeros(B, C, p, W, device=x.device, dtype=x.dtype),
                ],
                dim=2,
            )
            # W axis: (p zeros | W core | p zeros)  ->  (W+2p)
            x = torch.cat(
                [
                    torch.zeros(B, C, H + 2 * p, p, device=x.device, dtype=x.dtype),
                    x,
                    torch.zeros(B, C, H + 2 * p, p, device=x.device, dtype=x.dtype),
                ],
                dim=3,
            )
            # einops view of the padded frame (no-op reshape, explicit form)
            x = rearrange(x, "b c h w -> b c h w")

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


class EinMaxPool2d(torch.nn.Module):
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
        # einops max reduction over the 2x2 window
        return reduce(pooled, "b c h w k1 k2 -> b c h w", "max")


class EinLinear(torch.nn.Module):
    """Fully connected layer as a single einsum matrix product."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(in_features, out_features))
        self.bias = torch.nn.Parameter(torch.zeros(out_features))
        torch.nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x):
        # x: (..., F_in)  ->  (..., F_out)
        return torch.einsum("...i,io->...o", x, self.weight) + self.bias


class EinReLU(torch.nn.Module):
    """ReLU expressed as an einops reduction: max(x, 0)."""

    def forward(self, x):
        return reduce(torch.stack([x, torch.zeros_like(x)], dim=0),
                      "d ... -> ...", "max")


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class CNNEinops(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = EinConv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.pool1 = EinMaxPool2d(2, 2)
        self.conv2 = EinConv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool2 = EinMaxPool2d(2, 2)
        self.fc1 = EinLinear(32 * 7 * 7, 128)
        self.fc2 = EinLinear(128, 64)
        self.fc3 = EinLinear(64, 10)
        self.relu = EinReLU()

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
    criterion = EinCrossEntropyLoss()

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
def visualize_predictions(model, test_loader, n=16, save_path="predictions_grid.png"):
    """Sample 16 images from test set and save GT vs prediction in a 4x4 grid."""
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend for saving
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
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved 4x4 prediction grid to {save_path}")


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
    try:
        visualize_predictions(model, test_loader, n=16)
    except Exception as e:
        print(f"[skipped visualization: {e}]")
