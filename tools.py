"""MNIST 3/8 tools: cross-entropy training and zero-one validation reward.

Images are CPU float32 tensors with pixels in [0, 1]. All clients use the same
SmallCNN architecture and parameter ordering; only model parameters are averaged.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torchvision.datasets import MNIST


class SmallCNN(nn.Module):
    """The course's small CNN, with two outputs for digits 3 and 8."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * 7 * 7, 32), nn.ReLU(), nn.Linear(32, 2),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _check_data(data):
    images, labels = data
    if (not isinstance(images, torch.Tensor) or not isinstance(labels, torch.Tensor)
            or images.ndim != 4 or tuple(images.shape[1:]) != (1, 28, 28)
            or labels.ndim != 1 or len(labels) != len(images) or not len(labels)):
        raise ValueError("Data must be nonempty image/label tensors with shapes (n,1,28,28) and (n,)")
    if images.device.type != "cpu" or labels.device.type != "cpu":
        raise ValueError("These experiments use CPU tensors")
    if images.dtype != torch.float32 or labels.dtype != torch.int64:
        raise ValueError("Images must be float32 and labels int64")
    if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("Images must have finite pixel values in [0, 1]")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("Labels must be mapped to 0 (digit 3) or 1 (digit 8)")
    return images, labels


def load_mnist_38(data_dir):
    """Load only the existing MNIST TRAIN split; never download or use its test split.

    Returns float32 images in [0,1] and int64 labels mapped 3->0, 8->1.
    ``data_dir`` is the directory containing ``MNIST/raw``.
    """
    dataset = MNIST(root=str(Path(data_dir)), train=True, download=False)
    keep = (dataset.targets == 3) | (dataset.targets == 8)
    images = dataset.data[keep].unsqueeze(1).to(torch.float32).div_(255.0)
    labels = (dataset.targets[keep] == 8).to(torch.int64)
    return images, labels


def make_clients(data_dir, n_clients=10, n_train=320, n_validation=160, seed=42):
    """Partition TRAIN images into globally disjoint client train/validation sets.

    Client 0 is balanced; other digit-8 priors range from .15 to .85. Each
    client's train and validation counts use the same prior, rounded to integers.
    Returned indices refer to the filtered TRAIN array from ``load_mnist_38``.
    """
    n_clients = _integer(n_clients, "n_clients")
    n_train = _integer(n_train, "n_train")
    n_validation = _integer(n_validation, "n_validation")
    images, labels = load_mnist_38(data_dir)
    rng = np.random.default_rng(seed)
    priors = np.r_[0.5, np.linspace(0.15, 0.85, n_clients - 1)]
    pools = [rng.permutation(torch.where(labels == label)[0].numpy()) for label in (0, 1)]
    counts = [[(size - round(size * p), round(size * p))
               for size in (n_train, n_validation)] for p in priors]
    needed = [sum(pair[label] for client in counts for pair in client) for label in (0, 1)]
    if any(needed[label] > len(pools[label]) for label in (0, 1)):
        raise ValueError("Not enough distinct digit-3/8 TRAIN images for the requested partitions")
    cursors, clients = [0, 0], []
    for pair in counts:
        splits, split_indices = [], []
        for desired in pair:
            pieces = []
            for label, amount in enumerate(desired):
                start = cursors[label]
                pieces.append(pools[label][start:start + amount])
                cursors[label] += amount
            indices = torch.from_numpy(rng.permutation(np.concatenate(pieces)).copy()).long()
            splits.append((images[indices].clone(), labels[indices].clone()))
            split_indices.append(indices)
        clients.append({
            "train": splits[0], "validation": splits[1],
            "train_indices": split_indices[0], "validation_indices": split_indices[1],
            "fraction_8": float(splits[0][1].float().mean()),
        })
    return clients


def new_weights(seed=7):
    """Return one CPU flat initialization, preserving the caller's global RNG state."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return parameters_to_vector(SmallCNN().parameters()).detach().clone()


def _load_weights(model, weights):
    if not isinstance(weights, torch.Tensor) or weights.ndim != 1:
        raise ValueError("weights must be one flat tensor")
    expected = sum(parameter.numel() for parameter in model.parameters())
    if weights.numel() != expected or not torch.isfinite(weights).all():
        raise ValueError(f"weights must contain {expected} finite parameters")
    # Clone is essential: vector_to_parameters uses views into the supplied vector.
    vector_to_parameters(weights.detach().to(device="cpu", dtype=torch.float32).clone(),
                         model.parameters())


def local_opt(weights, train, epochs=1, batch_size=64, learning_rate=0.05, seed=0):
    """Return a new CNN vector after SGD on cross-entropy, never changing the input.

    Cross-entropy is the differentiable training surrogate only. Selection uses
    negative zero-one validation error, as implemented by ``make_reward``.
    """
    images, labels = _check_data(train)
    epochs = _integer(epochs, "epochs", minimum=0)
    batch_size = _integer(batch_size, "batch_size")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    with torch.random.fork_rng(devices=[]):
        model = SmallCNN()
    _load_weights(model, weights)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        order = torch.randperm(len(labels), generator=generator)
        for start in range(0, len(labels), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(images[batch]), labels[batch])
            loss.backward()
            optimizer.step()
    result = parameters_to_vector(model.parameters()).detach().clone()
    if not torch.isfinite(result).all():
        raise FloatingPointError("Local optimization diverged; reduce the learning rate")
    return result


def initialize_models(clients, epochs=5, batch_size=64, learning_rate=0.05, seed=7):
    """Run each client's warm-up from the exact same initial parameter vector."""
    if not clients:
        raise ValueError("At least one client is required")
    common = new_weights(seed)
    return [local_opt(common, client["train"], epochs, batch_size, learning_rate,
                      seed=seed + index + 1) for index, client in enumerate(clients)]


def make_reward(validation):
    """Return a deterministic full-validation reward: minus argmax zero-one error.

    The closure owns a reusable evaluation CNN and frozen copies of the data.
    Float64 aggregate vectors are cast to float32 before loading the CNN.
    """
    images, labels = _check_data(validation)
    images, labels = images.detach().clone(), labels.detach().clone()
    with torch.random.fork_rng(devices=[]):
        model = SmallCNN()
    model.eval()

    @torch.no_grad()
    def reward(weights):
        _load_weights(model, weights)
        errors = 0
        for start in range(0, len(labels), 256):
            predictions = model(images[start:start + 256]).argmax(dim=1)
            errors += int((predictions != labels[start:start + 256]).sum())
        return -errors / len(labels)

    return reward


def aggregate(models, target, peers):
    """Equal-weight parameter average, including self once, without input aliasing."""
    target = _integer(target, "target", minimum=0)
    indices = sorted(set(_integer(peer, "peer", minimum=0) for peer in peers) | {target})
    if not models or any(index >= len(models) for index in indices):
        raise ValueError("target and peers must index existing models")
    total = models[target].detach().to(device="cpu", dtype=torch.float64).clone()
    for index in indices:
        if index != target:
            if models[index].shape != models[target].shape:
                raise ValueError("All averaged models must use the same parameter ordering")
            total.add_(models[index].detach().to(device="cpu", dtype=torch.float64))
    return (total / len(indices)).to(dtype=models[target].dtype)


def classification_error(weights, validation):
    """Convenience wrapper returning positive zero-one validation error."""
    return -make_reward(validation)(weights)
