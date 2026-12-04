"""Данные, полносвязная сеть и обучение с фиксированной маской."""

import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn
from torchvision.datasets import FashionMNIST
from torchvision.datasets.utils import download_and_extract_archive


def load_data(root, device):
    """Официальный тест сохраняем, из train выделяем 6000 примеров для проверки."""
    raw = Path(root) / "FashionMNIST" / "raw"
    source = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion"
    for filename, md5 in FashionMNIST.resources:
        if not (raw / filename.removesuffix(".gz")).is_file():
            download_and_extract_archive(f"{source}/{filename}", str(raw), md5=md5)

    original_train = FashionMNIST(root, train=True)
    original_test = FashionMNIST(root, train=False)
    generator = torch.Generator().manual_seed(2026)
    val_parts, train_parts = [], []
    for label in range(10):
        indices = (original_train.targets == label).nonzero().flatten()
        indices = indices[torch.randperm(len(indices), generator=generator)]
        val_parts.append(indices[:600])
        train_parts.append(indices[600:])
    train_idx = torch.cat(train_parts)
    val_idx = torch.cat(val_parts)

    train_pixels = original_train.data[train_idx].float().div_(255)
    mean = train_pixels.mean().item()
    std = train_pixels.std(unbiased=False).item()

    def prepare(pixels, labels):
        images = pixels.reshape(-1, 784).sub_(mean).div_(std)
        return images.to(device), labels.to(device)

    splits = {
        "train": prepare(train_pixels, original_train.targets[train_idx]),
        "val": prepare(original_train.data[val_idx].float().div_(255), original_train.targets[val_idx]),
        "test": prepare(original_test.data.float().div_(255), original_test.targets),
    }
    return splits, {"mean": mean, "std": std}


def make_model(widths, seed, device):
    """Вход уже развёрнут в вектор из 784 чисел, выход содержит 10 логитов."""
    first, second = widths
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(784, first), nn.ReLU(),
        nn.Linear(first, second), nn.ReLU(),
        nn.Linear(second, 10),
    ).to(device)


def layer_weights(model):
    return [layer.weight for layer in model if isinstance(layer, nn.Linear)]


@torch.no_grad()
def apply_masks(weights, masks):
    for weight, mask in zip(weights, masks, strict=True):
        weight.masked_fill_(~mask, 0)


@torch.no_grad()
def prune(model, masks, share=0.20):
    """Удаляем 20% от текущих связей, сравнивая веса всех трёх слоёв вместе."""
    weights = layer_weights(model)
    flat_mask = torch.cat([mask.flatten() for mask in masks])
    magnitude = torch.cat([weight.abs().flatten() for weight in weights])
    active = flat_mask.nonzero().flatten()
    count = round(len(active) * share)
    order = magnitude[active].argsort(stable=True)
    flat_mask[active[order[:count]]] = False
    chunks = flat_mask.split([mask.numel() for mask in masks])
    next_masks = [chunk.reshape_as(mask) for chunk, mask in zip(chunks, masks, strict=True)]
    apply_masks(weights, next_masks)
    return next_masks


@torch.no_grad()
def accuracy(model, data):
    model.eval()
    images, labels = data
    correct = 0
    for x, y in zip(images.split(2048), labels.split(2048), strict=True):
        correct += (model(x).argmax(dim=1) == y).sum()
    return correct.item() / len(labels)


def fit(model, data, epochs, lr, seed, masks=None, validation=None):
    """Каждый вызов создаёт новый Adam, а маска действует на всём дообучении."""
    images, labels = data
    batch_size = 512
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    weights = layer_weights(model)
    if masks is not None:
        apply_masks(weights, masks)

    history = []
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(labels), generator=generator).to(images.device)
        total_loss = torch.zeros((), device=images.device)
        for batch in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images[batch]), labels[batch])
            loss.backward()
            if masks is not None:
                # Убрали связь, значит обновлять её градиентом больше нельзя.
                for weight, mask in zip(weights, masks, strict=True):
                    weight.grad.masked_fill_(~mask, 0)
            optimizer.step()
            if masks is not None:
                apply_masks(weights, masks)
            total_loss += loss.detach() * len(batch)

        row = {"loss": total_loss.item() / len(labels)}
        if validation is not None:
            row["val_accuracy"] = accuracy(model, validation)
        history.append(row)
    return history


def save_checkpoint(path, model, widths, normalization, seed, step, scores):
    torch.save({
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "widths": list(widths), "normalization": normalization,
        "seed": seed, "step": step, "scores": scores,
    }, path)


def load_checkpoint(path, device="cpu"):
    """Восстанавливает модель и параметры нормализации из файла .pt."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model(checkpoint["widths"], checkpoint["seed"], device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint


def forward_time(model, images):
    """Медиана времени прямого прохода на одном батче после прогрева."""
    sync = torch.cuda.synchronize if images.is_cuda else lambda: None
    with torch.inference_mode():
        for _ in range(15):
            model(images)
        sync()
        samples = []
        for _ in range(7):
            start = perf_counter()
            for _ in range(50):
                model(images)
            sync()
            samples.append((perf_counter() - start) / 50)
    return sorted(samples)[len(samples) // 2]
