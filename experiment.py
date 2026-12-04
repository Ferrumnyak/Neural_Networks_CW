"""Подбор параметров и полный эксперимент с прореживанием."""

import argparse
import json
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np

from model import (
    accuracy, fit, forward_time, layer_weights, load_data, make_model, prune,
    save_checkpoint, torch,
)


DENSE_EPOCHS = 24
FINE_EPOCHS = 2
SCRATCH_STEPS = (3, 7, 11)  # около 49%, 79% и 91% нулей
PRUNE_SHARE = 0.20
SPLIT_SEED = 2026


def select_params(data, device, destination):
    """Сравниваем четыре варианта на val, тест в подборе не участвует."""
    if destination.exists():
        return json.loads(destination.read_text(encoding="utf-8"))["chosen"]

    candidates = []
    for widths in [(96, 48), (128, 64)]:
        for lr in [0.001, 0.002]:
            scores = []
            for seed in [101, 102]:
                model = make_model(widths, seed, device)
                fit(model, data["train"], 14, lr, seed + 10000)
                scores.append(accuracy(model, data["val"]))
            row = {"widths": widths, "lr": lr, "val_scores": scores, "val_mean": float(np.mean(scores))}
            candidates.append(row)
            print(f"Подбор: {widths}, lr={lr}: val {row['val_mean']:.2%}", flush=True)
    chosen = max(candidates, key=lambda row: row["val_mean"])
    write_json(destination, {"candidates": candidates, "chosen": chosen})
    return chosen


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def scores(model, data):
    return {f"{part}_accuracy": accuracy(model, data[part]) for part in ("train", "val", "test")}


def mask_stats(model, masks):
    weights = layer_weights(model)
    total = sum(weight.numel() for weight in weights)
    remaining = [int(mask.sum()) for mask in masks]
    nonzero = [int(weight.count_nonzero()) for weight in weights]
    if any((weight[~mask] != 0).any() for weight, mask in zip(weights, masks, strict=True)):
        raise RuntimeError("В удалённой связи появился ненулевой вес")
    return {
        "sparsity": 1 - sum(nonzero) / total,
        "mask_sparsity": 1 - sum(remaining) / total,
        "layer_sparsity": [1 - n / w.numel() for n, w in zip(nonzero, weights, strict=True)],
        "remaining": sum(remaining),
    }


def run_seed(seed, params, data, normalization, device, directory):
    """Одна плотная сеть, вложенная цепочка масок и три обучения с нуля."""
    widths, lr = params["widths"], params["lr"]
    model = make_model(widths, seed, device)
    masks = [torch.ones_like(weight, dtype=torch.bool) for weight in layer_weights(model)]
    first_masks, pruning_rows, scratch_rows = [], [], []

    start = perf_counter()
    history = fit(model, data["train"], DENSE_EPOCHS, lr, seed + 10000, validation=data["val"])
    fit_seconds = perf_counter() - start
    best_val = -1.0
    step = 0
    before_train = None
    before_test = None
    while True:
        step_scores = scores(model, data)
        row = {"step": step, **mask_stats(model, masks), **step_scores, "fit_seconds": fit_seconds,
               "before_train_accuracy": before_train, "before_test_accuracy": before_test}
        first_masks.append(masks[0].cpu().numpy().reshape(-1, 28, 28))
        pruning_rows.append(row)
        if step == 0:
            row["forward_seconds"] = forward_time(model, data["test"][0][:512])
        if step_scores["val_accuracy"] > best_val:
            best_val = step_scores["val_accuracy"]
            save_checkpoint(directory / f"{seed}_best.pt", model, widths, normalization, seed, step, step_scores)

        if step in SCRATCH_STEPS:
            scratch = make_model(widths, seed + 20000, device)
            start = perf_counter()
            fit(scratch, data["train"], DENSE_EPOCHS, lr, seed + 10000, masks=masks)
            scratch_seconds = perf_counter() - start
            scratch_rows.append({"step": step, **mask_stats(scratch, masks),
                                 **scores(scratch, data), "fit_seconds": scratch_seconds})

        print(f"seed {seed}, шаг {step:2}: нулей {row['sparsity']:6.2%}, test {row['test_accuracy']:.2%}", flush=True)
        if row["mask_sparsity"] >= 0.90:
            row["forward_seconds"] = forward_time(model, data["test"][0][:512])
            break

        step += 1
        masks = prune(model, masks, PRUNE_SHARE)
        before_train = accuracy(model, data["train"])
        before_test = accuracy(model, data["test"])
        start = perf_counter()
        fit(model, data["train"], FINE_EPOCHS, lr * 0.3, seed + 10000 + step, masks=masks)
        fit_seconds = perf_counter() - start

    payload = {"seed": seed, "pruning": pruning_rows, "scratch": scratch_rows, "history": history}
    temp = directory / f"{seed}.partial.npz"
    np.savez_compressed(temp, masks=np.stack(first_masks), metrics=json.dumps(payload))
    temp.replace(directory / f"{seed}.npz")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=20, help="число повторов, начиная с seed=1001")
    args = parser.parse_args()
    if min(args.threads, args.seeds) < 1:
        parser.error("--threads и --seeds должны быть положительными")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Для --device cuda нужна рабочая CUDA")

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    directory = args.output / "runs"
    directory.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    config = {
        "device": args.device, "threads": args.threads, "split_seed": SPLIT_SEED,
        "dense_epochs": DENSE_EPOCHS, "finetune_epochs": FINE_EPOCHS, "scratch_steps": list(SCRATCH_STEPS),
        "prune_share": PRUNE_SHARE, "batch_size": 512, "torch_version": str(torch.__version__),
    }
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if any(old[key] != value for key, value in config.items()):
            parser.error("Настройки отличаются от предыдущего запуска. Укажите новую папку --output.")
    print("Загружаю Fashion-MNIST", flush=True)
    data, normalization = load_data(args.data, args.device)
    selection_file = args.output / "selection.json"
    params = select_params(data, args.device, selection_file)
    seeds = list(range(1001, 1001 + args.seeds))
    write_json(config_path, {**config, "seeds": seeds, "widths": list(params["widths"]),
                             "lr": params["lr"], "normalization": normalization})

    best = None
    for seed in seeds:
        archive = directory / f"{seed}.npz"
        if archive.exists():
            with np.load(archive) as stored:
                payload = json.loads(stored["metrics"].item())
            print(f"seed {seed}: результат уже есть", flush=True)
        else:
            payload = run_seed(seed, params, data, normalization, args.device, directory)

        row = max(payload["pruning"], key=lambda item: item["val_accuracy"])
        if best is None or row["val_accuracy"] > best["val_accuracy"]:
            best = row
            shutil.copyfile(directory / f"{seed}_best.pt", args.output / "best_model.pt")

    print(f"Сохранено серий: {len(seeds)}. Данные в {args.output}", flush=True)


if __name__ == "__main__":
    main()
