"""Таблицы, статистика и графики по сохранённым сериям обучения."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from model import accuracy, load_checkpoint, load_data, torch


BLUE = "#225a91"
ORANGE = "#bd502c"
GREEN = "#26775a"
GRAY = "#727987"
LABELS = ("Футболка", "Брюки", "Пуловер", "Платье", "Пальто", "Сандалия",
          "Рубашка", "Кроссовок", "Сумка", "Ботинок")
COORDINATES = np.indices((28, 28)).reshape(2, -1).T


def interval(values):
    """Точечный 95% t-интервал для среднего по случайным запускам."""
    values = np.asarray(values, dtype=float)
    mean = values.mean(axis=0)
    error = stats.t.ppf(0.975, len(values) - 1) * values.std(axis=0, ddof=1) / np.sqrt(len(values))
    return mean, mean - error, mean + error


def describe(values):
    mean, low, high = interval(values)
    return {"mean": float(mean), "low": float(low), "high": float(high)}


def locality(masks):
    """Локальность относительно случайных k пикселей и доля связей в лучшем окне 5×5."""
    flat = masks.reshape(-1, 784).astype(float)
    degree = flat.sum(axis=1)
    counts = np.maximum(degree, 1)
    centroid = (flat @ COORDINATES) / counts[:, None]
    squared_norm = (COORDINATES**2).sum(axis=1)
    radius = (flat @ squared_norm) / counts - (centroid**2).sum(axis=1)
    population_radius = COORDINATES.var(axis=0).sum()
    # У случайной выборки из разных пикселей разброс зависит от её размера.
    expected = population_radius * 784 / 783 * (degree - 1) / counts
    score = np.full(len(flat), np.nan)
    valid = degree >= 2
    score[valid] = 1 - radius[valid] / expected[valid]

    integral = np.pad(masks, ((0, 0), (1, 0), (1, 0))).cumsum(axis=1).cumsum(axis=2)
    boxes = integral[:, 5:, 5:] - integral[:, :-5, 5:] - integral[:, 5:, :-5] + integral[:, :-5, :-5]
    in_box = np.full(len(flat), np.nan)
    in_box[valid] = boxes[valid].max(axis=(1, 2)) / degree[valid]
    return degree.astype(int), score, in_box


def convolution_reference():
    """Строка плотной матрицы — одно положение ядра 5×5 без дополнения краёв."""
    generator = torch.Generator().manual_seed(7)
    kernel = torch.rand((5, 5), generator=generator, dtype=torch.float64) + 0.1
    matrix = torch.zeros((24 * 24, 28, 28), dtype=torch.float64)
    for row in range(24):
        for col in range(24):
            matrix[row * 24 + col, row:row + 5, col:col + 5] = kernel

    images = torch.randn((4, 1, 28, 28), generator=generator, dtype=torch.float64)
    dense = torch.nn.functional.linear(images.flatten(1), matrix.flatten(1))
    conv = torch.nn.functional.conv2d(images, kernel[None, None]).flatten(1)
    torch.testing.assert_close(dense, conv, rtol=1e-12, atol=1e-12)
    return matrix.numpy() != 0, float((dense - conv).abs().max())


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def line_with_ci(ax, x, values, label, color):
    mean, lo, hi = interval(values)
    ax.plot(x, mean, "o-", label=label, color=color, markersize=3)
    ax.fill_between(x, lo, hi, color=color, alpha=0.15)


def save_figure(fig, path):
    fig.savefig(path, dpi=175, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_curves(directory, x, series, scratch, scratch_steps, learning, local, layers):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.35), layout="constrained")
    epochs = np.arange(1, learning["loss"].shape[1] + 1)
    line_with_ci(axes[0], epochs, learning["loss"], "Train", BLUE)
    line_with_ci(axes[1], epochs, 100 * learning["val_accuracy"], "Validation", GREEN)
    axes[0].set(xlabel="Эпоха", ylabel="Кросс-энтропия", title="Потери при обучении плотной сети")
    axes[1].set(xlabel="Эпоха", ylabel="Accuracy, %", title="Точность на валидации")
    save_figure(fig, directory / "01_learning.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.35), layout="constrained")
    for ax, split, name in zip(axes, ("train", "test"), ("Обучающая выборка", "Тестовая выборка"), strict=True):
        line_with_ci(ax, x, 100 * series[f"{split}_accuracy"], "После дообучения", BLUE)
        ax.plot(x[1:], 100 * series[f"before_{split}_accuracy"][:, 1:].mean(0), "--", color=GRAY,
                label="Сразу после удаления")
        mean, lo, hi = interval(100 * scratch[f"{split}_accuracy"])
        ax.errorbar(x[scratch_steps], mean, yerr=(mean - lo, hi - mean), fmt="s", color=ORANGE,
                    capsize=3, label="Та же маска, с нуля")
        ax.set(xlabel="Глобальная разреженность, %", ylabel="Accuracy, %", title=name)
        ax.legend(loc="lower left", frameon=False, fontsize=8)
    save_figure(fig, directory / "02_accuracy.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.35), layout="constrained")
    line_with_ci(axes[0], x, local, "Маски первого слоя", GREEN)
    axes[0].axhline(0, color=GRAY, linestyle="--", linewidth=1, label="Случайные пиксели")
    axes[0].set(xlabel="Глобальная разреженность, %", ylabel="Локальность L", title="Компактность входных связей")
    axes[0].legend(frameon=False, fontsize=8)
    for index, color in enumerate((BLUE, ORANGE, GREEN)):
        line_with_ci(axes[1], x, 100 * layers[:, :, index], f"Слой {index + 1}", color)
    axes[1].set(xlabel="Глобальная разреженность, %", ylabel="Нулевые веса в слое, %", title="Прореживание по слоям")
    axes[1].legend(frameon=False, fontsize=8)
    save_figure(fig, directory / "03_locality.png")


def gallery(masks, seed, step, path):
    """Показывает все нейроны первого слоя в исходной нумерации."""
    columns = 12
    rows = (len(masks) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(10.8, rows * 0.87 + 0.5), layout="constrained")
    for index, ax in enumerate(axes.flat):
        ax.set_axis_off()
        if index < len(masks):
            ax.imshow(masks[index], cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(str(index + 1), fontsize=7, pad=2)
    fig.suptitle(f"Нейроны первого слоя · seed {seed}, шаг {step} · синий пиксель: связь сохранена", fontsize=12)
    save_figure(fig, path)


def plot_structure(path, learned, conv, seed):
    fig, axes = plt.subplots(2, 5, figsize=(9.6, 4.05), layout="constrained")
    coverage_max = np.ceil(10 * max(learned.mean(0).max(), conv.mean(0).max())) / 10
    for row, (masks, indices, title) in enumerate(((learned, range(4), f"MLP, seed {seed}"),
                                                 (conv, (49, 157, 302, 475), "Свёртка 5×5"))):
        for col, index in enumerate(indices):
            axes[row, col].imshow(masks[index], cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            axes[row, col].set_title(f"Нейрон {index + 1}", fontsize=9)
        axes[row, 0].set_ylabel(title)
        axes[row, 4].imshow(masks.mean(0), cmap="viridis", vmin=0, vmax=coverage_max, interpolation="nearest")
        axes[row, 4].set_title("Доля нейронов", fontsize=9)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_color("#d4d9e0")
    fig.colorbar(axes[0, 4].images[0], ax=list(axes[:, 4]), shrink=0.83, label="Доля")
    save_figure(fig, path)


def sample_predictions(run, data_root, destination):
    model, checkpoint = load_checkpoint(run / "best_model.pt")
    data, normalization = load_data(data_root, "cpu")
    np.testing.assert_allclose(list(normalization.values()), list(checkpoint["normalization"].values()), rtol=1e-5)
    actual = accuracy(model, data["test"])
    np.testing.assert_allclose(actual, checkpoint["scores"]["test_accuracy"], atol=0.0002)
    images, labels = data["test"]
    with torch.inference_mode():
        predictions = torch.cat([model(x).argmax(dim=1) for x in images.split(2048)])
    correct = predictions == labels
    indices = torch.cat((correct.nonzero()[:3], (~correct).nonzero()[:3])).flatten().tolist()
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.3), layout="constrained")
    for ax, index in zip(axes.flat, indices, strict=True):
        image = images[index].reshape(28, 28) * normalization["std"] + normalization["mean"]
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{LABELS[labels[index]]} → {LABELS[predictions[index]]}", fontsize=9,
                     color=GREEN if correct[index] else ORANGE)
        ax.set_axis_off()
    save_figure(fig, destination)
    return {"seed": checkpoint["seed"], "step": checkpoint["step"], "test_reloaded": actual,
            "scores": checkpoint["scores"], "file_bytes": (run / "best_model.pt").stat().st_size}


def analyze(run, data_root):
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    torch.set_num_threads(config["threads"])
    seeds = config["seeds"]
    if len(seeds) < 2:
        raise ValueError("Для интервалов нужны хотя бы два запуска")
    scratch_steps = config["scratch_steps"]
    payloads, masks = [], []
    for seed in seeds:
        with np.load(run / "runs" / f"{seed}.npz") as payload:
            payloads.append(json.loads(payload["metrics"].item()))
            masks.append(payload["masks"])
    masks = np.stack(masks)
    if np.any(masks[:, 1:] & ~masks[:, :-1]):
        raise ValueError("На одном из шагов восстановилась удалённая связь")
    conv, conv_error = convolution_reference()
    conv_degree, conv_score, conv_in_box = locality(conv)

    plot_dir = run / "figures"
    plot_dir.mkdir(exist_ok=True)
    np.savez_compressed(run / "first_layer_masks.npz", seeds=np.array(seeds), masks=masks, convolution=conv)
    measures, step_rows, scratch_rows, history_rows = [], [], [], []
    local_means, box_means, invalid_counts, mean_degrees = [], [], [], []
    for payload, seed_masks in zip(payloads, masks, strict=True):
        seed = payload["seed"]
        seed_local, seed_box, seed_invalid, seed_degree = [], [], [], []
        for row, mask in zip(payload["pruning"], seed_masks, strict=True):
            degree, compactness, in_box = locality(mask)
            seed_local.append(np.nanmean(compactness))
            seed_box.append(np.nanmean(in_box))
            seed_invalid.append(int((degree < 2).sum()))
            seed_degree.append(degree.mean())
            for neuron, (count, value, box) in enumerate(zip(degree, compactness, in_box, strict=True), start=1):
                measures.append({"seed": seed, "step": row["step"], "neuron": neuron, "degree": count,
                                 "locality": None if np.isnan(value) else value,
                                 "best_5x5_fraction": None if np.isnan(box) else box})
            step_rows.append({"seed": seed, **row, "forward_seconds": row.get("forward_seconds"),
                              "locality": seed_local[-1], "best_5x5_fraction": seed_box[-1],
                              "neurons_below_two": seed_invalid[-1], "mean_degree": seed_degree[-1]})
        local_means.append(seed_local)
        box_means.append(seed_box)
        invalid_counts.append(seed_invalid)
        mean_degrees.append(seed_degree)
        scratch_rows.extend({"seed": seed, **row} for row in payload["scratch"])
        history_rows.extend({"seed": seed, "epoch": epoch, **row}
                            for epoch, row in enumerate(payload["history"], start=1))
    for filename, rows in (("pruning", step_rows), ("scratch", scratch_rows), ("training", history_rows),
                           ("neurons", measures)):
        write_csv(run / f"{filename}.csv", rows)

    keys = ("train_accuracy", "val_accuracy", "test_accuracy", "fit_seconds", "sparsity", "mask_sparsity",
            "before_train_accuracy", "before_test_accuracy")
    series = {key: np.array([[row[key] for row in p["pruning"]] for p in payloads], dtype=float) for key in keys}
    scratch = {key: np.array([[row[key] for row in p["scratch"]] for p in payloads]) for key in keys[:4]}
    learning = {key: np.array([[row[key] for row in p["history"]] for p in payloads])
                for key in ("loss", "val_accuracy")}
    layers = np.array([[row["layer_sparsity"] for row in p["pruning"]] for p in payloads])
    local = np.array(local_means)
    box = np.array(box_means)
    degree = np.array(mean_degrees)
    x = series["mask_sparsity"].mean(axis=0)
    slopes = np.array([np.polyfit(x[1:], row[1:], deg=1)[0] * 0.1 for row in local])

    plot_curves(plot_dir, 100 * x, series, scratch, scratch_steps, learning, local, layers)
    plot_structure(plot_dir / "04_structure.png", masks[0, -1], conv, seeds[0])
    checkpoint = sample_predictions(run, data_root, plot_dir / "05_examples.png")
    gallery_dir = plot_dir / "masks"
    gallery_dir.mkdir(exist_ok=True)
    for step, image_masks in enumerate(masks[0]):
        gallery(image_masks, seeds[0], step, gallery_dir / f"step_{step:02}.png")

    stages = [{"step": i, "sparsity": float(x[i]), "remaining": payloads[0]["pruning"][i]["remaining"],
               "layer_sparsity": layers[:, i].mean(axis=0).tolist(), "degree": float(degree[:, i].mean()),
               "test_before": None if i == 0 else describe(series["before_test_accuracy"][:, i]),
               "locality": describe(local[:, i]), "box": describe(box[:, i]),
               **{key: describe(series[key][:, i]) for key in keys[:4]}} for i in range(len(x))]
    comparisons = [{"step": step, **{key: describe(scratch[key][:, i]) for key in keys[:4]},
                    "test_delta": describe(series["test_accuracy"][:, step] - scratch["test_accuracy"][:, i])}
                   for i, step in enumerate(scratch_steps)]
    n_params = stages[0]["remaining"] + sum(config["widths"]) + 10
    timing = [np.array([p["pruning"][i]["forward_seconds"] for p in payloads]) for i in (0, -1)]
    summary = {
        "stages": stages, "comparisons": comparisons, "checkpoint": checkpoint,
        "locality_slope_10pp": describe(slopes),
        "locality_trend_p": float(stats.ttest_1samp(slopes, 0).pvalue),
        "locality_excluded_counts": np.sum(invalid_counts, axis=0).tolist(),
        "final_test_delta": describe(series["test_accuracy"][:, -1] - series["test_accuracy"][:, 0]),
        "conv": {"locality": float(conv_score.mean()), "connections": int(conv_degree[0]),
                 "box": float(conv_in_box.mean()), "max_error": conv_error},
        "resources": {"dense_parameter_bytes": n_params * 4,
                      "dense_fit_seconds": describe(series["fit_seconds"][:, 0]),
                      "pruning_fit_seconds": describe(series["fit_seconds"][:, 1:].sum(axis=1)),
                      "dense_forward_ms": describe(timing[0] * 1000),
                      "pruned_forward_ms": describe(timing[1] * 1000)},
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--gallery", type=int, nargs=2, metavar=("SEED", "STEP"))
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.23})
    if args.gallery:
        seed, step = args.gallery
        with np.load(args.results / "first_layer_masks.npz") as archive:
            seeds = archive["seeds"].tolist()
            masks = archive["masks"]
            if seed not in seeds or not 0 <= step < masks.shape[1]:
                parser.error("Такой пары seed и шага в результатах нет")
            path = args.results / "figures" / f"masks_{seed}_{step:02}.png"
            gallery(masks[seeds.index(seed), step], seed, step, path)
        print(path)
    else:
        analyze(args.results, args.data)
        print(f"Таблицы и графики сохранены в {args.results}")


if __name__ == "__main__":
    main()
