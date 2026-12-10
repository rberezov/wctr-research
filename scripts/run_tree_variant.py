"""Train one regression-tree variant and compare it on validation with earlier solutions.

Rows, features, preprocessing and the split come unchanged from run_tree_baseline.py.
Only max_depth and min_samples_leaf can differ. Test rows are never loaded for modelling.
"""

import argparse
import csv
import json
import subprocess
import sys
import traceback
from pathlib import Path
from time import monotonic

import run_tree_baseline as base

LIMIT_SECONDS = 120
BASELINE_LABEL = "Постоянный прогноз"
FIRST_TREE_LABEL = "Дерево: глубина 3, лист 20"


def load_prior(directories):
    """Return validation RMSE of every solution already stored in earlier runs."""
    prior = []
    for directory in directories:
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        for model, values in metrics["models"].items():
            label = {"baseline": BASELINE_LABEL, "tree": FIRST_TREE_LABEL}.get(model) or metrics["variant_label"]
            if label not in [item["label"] for item in prior]:
                prior.append({"label": label, "run": directory.name, "rmse": values["rmse"]})
    return prior


def load_first_tree(directory, row_ids):
    with (directory / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        stored = {int(row["row_id"]): float(row["tree_prediction_wctr_pct"]) for row in csv.DictReader(stream)}
    if set(stored) != set(row_ids):
        raise ValueError("Stored predictions do not match the validation row IDs")
    return [stored[row_id] for row_id in row_ids]


def summarise(actual, predicted):
    import numpy as np

    if predicted.shape != actual.shape or not np.isfinite(predicted).all():
        raise ValueError("Incomplete or non-finite validation predictions")
    error = np.abs(predicted - actual)
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(error.mean()),
        "mae_zero": float(error[actual == 0].mean()),
        "mae_positive": float(error[actual > 0].mean()),
    }


def plot_dashboard(path, actual, curves, points, upper_bound):
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    styles = [("#176187", "-"), ("#ae4e21", "--"), ("#3b7a3b", "-.")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    ax = axes[0]
    names = [name for name, _ in points]
    values = [value for _, value in points]
    ax.plot(values, range(len(points)), "o", color="#176187", markersize=9)
    for position, value in enumerate(values):
        ax.annotate(f"{value:.3f}", (value, position), xytext=(0, 9), textcoords="offset points", ha="center")
    ax.axvline(upper_bound, color="#ae4e21", linestyle="--", label=f"Порог успеха {upper_bound:.3f}")
    ax.set_yticks(range(len(points)), names)
    ax.set_ylim(len(points) - 0.4, -0.7)
    ax.margins(x=0.2)
    ax.set_xlabel("RMSE, процентные пункты (шкала не от нуля)")
    ax.set_title("Основная метрика", loc="left", fontweight="bold")
    ax.legend(loc="lower center", framealpha=0.95)
    ax.grid(axis="x", alpha=0.22)
    for ax, title, mask in zip(axes[1:], ("wCTR = 0", "wCTR > 0"), (actual == 0, actual > 0), strict=True):
        count = int(mask.sum())
        right = max(float(np.abs(predicted - actual)[mask].max()) for _, predicted in curves) * 1.03
        for (name, predicted), (color, linestyle) in zip(curves, styles, strict=True):
            errors, frequencies = np.unique(np.abs(predicted - actual)[mask], return_counts=True)
            ax.step(np.r_[0, errors, right], np.r_[0, np.cumsum(frequencies) / count, 1], where="post",
                    label=name, color=color, linestyle=linestyle, linewidth=2)
        ax.set(xlim=(0, right), ylim=(0, 1.045), xlabel="Абсолютная ошибка, процентные пункты",
               ylabel="Доля строк с ошибкой не выше указанной")
        ax.set_title(f"{title}, строк: {count}", loc="left", fontweight="bold")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.legend(loc="lower right", framealpha=0.95, fontsize=8)
        ax.grid(alpha=0.22)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Прогноз wCTR на проверочной выборке", fontweight="bold")
    path.parent.mkdir()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run(output_dir, args, deadline):
    import numpy as np
    from scipy.sparse import hstack
    from sklearn.tree import DecisionTreeRegressor

    parameters = {**base.TREE_PARAMETERS, "max_depth": args.max_depth, "min_samples_leaf": args.min_samples_leaf}
    base.TREE_PARAMETERS = parameters  # record_config writes this module value
    label = f"Дерево: глубина {args.max_depth}, лист {args.min_samples_leaf}"

    protocol = json.loads(base.PROTOCOL.read_text(encoding="utf-8"))
    columns = [name for name in protocol["features"] if name not in (base.DATE, *base.EXCLUDED_TEXT)]
    split_ids = {name: protocol["split"]["row_ids"][name] for name in base.ROW_COUNTS}
    if {name: len(ids) for name, ids in split_ids.items()} != base.ROW_COUNTS:
        raise ValueError("Unexpected train or validation size in the protocol")

    prior = load_prior(args.prior_dir)
    reference = min(prior, key=lambda item: item["rmse"])
    if reference["rmse"] <= 0:
        raise ValueError("Reference RMSE must be positive")
    upper_bound = (1.0 - base.MIN_IMPROVEMENT) * reference["rmse"]
    settings = {"command": subprocess.list2cmdline(sys.orig_argv), "argv": sys.orig_argv,
                "wall_clock_limit_seconds": LIMIT_SECONDS}
    base.record_config(output_dir, settings, protocol, columns, base.check_encoder())
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    config.update({
        "decision_rule": "variant_rmse <= 0.99 * reference_rmse before rounding; reference is the lowest "
                         "validation RMSE among all earlier solutions",
        "earlier_solutions": prior, "reference": reference, "variant_rmse_upper_bound": upper_bound,
    })
    base.write_json(output_dir / "config.json", config)
    base.run_checker(output_dir, deadline)

    rows = base.load_rows(split_ids)
    train_days, train_cats, train_y, _ = base.model_inputs(rows["train"], columns, protocol["target"])
    valid_days, valid_cats, valid_y, _ = base.model_inputs(rows["validation"], columns, protocol["target"])
    encoder = base.fit_encoder(train_cats)
    train_x = hstack((train_days, encoder.transform(train_cats)), format="csr")
    valid_x = hstack((valid_days, encoder.transform(valid_cats)), format="csr")
    tree = DecisionTreeRegressor(**parameters).fit(train_x, train_y)
    constant = np.full(len(valid_y), float(np.mean(train_y)))
    variant = tree.predict(valid_x)

    models = {"baseline": summarise(valid_y, constant), "variant": summarise(valid_y, variant)}
    stored_constant = next(item["rmse"] for item in prior if item["label"] == BASELINE_LABEL)
    if abs(models["baseline"]["rmse"] - stored_constant) > 1e-9:
        raise ValueError("Recomputed constant RMSE differs from the stored one: data or split changed")
    supported = models["variant"]["rmse"] <= upper_bound
    metrics = {
        "split": "validation", "validation_count": len(valid_y),
        "zero_count": int((valid_y == 0).sum()), "positive_count": int((valid_y > 0).sum()),
        "units": "percentage points", "variant_label": label, "models": models,
        "tree_depth": int(tree.get_depth()), "tree_leaves": int(tree.get_n_leaves()),
        "largest_prediction": float(variant.max()),
        "decision": {
            "reference": reference, "variant_rmse_upper_bound": upper_bound,
            "relative_rmse_reduction": 1.0 - models["variant"]["rmse"] / reference["rmse"],
            "supported": supported, "status": "supported" if supported else "not_supported",
        },
    }
    with (output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row_id", "actual_wctr_pct", "baseline_prediction_wctr_pct", "variant_prediction_wctr_pct"])
        writer.writerows(zip(split_ids["validation"], valid_y, constant, variant, strict=True))
    base.write_json(output_dir / "metrics.json", metrics)
    base.log(output_dir, f"[3/4] predictions.csv, metrics.json | RMSE variant={models['variant']['rmse']!r} | "
             f"bound={upper_bound!r} | {metrics['decision']['status']}")

    first_tree = np.array(load_first_tree(args.prior_dir[0], split_ids["validation"]))
    plot_dashboard(
        output_dir / "plots/dashboard.png", valid_y,
        [(BASELINE_LABEL, constant), (FIRST_TREE_LABEL, first_tree), (label, variant)],
        [*((item["label"], item["rmse"]) for item in prior), (label, models["variant"]["rmse"])], upper_bound,
    )
    base.log(output_dir, "[4/4] plots/dashboard.png")


def main():
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-depth", type=int, required=True)
    parser.add_argument("--min-samples-leaf", type=int, required=True)
    parser.add_argument("--prior-dir", type=Path, action="append", required=True,
                        help="earlier run folder; the first one must be the first tree run")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"output directory already exists: {output_dir}")
    base.log(output_dir, f"START command={subprocess.list2cmdline(sys.orig_argv)}")
    status, exit_code = "succeeded", 0
    try:
        run(output_dir, args, started + LIMIT_SECONDS)
        if monotonic() - started > LIMIT_SECONDS:
            raise TimeoutError("Run finished after its time limit")
    except Exception:
        base.log(output_dir, traceback.format_exc().rstrip())
        status, exit_code = "failed", 1
    base.log(output_dir, f"FINISH status={status} exit_code={exit_code} elapsed_seconds={monotonic() - started:.3f}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
