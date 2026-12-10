"""Compare the training mean with a shallow tree on the frozen validation IDs."""

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import traceback
from datetime import UTC, datetime
from importlib.metadata import distributions
from multiprocessing.connection import wait
from pathlib import Path
from time import monotonic


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/advertising.csv"
PROTOCOL = ROOT / "data/protocol.json"
DATE = "Дата"
EXCLUDED_TEXT = ("Заголовок", "Текст")
MISSING = "missing:"
VALUE_PREFIX = "value:"
MIN_IMPROVEMENT = 0.01
ROW_COUNTS = {"train": 6093, "validation": 1895}
TREE_PARAMETERS = {
    "criterion": "squared_error",
    "splitter": "best",
    "max_depth": 3,
    "min_samples_split": 2,
    "min_samples_leaf": 20,
    "min_weight_fraction_leaf": 0.0,
    "max_features": None,
    "random_state": 42,
    "max_leaf_nodes": None,
    "min_impurity_decrease": 0.0,
    "ccp_alpha": 0.0,
    "monotonic_cst": None,
}
CHECKER_COMMAND = [sys.executable, "-X", "utf8", "scripts/check_data.py"]


def log(output_dir, message):
    timestamp = datetime.now(UTC).isoformat(timespec="milliseconds")
    line = f"{timestamp} {message}"
    with (output_dir / "run.log").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(line, flush=True)


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def categorical_value(raw):
    if raw is None or raw.strip() in {"", "-"}:
        return MISSING
    return VALUE_PREFIX + raw


def fit_encoder(train_values):
    from sklearn.preprocessing import OneHotEncoder

    categories = [sorted(set(column) | {MISSING}) for column in train_values.T]
    return OneHotEncoder(
        categories=categories, handle_unknown="ignore", drop=None,
        sparse_output=True, min_frequency=None, max_categories=None,
    ).fit(train_values)


def check_encoder():
    import numpy as np

    train_values = np.array([[categorical_value("known")]], dtype=object)
    encoder = fit_encoder(train_values)
    missing = encoder.transform([[categorical_value(" - ")]]).toarray()[0]
    missing_index = encoder.categories_[0].tolist().index(MISSING)
    if missing[missing_index] != 1 or missing.sum() != 1:
        raise ValueError("Synthetic missing value did not activate only its reserved indicator")
    unseen = encoder.transform([[categorical_value("unseen")]]).toarray()[0]
    if np.any(unseen != 0):
        raise ValueError("Synthetic unseen category activated an indicator")
    return {"missing_indicator": missing.tolist(), "unseen_category": unseen.tolist()}


def record_config(output_dir, settings, protocol, columns, encoder_checks):
    packages = dict(sorted(
        ((package.metadata["Name"], package.version) for package in distributions()),
        key=lambda entry: entry[0].casefold(),
    ))
    python_version = platform.python_version()
    lock = [f"# Python {python_version}"]
    lock.extend(f"{name}=={version}" for name, version in packages.items())
    (output_dir / "requirements-lock.txt").write_text("\n".join(lock) + "\n", encoding="utf-8")
    write_json(output_dir / "config.json", {
        **settings,
        "cwd": str(ROOT),
        "checker_command": CHECKER_COMMAND,
        "python_version": python_version,
        "platform": platform.platform(),
        "packages": packages,
        "device": "CPU",
        "data": str(DATA.relative_to(ROOT)),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "protocol_version": protocol["version"],
        "dataset_sha256": protocol["dataset_sha256"],
        "splits": ROW_COUNTS,
        "target": protocol["target"],
        "target_scale": "raw percent",
        "metric_units": "percentage points",
        "baseline": "unweighted arithmetic mean of all training targets, including zeros",
        "tree_parameters": TREE_PARAMETERS,
        "sample_weight": None,
        "calendar_features": {"month": "1–12", "weekday": "0 (Monday)–6 (Sunday)"},
        "categorical_features": columns,
        "excluded_from_inputs": ["row_id", *EXCLUDED_TEXT, protocol["target"]],
        "encoder": {
            "fit_split": "train",
            "handle_unknown": "ignore",
            "drop": None,
            "sparse_output": True,
            "min_frequency": None,
            "max_categories": None,
            "missing_inputs": ["empty", "whitespace only", "-"],
            "missing_category": MISSING,
            "nonmissing_value_prefix": VALUE_PREFIX,
            "synthetic_checks": encoder_checks,
        },
        "primary_metric": "RMSE",
        "minimum_relative_rmse_reduction": MIN_IMPROVEMENT,
        "decision_rule": "tree_rmse <= 0.99 * baseline_rmse before rounding; baseline_rmse must be positive",
    })
    log(output_dir, f"[1/4] config.json, requirements-lock.txt | Python {python_version} | "
        f"synthetic encoder checks passed: {json.dumps(encoder_checks)}")


def load_rows(split_ids):
    wanted = set(split_ids["train"]) | set(split_ids["validation"])
    with DATA.open(encoding="utf-8", newline="") as stream:
        rows_by_id = {}
        for row in csv.DictReader(stream):
            row_id = int(row["row_id"])
            if row_id in wanted:
                rows_by_id[row_id] = row
    return {name: [rows_by_id[row_id] for row_id in ids] for name, ids in split_ids.items()}


def model_inputs(rows, columns, target_column):
    import numpy as np

    dates = [datetime.strptime(row[DATE], "%d.%m.%Y").date() for row in rows]
    calendar = np.array([(date.month, date.weekday()) for date in dates])
    categories = np.array([[categorical_value(row[column]) for column in columns] for row in rows], dtype=object)
    target = np.array([float(row[target_column]) for row in rows])
    return calendar, categories, target, len(set(dates))


def validation_metrics(actual, predictions):
    import numpy as np

    metrics = {"validation_count": len(actual), "units": "percentage points", "models": {}, "groups": {}}
    errors = {}
    for name, predicted in predictions.items():
        if predicted.shape != actual.shape or not np.isfinite(predicted).all():
            raise ValueError(f"Incomplete or non-finite validation predictions: {name}")
        absolute_error = np.abs(predicted - actual)
        errors[name] = absolute_error
        metrics["models"][name] = {
            "rmse": float(np.sqrt(np.mean(absolute_error ** 2))),
            "mae": float(absolute_error.mean()),
        }
    for group, mask in {"zero": actual == 0, "positive": actual > 0}.items():
        count = int(mask.sum())
        metrics["groups"][group] = {
            "count": count,
            "mae": {name: float(error[mask].mean()) if count else None for name, error in errors.items()},
        }
        if not count:
            metrics["groups"][group]["note"] = "нет наблюдений"
    baseline_rmse = metrics["models"]["baseline"]["rmse"]
    tree_rmse = metrics["models"]["tree"]["rmse"]
    if not all(math.isfinite(value) for model in metrics["models"].values() for value in model.values()):
        raise ValueError("Non-finite validation metrics")
    upper_bound = (1.0 - MIN_IMPROVEMENT) * baseline_rmse if baseline_rmse > 0 else None
    supported = tree_rmse <= upper_bound if upper_bound is not None else None
    metrics["decision"] = {
        "minimum_relative_rmse_reduction": MIN_IMPROVEMENT,
        "tree_rmse_upper_bound": upper_bound,
        "relative_rmse_reduction": 1.0 - tree_rmse / baseline_rmse if baseline_rmse > 0 else None,
        "supported": supported,
        "status": {True: "supported", False: "not_supported", None: "open"}[supported],
    }
    if baseline_rmse == 0:
        metrics["decision"]["reason"] = "zero baseline RMSE"
    return metrics, errors


def plot_dashboard(path, actual, errors):
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    styles = {"baseline": ("Постоянный прогноз", "#176187", "-"),
              "tree": ("Дерево регрессии", "#ae4e21", "--")}
    for ax, title, mask in zip(axes, ("wCTR = 0", "wCTR > 0"), (actual == 0, actual > 0), strict=True):
        count = int(mask.sum())
        ax.set_title(f"{title}  ·  n = {count:,}".replace(",", "\u202f"), loc="left", fontweight="bold")
        ax.set_xlabel("Абсолютная ошибка, процентные пункты")
        ax.set_ylim(0, 1.045)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        if not count:
            ax.text(0.5, 0.5, "нет наблюдений", ha="center", transform=ax.transAxes)
            continue
        largest = max(float(error[mask].max()) for error in errors.values())
        right = largest * 1.03 if largest else 1.0
        ax.set_xlim(0, right)
        for name, error in errors.items():
            values, frequencies = np.unique(error[mask], return_counts=True)
            fractions = np.cumsum(frequencies) / count
            label, color, linestyle = styles[name]
            ax.step(np.r_[0, values, right], np.r_[0, fractions, 1], where="post",
                    label=label, color=color, linestyle=linestyle, linewidth=2)
        ax.legend(loc="lower right", framealpha=0.95)
    axes[0].set_ylabel("Доля строк с ошибкой не выше указанной")
    fig.suptitle("Абсолютная ошибка прогнозов wCTR на проверочной выборке", fontweight="bold")
    path.parent.mkdir()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def experiment(output_dir, settings, ready, checked):
    try:
        import numpy as np
        from scipy.sparse import hstack
        from sklearn.tree import DecisionTreeRegressor

        protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        columns = [name for name in protocol["features"] if name not in (DATE, *EXCLUDED_TEXT)]
        split_ids = {name: protocol["split"]["row_ids"][name] for name in ROW_COUNTS}
        if {name: len(ids) for name, ids in split_ids.items()} != ROW_COUNTS:
            raise ValueError("Unexpected train or validation size in the protocol")
        record_config(output_dir, settings, protocol, columns, check_encoder())
        ready.send(True)
        ready.close()
        checked.wait()

        rows = load_rows(split_ids)
        train_days, train_cats, train_y, train_date_count = model_inputs(rows["train"], columns, protocol["target"])
        valid_days, valid_cats, valid_y, valid_date_count = model_inputs(rows["validation"], columns, protocol["target"])
        log(output_dir, f"Distinct dates | train={train_date_count} | validation={valid_date_count}")
        encoder = fit_encoder(train_cats)
        train_x = hstack((train_days, encoder.transform(train_cats)), format="csr")
        valid_x = hstack((valid_days, encoder.transform(valid_cats)), format="csr")
        train_mean = float(np.mean(train_y))
        tree = DecisionTreeRegressor(**TREE_PARAMETERS).fit(train_x, train_y)
        predictions = {"baseline": np.full(len(valid_y), train_mean), "tree": tree.predict(valid_x)}
        metrics, errors = validation_metrics(valid_y, predictions)
        metrics["training_mean"] = train_mean
        metrics["tree_depth"] = int(tree.get_depth())
        metrics["tree_leaves"] = int(tree.get_n_leaves())

        with (output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["row_id", "actual_wctr_pct", "baseline_prediction_wctr_pct", "tree_prediction_wctr_pct"])
            writer.writerows(zip(split_ids["validation"], valid_y, *predictions.values(), strict=True))
        write_json(output_dir / "metrics.json", metrics)
        log(output_dir, f"[3/4] predictions.csv ({len(valid_y)} validation rows), metrics.json | "
            f"RMSE baseline={metrics['models']['baseline']['rmse']!r}, tree={metrics['models']['tree']['rmse']!r} | "
            f"threshold decision={metrics['decision']['status']}")
        plot_dashboard(output_dir / "plots/dashboard.png", valid_y, errors)
        log(output_dir, "[4/4] plots/dashboard.png | validation absolute-error ECDFs")
    except Exception:
        log(output_dir, traceback.format_exc().rstrip())
        raise SystemExit(1) from None


def remaining_time(deadline):
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("Wall-clock limit exhausted")
    return remaining


def run_checker(output_dir, deadline):
    try:
        result = subprocess.run(
            CHECKER_COMMAND, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=remaining_time(deadline), check=False,
        )
    except subprocess.TimeoutExpired as exc:
        if exc.output:
            log(output_dir, exc.output.decode("utf-8", errors="replace").rstrip())
        log(output_dir, "[2/4] check_data.py terminated at the wall-clock limit")
        raise
    log(output_dir, f"[2/4] check_data.py exit_code={result.returncode}\n"
        + result.stdout.decode("utf-8", errors="replace").rstrip())
    if result.returncode:
        raise RuntimeError(f"Data checker failed with exit code {result.returncode}")


def main():
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=600)
    args = parser.parse_args()
    if not 0 < args.timeout_seconds <= 600:
        parser.error("--timeout-seconds must be between 1 and 600")
    output_dir = args.output_dir.resolve()
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"output directory already exists: {output_dir}")

    settings = {"command": subprocess.list2cmdline(sys.orig_argv),
                "argv": sys.orig_argv, "wall_clock_limit_seconds": args.timeout_seconds}
    log(output_dir, f"START command={settings['command']} | wall_clock_limit_seconds={args.timeout_seconds}")
    deadline = started + args.timeout_seconds
    context = mp.get_context("spawn")
    ready, ready_sender = context.Pipe(duplex=False)
    checked = context.Event()
    worker = context.Process(target=experiment, args=(output_dir, settings, ready_sender, checked))
    status = "failed"
    exit_code = 1
    try:
        worker.start()
        ready_sender.close()
        active = wait([ready, worker.sentinel], timeout=remaining_time(deadline))
        if not active:
            raise TimeoutError("Wall-clock limit exhausted during configuration and encoder checks")
        if ready not in active:
            raise RuntimeError("Worker exited before completing configuration and encoder checks")
        ready.recv()
        run_checker(output_dir, deadline)
        checked.set()
        worker.join(remaining_time(deadline))
        if worker.is_alive() or monotonic() >= deadline:
            raise TimeoutError("Wall-clock limit exhausted during model evaluation or output generation")
        if worker.exitcode != 0:
            raise RuntimeError(f"Experiment worker exited with code {worker.exitcode}. See traceback above.")
        status = "succeeded"
        exit_code = 0
    except (TimeoutError, subprocess.TimeoutExpired) as exc:
        log(output_dir, f"TIMEOUT {exc}")
        status = "timed_out"
        exit_code = 124
    except Exception as exc:
        log(output_dir, f"FAILED {type(exc).__name__}: {exc}")
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()
        ready.close()
        ready_sender.close()
        log(output_dir, f"FINISH status={status} exit_code={exit_code} elapsed_seconds={monotonic() - started:.3f}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
