import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config.yaml"
OUTPUT_DIR = REPO_ROOT / "outputs"
STAGES = ["baseline", "tuned"]
KEY_COLUMNS = ["task", "model", "stage", "cv"]
TAIL_COLUMNS = ["fit_seconds", "params"]


def _load_config():
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def _flatten(metrics, prefix=""):
    flat = {}
    for key, value in metrics.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{name}_"))
        elif hasattr(value, "item"):
            flat[name] = value.item()
        else:
            flat[name] = value
    return flat


def _clean_number(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def results_path(task, output_dir=None):
    folder = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    return folder / f"results_{task}.csv"


def log_result(task, model, stage, metrics, *, params=None, fit_seconds=None, cv="", output_dir=None, config=None):
    if config is None:
        config = _load_config()
    if task not in config["tasks"]:
        raise ValueError(f"Unknown task: {task}")
    models = config["tasks"][task]["models"]
    if model not in models:
        raise ValueError(f"{model} is not listed in config.yaml for {task}")
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("metrics must be a non-empty dictionary")

    flat_metrics = {name: _clean_number(value) for name, value in _flatten(metrics).items()}
    overlap = set(flat_metrics) & set(KEY_COLUMNS + TAIL_COLUMNS)
    if overlap:
        raise ValueError(f"metric names clash with reserved columns: {sorted(overlap)}")

    row = {"task": task, "model": model, "stage": stage, "cv": cv}
    row.update(flat_metrics)
    row["fit_seconds"] = None if fit_seconds is None else round(float(fit_seconds), 3)
    row["params"] = json.dumps(params or {}, sort_keys=True, default=str)

    path = results_path(task, output_dir)
    rows = []
    if path.exists():
        existing = pd.read_csv(path, keep_default_na=False, na_values=[""])
        kept = existing[~((existing["model"] == model) & (existing["stage"] == stage))]
        rows = kept.to_dict("records")
    rows.append(row)
    table = pd.DataFrame(rows)

    metric_columns = [c for c in table.columns if c not in KEY_COLUMNS + TAIL_COLUMNS]
    table = table[KEY_COLUMNS + metric_columns + TAIL_COLUMNS]
    table["_model_order"] = table["model"].map({name: i for i, name in enumerate(models)})
    table["_stage_order"] = table["stage"].map({name: i for i, name in enumerate(STAGES)})
    table = table.sort_values(["_model_order", "_stage_order"]).drop(columns=["_model_order", "_stage_order"])

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temp_path = Path(temp_dir) / path.name
        table.to_csv(temp_path, index=False)
        temp_path.replace(path)
    return path
