import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUTPUTS = REPO_ROOT / "outputs"

# The metrics each task records, in the order the tables show them.
METRICS = {
    "regression": ["mae", "rmse", "r2"],
    "classification": ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"],
}


def configured_models(task):
    """The models the pipeline runs, in the order config.yaml lists them.

    `outputs/results_<task>.csv` keeps every row ever recorded, including models that are no
    longer part of the pipeline; the comparison table features only the configured models.
    """
    config = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    return list(config["tasks"][task]["models"])


def compare(task):
    """One row per model: baseline, tuned, and the difference for every metric."""
    table = pd.read_csv(OUTPUTS / f"results_{task}.csv")
    table = table[table["model"].isin(configured_models(task))]
    rows = []
    for model, group in table.groupby("model", sort=False):
        stages = group.set_index("stage")
        if not {"baseline", "tuned"} <= set(stages.index):
            continue
        row = {"model": model}
        for metric in METRICS[task]:
            base = float(stages.loc["baseline", metric])
            tuned = float(stages.loc["tuned", metric])
            row[f"{metric}_baseline"] = round(base, 4)
            row[f"{metric}_tuned"] = round(tuned, 4)
            row[f"{metric}_delta"] = round(tuned - base, 4)
        rows.append(row)
    return pd.DataFrame(rows)


def write_markdown(frame, path):
    header = "| " + " | ".join(frame.columns) + " |"
    divider = "|" + "---|" * len(frame.columns)
    lines = [header, divider]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in frame.columns) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    for task in METRICS:
        frame = compare(task)
        if frame.empty:
            print(f"{task}: no model has both a baseline and a tuned row yet")
            continue
        out = OUTPUTS / f"comparison_{task}.csv"
        markdown = OUTPUTS / f"comparison_{task}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, index=False)
        write_markdown(frame, markdown)
        print(f"\n=== comparison_{task} ===")
        print(frame.to_string(index=False))
        print("saved:", out)
        print("saved:", markdown)


if __name__ == "__main__":
    main()