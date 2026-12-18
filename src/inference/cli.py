"""Command-line interface for the whole project.

Every subcommand here maps to a requirement in the project PDF: view the data,
train, tune, evaluate, run the clustering, and predict one booking.

Run from the repository root:

    python main.py analyze
    python main.py train --task regression
    python main.py tune --task clustering
    python main.py evaluate --task all
    python main.py audit
    python main.py final-test
    python main.py cluster
    python main.py predict --task segment --template
    python main.py app

main.py is a thin wrapper around this module, so the same commands work as
`python -m src.inference.cli ...` if main.py is being edited by someone else.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference import predict as scoring

OUTPUTS = REPO_ROOT / "outputs"
CLUSTERING_REPORT_SCRIPT = "src/evaluation/compare_clustering.py"
CLUSTERING_SEARCH_SCRIPTS = [
    "src/clustering/baseline.py",
    "src/clustering/hierarchical.py",
    "src/clustering/gmm.py",
    "src/clustering/kmeans_sample_check.py",
]
CLUSTERING_SUMMARY_SCRIPTS = [
    "src/clustering/compare.py",
    CLUSTERING_REPORT_SCRIPT,
    "src/clustering/clusters_profile.py",
    "src/clustering/pca_clusters.py",
]
CLUSTERING_RESULTS_SCRIPT = "src/clustering/compare.py"
SEGMENTER_SCRIPT = "src/clustering/artifacts.py"
SEGMENTER_ARTIFACT = REPO_ROOT / "artifacts" / "kmeans.joblib"
NEEDS_SEGMENTER = {"src/clustering/clusters_profile.py", "src/clustering/pca_clusters.py"}
CLASSIFICATION_BASELINE_SCRIPT = "src/classification/baseline.py"
FIT_ARTIFACTS_SCRIPT = "src/inference/fit_artifacts.py"
SCRIPTS = {
    "data": ["src/data/load_data.py", "src/data/inspect_data.py", "src/data/clean_data.py",
             "src/data/features.py", "src/preprocessing/split.py", "src/preprocessing/outliers.py",
             "src/data/eda.py"],
    "regression": ["src/regression/baseline.py", "src/regression/train.py"],
    "classification": [CLASSIFICATION_BASELINE_SCRIPT, "src/classification/train.py"],
    "clustering": CLUSTERING_SEARCH_SCRIPTS + CLUSTERING_SUMMARY_SCRIPTS,
}
TUNE_SCRIPTS = {
    "regression": ["src/regression/tune.py"],
    "classification": ["src/classification/tune.py"],
    "clustering": CLUSTERING_SEARCH_SCRIPTS,
}
COMPARISON_TABLES = {
    "clustering": ["clustering_kmeans_search.csv", "clustering_hierarchical_search.csv",
                   "clustering_gmm_search.csv", "results_clustering.csv",
                   "comparison_clustering.csv", "clusters_profile.csv"],
    "regression": ["results_regression.csv", "comparison_regression.csv"],
    "classification": ["results_classification.csv", "comparison_classification.csv"],
    "final": ["comparison_dimred.csv", "final_test_results.csv", "split_gap.csv"],
}
AUDIT_SCRIPT = "src/preprocessing/audit.py"
FINAL_TEST_SCRIPT = "src/evaluation/final_test.py"
STALE_TEST_NOTE = ("\nThe artifacts were refitted, so outputs/final_test_results.csv now belongs to the previous build.\n"
                   "If these artifacts are the ones to keep, run once: python src/evaluation/final_test.py --new-artifacts")


def run_scripts(paths: list) -> int:
    for relative in paths:
        if not (REPO_ROOT / relative).exists():
            print(f"\n=== {relative} is not in this checkout yet ===")
            continue
        if relative in NEEDS_SEGMENTER and not SEGMENTER_ARTIFACT.exists():
            print("\nartifacts/kmeans.joblib is missing (a fresh ZIP has no fitted models), so it is fitted first.")
            code = run_scripts([SEGMENTER_SCRIPT])
            if code:
                return code
        print(f"\n=== python {relative} ===", flush=True)
        completed = subprocess.run([sys.executable, str(REPO_ROOT / relative)], cwd=REPO_ROOT)
        if completed.returncode != 0:
            print(f"stopped: {relative} exited with {completed.returncode}")
            return completed.returncode
    return 0


def command_analyze(args) -> int:
    features = REPO_ROOT / "data" / "H2_features.csv"
    if not features.exists():
        print("data/H2_features.csv is missing. Run: python main.py train --task data")
        return 1
    frame = pd.read_csv(features)
    print("City Hotel (H2) after cleaning and feature engineering")
    print(f"  rows: {len(frame):,}")
    print(f"  columns: {frame.shape[1]}")
    print(f"  cancellation rate: {frame['IsCanceled'].mean():.3f}")
    print(f"  mean ADR: {frame['ADR'].mean():.2f}   median: {frame['ADR'].median():.2f}")
    print(f"  mean lead time: {frame['LeadTime'].mean():.1f} days")
    print(f"  market segments: {frame['MarketSegment'].nunique()}")
    figures = sorted(path.name for path in (OUTPUTS / "figures").glob("*.png"))
    print(f"  figures in outputs/figures: {', '.join(figures) if figures else 'none yet'}")
    return 0


def command_train(args) -> int:
    if args.task == "all":
        code = run_scripts([
            *SCRIPTS["data"],
            "src/regression/baseline.py",
            CLASSIFICATION_BASELINE_SCRIPT,
            *SCRIPTS["clustering"],
            FIT_ARTIFACTS_SCRIPT,
        ])
        if code == 0:
            print(STALE_TEST_NOTE)
        return code

    code = run_scripts(SCRIPTS[args.task])
    if code == 0 and args.task != "data":
        print("\nTo build the full prediction bundle, run `python main.py fit-artifacts`.")
    return code


def command_tune(args) -> int:
    return run_scripts(TUNE_SCRIPTS[args.task])


def command_evaluate(args) -> int:
    tasks = COMPARISON_TABLES.keys() if args.task == "all" else [args.task]
    missing = []
    for task in tasks:
        for name in COMPARISON_TABLES[task]:
            path = OUTPUTS / name
            print(f"\n=== outputs/{name} ===")
            if not path.exists():
                missing.append(name)
                print("not in the repository yet")
                continue
            print(pd.read_csv(path).to_string(index=False))
    tuning = OUTPUTS / "tuning"
    if tuning.exists():
        for path in sorted(tuning.glob("*.json")):
            print(f"\n=== outputs/tuning/{path.name} ===")
            payload = json.loads(path.read_text(encoding="utf-8"))
            print(f"best score: {payload.get('best_score_')}")
            print(f"best params: {payload.get('best_params_')}")
    if missing:
        print("\nmissing tables: " + ", ".join(missing))
    return 0

def command_compare(args) -> int:
    tasks = ["regression", "classification", "clustering"] if args.task == "all" else [args.task]
    if "clustering" in tasks:
        code = run_scripts([CLUSTERING_RESULTS_SCRIPT, CLUSTERING_REPORT_SCRIPT])
        if code:
            return code
    if any(task in ("regression", "classification") for task in tasks):
        code = run_scripts(["src/evaluation/compare_supervised.py"])
        if code:
            return code
    for task in tasks:
        path = OUTPUTS / f"comparison_{task}.csv"
        print(f"\n=== outputs/{path.name} ===")
        print(pd.read_csv(path).to_string(index=False) if path.exists() else "not in the repository yet")
    return 0


def command_cluster(args) -> int:
    if args.refresh:
        code = run_scripts(CLUSTERING_SUMMARY_SCRIPTS)
        if code:
            return code
    profile = scoring.segment_profile()
    print("\nDeployed segmentation: K-Means, k = 5, fitted on all training rows")
    print(profile[["bookings", "share_pct", "mean_LeadTime", "mean_TotalNights",
                   "mean_TotalGuests", "mean_ADR", "dominant_segment"]].to_string())
    print("\nfigures: outputs/figures/clusters_pca.png, outputs/figures/clusters_elbow.png,"
          " outputs/figures/clusters_dendrogram.png")
    print("comparison table: outputs/comparison_clustering.csv")
    print("shared results table: outputs/results_clustering.csv")
    if args.predict:
        print()
        return _predict("segment", args)
    return 0


def _load_booking(args) -> dict:
    if args.template:
        print(json.dumps(scoring.default_booking(), indent=2))
        raise SystemExit(0)
    if args.input:
        path = Path(args.input)
        if not path.is_absolute():
            path = REPO_ROOT / path
        if not path.exists():
            print(f"no such file: {args.input}")
            raise SystemExit(1)
        return json.loads(path.read_text(encoding="utf-8"))
    booking = scoring.default_booking()
    overrides = {
        "LeadTime": args.lead_time,
        "StaysInWeekendNights": args.weekend_nights,
        "StaysInWeekNights": args.week_nights,
        "Adults": args.adults,
        "Children": args.children,
        "Babies": args.babies,
        "MarketSegment": args.market_segment,
        "DistributionChannel": args.channel,
        "ArrivalDate": args.arrival_date,
        "Meal": args.meal,
        "CustomerType": args.customer_type,
        "CountryGroup": args.country_group,
        "IsRepeatedGuest": args.repeated_guest,
    }
    booking.update({key: value for key, value in overrides.items() if value is not None})
    return booking


def _predict(task: str, args) -> int:
    try:
        booking = _load_booking(args)
        if task == "regression":
            result = scoring.predict_adr(booking)
            print(f"predicted ADR: {result['adr']:.2f} per night")
            if result.get("clipped_inputs"):
                print(f"  clipped at the training caps: {', '.join(result['clipped_inputs'])}")
            if result["mae"] is not None:
                print(f"  model: {result['model']}, cross-validated MAE {result['mae']:.2f},"
                      f" RMSE {result['rmse']:.2f}, R2 {result['r2']:.3f}")
        elif task == "classification":
            result = scoring.predict_cancel(booking)
            verdict = "likely to cancel" if result["will_cancel"] else "likely to keep the booking"
            print(f"cancellation probability: {result['probability']:.4f} at threshold {result['threshold']}")
            print(f"  prediction: {verdict}")
            if result["f1"] is not None:
                print(f"  model: {result['model']}, cross-validated F1 {result['f1']:.3f},"
                      f" ROC-AUC {result['roc_auc']:.3f}")
        else:
            result = scoring.predict_segment(booking, adr=getattr(args, "adr", None))
            print(f"segment: cluster {result['cluster']}, {result['segment']}")
            print(f"  ADR used: {result['adr_used']:.2f} ({result['adr_source']})")
            print(f"  {result['bookings']:,} bookings, {result['share_pct']:.1f}% of the training data")
            print(f"  means: lead time {result['mean_lead_time']:.1f}, nights {result['mean_nights']:.2f},"
                  f" guests {result['mean_guests']:.2f}, ADR {result['mean_adr']:.2f}")
            print(f"  segments: {result['segment_mix']}")
            print(f"  {result['description']}")
        return 0
    except scoring.BookingError as error:
        print(str(error), file=sys.stderr)
        return 2


def command_predict(args) -> int:
    if args.task == "all":
        for task in ("regression", "classification", "segment"):
            code = _predict(task, args)
            if code:
                return code
            print()
        return 0
    return _predict(args.task, args)


def command_fit_artifacts(args) -> int:
    code = run_scripts([FIT_ARTIFACTS_SCRIPT])
    if code == 0:
        print(STALE_TEST_NOTE)
    return code


def command_audit(args) -> int:
    return run_scripts([AUDIT_SCRIPT])


def command_final_test(args) -> int:
    command = [sys.executable, str(REPO_ROOT / FINAL_TEST_SCRIPT)]
    if args.new_artifacts:
        command.append("--new-artifacts")
    print(f"\n=== python {FINAL_TEST_SCRIPT}{' --new-artifacts' if args.new_artifacts else ''} ===", flush=True)
    return subprocess.run(command, cwd=REPO_ROOT).returncode


def command_app(args) -> int:
    app = REPO_ROOT / "src" / "app" / "app.py"
    if not app.exists():
        print("src/app/app.py is not in this checkout yet.")
        return 1
    command = [sys.executable, "-m", "streamlit", "run", str(app)]
    print(" ".join(command))
    return subprocess.run(command, cwd=REPO_ROOT).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="City Hotel booking project: regression, classification, clustering and inference.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="show dataset information and analysis results")
    analyze.set_defaults(func=command_analyze)

    train = subparsers.add_parser("train", help="run training and build prediction artifacts when using all")
    train.add_argument("--task", default="all", choices=["all", "data", "regression", "classification", "clustering"])
    train.set_defaults(func=command_train)

    tune = subparsers.add_parser("tune", help="run a task's hyperparameter search scripts")
    tune.add_argument("--task", default="clustering", choices=["regression", "classification", "clustering"])
    tune.set_defaults(func=command_tune)

    evaluate = subparsers.add_parser("evaluate", help="print the comparison tables")
    evaluate.add_argument("--task", default="all", choices=["all", "regression", "classification", "clustering", "final"])
    evaluate.set_defaults(func=command_evaluate)
    compare = subparsers.add_parser("compare", help="rebuild and print the baseline versus tuned tables")
    compare.add_argument("--task", default="all", choices=["all", "regression", "classification", "clustering"])
    compare.set_defaults(func=command_compare)
    cluster = subparsers.add_parser("cluster", help="show the deployed segmentation")
    cluster.add_argument("--refresh", action="store_true", help="re-run the clustering scripts first")
    cluster.add_argument("--predict", action="store_true", help="score one booking into a segment")
    _add_booking_flags(cluster)
    cluster.set_defaults(func=command_cluster)

    predict = subparsers.add_parser("predict", help="score one booking")
    predict.add_argument("--task", default="all", choices=["all", "regression", "classification", "segment"])
    predict.add_argument("--adr", type=float, default=None, help="use this ADR for the segment instead of predicting it")
    _add_booking_flags(predict)
    predict.set_defaults(func=command_predict)

    fit = subparsers.add_parser("fit-artifacts", help="fit and save the inference artifacts")
    fit.set_defaults(func=command_fit_artifacts)

    audit = subparsers.add_parser("audit", help="run the leakage audit and its hard checks")
    audit.set_defaults(func=command_audit)

    final = subparsers.add_parser("final-test", help="show the one-time test result of the deployed artifacts")
    final.add_argument("--new-artifacts", action="store_true",
                       help="score again only because the artifacts were refitted on purpose")
    final.set_defaults(func=command_final_test)

    app = subparsers.add_parser("app", help="start the web interface")
    app.set_defaults(func=command_app)

    return parser


def _add_booking_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--template", action="store_true", help="print one booking as JSON and exit")
    parser.add_argument("--input", help="path to a JSON file holding one booking")
    parser.add_argument("--lead-time", type=int, help="days between booking and arrival")
    parser.add_argument("--arrival-date", help="arrival date, 2016-08-14")
    parser.add_argument("--weekend-nights", type=int)
    parser.add_argument("--week-nights", type=int)
    parser.add_argument("--adults", type=int)
    parser.add_argument("--children", type=int)
    parser.add_argument("--babies", type=int)
    parser.add_argument("--meal", help=", ".join(scoring.MEALS))
    parser.add_argument("--market-segment", help=", ".join(scoring.MARKET_SEGMENTS))
    parser.add_argument("--channel", help=", ".join(scoring.DISTRIBUTION_CHANNELS))
    parser.add_argument("--customer-type", help=", ".join(scoring.CUSTOMER_TYPES))
    parser.add_argument("--country-group", help=", ".join(scoring.COUNTRY_GROUPS))
    parser.add_argument("--repeated-guest", type=int, choices=[0, 1])


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
