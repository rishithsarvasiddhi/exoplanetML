"""Main entry point for the Kepler Exoplanet Detection pipeline."""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Kepler Exoplanet Detection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Commands:
  preprocess    Download and preprocess light curves into views
  split         Create stratified train/val/test splits
  augment       Augment training data to balance classes
  train         Train the Random Forest classifier
  evaluate      Evaluate a saved model and generate reports/plots
  run-all       Run the full pipeline

Examples:
  python -m keppler_exo preprocess --limit 100
  python -m keppler_exo split
  python -m keppler_exo augment
  python -m keppler_exo train --reuse-features
  python -m keppler_exo evaluate --reuse-features
  python -m keppler_exo run-all
""",
    )
    parser.add_argument(
        "command",
        choices=["preprocess", "split", "augment", "train", "evaluate", "compare-period-feature", "run-all"],
        help="Command to run",
    )
    parser.add_argument("--limit", type=int, help="Limit number of samples (for testing)")
    parser.add_argument("--tune", action="store_true", help="Run hyperparameter tuning")
    parser.add_argument(
        "--reuse-features", action="store_true",
        help="Use cached feature parquet files instead of extracting features",
    )
    parser.add_argument(
        "--include-catalog-features", action="store_true",
        help="Include catalog predictors (may leak target information)",
    )
    parser.add_argument(
        "--include-period-feature", action="store_true",
        help="Add tce_period as the only direct catalog predictor",
    )
    parser.add_argument(
        "--threshold-mode", choices=["f1", "recall90"], default="f1",
        help="Threshold selection mode for training",
    )
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download")
    parser.add_argument("--model", type=Path, default=Path("outputs/exoplanet_rf.joblib"))
    parser.add_argument("--features-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--views", type=Path, default=Path("outputs/kepler_views.npz"))
    parser.add_argument("--split", type=Path, default=Path("outputs/kepler_split.npz"))
    parser.add_argument("--meta", type=Path, default=Path("outputs/kepler_meta.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))

    args = parser.parse_args()

    if args.command == "preprocess":
        from keppler_exo.scripts.preprocess import main as preprocess_main
        sys.argv = ["preprocess"] + (
            ["--max-shards", str(args.limit)] if args.limit else []
        ) + (["--download"] if not args.skip_download else [])
        preprocess_main()

    elif args.command == "split":
        from keppler_exo.scripts.split import main as split_main
        sys.argv = ["split"]
        split_main()

    elif args.command == "augment":
        from keppler_exo.scripts.augment import main as augment_main
        sys.argv = ["augment"]
        augment_main()

    elif args.command == "train":
        from keppler_exo.scripts.train import main as train_main
        sys.argv = ["train"] + (["--tune"] if args.tune else []) + (
            ["--reuse-features"] if args.reuse_features else []
        ) + (
            ["--include-catalog-features"] if args.include_catalog_features else []
        ) + (
            ["--include-period-feature"] if args.include_period_feature else []
        ) + ["--threshold-mode", args.threshold_mode]
        train_main()

    elif args.command == "evaluate":
        from keppler_exo.scripts.evaluate import main as evaluate_main
        sys.argv = ["evaluate"] + (
            ["--model", str(args.model),
             "--features-dir", str(args.features_dir),
             "--views", str(args.views),
             "--split", str(args.split),
             "--meta", str(args.meta),
             "--output-dir", str(args.output_dir)]
        ) + (["--reuse-features"] if args.reuse_features else [])
        evaluate_main()

    elif args.command == "compare-period-feature":
        from keppler_exo.scripts.compare_period_feature import main as compare_main
        sys.argv = ["compare-period-feature",
                    "--features-dir", str(args.features_dir),
                    "--views", str(args.views),
                    "--split", str(args.split),
                    "--output-dir", "outputs/period_feature_comparison"]
        compare_main()

    elif args.command == "run-all":
        run_all(args)


def run_all(args):
    """Run the full pipeline."""
    import subprocess

    root = Path(__file__).parent.parent
    commands = [
        ("Preprocessing", ["python", "-m", "keppler_exo.scripts.preprocess"]
         + (["--max-shards", str(args.limit)] if args.limit else [])
         + (["--download"] if not args.skip_download else [])),
        ("Splitting", ["python", "-m", "keppler_exo.scripts.split"]),
        ("Augmentation", ["python", "-m", "keppler_exo.scripts.augment"]),
        ("Training", ["python", "-m", "keppler_exo.scripts.train"]
         + (["--tune"] if args.tune else [])
         + (["--include-catalog-features"] if args.include_catalog_features else [])
         + (["--include-period-feature"] if args.include_period_feature else [])
         + ["--threshold-mode", args.threshold_mode]),
    ]
    for label, command in commands:
        print(f"\n{'=' * 60}\nRunning: {label}\n{'=' * 60}")
        result = subprocess.run(command, cwd=root, check=False)
        if result.returncode:
            print(f"\n{label} failed with exit code {result.returncode}")
            sys.exit(result.returncode)
    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
