"""Main entry point for the Kepler Exoplanet Detection pipeline."""

import sys
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Kepler Exoplanet Detection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  preprocess    Download and preprocess light curves into views
  split         Create stratified train/val/test splits
  augment       Augment training data to balance classes
  train         Train the Random Forest classifier
  run-all       Run the full pipeline

Examples:
  python -m keppler_exo preprocess --limit 100
  python -m keppler_exo split
  python -m keppler_exo augment
  python -m keppler_exo train --tune
  python -m keppler_exo train --reuse-features
  python -m keppler_exo run-all
"""
    )
    parser.add_argument("command", choices=[
        "preprocess", "split", "augment", "train", "run-all"
    ], help="Command to run")
    parser.add_argument("--limit", type=int, help="Limit number of samples (for testing)")
    parser.add_argument("--tune", action="store_true", help="Run hyperparameter tuning")
    parser.add_argument("--reuse-features", action="store_true",
                        help="Train from cached feature parquet files without re-extracting")
    parser.add_argument("--include-catalog-features", action="store_true",
                        help="Include catalog predictors (may leak target information)")
    parser.add_argument("--threshold-mode", choices=["f1", "recall90"], default="f1",
                        help="Threshold selection mode for training")
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download")

    args = parser.parse_args()

    if args.command == "preprocess":
        from keppler_exo.scripts.preprocess import main as preprocess_main
        sys.argv = ["preprocess"] + (["--max-shards", str(args.limit)] if args.limit else []) + \
                    (["--download"] if not args.skip_download else [])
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
        sys.argv = ["train"] + (["--tune"] if args.tune else []) + \
                    (["--reuse-features"] if args.reuse_features else []) + \
                    (["--include-catalog-features"] if args.include_catalog_features else []) + \
                    ["--threshold-mode", args.threshold_mode]
        train_main()

    elif args.command == "run-all":
        run_all(args)


def run_all(args):
    """Run the full pipeline."""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).parent.parent

    cmd = ["python", "-m", "keppler_exo.scripts.preprocess"]
    if args.limit:
        cmd += ["--max-shards", str(args.limit)]
    if not args.skip_download:
        cmd += ["--download"]
    print(f"\n{'='*60}")
    print("Running: Preprocessing")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=root)
    if result.returncode != 0:
        print(f"\nPreprocessing failed with exit code {result.returncode}")
        sys.exit(result.returncode)

    cmd = ["python", "-m", "keppler_exo.scripts.split"]
    print(f"\n{'='*60}")
    print("Running: Splitting")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=root)
    if result.returncode != 0:
        print(f"\nSplitting failed with exit code {result.returncode}")
        sys.exit(result.returncode)

    cmd = ["python", "-m", "keppler_exo.scripts.augment"]
    print(f"\n{'='*60}")
    print("Running: Augmentation")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=root)
    if result.returncode != 0:
        print(f"\nAugmentation failed with exit code {result.returncode}")
        sys.exit(result.returncode)

    cmd = ["python", "-m", "keppler_exo.scripts.train"]
    if args.tune:
        cmd += ["--tune"]
    if args.include_catalog_features:
        cmd += ["--include-catalog-features"]
    cmd += ["--threshold-mode", args.threshold_mode]
    print(f"\n{'='*60}")
    print("Running: Training")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=root)
    if result.returncode != 0:
        print(f"\nTraining failed with exit code {result.returncode}")
        sys.exit(result.returncode)

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
