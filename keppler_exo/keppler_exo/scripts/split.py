"""Script to create train/val/test splits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from keppler_exo.splitting import create_splits, save_splits, print_split_summary
from keppler_exo.configs import get_settings


def main():
    parser = argparse.ArgumentParser(description="Create train/val/test splits")
    parser.add_argument("--views", type=Path, default="outputs/kepler_views.npz", help="Views NPZ file")
    parser.add_argument("--output", type=Path, default="outputs/kepler_split.npz", help="Output split NPZ")
    parser.add_argument("--meta-output", type=Path, default="outputs/kepler_meta.parquet", help="Output metadata parquet")
    parser.add_argument("--outer-splits", type=int, default=7, help="Outer CV splits")
    parser.add_argument("--inner-splits", type=int, default=6, help="Inner CV splits")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    settings = get_settings()

    print("Loading views...")
    d = np.load(args.views)
    G, L, O, E = d["global_view"], d["local_view"], d["odd_view"], d["even_view"]
    Y3, K, N = d["label"], d["kepid"], d["tce_num"]

    # Binary labels: planet (PC=0) vs non-planet (AFP=1, NTP=2)
    y = (Y3 == 0).astype(int)

    print(f"Loaded {len(y)} TCEs from {len(np.unique(K))} stars")
    print(f"Planets: {y.sum()} ({100*y.mean():.1f}%), Non-planets: {(y==0).sum()}")

    # Create splits
    split_data = create_splits(
        y=y,
        kepid=K,
        n_outer_splits=args.outer_splits,
        n_inner_splits=args.inner_splits,
        random_state=args.random_state
    )

    # Save splits
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_splits(split_data, args.output)
    print(f"\nSaved splits to {args.output}")

    # Print summary
    print("\nSplit summary:")
    print_split_summary(split_data, K)

    # Load TCE catalog for metadata
    from keppler_exo.preprocessing import load_tce_catalog
    tces = load_tce_catalog(
        repo_id=settings.hf_repo_id,
        local_dir=settings.data_dir
    )
    CAT = [
        "tce_period", "tce_duration", "tce_depth", "tce_model_snr", "tce_max_mult_ev",
        "tce_impact", "tce_prad", "tce_steff", "tce_slogg", "tce_sradius", "tce_num_transits"
    ]
    meta = (pd.DataFrame({"kepid": K, "tce_plnt_num": N})
              .merge(tces[["kepid", "tce_plnt_num"] + CAT], on=["kepid", "tce_plnt_num"], how="left"))
    assert len(meta) == len(y), "Row mismatch between views and catalog"

    # Add row_id for indexing
    meta = meta.reset_index().rename(columns={"index": "row_id"})

    meta.to_parquet(args.meta_output)
    print(f"\nSaved metadata to {args.meta_output}")


if __name__ == "__main__":
    main()