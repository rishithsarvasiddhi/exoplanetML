"""Script to augment training data to balance classes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from keppler_exo.augmentation import augment_dataset, AugmentationConfig
from keppler_exo.configs import get_settings


def main():
    parser = argparse.ArgumentParser(description="Augment training data")
    parser.add_argument("--views", type=Path, default="outputs/kepler_views.npz", help="Views NPZ")
    parser.add_argument("--split", type=Path, default="outputs/kepler_split.npz", help="Split NPZ")
    parser.add_argument("--meta", type=Path, default="outputs/kepler_meta.parquet", help="Metadata parquet")
    parser.add_argument("--output", type=Path, default="outputs/kepler_train_aug.npz", help="Augmented output path")
    parser.add_argument("--flip-prob", type=float, default=0.0, help="Flip probability")
    parser.add_argument("--max-local-shift", type=int, default=3, help="Max local shift in bins")
    parser.add_argument("--noise-factor", type=float, default=0.5, help="Noise factor")
    args = parser.parse_args()

    settings = get_settings()

    # Load data
    print("Loading data...")
    d = np.load(args.views)
    G, L, O, E = d["global_view"], d["local_view"], d["odd_view"], d["even_view"]
    K = d["kepid"]
    s = np.load(args.split)
    train_idx = s["train"]
    y = s["y"]

    # Load metadata for TCE periods and durations
    meta = pd.read_parquet(args.meta)

    print(f"Original training set: {len(train_idx)} TCEs")
    print(f"  Positive (planet): {(y[train_idx] == 1).sum()}")
    print(f"  Negative (non-planet): {(y[train_idx] == 0).sum()}")

    # Configure augmentation
    config = AugmentationConfig(
        flip_prob=args.flip_prob,
        max_local_shift=args.max_local_shift,
        noise_factor=args.noise_factor,
        random_state=settings.random_state
    )

    # Run augmentation
    print("\nRunning augmentation...")
    G_aug, L_aug, O_aug, E_aug, y_aug, source_row, is_aug = augment_dataset(
        G, L, O, E, y, train_idx, meta, config
    )

    # Get kepid for augmented data
    K_aug = K[source_row]

    # Save augmented data
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        global_view=G_aug,
        local_view=L_aug,
        odd_view=O_aug,
        even_view=E_aug,
        source_row=source_row,
        y=y_aug,
        is_aug=is_aug,
        kepid=K_aug,
    )

    print(f"\nAugmented data saved to {args.output}")
    print(f"Total samples: {len(y_aug)}")
    print(f"  Original: {(~is_aug).sum()}")
    print(f"  Augmented: {is_aug.sum()}")
    print(f"  Positive: {(y_aug == 1).sum()}")
    print(f"  Negative: {(y_aug == 0).sum()}")


if __name__ == "__main__":
    main()