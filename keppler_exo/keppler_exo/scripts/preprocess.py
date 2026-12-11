"""Script to preprocess Kepler light curves into views."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from keppler_exo.preprocessing import (
    download_dataset,
    find_shards,
    load_shard,
    load_tce_catalog,
    group_tces_by_star,
    clean_star,
    views_for_tce_oe,
    COLS,
    LABELS,
)
from keppler_exo.configs import get_settings


def process_shards(
    shards: list[Path],
    tces_by_star: dict[int, pd.DataFrame],
    output_path: Path,
    max_shards: int | None = None
) -> None:
    """
    Process all shards and save views to NPZ.

    Args:
        shards: List of shard file paths
        tces_by_star: TCEs grouped by kepid
        output_path: Output NPZ file path
        max_shards: Optional limit on number of shards
    """
    if max_shards:
        shards = shards[:max_shards]

    G, L, O, E, Y, K, N = [], [], [], [], [], [], []
    failed = 0

    def process(df: pd.DataFrame) -> None:
        nonlocal failed
        for kepid, rows in df.groupby("kepid"):
            if kepid not in tces_by_star:
                continue
            try:
                t, f = clean_star(rows)
                if t is None:
                    continue
                for _, tce in tces_by_star[kepid].iterrows():
                    v = views_for_tce_oe(
                        t, f,
                        tce.tce_period,
                        tce.tce_time0bk,
                        tce.tce_duration
                    )
                    if v is None:
                        continue
                    g, l, o, e = v
                    G.append(g); L.append(l); O.append(o); E.append(e)
                    Y.append(LABELS[tce.av_training_set])
                    K.append(kepid); N.append(tce.tce_plnt_num)
            except Exception:
                failed += 1

    carry = None
    for path in tqdm(shards, desc="Processing shards"):
        df = load_shard(path, columns=COLS)
        if carry is not None:
            df = pd.concat([carry, df])
        df = df.sort_values(["kepid", "quarter"])
        last = df.kepid.iloc[-1]
        carry = df[df.kepid == last]
        process(df[df.kepid != last])
    process(carry)

    G = np.array(G, dtype=np.float32)
    L = np.array(L, dtype=np.float32)
    O = np.array(O, dtype=np.float32)
    E = np.array(E, dtype=np.float32)
    Y = np.array(Y)
    K = np.array(K)
    N = np.array(N)

    np.savez_compressed(
        output_path,
        global_view=G, local_view=L, odd_view=O, even_view=E,
        label=Y, kepid=K, tce_num=N
    )

    # Summary
    raw_gb = sum(os.path.getsize(s) for s in shards) / 1e9
    print(f"\nBEFORE: {raw_gb:.1f} GB raw light curves, {len(Y)} labeled TCEs")
    print(f"AFTER:  {os.path.getsize(output_path)/1e6:.0f} MB file | {len(Y)} TCEs | {failed} stars failed")
    print(f"        global {G.shape}, local {L.shape}, odd {O.shape}, even {E.shape}")
    print(f"        TCEs with no odd/even data: {(np.isnan(O[:, 0]) | np.isnan(E[:, 0])).sum()}")
    for name, idx in LABELS.items():
        print(f"        {name}: {(Y == idx).sum()}")

    # Odd vs even depth difference
    diff = np.abs(np.nanmin(O, 1) - np.nanmin(E, 1))
    print("\nAverage |odd depth − even depth| (0 = identical dips):")
    for name, idx in LABELS.items():
        print(f"        {name}: {np.nanmedian(diff[Y == idx]):.3f}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess Kepler light curves")
    parser.add_argument("--data-dir", type=Path, default="kepler_data", help="Data directory")
    parser.add_argument("--output", type=Path, default="outputs/kepler_views.npz", help="Output NPZ path")
    parser.add_argument("--max-shards", type=int, default=None, help="Max shards to process")
    parser.add_argument("--download", action="store_true", help="Download dataset first")
    args = parser.parse_args()

    settings = get_settings()

    if args.download:
        print("Downloading dataset...")
        download_dataset(
            repo_id=settings.hf_repo_id,
            local_dir=args.data_dir,
            repo_type=settings.hf_repo_type
        )

    print("Loading TCE catalog...")
    tces = load_tce_catalog(
        repo_id=settings.hf_repo_id,
        local_dir=args.data_dir
    )
    tces_by_star = group_tces_by_star(tces)
    print(f"Loaded {len(tces)} TCEs from {len(tces_by_star)} stars")

    print("Finding shards...")
    shards = find_shards(args.data_dir)
    print(f"Found {len(shards)} shards")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    process_shards(shards, tces_by_star, args.output, args.max_shards)
    print(f"\nDone! Saved to {args.output}")


if __name__ == "__main__":
    main()