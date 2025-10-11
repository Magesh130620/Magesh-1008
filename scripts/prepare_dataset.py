from __future__ import annotations

import argparse
import pandas as pd
from aml_insider.features.preprocess import engineer_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_path", type=str, required=True)
    ap.add_argument("--out_path", type=str, required=True)
    args = ap.parse_args()

    df = pd.read_parquet(args.in_path)
    df_feat = engineer_features(df)
    df_feat.to_parquet(args.out_path, index=False)
    print(f"Wrote features to {args.out_path}")


if __name__ == "__main__":
    main()
