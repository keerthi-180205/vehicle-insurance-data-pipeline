"""
Creates demo files for drift monitoring from the project dataset:

    reference.csv      a sample of the training rows
    stable_batch.csv   rows outside the training set, unchanged: no drift expected
    drifted_batch.csv  the same rows after a simulated change in the customer mix

The drift is artificial: the dataset itself does not change over time.

    python simulate_drift.py
"""
import argparse
import os

import numpy as np
import pandas as pd
from pandas import DataFrame

from src.constants import (DATA_DRIFT_REFERENCE_FILE_NAME, DATA_DRIFT_REFERENCE_SAMPLE_SIZE,
                           DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO, ID_COLUMNS, TARGET_COLUMN)
from src.utils.feature_utils import holdout_mask, save_reference_sample


def simulate_drift(batch: DataFrame, seed: int) -> DataFrame:
    """
    Imitates a campaign that attracts older customers with older, previously damaged
    vehicles who pay higher premiums.
    """
    rng = np.random.default_rng(seed)
    drifted = batch.copy()
    drifted["Age"] = (drifted["Age"] + 12).clip(upper=85)
    drifted["Annual_Premium"] = drifted["Annual_Premium"] * 1.4
    drifted.loc[rng.random(len(drifted)) < 0.7, "Vehicle_Damage"] = "Yes"
    drifted.loc[rng.random(len(drifted)) < 0.5, "Vehicle_Age"] = "> 2 Years"
    return drifted


def main() -> None:
    parser = argparse.ArgumentParser(description="Create reference, stable and drifted demo data.")
    parser.add_argument("--source", default=os.path.join("notebook", "data.csv"), help="dataset CSV")
    parser.add_argument("--output", default=os.path.join("artifact", "drift_demo"), help="output folder")
    parser.add_argument("--rows", type=int, default=5000, help="rows in each batch")
    parser.add_argument("--seed", type=int, default=7, help="random seed")
    args = parser.parse_args()

    data = pd.read_csv(args.source)
    is_holdout = holdout_mask(data, ratio=DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO,
                              ignore_columns=ID_COLUMNS + [TARGET_COLUMN])
    # The batches have no answers, like new customers, so they cannot be used for training by mistake
    batch = data[is_holdout].sample(n=args.rows, random_state=args.seed)
    batch = batch.drop(columns=ID_COLUMNS + [TARGET_COLUMN], errors="ignore")

    save_reference_sample(data[~is_holdout], os.path.join(args.output, DATA_DRIFT_REFERENCE_FILE_NAME),
                          DATA_DRIFT_REFERENCE_SAMPLE_SIZE)
    batch.to_csv(os.path.join(args.output, "stable_batch.csv"), index=False)
    simulate_drift(batch, args.seed).to_csv(os.path.join(args.output, "drifted_batch.csv"), index=False)
    print(f"Wrote {DATA_DRIFT_REFERENCE_FILE_NAME}, stable_batch.csv and drifted_batch.csv to {args.output}")


if __name__ == "__main__":
    main()
