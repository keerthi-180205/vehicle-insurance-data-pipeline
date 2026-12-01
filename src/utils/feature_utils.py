"""
Feature handling shared by the training pipeline components, so that every step
encodes and splits the data in exactly the same way.
"""
import hashlib
import os
from typing import Iterable

import pandas as pd
from pandas import DataFrame, Series

from src.constants import DATA_DRIFT_RANDOM_STATE, ID_COLUMNS, TARGET_COLUMN

GENDER_CODES = {"Female": 0, "Male": 1}
VEHICLE_AGE_VALUES = ["< 1 Year", "1-2 Year", "> 2 Years"]
VEHICLE_DAMAGE_VALUES = ["No", "Yes"]


def encode_features(df: DataFrame) -> DataFrame:
    """
    Converts raw feature columns into the numeric columns the model is trained on.
    Raises ValueError on a category it does not know.
    """
    allowed_values = {
        "Gender": list(GENDER_CODES),
        "Vehicle_Age": VEHICLE_AGE_VALUES,
        "Vehicle_Damage": VEHICLE_DAMAGE_VALUES,
    }
    for column, allowed in allowed_values.items():
        unknown = df.loc[~df[column].isin(allowed), column].unique()
        if len(unknown) > 0:
            raise ValueError(f"Unexpected values in column '{column}': {list(unknown[:5])}")

    encoded = df.drop(columns=[column for column in ID_COLUMNS if column in df.columns])
    encoded["Gender"] = encoded["Gender"].map(GENDER_CODES).astype(int)
    vehicle_age = encoded.pop("Vehicle_Age")
    vehicle_damage = encoded.pop("Vehicle_Damage")
    encoded["Vehicle_Age_lt_1_Year"] = (vehicle_age == "< 1 Year").astype(int)
    encoded["Vehicle_Age_gt_2_Years"] = (vehicle_age == "> 2 Years").astype(int)
    encoded["Vehicle_Damage_Yes"] = (vehicle_damage == "Yes").astype(int)
    return encoded


def save_reference_sample(train_df: DataFrame, file_path: str, sample_size: int) -> None:
    """
    Saves a sample of the raw training features. New data is compared with this
    sample to detect data drift.
    """
    features = train_df.drop(columns=ID_COLUMNS + [TARGET_COLUMN], errors="ignore")
    sample = features.sample(n=min(sample_size, len(features)), random_state=DATA_DRIFT_RANDOM_STATE)
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
    sample.to_csv(file_path, index=False)


def holdout_mask(df: DataFrame, ratio: float, ignore_columns: Iterable[str]) -> Series:
    """
    Marks the rows that belong to the holdout set (about `ratio` of all rows).

    The decision depends only on a row's own feature values. A row therefore stays
    on the same side in every run, even after new data is added, and identical rows
    can never end up on both sides.
    """
    columns = sorted(set(df.columns) - set(ignore_columns))
    values = df[columns].copy()
    for column in columns:
        # 44 and 44.0 must produce the same key
        if pd.api.types.is_numeric_dtype(values[column]):
            values[column] = values[column].astype(float)

    def in_holdout(row: tuple) -> bool:
        digest = hashlib.md5("|".join(map(str, row)).encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2 ** 64 < ratio

    return Series([in_holdout(row) for row in values.itertuples(index=False, name=None)],
                  index=df.index, dtype=bool)
