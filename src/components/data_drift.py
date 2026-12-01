import json
import os
import sys
from dataclasses import asdict

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from pandas import DataFrame

from src.constants import SCHEMA_FILE_PATH
from src.entity.artifact_entity import DataDriftArtifact
from src.entity.config_entity import DataDriftConfig
from src.exception import MyException
from src.logger import logging
from src.utils.main_utils import read_yaml_file


class DataDrift:
    def __init__(self, data_drift_config: DataDriftConfig):
        """
        :param data_drift_config: configuration for data drift detection
        """
        try:
            self.data_drift_config = data_drift_config
            schema = read_yaml_file(file_path=SCHEMA_FILE_PATH)
            self.numerical_columns = schema["drift_numerical_columns"]
            self.categorical_columns = schema["drift_categorical_columns"]
        except Exception as e:
            raise MyException(e, sys) from e

    def _prepare(self, df: DataFrame, name: str) -> DataFrame:
        """
        Keeps the monitored columns and gives them the same types in both datasets,
        so that for example region 28 and 28.0 count as the same category.
        """
        columns = self.numerical_columns + self.categorical_columns
        missing = [column for column in columns if column not in df.columns]
        if missing:
            raise ValueError(f"The {name} data is missing columns: {missing}")

        prepared = df[columns].copy()
        for column in self.numerical_columns:
            prepared[column] = prepared[column].astype(float)
        for column in self.categorical_columns:
            if pd.api.types.is_numeric_dtype(prepared[column]):
                prepared[column] = prepared[column].astype(float)
            prepared[column] = prepared[column].astype(str)
        return prepared

    def initiate_data_drift_detection(self, reference_df: DataFrame, current_df: DataFrame) -> DataDriftArtifact:
        """
        Method Name :   initiate_data_drift_detection
        Description :   This method compares each monitored column of the current data with
                        the reference data using Evidently. Numerical columns use the normalised
                        Wasserstein distance and categorical columns the Jensen-Shannon distance.

        Output      :   Returns the drift artifact and saves an HTML report and a JSON summary
        On Failure  :   Write an exception log and then raise an exception
        """
        try:
            config = self.data_drift_config
            if len(current_df) < config.min_current_rows:
                raise ValueError(f"The current data has {len(current_df)} rows. At least "
                                 f"{config.min_current_rows} are needed for a reliable drift check.")

            reference = self._prepare(reference_df, "reference")
            current = self._prepare(current_df, "current")
            definition = DataDefinition(numerical_columns=self.numerical_columns,
                                        categorical_columns=self.categorical_columns)

            logging.info(f"Checking drift: reference rows={len(reference)}, current rows={len(current)}")
            report = Report([DataDriftPreset(num_method="wasserstein", cat_method="jensenshannon",
                                             num_threshold=config.column_threshold,
                                             cat_threshold=config.column_threshold,
                                             drift_share=config.share_threshold)])
            snapshot = report.run(current_data=Dataset.from_pandas(current, data_definition=definition),
                                  reference_data=Dataset.from_pandas(reference, data_definition=definition))

            scores = {metric["config"]["column"]: float(metric["value"])
                      for metric in snapshot.dict()["metrics"] if "column" in metric["config"]}
            if set(scores) != set(current.columns):
                raise ValueError(f"Evidently returned scores for unexpected columns: {sorted(scores)}")

            scores = dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))
            drifted_columns = [column for column, score in scores.items() if score >= config.column_threshold]
            drifted_share = len(drifted_columns) / len(scores)

            artifact = DataDriftArtifact(
                drift_detected=drifted_share >= config.share_threshold,
                drifted_share=drifted_share,
                drifted_columns=drifted_columns,
                column_scores=scores,
                report_file_path=config.report_file_path,
                summary_file_path=config.summary_file_path
            )

            os.makedirs(config.data_drift_dir, exist_ok=True)
            snapshot.save_html(config.report_file_path)
            with open(config.summary_file_path, "w") as summary_file:
                json.dump(asdict(artifact), summary_file, indent=4)

            logging.info(f"Data drift artifact: {artifact}")
            return artifact

        except Exception as e:
            raise MyException(e, sys) from e
