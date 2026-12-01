import os
from src.constants import *
from dataclasses import dataclass, field
from datetime import datetime


def new_artifact_dir() -> str:
    """Folder for the files of one run, named after the time it starts."""
    return os.path.join(ARTIFACT_DIR, datetime.now().strftime("%m_%d_%Y_%H_%M_%S"))


@dataclass
class DataIngestionConfig:
    artifact_dir: str = field(default_factory=new_artifact_dir)
    train_test_split_ratio: float = DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO
    reference_sample_size: int = DATA_DRIFT_REFERENCE_SAMPLE_SIZE
    collection_name:str = DATA_INGESTION_COLLECTION_NAME

    @property
    def data_ingestion_dir(self) -> str:
        return os.path.join(self.artifact_dir, DATA_INGESTION_DIR_NAME)

    @property
    def feature_store_file_path(self) -> str:
        return os.path.join(self.data_ingestion_dir, DATA_INGESTION_FEATURE_STORE_DIR, FILE_NAME)

    @property
    def training_file_path(self) -> str:
        return os.path.join(self.data_ingestion_dir, DATA_INGESTION_INGESTED_DIR, TRAIN_FILE_NAME)

    @property
    def testing_file_path(self) -> str:
        return os.path.join(self.data_ingestion_dir, DATA_INGESTION_INGESTED_DIR, TEST_FILE_NAME)

    @property
    def reference_file_path(self) -> str:
        return os.path.join(self.data_ingestion_dir, DATA_INGESTION_INGESTED_DIR, DATA_DRIFT_REFERENCE_FILE_NAME)

@dataclass
class DataValidationConfig:
    artifact_dir: str = field(default_factory=new_artifact_dir)

    @property
    def validation_report_file_path(self) -> str:
        return os.path.join(self.artifact_dir, DATA_VALIDATION_DIR_NAME, DATA_VALIDATION_REPORT_FILE_NAME)

@dataclass
class DataTransformationConfig:
    artifact_dir: str = field(default_factory=new_artifact_dir)
    validation_split_ratio: float = DATA_TRANSFORMATION_VALIDATION_SPLIT_RATIO
    random_state: int = DATA_TRANSFORMATION_RANDOM_STATE

    @property
    def data_transformation_dir(self) -> str:
        return os.path.join(self.artifact_dir, DATA_TRANSFORMATION_DIR_NAME)

    @property
    def transformed_train_file_path(self) -> str:
        return os.path.join(self.data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
                            TRAIN_FILE_NAME.replace("csv", "npy"))

    @property
    def transformed_valid_file_path(self) -> str:
        return os.path.join(self.data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
                            DATA_TRANSFORMATION_VALIDATION_FILE_NAME)

    @property
    def transformed_object_file_path(self) -> str:
        return os.path.join(self.data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR,
                            PREPROCSSING_OBJECT_FILE_NAME)

@dataclass
class ModelTrainerConfig:
    artifact_dir: str = field(default_factory=new_artifact_dir)
    expected_f1_score: float = MODEL_TRAINER_EXPECTED_F1_SCORE
    model_config_file_path: str = MODEL_TRAINER_MODEL_CONFIG_FILE_PATH
    _n_estimators = MODEL_TRAINER_N_ESTIMATORS
    _min_samples_split = MODEL_TRAINER_MIN_SAMPLES_SPLIT
    _min_samples_leaf = MODEL_TRAINER_MIN_SAMPLES_LEAF
    _max_depth = MIN_SAMPLES_SPLIT_MAX_DEPTH
    _criterion = MIN_SAMPLES_SPLIT_CRITERION
    _random_state = MIN_SAMPLES_SPLIT_RANDOM_STATE

    @property
    def trained_model_file_path(self) -> str:
        return os.path.join(self.artifact_dir, MODEL_TRAINER_DIR_NAME, MODEL_TRAINER_TRAINED_MODEL_DIR,
                            MODEL_FILE_NAME)

@dataclass
class ModelEvaluationConfig:
    changed_threshold_score: float = MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE
    bucket_name: str = MODEL_BUCKET_NAME
    s3_model_key_path: str = MODEL_FILE_NAME

@dataclass
class ModelPusherConfig:
    bucket_name: str = MODEL_BUCKET_NAME
    s3_model_key_path: str = MODEL_FILE_NAME
    s3_reference_key_path: str = DATA_DRIFT_REFERENCE_FILE_NAME

@dataclass
class DataDriftConfig:
    artifact_dir: str = field(default_factory=new_artifact_dir)
    min_current_rows: int = DATA_DRIFT_MIN_CURRENT_ROWS
    column_threshold: float = DATA_DRIFT_COLUMN_THRESHOLD
    share_threshold: float = DATA_DRIFT_SHARE_THRESHOLD
    bucket_name: str = MODEL_BUCKET_NAME
    s3_reference_key_path: str = DATA_DRIFT_REFERENCE_FILE_NAME

    @property
    def data_drift_dir(self) -> str:
        return os.path.join(self.artifact_dir, DATA_DRIFT_DIR_NAME)

    @property
    def report_file_path(self) -> str:
        return os.path.join(self.data_drift_dir, DATA_DRIFT_REPORT_FILE_NAME)

    @property
    def summary_file_path(self) -> str:
        return os.path.join(self.data_drift_dir, DATA_DRIFT_SUMMARY_FILE_NAME)

@dataclass
class VehiclePredictorConfig:
    model_file_path: str = MODEL_FILE_NAME
    model_bucket_name: str = MODEL_BUCKET_NAME
