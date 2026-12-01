import os
from datetime import date

# For MongoDB connection
DATABASE_NAME = "Proj1"
COLLECTION_NAME = "Proj1-Data"
MONGODB_URL_KEY = "MONGODB_URL"

PIPELINE_NAME: str = ""
ARTIFACT_DIR: str = "artifact"

MODEL_FILE_NAME = "model.pkl"

TARGET_COLUMN = "Response"
ID_COLUMNS = ["_id", "id"]
CURRENT_YEAR = date.today().year
PREPROCSSING_OBJECT_FILE_NAME = "preprocessing.pkl"

FILE_NAME: str = "data.csv"
TRAIN_FILE_NAME: str = "train.csv"
TEST_FILE_NAME: str = "test.csv"
SCHEMA_FILE_PATH = os.path.join("config", "schema.yaml")


AWS_ACCESS_KEY_ID_ENV_KEY = "AWS_ACCESS_KEY_ID"
AWS_SECRET_ACCESS_KEY_ENV_KEY = "AWS_SECRET_ACCESS_KEY"
REGION_NAME = "us-east-1"


"""
Data Ingestion related constant start with DATA_INGESTION VAR NAME
"""
DATA_INGESTION_COLLECTION_NAME: str = "Proj1-Data"
DATA_INGESTION_DIR_NAME: str = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR: str = "feature_store"
DATA_INGESTION_INGESTED_DIR: str = "ingested"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO: float = 0.25

"""
Data Validation realted contant start with DATA_VALIDATION VAR NAME
"""
DATA_VALIDATION_DIR_NAME: str = "data_validation"
DATA_VALIDATION_REPORT_FILE_NAME: str = "report.yaml"

"""
Data Transformation ralated constant start with DATA_TRANSFORMATION VAR NAME
"""
DATA_TRANSFORMATION_DIR_NAME: str = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR: str = "transformed"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR: str = "transformed_object"
DATA_TRANSFORMATION_VALIDATION_FILE_NAME: str = "valid.npy"
DATA_TRANSFORMATION_VALIDATION_SPLIT_RATIO: float = 0.2
DATA_TRANSFORMATION_RANDOM_STATE: int = 101

"""
MODEL TRAINER related constant start with MODEL_TRAINER var name
"""
MODEL_TRAINER_DIR_NAME: str = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR: str = "trained_model"
MODEL_TRAINER_TRAINED_MODEL_NAME: str = "model.pkl"
MODEL_TRAINER_EXPECTED_F1_SCORE: float = 0.35  # minimum F1 on validation data
MODEL_TRAINER_MODEL_CONFIG_FILE_PATH: str = os.path.join("config", "model.yaml")
MODEL_TRAINER_N_ESTIMATORS=200
MODEL_TRAINER_MIN_SAMPLES_SPLIT: int = 7
MODEL_TRAINER_MIN_SAMPLES_LEAF: int = 6
MIN_SAMPLES_SPLIT_MAX_DEPTH: int = 10
MIN_SAMPLES_SPLIT_CRITERION: str = 'entropy'
MIN_SAMPLES_SPLIT_RANDOM_STATE: int = 101

"""
MODEL Evaluation related constants
"""
MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE: float = 0.02
MODEL_BUCKET_NAME = "my-model-mlopsproj-255229736561"
MODEL_PUSHER_S3_KEY = "model-registry"

"""
Data Drift related constants start with DATA_DRIFT VAR NAME
"""
DATA_DRIFT_DIR_NAME: str = "data_drift"
DATA_DRIFT_REPORT_FILE_NAME: str = "report.html"
DATA_DRIFT_SUMMARY_FILE_NAME: str = "summary.json"
# Sample of the training data, saved next to the model in S3 under the same name
DATA_DRIFT_REFERENCE_FILE_NAME: str = "reference.csv"
DATA_DRIFT_REFERENCE_SAMPLE_SIZE: int = 20000
DATA_DRIFT_RANDOM_STATE: int = 101
# Smaller batches differ from the reference by chance alone
DATA_DRIFT_MIN_CURRENT_ROWS: int = 2000
# A column has drifted when its distance from the reference reaches this value
DATA_DRIFT_COLUMN_THRESHOLD: float = 0.1
# Retraining is triggered when at least this share of the columns has drifted
DATA_DRIFT_SHARE_THRESHOLD: float = 0.3


# How often the web app checks S3 for a newer model
MODEL_REFRESH_SECONDS: int = 300
# Training through the web app is allowed only when this environment variable is set
TRAIN_TOKEN_ENV_KEY = "TRAIN_TOKEN"

APP_HOST = "0.0.0.0"
APP_PORT = 5000