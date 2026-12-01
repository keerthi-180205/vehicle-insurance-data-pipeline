import sys
import threading
import time

from pandas import DataFrame

from src.cloud_storage.aws_storage import SimpleStorageService
from src.constants import MODEL_REFRESH_SECONDS
from src.entity.config_entity import VehiclePredictorConfig
from src.exception import MyException
from src.logger import logging


class ProductionModel:
    """
    Keeps the production model in memory. At most once per refresh interval it asks S3
    whether the model file has changed, and downloads it only when it has.

    Once a model is loaded, predictions never wait for S3: the check and any download
    happen in a background thread while the current model keeps answering.
    """

    def __init__(self, config: VehiclePredictorConfig = VehiclePredictorConfig(),
                 refresh_seconds: float = MODEL_REFRESH_SECONDS):
        self.config = config
        self.refresh_seconds = refresh_seconds
        self._lock = threading.Lock()
        self._model = None
        self._version = None
        self._next_check = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def refresh(self) -> None:
        """Checks S3 for a new model now, without waiting for the interval to end."""
        # If a check is already running, this makes the next prediction start another one
        self._next_check = 0.0
        self.refresh_in_background()

    def refresh_in_background(self) -> None:
        """Starts a check in a separate thread. Does nothing if one is already running."""
        if not self._lock.acquire(blocking=False):
            return
        self._next_check = time.monotonic() + self.refresh_seconds
        threading.Thread(target=self._check_and_release, daemon=True).start()

    def get(self):
        """
        Returns the model. Waits only when no model has been loaded yet, and raises
        if it cannot be loaded.
        """
        if self._model is None:
            with self._lock:
                # Another thread may have loaded it while this one was waiting
                if self._model is None:
                    self._next_check = time.monotonic() + self.refresh_seconds
                    self._load_if_changed()
        elif time.monotonic() >= self._next_check:
            self.refresh_in_background()
        return self._model

    def _load_if_changed(self) -> None:
        """Downloads the model if the file in S3 differs from the loaded one. Needs the lock."""
        storage = SimpleStorageService()
        bucket_name, key = self.config.model_bucket_name, self.config.model_file_path
        version = storage.get_object_version(bucket_name=bucket_name, s3_key=key)
        if version != self._version:
            self._model = storage.load_model(key, bucket_name=bucket_name)
            self._version = version
            logging.info("Loaded the production model from S3.")

    def _check_and_release(self) -> None:
        try:
            self._load_if_changed()
        except Exception:
            logging.warning("Could not load or check the production model. Any loaded model stays in use.",
                            exc_info=True)
        finally:
            self._lock.release()


production_model = ProductionModel()


class VehicleDataClassifier:
    def __init__(self, model_source: ProductionModel = production_model) -> None:
        """
        :param model_source: where the model comes from; shared by default, so it is loaded only once
        """
        self.model_source = model_source

    def predict(self, dataframe: DataFrame):
        """
        This is the method of VehicleDataClassifier
        Returns: Array with 1 (interested) or 0 for each row
        """
        try:
            logging.info("Entered predict method of VehicleDataClassifier class")
            return self.model_source.get().predict(dataframe)

        except Exception as e:
            raise MyException(e, sys) from e
