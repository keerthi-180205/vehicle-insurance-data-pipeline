import threading
from datetime import datetime, timezone
from typing import Callable

from src.logger import logging
from src.pipline.prediction_pipeline import production_model
from src.pipline.training_pipeline import TrainPipeline


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TrainingJob:
    """
    Runs the training pipeline in the background, one run at a time.
    """

    def __init__(self, pipeline_factory: Callable[[], TrainPipeline] = TrainPipeline):
        self.pipeline_factory = pipeline_factory
        self._lock = threading.Lock()
        self._status = {"state": "idle"}

    def status(self) -> dict:
        return dict(self._status)

    def start(self) -> bool:
        """
        Starts a training run. Returns False if one is already running.
        """
        if not self._lock.acquire(blocking=False):
            return False
        self._status = {"state": "running", "started_at": _now()}
        threading.Thread(target=self._run, daemon=True).start()
        return True

    def _run(self) -> None:
        started_at = self._status["started_at"]
        try:
            pushed = self.pipeline_factory().run_pipeline()
            production_model.refresh()
            self._status = {"state": "succeeded", "model_promoted": pushed is not None,
                            "started_at": started_at, "finished_at": _now()}
        except Exception:
            # Details go to the log only, because the status is visible to anyone
            logging.exception("Training run failed")
            self._status = {"state": "failed", "started_at": started_at, "finished_at": _now()}
        finally:
            self._lock.release()
