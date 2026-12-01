import os
import secrets
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError
from uvicorn import run as app_run

# Importing constants and pipeline modules from the project
from src.constants import APP_HOST, APP_PORT, TRAIN_TOKEN_ENV_KEY
from src.entity.prediction_input import PredictionInput
from src.logger import logging
from src.pipline.prediction_pipeline import VehicleDataClassifier, production_model
from src.pipline.training_job import TrainingJob

@asynccontextmanager
async def lifespan(_: FastAPI):
    # Start loading the model now, so that visitors do not wait for the download
    production_model.refresh_in_background()
    yield


# Initialize FastAPI application
app = FastAPI(title="AutoInsurance AI", lifespan=lifespan)

# Mount the 'static' directory for serving static files (like CSS)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Set up Jinja2 template engine for rendering HTML templates
templates = Jinja2Templates(directory='templates')

training_job = TrainingJob()

UNAVAILABLE_MESSAGE = "Prediction is unavailable right now. Please try again later."


def render_page(request: Request, status_code: int = 200, **context):
    context = {"context": None, "form_data": {}, "errors": [], **context}
    return templates.TemplateResponse(request=request, name="vehicledata.html", context=context,
                                      status_code=status_code)


async def predict_response(customer: PredictionInput) -> int:
    """Returns 1 when the customer is likely to be interested, otherwise 0."""
    dataframe = customer.to_dataframe()
    # Loading the model and predicting block, so they run outside the event loop
    result = await run_in_threadpool(VehicleDataClassifier().predict, dataframe)
    return int(result[0])


# Route to render the main page with the form
@app.get("/")
async def index(request: Request):
    """
    Renders the main HTML form page for vehicle data input.
    """
    return render_page(request)


# Route to handle form submission and make predictions
@app.post("/")
async def predict_form(request: Request):
    """
    Receives the web form, validates it and renders the page with the prediction.
    """
    form_data = dict(await request.form())
    try:
        customer = PredictionInput.model_validate(form_data)
    except ValidationError as error:
        errors = [f"{item['loc'][0].replace('_', ' ')}: {item['msg']}" for item in error.errors()]
        return render_page(request, status_code=422, form_data=form_data, errors=errors)

    try:
        value = await predict_response(customer)
    except Exception:
        logging.exception("Prediction failed")
        return render_page(request, status_code=503, form_data=form_data, errors=[UNAVAILABLE_MESSAGE])

    status = "Response-Yes" if value == 1 else "Response-No"
    return render_page(request, context=status, form_data=form_data)


@app.post("/predict")
async def predict_json(customer: PredictionInput):
    """
    JSON version of the prediction. Invalid input is rejected with status 422.
    """
    try:
        value = await predict_response(customer)
    except Exception:
        logging.exception("Prediction failed")
        raise HTTPException(status_code=503, detail=UNAVAILABLE_MESSAGE)
    return {"prediction": value, "response": "Yes" if value == 1 else "No"}


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": production_model.is_loaded}


# Route to trigger the model training process
@app.post("/train", status_code=202)
async def start_training(x_train_token: Optional[str] = Header(default=None)):
    """
    Starts the training pipeline in the background. Requires the X-Train-Token header
    to match the TRAIN_TOKEN environment variable.
    """
    expected = os.environ.get(TRAIN_TOKEN_ENV_KEY)
    if not expected:
        raise HTTPException(status_code=403, detail="Training from the web app is disabled on this server.")
    if x_train_token is None or not secrets.compare_digest(x_train_token.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Wrong training token.")
    if not training_job.start():
        raise HTTPException(status_code=409, detail="Training is already running.")
    return training_job.status()


@app.get("/train/status")
async def training_status():
    return training_job.status()


# Main entry point to start the FastAPI server
if __name__ == "__main__":
    app_run(app, host=APP_HOST, port=APP_PORT)
