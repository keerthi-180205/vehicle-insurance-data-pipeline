# Drift-Aware MLOps Pipeline for Insurance Response Prediction

Predicts whether a customer is likely to be interested in buying vehicle insurance. The project covers the full path from data in MongoDB to a trained model in AWS S3, served by a FastAPI web app and deployed to EC2 with GitHub Actions. It checks new data for drift with Evidently, retrains when drift is found, and replaces the model only if the new one is better.

## Results

Dataset: 381,109 customer records, of which 12.3% responded positively. The metrics below come from a training run on the data in MongoDB, measured on a test set of 95,298 rows that the run does not use for training or tuning.

| Metric | Tuned threshold (0.74) | Default threshold (0.50) |
|---|---|---|
| F1 | **0.453** | 0.426 |
| Precision | 0.315 | 0.276 |
| Recall | 0.803 | 0.934 |

ROC-AUC is 0.851 (it does not depend on the threshold).

At the tuned threshold the model finds about 80% of interested customers, and the customers it flags respond about 2.6 times as often as average. Accuracy is not reported because predicting "no" for everyone would already score about 88%.

In the same run, the new model replaced the previous one in S3 because it raised F1 on this test set from 0.427 to 0.453. The previous model was trained with a random split, so it had probably seen part of this test set.

## How it works

```mermaid
flowchart LR
    A[(MongoDB)] --> B[Ingestion]
    B --> C[Validation]
    C --> D[Transformation]
    D --> E[Training]
    E --> F[Evaluation]
    F -->|accepted| G[(S3 model)]
    G --> H[FastAPI app]
    N[New data] --> M{Drift check}
    G -.reference data.-> M
    M -->|drift| B
```

| Stage | What it does |
|---|---|
| Ingestion | Exports the MongoDB collection, splits it into training (about 75%) and test (about 25%) data, and saves a reference sample of the training data |
| Validation | Checks the number of columns and that the required columns are present |
| Transformation | Encodes categories, holds out 20% of the training data for validation, scales numeric features, and applies SMOTEENN to the remaining training data |
| Training | Trains a random forest, picks the decision threshold with the best validation F1, and fails the run if that F1 is below 0.35 |
| Evaluation | Scores the new model and the current S3 model on the same test set |
| Push | Uploads the new model and its reference data to S3 if the model was accepted |

### Evaluation rules

- **Fixed test set.** Each row is assigned to training or test by a hash of its feature values. A row stays on the same side in every run, even after new data is added, and identical rows never appear on both sides.
- **No resampled evaluation data.** Only training data is resampled. Validation and test data keep the real class balance.
- **Promotion gate.** A new model replaces the current one only if its F1 is more than 0.02 higher. If there is no current model, the new one is accepted.
- **Fail closed.** If S3 cannot be checked, the run stops instead of promoting the new model.

## Drift monitoring

`monitor.py` compares a batch of new data with a sample of the data the current model was trained on.

1. Each of the 10 input columns is compared using [Evidently](https://github.com/evidentlyai/evidently): normalised Wasserstein distance for numerical columns and Jensen-Shannon distance for categorical ones.
2. A column has drifted when its distance is at least 0.1.
3. When at least 30% of the columns have drifted, the training pipeline runs.
4. The retrained model goes through the same promotion gate as any other.

A batch needs at least 2,000 rows, because smaller random samples can look different by chance.

```bash
python monitor.py --current new_batch.csv
```

By default the reference data comes from S3. Use `--reference <file>` for a local file and `--check-only` to report drift without retraining. Retraining reads from MongoDB, so add the new records, with their actual responses, to the collection first. Each check saves an HTML report and a JSON summary under `artifact/<timestamp>/data_drift/`.

### Try it without any cloud services

```bash
python simulate_drift.py
```

```bash
python monitor.py --current artifact/drift_demo/drifted_batch.csv --reference artifact/drift_demo/reference.csv --check-only
```

The drift here is **simulated**: the dataset does not change over time, so the script alters four columns of 5,000 rows (age, annual premium, vehicle damage and vehicle age).

| Batch | Columns drifted | Retraining triggered |
|---|---|---|
| `stable_batch.csv` (unchanged rows) | 0 of 10 | No |
| `drifted_batch.csv` (four columns altered) | 4 of 10 | Yes |

## Tech stack

Python 3.10, scikit-learn, imbalanced-learn, pandas, Evidently, FastAPI, MongoDB Atlas, AWS (S3, ECR, EC2), Docker and GitHub Actions.

## Getting started

### 1. Install

```bash
conda create -n vehicle python=3.10 -y
conda activate vehicle
pip install -r requirements.txt
```

### 2. Load the data into MongoDB

1. Create a MongoDB Atlas cluster and a database user. Under network access, allow only the IP addresses that need to connect.
2. Open `notebook/mongoDB_demo.ipynb`, set `CONNECTION_URL`, and run it. It loads `notebook/data.csv` into the `Proj1-Data` collection of the `Proj1` database.
3. Clear `CONNECTION_URL` and the cell outputs before committing. Never commit credentials.

### 3. Set up AWS

1. Create a private S3 bucket in `us-east-1`, with **Block all public access** turned on. The app loads a pickled model from this bucket, so only trusted users should be able to write to it.
2. Set `MODEL_BUCKET_NAME` in `src/constants/__init__.py` to your bucket name.
3. Create an IAM user whose permissions are limited to that bucket (and to your ECR repository, for deployment).

### 4. Set environment variables

```bash
export MONGODB_URL="mongodb+srv://<username>:<password>@<cluster-url>/"
export AWS_ACCESS_KEY_ID="<access-key-id>"
export AWS_SECRET_ACCESS_KEY="<secret-access-key>"
```

### 5. Train

```bash
python demo.py
```

Each run writes its intermediate files to `artifact/<timestamp>/` and its logs to `logs/`.

### 6. Run the web app

```bash
python app.py
```

Open <http://localhost:5000>. A model must already be in S3, so train first. The app loads the model when it starts and keeps it in memory. About every five minutes, when predictions are being made, it checks S3 for a newer model and downloads it in the background while the current one keeps answering.

| Route | What it does |
|---|---|
| `GET /` and `POST /` | Web form and its result |
| `POST /predict` | Prediction as JSON |
| `GET /health` | Reports that the app is running |
| `POST /train` | Starts training in the background; needs a token |
| `GET /train/status` | State of the latest training run started from the app |

Example request:

```bash
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d '{"Age": 42, "Region_Code": 28, "Previously_Insured": "No", "Annual_Premium": 34500, "Policy_Sales_Channel": 152, "Vehicle_Age": "1 - 2 Years", "Vehicle_Damage": "Yes"}'
```

Input is validated, and invalid requests get status 422. `Gender`, `Driving_License` and `Vintage` are optional.

Training from the web app is disabled by default. To enable it, set a long random value as `TRAIN_TOKEN` before starting the app. The **Train Model** button asks for this value, and API clients send it in the `X-Train-Token` header.

```bash
export TRAIN_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
```

## Deployment

A push to `main` runs [`.github/workflows/aws.yaml`](.github/workflows/aws.yaml), which builds the Docker image and pushes it to Amazon ECR. A self-hosted runner on EC2 then pulls the image, replaces the running container, and fails the run if the app does not respond at `/health` on port 5000.

1. Create an ECR repository and an EC2 instance with Docker installed.
2. Register the instance as a self-hosted GitHub Actions runner.
3. Add these repository secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `ECR_REPO`, `MONGODB_URL`. Add `TRAIN_TOKEN` only if you want to train from the deployed app.
4. Allow inbound traffic on port 5000 only from trusted addresses. The app serves plain HTTP, and predictions need no sign-in.

## Project structure

```
.
├── app.py                  FastAPI app
├── demo.py                 Runs the training pipeline
├── monitor.py              Checks new data for drift and retrains
├── simulate_drift.py       Creates demo data for the drift check
├── config/schema.yaml      Expected columns, scaling and drift settings
├── src/
│   ├── components/         One module per pipeline stage
│   ├── pipline/            Training and prediction pipelines
│   ├── entity/             Config, artifact and model classes
│   ├── configuration/      MongoDB and AWS connections
│   ├── cloud_storage/      S3 operations
│   ├── data_access/        MongoDB export
│   ├── constants/          Pipeline settings
│   └── utils/              Shared helpers, including feature encoding and splitting
├── templates/, static/     Web page
├── notebook/               Dataset, exploration and MongoDB upload
├── Dockerfile
└── .github/workflows/      CI/CD
```

## Known limitations

- The web form asks for 7 inputs. The model also uses Gender, Driving License and Vintage, which the app fills with fixed values (Male, Yes, 150), so every customer is scored as male.
- Predictions need no sign-in, and the app serves plain HTTP, so a training token sent to a remote server is not encrypted.
- Training started from the app runs on the same server, and its status is lost when the app restarts.
- Each accepted model overwrites the previous one in S3.
- A deployment causes a short outage, and a failed one is not rolled back automatically.
- Data validation does not check types, value ranges or missing values.
- Most dependencies are not version-pinned, and there are no automated tests.
- Drift checks are started by hand, and the app does not record prediction inputs, so new data has to be collected separately.
- If a retrained model is rejected, the reference data stays the same, so the same drift triggers retraining again.

## Roadmap

- Scheduled drift checks on logged prediction inputs
- Model versioning with stored metrics
- Fixes for the limitations above

## Acknowledgements

The project structure and initial pipeline are based on the [YT-MLops-Proj1](https://github.com/vikashishere/YT-MLops-Proj1) tutorial by Vikash Das.

## License

MIT. See [LICENSE](LICENSE).