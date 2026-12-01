# Vehicle Insurance Response Prediction — MLOps Pipeline

Predicts whether a customer is likely to be interested in buying vehicle insurance. The project covers the full path from data in MongoDB to a trained model in AWS S3, served by a FastAPI web app and deployed to EC2 with GitHub Actions.

## Results

Dataset: 381,109 customer records, of which 12.3% responded positively. The metrics below come from a local training run, measured on a test set of 95,298 rows that is never used for training or tuning.

| Metric | Tuned threshold (0.75) | Default threshold (0.50) |
|---|---|---|
| F1 | **0.451** | 0.426 |
| Precision | 0.317 | 0.276 |
| Recall | 0.782 | 0.932 |

ROC-AUC is 0.851 (it does not depend on the threshold).

At the tuned threshold the model finds about 78% of interested customers, and the customers it flags respond about 2.6 times as often as average. Accuracy is not reported because predicting "no" for everyone would already score about 88%.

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
```

| Stage | What it does |
|---|---|
| Ingestion | Exports the MongoDB collection and splits it into training (about 75%) and test (about 25%) data |
| Validation | Checks the number of columns and that the required columns are present |
| Transformation | Encodes categories, holds out 20% of the training data for validation, scales numeric features, and applies SMOTEENN to the remaining training data |
| Training | Trains a random forest, picks the decision threshold with the best validation F1, and fails the run if that F1 is below 0.35 |
| Evaluation | Scores the new model and the current S3 model on the same test set |
| Push | Uploads the new model to S3 if it was accepted |

### Evaluation rules

- **Fixed test set.** Each row is assigned to training or test by a hash of its feature values. A row stays on the same side in every run, even after new data is added, and identical rows never appear on both sides.
- **No resampled evaluation data.** Only training data is resampled. Validation and test data keep the real class balance.
- **Promotion gate.** A new model replaces the current one only if its F1 is more than 0.02 higher. If there is no current model, the new one is accepted.
- **Fail closed.** If S3 cannot be checked, the run stops instead of promoting the new model.

## Tech stack

Python 3.10, scikit-learn, imbalanced-learn, pandas, FastAPI, MongoDB Atlas, AWS (S3, ECR, EC2), Docker and GitHub Actions.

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

Open <http://localhost:5000>. A model must already be in S3, so train first. The **Train Model** button (the `/train` route) runs the same pipeline.

## Deployment

A push to `main` runs [`.github/workflows/aws.yaml`](.github/workflows/aws.yaml), which builds the Docker image and pushes it to Amazon ECR. A self-hosted runner on EC2 then pulls the image, replaces the running container, and fails the run if the app does not respond on port 5000.

1. Create an ECR repository and an EC2 instance with Docker installed.
2. Register the instance as a self-hosted GitHub Actions runner.
3. Add these repository secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `ECR_REPO`, `MONGODB_URL`.
4. Allow inbound traffic on port 5000 only from trusted addresses, because the app has no authentication.

## Project structure

```
.
├── app.py                  FastAPI app
├── demo.py                 Runs the training pipeline
├── config/schema.yaml      Expected columns and scaling settings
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
- The app downloads the model from S3 for every prediction.
- Training runs inside the web request, and the app has no authentication.
- Each accepted model overwrites the previous one in S3.
- A deployment causes a short outage, and a failed one is not rolled back automatically.
- Data validation does not check types, value ranges or missing values.
- Dependencies are not version-pinned, and there are no automated tests.

## Roadmap

- Data drift detection with Evidently
- Automatic retraining when drift exceeds a threshold
- Model versioning with stored metrics
- Fixes for the limitations above

## Acknowledgements

The project structure and initial pipeline are based on the [YT-MLops-Proj1](https://github.com/vikashishere/YT-MLops-Proj1) tutorial by Vikash Das.

## License

MIT. See [LICENSE](LICENSE).