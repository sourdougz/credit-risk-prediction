# Credit Risk Assessment

A local web app that reviews a loan applicant with a small multi-agent workflow. It validates applicant data, estimates probability of default, and returns a recommendation with explanations.

## Requirements

- Python 3.10 or newer
- pip

## Setup

From the project directory, install the dependencies:

```bash
python3 -m pip install -r requirements.txt
```

The repository includes a sample dataset and trained models. To regenerate the models, run:

```bash
python3 models/train.py
```

## Run

Start the web app and API:

```bash
python3 -m uvicorn src.api.app:app --reload
```

Open [http://localhost:8000](http://localhost:8000). Stop the server with `Ctrl+C`.

## Use the dashboard

1. Enter the applicant’s income, debt, loan, credit, and employment details, or choose a sample profile.
2. Choose a model and select **Run assessment**.
3. Review the risk estimate, recommendation, explanations, and validation notes.

The affordability snapshot updates as monthly income and debt change. Applicant information is sent to the local API running on your machine.

## API documentation

With the server running, open [http://localhost:8000/docs](http://localhost:8000/docs) for interactive API documentation.

## Project layout

- `dashboard/` — web interface
- `src/api/` — FastAPI endpoints
- `src/agents/` — validation, risk prediction, and report agents
- `src/pipeline/` — model retraining and governance checks
- `models/` — training code and saved models
- `data/` — sample credit data
