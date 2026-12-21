API_URL ?= http://localhost:8080
USERS ?= 50
DURATION ?= 2m
export MLFLOW_DISABLE_AGENT_HINT=1

.PHONY: install data train train-synthetic export test serve replay drift shadow monitor loadtest dashboard mlflow-ui

install:
	pip install -r requirements.txt

data:  ## needs a Kaggle API token and the competition rules accepted on kaggle.com
	mkdir -p data/raw
	kaggle competitions download -c ieee-fraud-detection -p data/raw
	cd data/raw && unzip -o ieee-fraud-detection.zip && rm ieee-fraud-detection.zip

train:            ## real IEEE-CIS data
	python -m training.train
	python -m training.export

train-synthetic:  ## schema-identical synthetic data, for a dry run
	python -m training.train --synthetic
	python -m training.export

test:
	LOG_PREDICTIONS_STDOUT=false pytest

serve:
	LOG_PREDICTIONS_STDOUT=false uvicorn app.main:app --host 0.0.0.0 --port 8080 --workers 1 --no-access-log

replay:
	python -m monitoring.replay --api-url $(API_URL)

drift:
	python -m monitoring.drift

shadow:
	python -m monitoring.shadow_compare

monitor: replay drift shadow

loadtest:
	locust -f loadtest/locustfile.py --host $(API_URL) --headless -u $(USERS) -r 10 -t $(DURATION) \
	    --csv reports/locust --html reports/locust_report.html --only-summary
	python -m loadtest.summarize reports/locust_stats.csv --label "$(API_URL), $(USERS) users"

dashboard:
	evidently ui --workspace workspace --port 8000

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
