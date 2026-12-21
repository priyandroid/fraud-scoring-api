"""MLflow pyfunc wrapper so every registered version is loadable with
`mlflow.pyfunc.load_model("models:/fraud-scorer@champion")`."""
from __future__ import annotations

import mlflow.pyfunc
import pandas as pd

from fraud.scorer import Scorer


class ScorerPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.scorer = Scorer.load(context.artifacts["scorer"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        return self.scorer.predict_proba(model_input)
