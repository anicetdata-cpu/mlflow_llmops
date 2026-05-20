import os
import mlflow
import pandas as pd

os.environ["MLFLOW_TRACKING_URI"] = "https://dagshub.com/anicetdata-cpu/mlflow_llmops.mlflow"
os.environ["MLFLOW_TRACKING_USERNAME"]="anicetdata-cpu"
os.environ["MLFLOW_TRACKING_PASSWORD"]="Azegha2002#"

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])

eval_data = pd.DataFrame({
    "question": [
        "What is MLflow?",
        "What is Spark?",
    ],
    "ground_truth": [
        "MLflow is an open-source platform for managing ML lifecycle.",
        "Apache Spark is a distributed big data processing system.",
    ],
})

with mlflow.start_run():

    logged_model_info = mlflow.langchain.log_model(
        lc_model="chain.py",
        artifact_path="model",
        input_example={
            "question": "What is MLflow?"
        }
    )

    results = mlflow.evaluate(
        model=logged_model_info.model_uri,
        data=eval_data,
        targets="ground_truth",
        model_type="question-answering",
        extra_metrics=[
            mlflow.metrics.toxicity(),
            mlflow.metrics.latency(),
            mlflow.metrics.genai.answer_similarity(),
        ]
    )

    print(results.metrics)