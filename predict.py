"""
CS 643 Programming Assignment 2 - Prediction application (single machine).

Loads the trained PipelineModel and prints the RMSE on a test file.

Usage:
  python predict.py <test_csv> [model_dir]
  (model_dir defaults to ./model, or the MODEL_PATH environment variable)
"""
import os
import sys

from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator

from pipeline_utils import load_csv, LABEL


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    test_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("MODEL_PATH", "model")

    spark = (SparkSession.builder
             .appName("EnergyConsumption-Prediction")
             .master(os.environ.get("SPARK_MASTER", "local[*]"))
             .config("spark.ui.enabled", "false")
             .config("spark.driver.memory", "1g")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    model = PipelineModel.load(model_path)
    test = load_csv(spark, test_path)
    predictions = model.transform(test)

    rmse = RegressionEvaluator(labelCol=LABEL, predictionCol="prediction",
                               metricName="rmse").evaluate(predictions)

    print(f"Model: {type(model.stages[-1]).__name__}")
    print(f"Rows evaluated: {test.count()}")
    print(f"RMSE: {rmse:.4f}")
    spark.stop()


if __name__ == "__main__":
    main()
