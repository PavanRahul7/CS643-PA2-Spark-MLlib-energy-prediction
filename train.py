"""
CS 643 Programming Assignment 2 - Parallel model training with Spark MLlib.

Trains several regression models in parallel on the Spark cluster (EMR / YARN),
evaluates each on the validation set, and saves the model with the lowest RMSE.

Models compared (all lightweight: shallow trees, small grids, 800 training rows):
  1. GeneralizedLinearRegression (Gaussian family, IRLS solver)
  2. LinearRegression (baseline required by the assignment, ElasticNet grid)
  3. GBTRegressor (gradient-boosted trees, depth 3)
  4. RandomForestRegressor (small forest, depth 10)

Usage:
  spark-submit train.py <training_csv> <validation_csv> <model_output_dir>

Example on EMR:
  spark-submit --master yarn --deploy-mode client train.py \
      s3://BUCKET/TrainingDataset.csv s3://BUCKET/ValidationDataset.csv \
      s3://BUCKET/model
"""
import sys
import time

from pyspark.sql import SparkSession

from pipeline_utils import load_csv, build_feature_stages, LABEL

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import (
    LinearRegression,
    GeneralizedLinearRegression,
    GBTRegressor,
    RandomForestRegressor,
)


def candidate_models():
    """Each entry: (name, estimator factory, parameter grid to try).

    GeneralizedLinearRegression is listed first so it is kept when it ties
    with plain LinearRegression on validation RMSE.
    """
    return [
        ("GeneralizedLinearRegression",
         lambda p: GeneralizedLinearRegression(featuresCol="features", labelCol=LABEL,
                                               family="gaussian", link="identity",
                                               maxIter=25, **p),
         [{"regParam": r} for r in (0.0, 0.001, 0.01)]),

        ("LinearRegression",
         lambda p: LinearRegression(featuresCol="features", labelCol=LABEL,
                                    maxIter=100, **p),
         [{"regParam": r, "elasticNetParam": a}
          for r in (0.0, 0.01, 0.1) for a in (0.0, 0.5)]),

        ("GBTRegressor",
         lambda p: GBTRegressor(featuresCol="features", labelCol=LABEL,
                                seed=42, maxDepth=3, **p),
         [{"maxIter": it, "stepSize": s} for it in (50, 100) for s in (0.1, 0.2)]),

        ("RandomForestRegressor",
         lambda p: RandomForestRegressor(featuresCol="features", labelCol=LABEL,
                                         seed=42, **p),
         [{"numTrees": n, "maxDepth": 10} for n in (30, 60)]),
    ]


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    train_path, val_path, model_out = sys.argv[1], sys.argv[2], sys.argv[3]

    spark = SparkSession.builder.appName("EnergyConsumption-Training").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    sc = spark.sparkContext
    print(f"Spark master: {sc.master}, default parallelism: {sc.defaultParallelism}")

    # Repartition so work is spread across all executors on the cluster.
    parts = max(sc.defaultParallelism, 4)
    train = load_csv(spark, train_path).repartition(parts).cache()
    val = load_csv(spark, val_path).cache()
    print(f"Training rows: {train.count()}, validation rows: {val.count()}")

    evaluator = RegressionEvaluator(labelCol=LABEL, predictionCol="prediction",
                                    metricName="rmse")

    results = []
    best = (None, float("inf"), None, None)  # (model, rmse, name, params)

    for name, make, grid in candidate_models():
        for params in grid:
            stages = build_feature_stages() + [make(params)]
            t0 = time.time()
            model = Pipeline(stages=stages).fit(train)
            rmse = evaluator.evaluate(model.transform(val))
            secs = time.time() - t0
            results.append((name, params, rmse, secs))
            print(f"{name:28s} {str(params):60s} RMSE={rmse:10.4f} ({secs:.1f}s)")
            # Tolerance: an earlier (listed-first) model wins near-exact ties.
            if rmse < best[1] - 1e-4:
                best = (model, rmse, name, params)

    print("\n===== Best model per algorithm (validation RMSE) =====")
    for name in dict.fromkeys(r[0] for r in results):
        r = min((x for x in results if x[0] == name), key=lambda x: x[2])
        print(f"{name:28s} RMSE={r[2]:10.4f}  params={r[1]}")

    model, rmse, name, params = best
    print(f"\nSelected model: {name} {params}  validation RMSE = {rmse:.4f}")
    model.write().overwrite().save(model_out)
    print(f"Model saved to {model_out}")

    spark.stop()


if __name__ == "__main__":
    main()
