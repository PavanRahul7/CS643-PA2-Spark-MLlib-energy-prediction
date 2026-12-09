"""Shared data loading and feature engineering for training and prediction."""
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler

LABEL = "label"

# Canonical column names (after cleaning) -> internal names
COLUMN_MAP = {
    "buildingtype": "building_type",
    "squarefootage": "square_footage",
    "numberofoccupants": "occupants",
    "appliancesused": "appliances",
    "averagetemperature": "avg_temp",
    "dayofweek": "day_of_week",
    "energyconsumption": LABEL,
}
CATEGORICAL = ["building_type", "day_of_week"]
NUMERIC = ["square_footage", "occupants", "appliances", "avg_temp"]


def _clean(name):
    """Make header matching robust to quotes, spaces, underscores and case."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


def load_csv(spark, path):
    df = spark.read.option("header", True).option("inferSchema", False).csv(path)
    for col in df.columns:
        key = _clean(col)
        if key in COLUMN_MAP:
            df = df.withColumnRenamed(col, COLUMN_MAP[key])
    missing = [c for c in CATEGORICAL + NUMERIC + [LABEL] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}. Found: {df.columns}")
    for c in NUMERIC + [LABEL]:
        df = df.withColumn(c, F.col(c).cast(DoubleType()))
    for c in CATEGORICAL:
        df = df.withColumn(c, F.trim(F.col(c)))
    return df.dropna(subset=NUMERIC + [LABEL] + CATEGORICAL)


def build_feature_stages(scaled=False):
    """StringIndexer + OneHotEncoder for categoricals, VectorAssembler for all."""
    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
                for c in CATEGORICAL]
    encoder = OneHotEncoder(inputCols=[f"{c}_idx" for c in CATEGORICAL],
                            outputCols=[f"{c}_vec" for c in CATEGORICAL],
                            handleInvalid="keep")
    assembler = VectorAssembler(inputCols=NUMERIC + [f"{c}_vec" for c in CATEGORICAL],
                                outputCol="features")
    stages = indexers + [encoder, assembler]
    if scaled:
        stages.append(StandardScaler(inputCol="features", outputCol="scaledFeatures",
                                     withMean=True, withStd=True))
    return stages
