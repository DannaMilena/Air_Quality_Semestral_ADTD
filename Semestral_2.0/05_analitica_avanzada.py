# Databricks notebook source
# MAGIC %md
# MAGIC # 05 - Analítica Avanzada: Modelo de Regresión (PySpark MLlib)
# MAGIC Reemplaza el modelo de `eda_analysis.py` (scikit-learn) por su
# MAGIC equivalente en **PySpark MLlib**, entrenado de forma distribuida.
# MAGIC
# MAGIC **Objetivo:** predecir `CO(GT)` (concentración real de monóxido de
# MAGIC carbono medida por el equipo de referencia) a partir de las
# MAGIC respuestas de los sensores de bajo costo — el caso de uso real
# MAGIC del dataset (calibración de sensores).

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "default"

df = spark.table(f"{CATALOG}.{SCHEMA}.clean_air_quality")

FEATURES = [
    "PT08_S1_CO_", 
    "PT08_S2_NMHC_", 
    "PT08_S3_NOx_",
    "PT08_S4_NO2_", 
    "PT08_S5_O3_", 
    "T", 
    "RH", 
    "AH",
]
TARGET = "CO_GT_"

model_df = df.select(*FEATURES, TARGET).na.drop()
print(f"Filas para entrenamiento: {model_df.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Partición train / test (75% / 25%)

# COMMAND ----------

train_df, test_df = model_df.randomSplit([0.75, 0.25], seed=42)
print(f"Train: {train_df.count():,}   Test: {test_df.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Pipeline: ensamblado de features + escalado

# COMMAND ----------

from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml import Pipeline

assembler = VectorAssembler(inputCols=FEATURES, outputCol="features_raw")
scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Modelo 1: Regresión Lineal

# COMMAND ----------

from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator

lr = LinearRegression(featuresCol="features", labelCol=TARGET)
pipeline_lr = Pipeline(stages=[assembler, scaler, lr])
model_lr = pipeline_lr.fit(train_df)
preds_lr = model_lr.transform(test_df)

evaluator_r2 = RegressionEvaluator(labelCol=TARGET, predictionCol="prediction", metricName="r2")
evaluator_mae = RegressionEvaluator(labelCol=TARGET, predictionCol="prediction", metricName="mae")

r2_lr = evaluator_r2.evaluate(preds_lr)
mae_lr = evaluator_mae.evaluate(preds_lr)
print(f"Regresión Lineal  ->  R2={r2_lr:.3f}   MAE={mae_lr:.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Modelo 2: Random Forest Regressor

# COMMAND ----------

from pyspark.ml.regression import RandomForestRegressor

rf = RandomForestRegressor(featuresCol="features", labelCol=TARGET, numTrees=200, seed=42)
pipeline_rf = Pipeline(stages=[assembler, scaler, rf])
model_rf = pipeline_rf.fit(train_df)
preds_rf = model_rf.transform(test_df)

r2_rf = evaluator_r2.evaluate(preds_rf)
mae_rf = evaluator_mae.evaluate(preds_rf)
print(f"Random Forest     ->  R2={r2_rf:.3f}   MAE={mae_rf:.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Importancia de variables (Random Forest)

# COMMAND ----------

import pandas as pd

rf_model = model_rf.stages[-1]
importances_pd = pd.DataFrame({
    "feature": FEATURES,
    "importancia": rf_model.featureImportances.toArray(),
}).sort_values("importancia", ascending=False)

importances_spark = spark.createDataFrame(importances_pd)
display(importances_spark)  # gráfico de barras

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Guardar resultados y predicciones para el informe / dashboard

# COMMAND ----------

resultados_pd = pd.DataFrame([
    {"modelo": "Regresión Lineal", "R2": round(r2_lr, 3), "MAE": round(mae_lr, 3)},
    {"modelo": "Random Forest",    "R2": round(r2_rf, 3), "MAE": round(mae_rf, 3)},
])
resultados_spark = spark.createDataFrame(resultados_pd)
display(resultados_spark)

(
    resultados_spark.write.format("delta").mode("overwrite")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.modelo_resultados")
)

# Muestra de predicciones reales vs. predichas (mejor modelo) para graficar
preds_sample = preds_rf.select(TARGET, "prediction").limit(500)

(
    preds_sample.write.format("delta").mode("overwrite")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.predicciones_muestra")
)

print("Tablas guardadas: modelo_resultados, predicciones_muestra")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT*FROM modelo_resultados

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT*FROM predicciones_muestra

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Siguiente paso
# MAGIC Continuar con **06_preparacion_dashboard** para dejar todas las
# MAGIC tablas "gold" listas y crear el Dashboard en la UI de Databricks.