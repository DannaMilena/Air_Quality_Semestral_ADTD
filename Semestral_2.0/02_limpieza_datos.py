# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Limpieza de Datos
# MAGIC Traduce la lógica de `data_processing.py` (pandas) a **PySpark**.
# MAGIC Pasos:
# MAGIC 1. Conversión de decimales con coma -> float
# MAGIC 2. Construcción de `timestamp` a partir de `Date` + `Time`
# MAGIC 3. Reemplazo del código de faltante `-200` por `NULL`
# MAGIC 4. Descarte de `NMHC(GT)` (>90% de faltantes)
# MAGIC 5. Imputación de faltantes por interpolación temporal
# MAGIC 6. Guardado como tabla Delta "silver"

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "default"

df = spark.table(f"{CATALOG}.{SCHEMA}.raw_air_quality")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Columnas numéricas y conversión de decimales
# MAGIC El CSV trae números como texto con coma decimal (`"12,3"`), hay que
# MAGIC reemplazar la coma por punto y castear a `double`.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

# COMMAND ----------

NUMERIC_COLS = [
    "CO_GT_",
    "PT08_S1_CO_",
    "NMHC_GT_",
    "C6H6_GT_",
    "PT08_S2_NMHC_",
    "NOx_GT_",
    "PT08_S3_NOx_",
    "NO2_GT_",
    "PT08_S4_NO2_",
    "PT08_S5_O3_",
    "T",
    "RH",
    "AH"
]

for c in NUMERIC_COLS:
    df = df.withColumn(
        c,
        F.regexp_replace(F.col(c).cast("string"), ",", ".").cast(DoubleType())
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Construcción de `timestamp`
# MAGIC `Time` viene como `HH.MM.SS` (puntos en vez de dos puntos).

# COMMAND ----------

df = df.withColumn("Time_fixed", F.regexp_replace(F.col("Time"), "\\.", ":"))
df = df.withColumn(
    "timestamp",
    F.to_timestamp(F.concat_ws(" ", F.col("Date"), F.col("Time_fixed")), 
    "yyyy-MM-dd HH:mm:ss")
)
df = df.filter(F.col("timestamp").isNotNull()).drop("Time_fixed")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Código de faltante `-200` -> `NULL`
# MAGIC Documentado por UCI como el valor usado para representar datos
# MAGIC faltantes de los sensores.

# COMMAND ----------

for c in NUMERIC_COLS:
    df = df.withColumn(c, F.when(F.col(c) == -200, None).otherwise(F.col(c)))

n_rows = df.count()
print(f"Filas después de limpiar timestamp: {n_rows:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Resumen de % de faltantes por variable (tabla "missing_summary")
# MAGIC Se guarda ANTES de imputar, para poder reportarlo en el dashboard
# MAGIC (uno de los gráficos estáticos originales de la Tarea #3).

# COMMAND ----------

missing_exprs = [
    (F.count(F.when(F.col(c).isNull(), c)) / F.lit(n_rows) * 100).alias(c)
    for c in NUMERIC_COLS
]
missing_wide = df.select(*missing_exprs)

# pivotear a formato largo (variable, pct_faltante) para graficar fácil
import pandas as pd
missing_pd = missing_wide.toPandas().T.reset_index()
missing_pd.columns = ["variable", "pct_faltante"]
missing_pd = missing_pd.sort_values("pct_faltante", ascending=False)
missing_df = spark.createDataFrame(missing_pd)

display(missing_df)

(
    missing_df.write.format("delta").mode("overwrite")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.missing_summary")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Descartar `NMHC(GT)` e imputar el resto
# MAGIC Spark no tiene interpolación temporal nativa como `pandas.interpolate`,
# MAGIC así que se usa la **API de pandas sobre Spark** (`pyspark.pandas`),
# MAGIC que ejecuta de forma distribuida pero permite reusar `interpolate()`.
# MAGIC Para datasets muy grandes, la alternativa 100% Spark es usar
# MAGIC `Window` + `last`/`first` con `ignorenulls=True` (forward/backward fill),
# MAGIC que se muestra comentada más abajo como referencia.

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql import functions as F

cols_to_impute = [c for c in NUMERIC_COLS if c != "NMHC_GT"]
# Forward Fill
w_fwd = Window.orderBy("timestamp").rowsBetween(
    Window.unboundedPreceding, 
    0
)
for c in cols_to_impute:
    df = df.withColumn(
        c,
        F.last(c, ignorenulls=True).over(w_fwd)
    )

# Backward Fill
w_bwd = Window.orderBy("timestamp").rowsBetween(
    0,
    Window.unboundedFollowing
)
for c in cols_to_impute:
    df = df.withColumn(
        c,
        F.first(c, ignorenulls=True).over(w_bwd)
    )

# COMMAND ----------

df.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Variables auxiliares de calendario

# COMMAND ----------

df = (
    df
    .withColumn("mes", F.month("timestamp"))
    .withColumn("hora", F.hour("timestamp"))
    .withColumn("dia_semana", F.date_format("timestamp", "EEEE"))
)


# COMMAND ----------

display(df.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Guardar tabla "clean" (limpia e imputada)

# COMMAND ----------

(
    df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.clean_air_quality")
)

print(f"Tabla creada: {CATALOG}.{SCHEMA}.clean_air_quality")
print(f"Filas finales: {df.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Siguiente paso
# MAGIC Continuar con **03_analisis_exploratorio** sobre `clean_air_quality`.