# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Análisis Exploratorio de Datos (EDA)
# MAGIC Equivalente en PySpark de los gráficos reactivos/estáticos que
# MAGIC estaban en `app.py` (Dash): serie de tiempo, histograma, boxplot
# MAGIC mensual, correlación y faltantes.
# MAGIC
# MAGIC En Databricks, `display(df)` habilita directamente el motor de
# MAGIC gráficos integrado (sin necesidad de Plotly/Dash).

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "default"

df = spark.table(f"{CATALOG}.{SCHEMA}.clean_air_quality")
print(f"Filas: {df.count():,}  Columnas: {len(df.columns)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Estadísticos descriptivos

# COMMAND ----------

NUMERIC_COLS = [
    "CO_GT_",
    "PT08_S1_CO_",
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

display(
    df.select(NUMERIC_COLS)
      .describe()
      .toPandas()
      .set_index("summary")
      .T
      .reset_index()
      .rename(columns={"index": "variable"})
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Serie de tiempo (agregación diaria)
# MAGIC Selecciona la variable en el widget y corre la celda para
# MAGIC actualizar el gráfico. Usa `display()` -> tipo de gráfico "Line".

# COMMAND ----------

dbutils.widgets.dropdown("variable", "CO_GT_", NUMERIC_COLS, "Variable de análisis")

# COMMAND ----------

from pyspark.sql import functions as F

variable = dbutils.widgets.get("variable")

serie_diaria = (
    df.groupBy(F.to_date("timestamp").alias("fecha"))
    .agg(F.avg(variable).alias(variable))
    .orderBy("fecha")
)
display(serie_diaria) 

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Distribución (histograma) de la variable seleccionada

# COMMAND ----------

display(df.select(variable))  # elegir "Histogram" en la UI de display()

# COMMAND ----------

from pyspark.sql.functions import skewness, kurtosis

stats_row = df.select(
    skewness(variable).alias("asimetria"),
    kurtosis(variable).alias("curtosis"),
).first()
print(f"Asimetría de {variable}: {stats_row['asimetria']:.3f}")
print(f"Curtosis de {variable}: {stats_row['curtosis']:.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Boxplot mensual
# MAGIC `display()` no dibuja boxplots nativamente sobre datos crudos con
# MAGIC muchas filas de forma eficiente; se calculan los cuartiles con
# MAGIC `approxQuantile` por mes (distribuido) y se grafican como barras
# MAGIC de rango, o se usa el tipo "Box plot" del editor visual de `display()`
# MAGIC directamente sobre una muestra.

# COMMAND ----------

MESES_ES = {
    1: "Ene", 2: "Feb", 3: "Mar", 4: "Abr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Ago", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dic",
}
meses_udf = F.udf(lambda m: MESES_ES.get(m, str(m)))

box_sample = df.select("mes", variable).withColumn("mes_nombre", meses_udf("mes"))
display(box_sample)  # elegir "Box plot", eje X = mes_nombre, eje Y = variable

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Matriz de correlación entre variables

# COMMAND ----------

from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation
import pandas as pd

assembler = VectorAssembler(inputCols=NUMERIC_COLS, outputCol="features", handleInvalid="skip")
vector_df = assembler.transform(df).select("features")
corr_matrix = Correlation.corr(vector_df, "features").head()[0].toArray()

corr_pd = pd.DataFrame(corr_matrix, index=NUMERIC_COLS, columns=NUMERIC_COLS).round(2)
corr_spark = spark.createDataFrame(corr_pd.reset_index().rename(columns={"index": "variable"}))
display(corr_spark)  # elegir "Heatmap" o exportar como imagen para el informe

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Porcentaje de valores faltantes por variable
# MAGIC Ya calculado en el notebook 02 y guardado en `missing_summary`.

# COMMAND ----------

display(spark.table(f"{CATALOG}.{SCHEMA}.missing_summary"))  # gráfico de barras

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Guardar tabla de correlación (para el notebook de dashboard)

# COMMAND ----------

(
    corr_spark.write.format("delta").mode("overwrite")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.correlation_matrix")
)
print("Tabla de correlación guardada.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Siguiente paso
# MAGIC Continuar con **04_analisis_sql** para las consultas analíticas
# MAGIC en SQL que alimentarán directamente el dashboard.