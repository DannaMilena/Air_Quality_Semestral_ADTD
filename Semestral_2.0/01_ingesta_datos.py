# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Ingesta de Datos
# MAGIC **Proyecto Final - Analítica de Datos en Databricks**
# MAGIC Dataset: *Air Quality* (UCI Machine Learning Repository)
# MAGIC https://archive.ics.uci.edu/dataset/360/air+quality
# MAGIC
# MAGIC En este notebook se carga el archivo CSV crudo a un Volumen de Unity
# MAGIC Catalog (o DBFS) y se lee con PySpark, dejando el resultado disponible
# MAGIC como una tabla temporal para el siguiente notebook.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuración de rutas
# MAGIC En Databricks Free Edition, sube el archivo `AirQualityUCI.csv` usando
# MAGIC **Catalog > Create > Upload file to volume** y ajusta la ruta de abajo.
# MAGIC Ejemplo de ruta de Volumen (Unity Catalog):
# MAGIC
# MAGIC `/Volumes/workspace/default/air_quality/AirQualityUCI.csv`
# MAGIC

# COMMAND ----------

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
import re

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "default"
VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/air_quality/AirQualityUCI.csv"

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Lectura del CSV crudo
# MAGIC El archivo original usa `;` como separador y `,` como separador
# MAGIC decimal (formato europeo), igual que en la Tarea #3.

# COMMAND ----------

raw_df = (
    spark.read.format("csv")
    .option("header", "true")
    .option("sep", ";")
    .option("inferSchema", "true")
    # Spark no soporta 'decimal=","' nativo como pandas -> se lee como string
    # y se convierte en el notebook de limpieza (02_limpieza_datos).
    .load(VOLUME_PATH)
)

print(f"Filas leídas: {raw_df.count():,}")
print(f"Columnas: {len(raw_df.columns)}")
raw_df.printSchema()

# COMMAND ----------

display(raw_df.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Eliminar columnas vacías generadas por el CSV original
# MAGIC El archivo trae dos columnas `Unnamed: 15` / `Unnamed: 16` totalmente
# MAGIC vacías (artefacto del export original de UCI).

# COMMAND ----------

cols_to_drop = [c for c in raw_df.columns if c.strip() == "" or c.lower().startswith("_c") or "unnamed" in c.lower()]
raw_df = raw_df.drop(*cols_to_drop)
raw_df = raw_df.filter(F.col("Date").isNotNull())

print("Columnas eliminadas:", cols_to_drop)
print(f"Filas tras quitar vacías: {raw_df.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Guardar la datos crudos como tabla Delta
# MAGIC Se guarda tal cual, sin transformar valores, para dejar trazabilidad
# MAGIC completa del dato de origen.

# COMMAND ----------

def standardize_columns(df: DataFrame) -> DataFrame:
    """
    Normaliza nombres de columnas para que sean compatibles con Delta/Spark SQL.

    Reemplaza caracteres especiales por '_'
    y elimina caracteres que puedan causar problemas.
    """

    for c in df.columns:
        new_name = re.sub(r"[^a-zA-Z0-9_]", "_", c)

        # evita nombres repetidos por reemplazos
        df = df.withColumnRenamed(c, new_name)

    return df

# COMMAND ----------

raw_df = standardize_columns(raw_df)
(
    raw_df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.raw_air_quality")
)

print(f"Tabla creada: {CATALOG}.{SCHEMA}.raw_air_quality")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM workspace.default.raw_air_quality LIMIT 10;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Siguiente paso
# MAGIC Continuar con el notebook **02_limpieza_datos**, que toma la tabla
# MAGIC `raw_air_quality` y produce la tabla `clean_air_quality` limpia.