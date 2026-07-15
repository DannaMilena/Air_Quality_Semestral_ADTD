# Databricks notebook source
# MAGIC %md
# MAGIC # 06 - Preparación del Dashboard
# MAGIC Este notebook no crea el dashboard (eso se hace en la UI de
# MAGIC Databricks, sección **Dashboards** / Lakeview), pero deja listas
# MAGIC y verificadas todas las tablas "gold" que el dashboard va a usar
# MAGIC como fuente de datos, además de un checklist de qué construir.

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "default"
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Verificación de todas las tablas generadas

# COMMAND ----------

tablas = [
    "clean_air_quality",       # tabla base limpia
    "missing_summary",          # % faltantes por variable
    "correlation_matrix",       # matriz de correlación
    "resumen_mensual",     # promedios por mes
    "resumen_horario",     # promedios por hora
    "modelo_resultados",   # R2 / MAE de los modelos
    "predicciones_muestra",# real vs. predicho
]

for t in tablas:
    try:
        n = spark.table(t).count()
        print(f"OK   {t:30s} -> {n:,} filas")
    except Exception as e:
        print(f"FALTA {t:30s} -> {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. KPI final para la tarjeta principal del dashboard

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE kpis AS
# MAGIC SELECT
# MAGIC   ROUND(AVG(`CO_GT_`), 2) AS co_promedio_general,
# MAGIC   ROUND(MAX(`CO_GT_`), 2) AS co_maximo_registrado,
# MAGIC   ROUND(AVG(T), 2)        AS temperatura_promedio,
# MAGIC   COUNT(*)                AS total_observaciones
# MAGIC FROM clean_air_quality;
# MAGIC
# MAGIC SELECT * FROM kpis;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Checklist para armar el Dashboard en la UI de Databricks
# MAGIC
# MAGIC Ir a **Dashboards > Create Dashboard** (Lakeview) y agregar, como
# MAGIC mínimo, lo que pide la guía del proyecto (3-5 gráficos, 1-2
# MAGIC filtros, 2-4 indicadores, interpretación textual):
# MAGIC
# MAGIC | # | Elemento | Fuente (tabla) | Tipo de visual |
# MAGIC |---|----------|----------------|-----------------|
# MAGIC | 1 | CO promedio general | `kpis` | Indicador (Counter) |
# MAGIC | 2 | Total de observaciones | `kpis` | Indicador (Counter) |
# MAGIC | 3 | Total de anomalías detectadas | `kpis` | Indicador (Counter) |
# MAGIC | 4 | Serie de tiempo de CO/NOx/NO2 por mes | `resumen_mensual` | Línea |
# MAGIC | 5 | Perfil horario de contaminación | `resumen_horario` | Línea o barras |
# MAGIC | 6 | % de faltantes por variable | `missing_summary` | Barras |
# MAGIC | 7 | Matriz de correlación | `correlation_matrix` | Heatmap |
# MAGIC | 8 | Real vs. predicho (modelo) | `predicciones_muestra` | Dispersión (scatter) |
# MAGIC | 9 | Comparación de modelos (R2/MAE) | `modelo_resultados` | Tabla o barras |
# MAGIC
# MAGIC **Filtros sugeridos** (agregar como "Filter" en Lakeview, enlazado
# MAGIC a `clean_air_quality` o `resumen_mensual`):
# MAGIC - Rango de fechas / mes
# MAGIC - Variable de contaminante (CO, NOx, NO2, benceno)
# MAGIC
# MAGIC **Interpretación textual:** agregar un widget de texto (Markdown) en
# MAGIC el dashboard resumiendo el hallazgo principal, por ejemplo: qué
# MAGIC horas/meses tienen peor calidad de aire y qué tan bien predice el
# MAGIC modelo el CO real a partir de los sensores.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Publicar el dashboard
# MAGIC 1. En el dashboard, clic en **Share** y ajustar el permiso a
# MAGIC    "Can view" para **todos los usuarios del workspace / público**,
# MAGIC    según lo que permita tu plan de Databricks Free Edition.
# MAGIC 2. Clic en **Publish** para generar el enlace público del
# MAGIC    dashboard — ese es el link que se entrega en el documento final.
# MAGIC 3. Copiar el link publicado y pegarlo en el README.txt del
# MAGIC    repositorio y en el documento IEEE del proyecto.