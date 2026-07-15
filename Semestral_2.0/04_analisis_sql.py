# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Análisis con SQL
# MAGIC Consultas SQL sobre la tabla `clean_air_quality` para responder
# MAGIC preguntas de negocio. Estas mismas consultas se reutilizan como
# MAGIC fuente de datos de los gráficos del **Dashboard de Databricks**
# MAGIC (notebook 06).

# COMMAND ----------

# MAGIC %sql
# MAGIC USE CATALOG workspace;
# MAGIC USE SCHEMA default;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Promedio de contaminantes por mes

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   mes,
# MAGIC   ROUND(AVG(`CO_GT_`), 3)   AS co_promedio,
# MAGIC   ROUND(AVG(`NOx_GT_`), 3)  AS nox_promedio,
# MAGIC   ROUND(AVG(`NO2_GT_`), 3)  AS no2_promedio,
# MAGIC   ROUND(AVG(`C6H6_GT_`), 3) AS benceno_promedio,
# MAGIC   COUNT(*) AS observaciones
# MAGIC FROM clean_air_quality
# MAGIC GROUP BY mes
# MAGIC ORDER BY mes;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Perfil horario de contaminación (¿a qué hora del día es peor?)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   hora,
# MAGIC   ROUND(AVG(`CO_GT_`), 3)  AS co_promedio,
# MAGIC   ROUND(AVG(`NOx_GT_`), 3) AS nox_promedio,
# MAGIC   ROUND(AVG(T), 2)         AS temperatura_promedio
# MAGIC FROM clean_air_quality
# MAGIC GROUP BY hora
# MAGIC ORDER BY hora;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Comparación entre días de semana y fin de semana

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   dia_semana,
# MAGIC   ROUND(AVG(`CO_GT_`), 3)  AS co_promedio,
# MAGIC   ROUND(AVG(`NOx_GT_`), 3) AS nox_promedio,
# MAGIC   COUNT(*) AS observaciones
# MAGIC FROM clean_air_quality
# MAGIC GROUP BY dia_semana
# MAGIC ORDER BY co_promedio DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Top 10 días con mayor concentración de CO
# MAGIC (útil como tabla de "alertas" en el dashboard)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   DATE(timestamp) AS fecha,
# MAGIC   ROUND(AVG(`CO_GT_`), 3) AS co_promedio_dia,
# MAGIC   ROUND(MAX(`CO_GT_`), 3) AS co_maximo_dia
# MAGIC FROM clean_air_quality
# MAGIC GROUP BY DATE(timestamp)
# MAGIC ORDER BY co_promedio_dia DESC
# MAGIC LIMIT 10;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Indicadores resumen (KPIs) para el dashboard

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   ROUND(AVG(`CO_GT_`), 2)     AS co_promedio_general,
# MAGIC   ROUND(MAX(`CO_GT_`), 2)     AS co_maximo_registrado,
# MAGIC   ROUND(AVG(T), 2)            AS temperatura_promedio,
# MAGIC   COUNT(*)                    AS total_observaciones,
# MAGIC   MIN(DATE(timestamp))        AS fecha_inicio,
# MAGIC   MAX(DATE(timestamp))        AS fecha_fin
# MAGIC FROM clean_air_quality;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Guardar vistas materializadas para el dashboard
# MAGIC Se guardan como tablas Delta "gold" (capa lista para consumo) para
# MAGIC que el Dashboard de Databricks las use directamente sin recalcular.

# COMMAND ----------

spark.sql("""
CREATE OR REPLACE TABLE resumen_mensual AS
SELECT
  mes,
  ROUND(AVG(`CO_GT_`), 3)   AS co_promedio,
  ROUND(AVG(`NOx_GT_`), 3)  AS nox_promedio,
  ROUND(AVG(`NO2_GT_`), 3)  AS no2_promedio,
  ROUND(AVG(`C6H6_GT_`), 3) AS benceno_promedio,
  COUNT(*) AS observaciones
FROM clean_air_quality
GROUP BY mes
""")

spark.sql("""
CREATE OR REPLACE TABLE resumen_horario AS
SELECT
  hora,
  ROUND(AVG(`CO_GT_`), 3)  AS co_promedio,
  ROUND(AVG(`NOx_GT_`), 3) AS nox_promedio,
  ROUND(AVG(T), 2)         AS temperatura_promedio
FROM clean_air_quality
GROUP BY hora
""")

print("Tablas creadas: resumen_mensual, resumen_horario")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Siguiente paso
# MAGIC Continuar con **05_analitica_avanzada** para el modelo de Machine
# MAGIC Learning (regresión) con PySpark MLlib.