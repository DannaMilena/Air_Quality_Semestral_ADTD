		Air Quality Dashboard — Proyecto Final

Curso: Análisis de Datos y Toma de Decisiones en Computación
Grupo: 1IL-133 — 1er Semestre 2026
Dataset: [Air Quality — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/360/air+quality)
(De Vito, S. et al., 2008. DOI: 10.24432/C59K5F)

Autores:	Danna Medrano
		Nathanael Villar
		Elizabeth Archibold
		Ester García
		Emily Morales


	Descripción

Dashboard interactivo construido con PySpark + Pandas + Matplotlib + MLlib y
montado en GitHub para su despliegue en Databricks. Se trabajó con el dataset
Air Quality del UCI ML Repository, con el propósito de mostrar estadísticos
relacionados con la composición del aire y aplicar un modelo de aprendizaje
para ver su eficacia en colaboración de sensores de baja calidad.



	Estructura del repositorio

.
├── 01_ingesta_datos
├── 02_limpieza_datos
├── 03_analisis_exploratorio
├── 04_analisis_sql
├── 05_analitica_avanzada
├── 06_preparacion_dashboard
└── README.txt


	Contenido del dashboard

A. Datos y estadísticas:
  1. Total de registros
  2. Promedio de CO
  3. Promedio de NO2
  4. R2 del modelo
  5. Error absoluto mediano (MAE)

B. Gráficas:
  1. Promedio mensual de CO
  2. Promedio mensual de NO2
  3. Evolución del CO en el tiempo
  4. Evolución del NO2 en el tiempo
  5. Valores reales frente a valores predichos
  6. Matriz de correlación