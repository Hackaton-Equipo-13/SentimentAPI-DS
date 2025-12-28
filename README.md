# 🧠 SentimentAPI - Módulo de Data Science (Sprint 1)

Este directorio contiene el pipeline de Machine Learning para el proyecto **SentimentAPI** (Hackathon No Country - Edición ONE).

El objetivo es proveer un modelo de **Análisis de Sentimientos** ligero y eficiente, exportado en formato **ONNX**, para ser embebido directamente en un Backend Java (Spring Boot) sin necesidad de microservicios externos.

## 📂 Estructura del Repositorio

| Archivo | Descripción |
| :--- | :--- |
| `dataset_sprint1_listo.csv` | **Dataset Procesado**: 4,000 reseñas limpias en español, balanceadas (50% Neg / 50% Pos). |
| `data_cleaning.py` | **Script ETL**: Código utilizado para limpiar los datos crudos, filtrar por idioma (ES) y binarizar etiquetas. |
| `visualization.py` | **EDA (Análisis Exploratorio)**: Genera gráficas de distribución y nubes de palabras para auditar los datos. |
| `train_and_export.py` | **Entrenamiento**: Entrena el modelo (Regresión Logística + TF-IDF) y lo serializa a ONNX. |
| `sentiment_pipeline.onnx` | **Artefacto Final**: El modelo binario listo para producción en Java. |

## 🛠️ Requisitos e Instalación

Para replicar el entorno de desarrollo localmente (o en Google Colab), instala las dependencias necesarias:

```bash
pip install pandas scikit-learn skl2onnx numpy matplotlib seaborn wordcloud