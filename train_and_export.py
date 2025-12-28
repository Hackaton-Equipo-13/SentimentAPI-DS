!pip install skl2onnx



import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Librerías para exportar a ONNX (La clave para Java)
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType

# 1. CARGAR DATOS
print("🔄 Cargando dataset...")
try:
    df = pd.read_csv('dataset_sprint1_listo.csv')
    # Asegurarnos de que no haya nulos
    df = df.dropna(subset=['texto', 'etiqueta'])
    print(f"✅ Datos cargados: {len(df)} registros.")
except FileNotFoundError:
    print("❌ Error: Sube primero el archivo 'dataset_sprint1_listo.csv'")
    exit()

# 2. SEPARAR TRAIN (80%) Y TEST (20%)
X = df['texto']
y = df['etiqueta']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. CREAR EL PIPELINE (La Arquitectura del Modelo)
# Usamos TF-IDF (para entender texto) + Regresión Logística (simple y rápida para Java)
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer()),  # Convierte texto a números
    ('classifier', LogisticRegression()) # Decide si es 0 o 1
])

# 4. ENTRENAR ("El Aprendizaje")
print("🧠 Entrenando el modelo...")
pipeline.fit(X_train, y_train)

# 5. EVALUAR
# Vemos qué tan bueno es antes de exportarlo
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n📊 Precisión del modelo: {accuracy:.2f} (Un {accuracy*100}% de aciertos)")
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred))

# 6. EXPORTAR A ONNX (El paso crítico para Matías Martínez)
print("\n📦 Exportando a ONNX para el Backend...")

# Definimos que la entrada del modelo será un String (texto)
initial_type = [('string_input', StringTensorType([None, 1]))]

# Convertimos el pipeline de Sklearn a ONNX
onnx_model = convert_sklearn(pipeline, initial_types=initial_type)

# Guardamos el archivo binario
nombre_modelo = "sentiment_pipeline.onnx"
with open(nombre_modelo, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"🎉 ¡ÉXITO! Modelo guardado como: {nombre_modelo}")
print("👉 Este es el archivo que debes pasarle al equipo de Backend.")