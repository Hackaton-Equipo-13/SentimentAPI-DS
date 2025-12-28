import pandas as pd

# ---------------------------------------------------------
# SCRIPT DE LIMPIEZA DE DATOS - SPRINT 1 (MVP)
# ---------------------------------------------------------

# 1. Cargar el dataset
# Asegúrate de que 'test.csv' esté subido en la sección de archivos de Colab
try:
    df = pd.read_csv('test.csv')
    print("✅ Archivo 'test.csv' cargado correctamente.")
except FileNotFoundError:
    print("❌ Error: No se encuentra 'test.csv'. Súbelo al panel de la izquierda.")

# 2. FILTRADO POR IDIOMA
# El dataset original tiene inglés, alemán, japonés, etc.
# Nos quedamos SOLO con Español ('es').
df_es = df[df['language'] == 'es'].copy()
print(f"   -> Se encontraron {len(df_es)} reseñas en español.")

# 3. ELIMINAR NEUTRALES
# Las 3 estrellas confunden a los modelos simples. Las quitamos.
df_es = df_es[df_es['stars'] != 3]

# 4. CREAR ETIQUETA BINARIA (TARGET)
# Regla de Negocio:
# 1 y 2 estrellas = 0 (Negativo)
# 4 y 5 estrellas = 1 (Positivo)

def categorizar_sentimiento(stars):
    if stars <= 2:
        return 0  # Negativo
    else:
        return 1  # Positivo

# Aplicamos la función a la columna 'stars'
df_es['etiqueta'] = df_es['stars'].apply(categorizar_sentimiento)

# 5. SELECCIÓN FINAL DE COLUMNAS
# Solo necesitamos el texto y la etiqueta para entrenar.
# Renombramos 'review_body' a 'texto' para que sea más fácil de leer.
df_final = df_es[['review_body', 'etiqueta']]
df_final.columns = ['texto', 'etiqueta']

# 6. GUARDAR EL RESULTADO
nombre_archivo_salida = 'dataset_sprint1_listo.csv'
df_final.to_csv(nombre_archivo_salida, index=False)

print("\n" + "="*40)
print(f"🎉 ¡ÉXITO! Archivo generado: {nombre_archivo_salida}")
print(f"Total de filas listas para entrenar: {len(df_final)}")
print("="*40)

# Mostramos una vista previa para verificar
print("\nVista previa de los datos:")
print(df_final.head())