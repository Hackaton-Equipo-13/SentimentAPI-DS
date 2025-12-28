import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# 1. Cargar el dataset
try:
    df = pd.read_csv('dataset_sprint1_listo.csv')
    print("✅ Datos cargados correctamente.")
except:
    print("⚠️ No se encontró el archivo. Asegúrate de subir 'dataset_sprint1_listo.csv'")

# Configuración de estilo
sns.set_style("whitegrid")

# -------------------------------------------------------
# GRÁFICO 1: BARRAS (Cantidad de Negativos vs Positivos)
# -------------------------------------------------------
plt.figure(figsize=(8, 5)) # Crear figura nueva
ax = sns.countplot(x='etiqueta', data=df, palette=['#FF6B6B', '#4ECDC4']) # Rojo y Turquesa

plt.title('Distribución de Sentimientos (Cantidad)', fontsize=15)
plt.xlabel('Sentimiento (0=Negativo, 1=Positivo)', fontsize=12)
plt.ylabel('Cantidad de Reseñas', fontsize=12)
plt.xticks([0, 1], ['Negativo (0)', 'Positivo (1)'])

# Poner los números encima de las barras
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                ha = 'center', va = 'center', xytext = (0, 10), textcoords = 'offset points')

plt.show() # IMPORTANTE: Cierra y muestra este gráfico antes de seguir

# -------------------------------------------------------
# GRÁFICO 2: PASTEL (Porcentaje)
# -------------------------------------------------------
plt.figure(figsize=(6, 6)) # Crear figura nueva
conteo = df['etiqueta'].value_counts()
plt.pie(conteo, labels=['Negativo', 'Positivo'], autopct='%1.1f%%', 
        colors=['#FF6B6B', '#4ECDC4'], startangle=90, explode=(0.05, 0))
plt.title('Proporción de Sentimientos', fontsize=15)

plt.show() # Muestra el pastel

# -------------------------------------------------------
# GRÁFICO 3: NUBE DE PALABRAS NEGATIVAS
# -------------------------------------------------------
# Juntar todo el texto de los negativos
texto_negativo = " ".join(review for review in df[df['etiqueta']==0]['texto'])

wordcloud_neg = WordCloud(width=800, height=400, background_color='white', colormap='Reds').generate(texto_negativo)

plt.figure(figsize=(10, 5)) # Crear figura nueva
plt.imshow(wordcloud_neg, interpolation='bilinear')
plt.axis('off')
plt.title('Palabras más comunes en Reseñas NEGATIVAS', fontsize=15)

plt.show() # Muestra la nube roja

# -------------------------------------------------------
# GRÁFICO 4: NUBE DE PALABRAS POSITIVAS
# -------------------------------------------------------
# Juntar todo el texto de los positivos
texto_positivo = " ".join(review for review in df[df['etiqueta']==1]['texto'])

wordcloud_pos = WordCloud(width=800, height=400, background_color='white', colormap='Greens').generate(texto_positivo)

plt.figure(figsize=(10, 5)) # Crear figura nueva
plt.imshow(wordcloud_pos, interpolation='bilinear')
plt.axis('off')
plt.title('Palabras más comunes en Reseñas POSITIVAS', fontsize=15)

plt.show() # Muestra la nube verde