import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
import time

# 1. Cargar el dataset tabular
ruta_dataset = os.path.join(os.path.dirname(__file__), "complejidad_dataset.csv")

try:
    df = pd.read_csv(ruta_dataset)
except FileNotFoundError:
    print(f" Error: No se encontró el archivo en {ruta_dataset}")
    exit()

# 2. Separar características (X) y la etiqueta objetivo Big-O (y)
# Usamos las mismas 8 características extraídas por tu analizador AST
X = df[['for', 'while', 'if', 'recursion', 'logarithmic_pattern', 
        'max_loop_depth', 'multiple_recursion', 'loop_and_recursion']].values
y = df['O'].values

# 3. Dividir en conjuntos de entrenamiento y prueba (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(" --- Evaluación del Baseline k-NN ---")
print(f"Cantidad de datos de entrenamiento: {X_train.shape[0]}")
print(f"Cantidad de datos de prueba: {X_test.shape[0]}\n")

# 4. Entrenar y medir el tiempo del modelo k-NN (ej. con k=5 vecinos)
inicio_tiempo = time.time()

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

tiempo_entrenamiento = time.time() - inicio_tiempo

# 5. Realizar predicciones y evaluar la precisión (Accuracy)
predicciones = knn.predict(X_test)
precision = accuracy_score(y_test, predicciones) * 100

print(f" Tiempo de entrenamiento/ajuste: {tiempo_entrenamiento:.6f} segundos")
print(f" Precisión (Accuracy) en el conjunto de prueba: {precision:.2f}%\n")

# 6. Mostrar reporte detallado por cada clase de complejidad
print(" Reporte de Clasificación Detallado:")
clases_O = ['O(1)', 'O(log n)', 'O(n)', 'O(n log n)', 'O(n^2)', 'O(n^3)', 'O(2^n)', 'O(n!)']
# Filtrar solo las clases que realmente estén presentes en el set de prueba para evitar errores
clases_presentes = [clases_O[i] for i in np.unique(y_test)]

print(classification_report(y_test, predicciones, target_names=clases_presentes))