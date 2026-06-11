import random
import time
import heapq

# ---------------------------------------------------------
# 1. QUICKSELECT (Para calcular la mediana) - FASE 2
# ---------------------------------------------------------
def quickselect(arr, k):
    """Encuentra el k-ésimo elemento más pequeño usando divide y vencerás O(n)"""
    if len(arr) == 1:
        return arr[0]
    
    pivot = random.choice(arr)
    lows = [el for el in arr if el < pivot]
    highs = [el for el in arr if el > pivot]
    pivots = [el for el in arr if el == pivot]
    
    if k < len(lows):
        return quickselect(lows, k)
    elif k < len(lows) + len(pivots):
        return pivots[0]
    else:
        return quickselect(highs, k - len(lows) - len(pivots))

# ---------------------------------------------------------
# 2. VALIDACIÓN EMPÍRICA: TOP-K (HEAP VS SORT) - FASE 2 y 3
# ---------------------------------------------------------
if __name__ == "__main__":
    # Generamos 1 millón de datos de "pérdidas" simuladas de la red neuronal
    print("Generando 1,000,000 de datos simulados para la prueba de estrés...")
    perdidas = [random.uniform(0.01, 5.0) for _ in range(1000000)]
    
    # Prueba A: Mediana con Quickselect
    print("\n--- 1. Cálculo de Mediana (Quickselect) ---")
    inicio_mediana = time.time()
    mediana = quickselect(perdidas, len(perdidas) // 2)
    tiempo_mediana = time.time() - inicio_mediana
    print(f"Mediana encontrada: {mediana:.4f} (Tiempo: {tiempo_mediana:.4f}s)")

    # Prueba B: Hard Mining (Top 5 peores errores)
    k = 5
    print(f"\n--- 2. Extracción Top-{k} Hard Mining (Heap vs Sort) ---")
    
    # Método 1: Usando Sort tradicional (O(n log n))
    inicio_sort = time.time()
    top_k_sort = sorted(perdidas, reverse=True)[:k]
    tiempo_sort = time.time() - inicio_sort
    print(f"Tiempo usando Sort nativo: {tiempo_sort:.4f} segundos")

    # Método 2: Usando Min-Heap (O(n log k))
    inicio_heap = time.time()
    top_k_heap = heapq.nlargest(k, perdidas)
    tiempo_heap = time.time() - inicio_heap
    print(f"Tiempo usando Heap:        {tiempo_heap:.4f} segundos")
    
    mejora = (tiempo_sort / tiempo_heap) if tiempo_heap > 0 else 0
    print(f"\n✅ Conclusión: El Heap es {mejora:.1f} veces más rápido que el Sort para Hard Mining.")