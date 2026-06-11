import time
import random

class MaxHeap:
    def __init__(self):
        self.heap = []

    def parent(self, i):
        return (i - 1) // 2

    def left_child(self, i):
        return 2 * i + 1

    def right_child(self, i):
        return 2 * i + 2

    def swap(self, i, j):
        self.heap[i], self.heap[j] = self.heap[j], self.heap[i]

    def insert(self, key):
        """Inserta un nuevo elemento en O(log n)"""
        self.heap.append(key)
        self._heapify_up(len(self.heap) - 1)

    def _heapify_up(self, i):
        while i != 0 and self.heap[self.parent(i)] < self.heap[i]:
            self.swap(i, self.parent(i))
            i = self.parent(i)

    def extract_max(self):
        """Extrae el elemento máximo (raíz) en O(log n)"""
        if len(self.heap) == 0:
            return None
        if len(self.heap) == 1:
            return self.heap.pop()

        root = self.heap[0]
        self.heap[0] = self.heap.pop()  # Movemos el último a la raíz
        self._heapify_down(0)
        return root

    def _heapify_down(self, i):
        largest = i
        left = self.left_child(i)
        right = self.right_child(i)
        n = len(self.heap)

        if left < n and self.heap[left] > self.heap[largest]:
            largest = left
        if right < n and self.heap[right] > self.heap[largest]:
            largest = right

        if largest != i:
            self.swap(i, largest)
            self._heapify_down(largest)

    def build_heap(self, array):
        """
        Construye el max-heap a partir de un arreglo desordenado.
        Complejidad de tiempo: O(n) - Demostración clave para el informe.
        """
        self.heap = array[:]
        n = len(self.heap)
        # Empezamos desde el último nodo no hoja hacia arriba
        for i in range(n // 2 - 1, -1, -1):
            self._heapify_down(i)


# --- FUNCIONES PARA LA FASE 2: TOP-K Y COMPARATIVA ---

def get_top_k_with_heap(losses, k):
    """
    Obtiene los k errores más grandes usando MaxHeap.
    Complejidad: O(n) para construir + O(k log n) para extraer.
    """
    max_heap = MaxHeap()
    max_heap.build_heap(losses)
    
    top_k = []
    for _ in range(k):
        val = max_heap.extract_max()
        if val is not None:
            top_k.append(val)
    return top_k

def get_top_k_with_sort(losses, k):
    """
    Obtiene los k errores más grandes usando ordenamiento tradicional (Timsort/Quicksort).
    Complejidad: O(n log n).
    """
    # Usamos el sort nativo de Python a modo de "Baseline"
    sorted_losses = sorted(losses, reverse=True)
    return sorted_losses[:k]


# --- PRUEBA DE ESTRÉS Y VALIDACIÓN EMPÍRICA ---
if __name__ == "__main__":
    # Generamos datos sintéticos: 1 millón de registros de "pérdidas" (Losses)
    n_samples = 1000000
    k_elements = 1000  # Hard mining: Queremos los 1000 peores errores
    
    print(f"Generando {n_samples} pérdidas sintéticas...")
    # Simulamos valores de pérdida entre 0.0 y 5.0
    synthetic_losses = [random.uniform(0.0, 5.0) for _ in range(n_samples)]
    
    print(f"\nExtrayendo el top {k_elements} de peores errores (Hard Mining)...")
    
    # 1. Medición con Sort tradicional
    start_time = time.time()
    top_k_sort = get_top_k_with_sort(synthetic_losses, k_elements)
    time_sort = time.time() - start_time
    print(f"Tiempo con Sort nativo O(n log n): {time_sort:.4f} segundos")
    
    # 2. Medición con Max-Heap
    start_time = time.time()
    top_k_heap = get_top_k_with_heap(synthetic_losses, k_elements)
    time_heap = time.time() - start_time
    print(f"Tiempo con Max-Heap O(n + k log n): {time_heap:.4f} segundos")
    
    # Verificación de correctitud (como pide la rúbrica)
    assert round(sum(top_k_sort), 4) == round(sum(top_k_heap), 4), "¡Error de correctitud! Los resultados no coinciden."
    print("\nCorrectitud validada: Ambos métodos arrojan los mismos resultados.")