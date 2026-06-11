import time
import random

class NodoBST:
    def __init__(self, magnitud, capa, fila, columna):
        self.magnitud = magnitud  # Valor absoluto del peso (|W|)
        self.capa = capa          # Índice de la capa oculta
        self.fila = fila          # Índice de la neurona de origen
        self.columna = columna    # Índice de la neurona de destino
        self.izquierdo = None
        self.derecho = None

class ArbolPodaBST:
    def __init__(self):
        self.raiz = None

    def insertar(self, magnitud, capa, fila, columna):
        """
        Inserta un peso en el BST en O(log n) promedio.
        """
        if self.raiz is None:
            self.raiz = NodoBST(magnitud, capa, fila, columna)
        else:
            self._insertar_recursivo(self.raiz, magnitud, capa, fila, columna)

    def _insertar_recursivo(self, nodo_actual, magnitud, capa, fila, columna):
        if magnitud < nodo_actual.magnitud:
            if nodo_actual.izquierdo is None:
                nodo_actual.izquierdo = NodoBST(magnitud, capa, fila, columna)
            else:
                self._insertar_recursivo(nodo_actual.izquierdo, magnitud, capa, fila, columna)
        else:
            if nodo_actual.derecho is None:
                nodo_actual.derecho = NodoBST(magnitud, capa, fila, columna)
            else:
                self._insertar_recursivo(nodo_actual.derecho, magnitud, capa, fila, columna)

    def obtener_pesos_a_podar(self, umbral):
        """
        Encuentra todas las coordenadas de los pesos menores al umbral.
        Aprovecha la propiedad del BST para podar la búsqueda (no explora subárboles inútiles).
        """
        coordenadas_poda = []
        self._buscar_menores_que(self.raiz, umbral, coordenadas_poda)
        return coordenadas_poda

    def _buscar_menores_que(self, nodo_actual, umbral, resultado):
        if nodo_actual is None:
            return

        # Siempre revisamos el subárbol izquierdo (tiene los valores más pequeños)
        self._buscar_menores_que(nodo_actual.izquierdo, umbral, resultado)

        # Si el nodo actual es menor al umbral, lo agregamos a la lista de poda
        if nodo_actual.magnitud < umbral:
            resultado.append((nodo_actual.capa, nodo_actual.fila, nodo_actual.columna))
            
            # SOLO si el nodo actual es menor al umbral, vale la pena revisar su lado derecho.
            # (Si el actual ya superó el umbral, TODO su lado derecho también lo superará).
            self._buscar_menores_que(nodo_actual.derecho, umbral, resultado)


# --- PRUEBA DE ESTRÉS Y VALIDACIÓN EMPÍRICA (Fase 3) ---

def escaneo_lineal_tradicional(pesos_simulados, umbral):
    """
    Simula recorrer matrices de pesos tradicionales O(n)
    """
    a_podar = []
    for peso in pesos_simulados:
        if peso['magnitud'] < umbral:
            a_podar.append((peso['capa'], peso['fila'], peso['columna']))
    return a_podar

if __name__ == "__main__":
    n_pesos = 500000 # Medio millón de conexiones simuladas (parámetros de la red)
    umbral_poda = 0.05 # Podaremos cualquier peso cuyo valor absoluto sea menor a 0.05
    
    print(f"Generando {n_pesos} pesos sintéticos para simular la red...")
    # Simulamos magnitudes de pesos entre 0.0 y 2.0
    datos_pesos = []
    for i in range(n_pesos):
        datos_pesos.append({
            'magnitud': random.uniform(0.0, 2.0),
            'capa': random.randint(0, 3),
            'fila': random.randint(0, 100),
            'columna': random.randint(0, 100)
        })

    # 1. Construcción del BST
    print("\nConstruyendo el BST (O(n log n))...")
    arbol = ArbolPodaBST()
    start_time = time.time()
    for p in datos_pesos:
        arbol.insertar(p['magnitud'], p['capa'], p['fila'], p['columna'])
    print(f"Tiempo de construcción del árbol: {time.time() - start_time:.4f} segundos")

    # 2. Extracción de Poda con BST (Búsqueda Optimizada)
    print(f"\nBuscando pesos menores a {umbral_poda}...")
    start_time = time.time()
    poda_bst = arbol.obtener_pesos_a_podar(umbral_poda)
    tiempo_bst = time.time() - start_time
    print(f"Tiempo de búsqueda en BST: {tiempo_bst:.6f} segundos")

    # 3. Extracción con Escaneo Lineal Tradicional (Recorrer Matrices)
    start_time = time.time()
    poda_lineal = escaneo_lineal_tradicional(datos_pesos, umbral_poda)
    tiempo_lineal = time.time() - start_time
    print(f"Tiempo de escaneo lineal O(n): {tiempo_lineal:.6f} segundos")

    print(f"\nTotal de conexiones podadas: {len(poda_bst)}")
    assert len(poda_bst) == len(poda_lineal), "Error: Los algoritmos no encontraron la misma cantidad de pesos."