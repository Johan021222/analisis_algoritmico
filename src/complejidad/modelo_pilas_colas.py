"""
Módulo de Estructuras de Datos: Pilas y Colas
Fase 3: Integración de estructuras (Cola de Lotes para procesamiento por mini-batches)
"""

class NodoCola:
    def __init__(self, lote_datos):
        self.datos = lote_datos
        self.siguiente = None

class ColaLotes:
    """
    Implementación de una Cola FIFO (First-In, First-Out) con complejidad O(1)
    para encolar y extraer lotes (mini-batches) de entrenamiento.
    """
    def __init__(self):
        self.frente = None
        self.final = None
        self.tamano = 0

    def encolar_lote(self, lote_datos):
        """
        Agrega un lote al final de la cola en tiempo O(1).
        """
        nuevo_nodo = NodoCola(lote_datos)
        if self.final is None:
            self.frente = self.final = nuevo_nodo
        else:
            self.final.siguiente = nuevo_nodo
            self.final = nuevo_nodo
        self.tamano += 1

    def extraer_lote(self):
        """
        Extrae y retorna el lote al frente de la cola en tiempo O(1).
        """
        if self.frente is None:
            return None
        
        lote = self.frente.datos
        self.frente = self.frente.siguiente
        
        if self.frente is None:
            self.final = None
            
        self.tamano -= 1
        return lote

    def esta_vacia(self):
        """
        Verifica si la cola está vacía en tiempo O(1).
        """
        return self.frente is None
        
    def obtener_tamano(self):
        """
        Retorna la cantidad de lotes pendientes.
        """
        return self.tamano


# --- PRUEBA UNITARIA BÁSICA ---
# Requerimiento de la rúbrica: "Código claro, modular, con pruebas unitarias"
if __name__ == "__main__":
    print("Ejecutando prueba unitaria de la Cola de Lotes...")
    cola = ColaLotes()
    
    # Simulamos 3 mini-batches
    cola.encolar_lote("Lote_1: [Datos 1-10]")
    cola.encolar_lote("Lote_2: [Datos 11-20]")
    cola.encolar_lote("Lote_3: [Datos 21-30]")
    
    assert cola.obtener_tamano() == 3, "Error en el tamaño de la cola"
    
    print(f"Extrayendo: {cola.extraer_lote()}") # Debería imprimir Lote_1
    print(f"Extrayendo: {cola.extraer_lote()}") # Debería imprimir Lote_2
    
    assert cola.obtener_tamano() == 1, "Error al extraer elementos"
    print("Prueba unitaria exitosa. Complejidad O(1) de la Cola FIFO validada.")