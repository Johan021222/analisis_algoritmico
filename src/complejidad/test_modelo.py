import unittest
import numpy as np
from src.complejidad.modelo import analizar_codigo, relu, softmax

class TestAlgoritmos(unittest.TestCase):
    
    def test_analizador_ast_bucle_for(self):
        """Prueba que el AST detecta correctamente un bucle for"""
        codigo = "for i in range(10):\n    print(i)"
        caract = analizar_codigo(codigo)
        self.assertEqual(caract[0], 1, "Debería detectar exactamente 1 bucle for")

    def test_analizador_ast_recursion(self):
        """Prueba que el AST detecta recursión"""
        codigo = "def factorial(n):\n    if n==1: return 1\n    return n * factorial(n-1)"
        caract = analizar_codigo(codigo)
        self.assertEqual(caract[3], 1, "Debería detectar 1 función recursiva")

    def test_matematica_relu(self):
        """Prueba que la función ReLU elimina negativos y mantiene positivos"""
        self.assertEqual(relu(-5.0), 0.0, "ReLU de -5 debe ser 0")
        self.assertEqual(relu(10.0), 10.0, "ReLU de 10 debe ser 10")

if __name__ == '__main__':
    unittest.main()