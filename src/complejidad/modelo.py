import numpy as np
import pandas as pd
import os
import ast
from modelo_pilas_colas import ColaLotes

# ---------------------------------------------------------
# 1. GENERADOR DE DATOS (AST ANALYZER) 
# ---------------------------------------------------------
class CodeAnalyzer(ast.NodeVisitor):
    def __init__(self):
        self.for_count = 0
        self.while_count = 0
        self.if_count = 0
        self.recursion_count = 0
        self.logarithmic_pattern = 0
        self.max_loop_depth = 0
        self.current_loop_depth = 0
        self.multiple_recursion = 0
        self.loop_and_recursion = 0

    def visit_For(self, node):
        self.for_count += 1
        self.current_loop_depth += 1
        self.max_loop_depth = max(self.max_loop_depth, self.current_loop_depth)
        for n in ast.walk(node):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                self.loop_and_recursion = 1
        self.generic_visit(node)
        self.current_loop_depth -= 1

    def visit_While(self, node):
        self.while_count += 1
        self.current_loop_depth += 1
        self.max_loop_depth = max(self.max_loop_depth, self.current_loop_depth)
        for n in ast.walk(node):
            if isinstance(n, ast.Assign):
                if any(isinstance(t, ast.BinOp) and isinstance(t.op, ast.FloorDiv) for t in ast.walk(n)):
                    self.logarithmic_pattern = 1
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                self.loop_and_recursion = 1
        self.generic_visit(node)
        self.current_loop_depth -= 1

    def visit_If(self, node):
        self.if_count += 1
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        rec_calls = 0
        for n in ast.walk(node):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                if n.func.id == node.name:
                    rec_calls += 1
        if rec_calls > 1:
            self.multiple_recursion = 1
        if rec_calls > 0:
            self.recursion_count += 1
        self.generic_visit(node)

def analizar_codigo(codigo):
    tree = ast.parse(codigo)
    analyzer = CodeAnalyzer()
    analyzer.visit(tree)
    return [
        analyzer.for_count, analyzer.while_count, analyzer.if_count,
        analyzer.recursion_count, analyzer.logarithmic_pattern,
        analyzer.max_loop_depth, analyzer.multiple_recursion,
        analyzer.loop_and_recursion
    ]

# ---------------------------------------------------------
# 2. FUNCIONES DE ACTIVACIÓN, PÉRDIDA Y UTILIDADES
# ---------------------------------------------------------
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def softmax(x):
    # Se resta el máximo por estabilidad numérica frente a exponenciales grandes
    exps = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exps / np.sum(exps, axis=1, keepdims=True)

def to_one_hot(y, num_classes=8):
    m = y.shape[0]
    one_hot = np.zeros((m, num_classes))
    one_hot[np.arange(m), y] = 1
    return one_hot

def cross_entropy_loss(pred, y):
    m = y.shape[0]
    # Se añade un epsilon (1e-15) para evitar log(0) que causaría errores NaN
    p = np.clip(pred[np.arange(m), y], 1e-15, 1 - 1e-15)
    return -np.sum(np.log(p)) / m

# ---------------------------------------------------------
# 3. PERCEPTRÓN MULTICAPA (MLP) "DESDE CERO" CON MULTI-SALIDA
# ---------------------------------------------------------
class NumPyMultiComplexityNet:
    def __init__(self, input_size=8, hidden_size=16, output_size=8):
        # Inicialización de pesos de la capa oculta (He Initialization optimizada para ReLU)
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2. / input_size)
        self.b1 = np.zeros((1, hidden_size))
        
        # Pesos para la cabeza de salida O (Big-O)
        self.W_O = np.random.randn(hidden_size, output_size) * np.sqrt(1. / hidden_size)
        self.b_O = np.zeros((1, output_size))
        
        # Pesos para la cabeza de salida Omega
        self.W_omega = np.random.randn(hidden_size, output_size) * np.sqrt(1. / hidden_size)
        self.b_omega = np.zeros((1, output_size))
        
        # Pesos para la cabeza de salida Theta
        self.W_theta = np.random.randn(hidden_size, output_size) * np.sqrt(1. / hidden_size)
        self.b_theta = np.zeros((1, output_size))

    def forward(self, X):
        # Propagación hacia adelante: Capa Oculta
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = relu(self.Z1)
        
        # Propagación hacia adelante: Capas de Salida
        self.Z_O = np.dot(self.A1, self.W_O) + self.b_O
        self.Z_omega = np.dot(self.A1, self.W_omega) + self.b_omega
        self.Z_theta = np.dot(self.A1, self.W_theta) + self.b_theta
        
        # Probabilidades finales (Softmax)
        self.P_O = softmax(self.Z_O)
        self.P_omega = softmax(self.Z_omega)
        self.P_theta = softmax(self.Z_theta)
        
        return self.P_O, self.P_omega, self.P_theta

    def backward(self, X, y_O, y_omega, y_theta, lr=0.01):
        m = X.shape[0] # Tamaño del lote
        
        # 1. Convertir etiquetas a One-Hot para el cálculo del error
        y_O_oh = to_one_hot(y_O)
        y_omega_oh = to_one_hot(y_omega)
        y_theta_oh = to_one_hot(y_theta)
        
        # 2. Gradientes de las capas de salida (Derivada de Cross-Entropy + Softmax)
        dZ_O = self.P_O - y_O_oh
        dZ_omega = self.P_omega - y_omega_oh
        dZ_theta = self.P_theta - y_theta_oh
        
        # 3. Gradientes de los pesos y sesgos de salida
        dW_O = np.dot(self.A1.T, dZ_O) / m
        db_O = np.sum(dZ_O, axis=0, keepdims=True) / m
        
        dW_omega = np.dot(self.A1.T, dZ_omega) / m
        db_omega = np.sum(dZ_omega, axis=0, keepdims=True) / m
        
        dW_theta = np.dot(self.A1.T, dZ_theta) / m
        db_theta = np.sum(dZ_theta, axis=0, keepdims=True) / m
        
        # 4. Retropropagación (Backpropagation) a la capa oculta
        dA1 = (np.dot(dZ_O, self.W_O.T) + 
               np.dot(dZ_omega, self.W_omega.T) + 
               np.dot(dZ_theta, self.W_theta.T))
               
        dZ1 = dA1 * relu_derivative(self.Z1)
        
        # Gradientes de los pesos y sesgos de la capa oculta
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m
        
        # 5. Actualización de pesos usando Descenso de Gradiente Estocástico (SGD)
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        
        self.W_O -= lr * dW_O
        self.b_O -= lr * db_O
        
        self.W_omega -= lr * dW_omega
        self.b_omega -= lr * db_omega
        
        self.W_theta -= lr * dW_theta
        self.b_theta -= lr * db_theta

    def save(self, filename):
        # En NumPy se guarda usando arrays comprimidos (.npz) en lugar de tensores de PyTorch (.pth)
        np.savez(filename, 
                 W1=self.W1, b1=self.b1, 
                 W_O=self.W_O, b_O=self.b_O,
                 W_omega=self.W_omega, b_omega=self.b_omega,
                 W_theta=self.W_theta, b_theta=self.b_theta)

# ---------------------------------------------------------
# 4. CARGA DE DATOS Y ENTRENAMIENTO POR LOTES
# ---------------------------------------------------------
def generador_lotes(X, y_O, y_omega, y_theta, batch_size):
    """Sustituye al DataLoader de PyTorch"""
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    for start_idx in range(0, X.shape[0], batch_size):
        batch_idx = indices[start_idx:start_idx + batch_size]
        yield X[batch_idx], y_O[batch_idx], y_omega[batch_idx], y_theta[batch_idx]

if __name__ == "__main__":
    # 1. Cargar dataset
    ruta = os.path.join(os.path.dirname(__file__), "complejidad_dataset.csv")
    try:
        df = pd.read_csv(ruta)
        X = df[['for', 'while', 'if', 'recursion', 'logarithmic_pattern', 
                'max_loop_depth', 'multiple_recursion', 'loop_and_recursion']].values.astype(np.float32)
        y_O = df['O'].values.astype(int)
        y_omega = df['Omega'].values.astype(int)
        y_theta = df['Theta'].values.astype(int)
        
        # [OPCIONAL PERO RECOMENDADO]: Normalizar X para ayudar al entrenamiento matemático crudo
        X = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-8)
        
    except FileNotFoundError:
        print(f"Dataset no encontrado en {ruta}. Asegúrate de que el archivo exista en la misma ruta.")
        exit()

    # 2. Configurar Hiperparámetros
    batch_size = 256
    epochs = 501
    learning_rate = 0.05  # Puede que necesites ajustar este valor respecto al de PyTorch

    # Instanciar el modelo matemáticamente puro
    modelo = NumPyMultiComplexityNet(input_size=8, hidden_size=16, output_size=8)

    print("Iniciando entrenamiento desde cero con matrices...")
    for epoca in range(epochs):
        correct_O = 0
        correct_omega = 0
        correct_theta = 0
        total_loss = 0
        total = 0
        
        # Iterar sobre los lotes manualmente
        for xb, yb_O, yb_omega, yb_theta in generador_lotes(X, y_O, y_omega, y_theta, batch_size):
            
            # Forward Pass (Propagación hacia adelante)
            out_O, out_omega, out_theta = modelo.forward(xb)
            
            # Calcular pérdida (Loss)
            perd_O = cross_entropy_loss(out_O, yb_O)
            perd_omega = cross_entropy_loss(out_omega, yb_omega)
            perd_theta = cross_entropy_loss(out_theta, yb_theta)
            
            # Ponderar la pérdida por el tamaño del lote actual
            total_loss += (perd_O + perd_omega + perd_theta) * xb.shape[0]
            
            # Backward Pass y SGD (Retropropagación de gradientes)
            modelo.backward(xb, yb_O, yb_omega, yb_theta, lr=learning_rate)
            
            # Métricas de precisión
            pred_O = np.argmax(out_O, axis=1)
            pred_omega = np.argmax(out_omega, axis=1)
            pred_theta = np.argmax(out_theta, axis=1)
            
            correct_O += np.sum(pred_O == yb_O)
            correct_omega += np.sum(pred_omega == yb_omega)
            correct_theta += np.sum(pred_theta == yb_theta)
            total += xb.shape[0]

        # Imprimir progreso cada 100 épocas
        if (epoca + 1) % 100 == 0:
            avg_loss = total_loss / total
            acc_O = correct_O / total * 100
            acc_omega = correct_omega / total * 100
            acc_theta = correct_theta / total * 100
            print(f"Época {epoca+1}, Loss total: {avg_loss:.4f} | Acc O: {acc_O:.2f}% | Acc Ω: {acc_omega:.2f}% | Acc Θ: {acc_theta:.2f}%")

    # Guardar modelo en formato nativo de NumPy (.npz)
    modelo.save('modelo_complejidad.npz')
    print("\nModelo entrenado y guardado como 'modelo_complejidad.npz' exitosamente.")