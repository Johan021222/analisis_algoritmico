import numpy as np
import random
import os
from collections import deque

# --- Entorno RL para Quick Sort (acción: elegir pivote y particionar) ---
# (Se mantiene idéntico, ya que usa puro Python/NumPy)
class QuickEnv:
    def __init__(self, lista):
        self.init_list = lista.copy()
        self.reset()

    def reset(self):
        self.lista = self.init_list.copy()
        self.steps = 0
        self.active = [(0, len(self.lista)-1)]  # segmentos activos a ordenar
        return self.get_state()

    def get_state(self):
        return np.array(self.lista, dtype=np.float32)

    def is_sorted(self):
        return all(self.lista[i] <= self.lista[i+1] for i in range(len(self.lista)-1))

    def available_actions(self):
        if not self.active:
            return []
        l, r = self.active[0]
        return list(range(l, r+1)) if r > l else []

    def step(self, action):
        if not self.active:
            return self.get_state(), -1, True
        l, r = self.active.pop(0)
        if l >= r:
            return self.get_state(), -1, False
        pivot_idx = action
        pivot = self.lista[pivot_idx]
        
        # Particionar
        left = [x for i, x in enumerate(self.lista[l:r+1]) if self.lista[l+i] < pivot or (self.lista[l+i] == pivot and l+i != pivot_idx)]
        right = [x for i, x in enumerate(self.lista[l:r+1]) if self.lista[l+i] > pivot]
        new_segment = left + [pivot] + right
        self.lista[l:r+1] = new_segment
        
        # Nuevos segmentos a ordenar
        left_len = len(left)
        right_len = len(right)
        if left_len > 1:
            self.active.append((l, l+left_len-1))
        if right_len > 1:
            self.active.append((l+left_len+1, r))
            
        self.steps += 1
        reward = -1
        done = False
        if self.is_sorted() and not self.active:
            reward = 100
            done = True
        return self.get_state(), reward, done

# --- Red Neuronal MLP "Desde Cero" usando NumPy (Sin PyTorch) ---
class QNetNumpy:
    def __init__(self, n, lr=0.001):
        # Inicialización de pesos (He Initialization para ReLU)
        self.W1 = np.random.randn(n, 64) * np.sqrt(2. / n)
        self.b1 = np.zeros((1, 64))
        self.W2 = np.random.randn(64, n) * np.sqrt(2. / 64)
        self.b2 = np.zeros((1, n))
        self.lr = lr

    def forward(self, x):
        """Pase hacia adelante (Forward Propagation)"""
        # Garantizar que x sea un array 2D (batch_size, n)
        if x.ndim == 1:
            x = x.reshape(1, -1)
            
        self.z1 = np.dot(x, self.W1) + self.b1
        self.a1 = np.maximum(0, self.z1)  # Activación ReLU
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        return self.z2

    def backward(self, x, d_out):
        """Pase hacia atrás (Backpropagation) y Optimizador SGD"""
        if x.ndim == 1:
            x = x.reshape(1, -1)
            
        m = x.shape[0] # Tamaño del batch
        
        # Gradientes de la Capa 2
        d_W2 = np.dot(self.a1.T, d_out) / m
        d_b2 = np.sum(d_out, axis=0, keepdims=True) / m
        
        # Retropropagación del error a la Capa 1
        d_a1 = np.dot(d_out, self.W2.T)
        
        # Derivada de ReLU: 1 si z1 > 0, sino 0
        d_z1 = d_a1 * (self.z1 > 0)
        
        # Gradientes de la Capa 1
        d_W1 = np.dot(x.T, d_z1) / m
        d_b1 = np.sum(d_z1, axis=0, keepdims=True) / m
        
        # Actualización de pesos (Descenso de Gradiente Estocástico puro)
        self.W1 -= self.lr * d_W1
        self.b1 -= self.lr * d_b1
        self.W2 -= self.lr * d_W2
        self.b2 -= self.lr * d_b2

    def clone_from(self, other_net):
        """Copia los pesos de otra red (Utilizado para la Target Network)"""
        self.W1 = other_net.W1.copy()
        self.b1 = other_net.b1.copy()
        self.W2 = other_net.W2.copy()
        self.b2 = other_net.b2.copy()

    def save(self, filepath):
        np.savez(filepath, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, filepath):
        data = np.load(filepath)
        self.W1 = data['W1']
        self.b1 = data['b1']
        self.W2 = data['W2']
        self.b2 = data['b2']

# --- Replay Buffer (Adaptado a NumPy) ---
class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
        
    def push(self, state, action_i, reward, next_state, done):
        self.buffer.append((state, action_i, reward, next_state, done))
        
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action_i, reward, next_state, done = map(np.array, zip(*batch))
        return state, action_i, reward, next_state, done
        
    def __len__(self):
        return len(self.buffer)

# --- Entrenamiento RL con Álgebra Matricial Pura ---
def train_rl(epochs=10000, max_steps=20, n=6, batch_size=32, target_update=500):
    model_path = f"quick_rl_model_{n}_target.npz"
    
    # Instanciamos nuestras redes NumPy
    model = QNetNumpy(n, lr=0.01)
    target_net = QNetNumpy(n)
    target_net.clone_from(model)
    
    gamma = 0.9
    buffer = ReplayBuffer(capacity=5000)
    step_count = 0

    # Cargar modelo si existe
    if os.path.exists(model_path):
        model.load(model_path)
        target_net.clone_from(model)
        print("Modelo NumPy cargado, continuará aprendiendo.")
    else:
        print("Entrenando desde cero con NumPy puro.")

    for epoch in range(epochs):
        lista = random.sample(range(10, 100), n)
        env = QuickEnv(lista)
        state = env.reset()
        total_reward = 0
        
        for t in range(max_steps):
            actions = env.available_actions()
            if not actions:
                break
                
            # Forward pass para predecir Q-values
            q_values = model.forward(state).flatten()
            
            # Epsilon-greedy
            if random.random() < 0.2:
                action_i = random.randint(0, len(actions)-1)
            else:
                action_i = np.argmax(q_values[actions])
            action = actions[action_i]
            
            next_state, reward, done = env.step(action)
            total_reward += reward

            # Guardar experiencia en el buffer
            buffer.push(state, action, reward, next_state, done)

            # --- ENTRENAMIENTO DESDE EL BUFFER (La Matemática) ---
            if len(buffer) >= batch_size:
                b_state, b_action, b_reward, b_next_state, b_done = buffer.sample(batch_size)
                
                # 1. Pase adelante en la red principal
                q_values_batch = model.forward(b_state)
                
                # 2. Calcular los valores Target (con la Target Network)
                next_q_values = target_net.forward(b_next_state)
                max_next_q = np.max(next_q_values, axis=1)
                
                # Ecuación de Bellman: Q_target = r + gamma * max(Q(s')) * (1 - done)
                targets = b_reward + gamma * max_next_q * (1 - b_done.astype(int))
                
                # 3. Calcular el gradiente de la función de pérdida MSE
                # Loss = (Q_pred - Target)^2. La derivada respecto a la salida es 2*(Q_pred - Target)
                d_out = np.zeros_like(q_values_batch)
                
                for i in range(batch_size):
                    act_idx = b_action[i]
                    # Solo actualizamos el gradiente de la acción que tomamos
                    error = q_values_batch[i, act_idx] - targets[i]
                    d_out[i, act_idx] = 2 * error
                
                # 4. Backpropagation manual (actualiza los pesos)
                model.backward(b_state, d_out)

            # Actualizar la target network cada cierto número de pasos
            step_count += 1
            if step_count % target_update == 0:
                target_net.clone_from(model)

            state = next_state
            if done:
                break
                
        if (epoch+1) % 1000 == 0:
            print(f"Epoca {epoch+1}, Lista: {lista}, Total reward: {total_reward}, Steps: {t+1}")

    # Guardar modelo entrenado
    model.save(model_path)
    print(f"Modelo guardado en {model_path}")

    return model, n

# --- Prueba ---
if __name__ == "__main__":
    while True:
        model, n = train_rl(epochs=10000, n=random.randint(4,6))
        test_lista = random.sample(range(10, 100), n)
        env = QuickEnv(test_lista)
        state = env.reset()
        print(f"Lista inicial: {state.tolist()}")
        
        for step in range(30):
            actions = env.available_actions()
            if not actions:
                print("No hay más particiones posibles.")
                break
                
            q_values = model.forward(state).flatten()
            action_i = np.argmax(q_values[actions])
            action = actions[action_i]
            
            state, reward, done = env.step(action)
            print(f"Paso {step+1}: pivote en índice {action}, lista: {state.tolist()}, reward: {reward}")
            
            if done:
                print("¡Lista ordenada!")
                break
                
        print("Ciclo de entrenamiento terminado. Iniciando otro ciclo...\n")