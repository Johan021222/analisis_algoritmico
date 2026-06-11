import telebot
import numpy as np
import os
import sys

# Esto asegura que Python encuentre 'modelo.py' incluso si ejecutas el bot desde la raíz
sys.path.append(os.path.dirname(__file__))
from modelo import analizar_codigo, relu, softmax

# Token de tu bot de Telegram
TOKEN = 'TU_TOKEN_A
bot = telebot.TeleBot(TOKEN)

# 1. Construir la ruta correcta al archivo .npz de los pesos
ruta_modelo = os.path.join(os.path.dirname(__file__), 'modelo_complejidad.npz')

# 2. Cargar los pesos del modelo puro en NumPy
pesos = np.load(ruta_modelo)
W1, b1 = pesos['W1'], pesos['b1']
W_O, b_O = pesos['W_O'], pesos['b_O']
W_omega, b_omega = pesos['W_omega'], pesos['b_omega']
W_theta, b_theta = pesos['W_theta'], pesos['b_theta']

# Mapeo de las 8 clases (Ajusta esto según tus etiquetas reales)
clases_O = ['O(1)', 'O(log n)', 'O(n)', 'O(n log n)', 'O(n^2)', 'O(n^3)', 'O(2^n)', 'O(n!)']

def predecir_complejidad(caracteristicas):
    X = np.array([caracteristicas])
    # Forward pass manual con las matrices cargadas
    A1 = relu(np.dot(X, W1) + b1)
    P_O = softmax(np.dot(A1, W_O) + b_O)
    P_omega = softmax(np.dot(A1, W_omega) + b_omega)
    P_theta = softmax(np.dot(A1, W_theta) + b_theta)
    
    return np.argmax(P_O), np.argmax(P_omega), np.argmax(P_theta)

@bot.message_handler(commands=['start', 'help'])
def enviar_bienvenida(message):
    bot.reply_to(message, "¡Hola! Envíame un bloque de código en Python y te diré su complejidad Big-O, Omega y Theta.")

@bot.message_handler(func=lambda message: True)
def analizar_mensaje(message):
    codigo = message.text
    try:
        # 1. Extraer características con tu analizador AST
        caracteristicas = analizar_codigo(codigo)
        
        # 2. Predecir usando matemática matricial
        pred_O, pred_omega, pred_theta = predecir_complejidad(caracteristicas)
        
        # 3. Responder al usuario
        respuesta = f" Análisis de Complejidad:\n\n"
        respuesta += f"Big-O (Peor caso): {clases_O[pred_O]}\n"
        respuesta += f"Omega (Mejor caso): Clase {pred_omega}\n"
        respuesta += f"Theta (Caso promedio): Clase {pred_theta}\n\n"
        respuesta += f"Características extraídas: {caracteristicas}"
        
        bot.reply_to(message, respuesta)
    except Exception as e:
        bot.reply_to(message, f"Error al analizar el código. Asegúrate de que sea Python válido. Detalle: {e}")

print("Bot de Telegram corriendo...")
bot.polling()