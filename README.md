# SpamShield AI — Detección Inteligente de Spam

Sistema de Machine Learning para clasificar correos electrónicos como **Spam** o **No Spam** usando el dataset Spambase (UCI) con Regresión Logística y Red Neuronal.

## ¿Por qué este dataset?

**Spambase (UCI Machine Learning Repository)** fue elegido porque:
- Es un problema de clasificación binaria clásico diferente a cáncer, enfermedades cardíacas o datos bancarios
- Contiene 4,601 muestras reales de correos electrónicos
- 57 características numéricas (frecuencias de palabras, caracteres y longitud de mayúsculas)
- Limpio y sin valores faltantes
- Benchmark ideal para comparar modelos de ML
- Temática práctica y relevante en la vida real

## Estructura del Proyecto

```
├── backend/
│   └── app.py                  # Servidor Flask (API REST)
├── data/
│   └── generate_dataset.py     # Generador del dataset
├── frontend/
│   ├── index.html              # Interfaz web
│   ├── css/style.css           # Estilos (diseño dark glassmorphism)
│   ├── js/app.js               # Lógica del frontend
│   └── static/                 # Archivos estáticos generados
├── models/                     # Modelos entrenados (.pkl) y métricas
├── notebooks/
│   ├── train_logistic_regression.py  # Entrenamiento Regresión Logística
│   └── train_neural_network.py       # Entrenamiento Red Neuronal (MLP)
├── requirements.txt
└── README.md
```

## Instalación y Ejecución

### 1. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 2. Generar dataset y entrenar modelos
```bash
python data/generate_dataset.py
python notebooks/train_logistic_regression.py
python notebooks/train_neural_network.py
```

### 3. Iniciar el servidor
```bash
python backend/app.py
```

### 4. Abrir en el navegador
```
http://localhost:5000
```

## Modelos

### Regresión Logística
- `max_iter=1000`, `random_state=42`
- Accuracy típica: ~93%

### Red Neuronal (MLP)
- Capas: `[64, 32]`, activación `relu`
- Early stopping, `max_iter=500`
- Accuracy típica: ~95%

## Funcionalidades

### Predicción Individual
1. Ve a la sección "Individual"
2. Llena los campos o usa el botón "Ejemplo"
3. Selecciona el modelo
4. Haz clic en "Predecir"
5. El resultado muestra la clase (Spam/No Spam) y probabilidades

### Predicción por Lote
1. Ve a la sección "Lote"
2. Descarga el CSV de ejemplo
3. Sube el archivo (arrastra o clic)
4. Haz clic en "Predecir Lote"
5. Verás tabla de resultados y métricas (si el CSV incluye columna `target`)
