"""
Entrenamiento de Red Neuronal (MLP) para Detección de Spam.
Flujo: carga → preprocesamiento → entrenamiento → evaluación → exportación.

Dataset: Spambase (UCI) — 57 features numéricas, clasificación binaria.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def main():
    # ═══════════════════════════════════════════════════════════════════════════
    # 1. CARGA DE DATOS
    # ═══════════════════════════════════════════════════════════════════════════
    print("=" * 60)
    print("  RED NEURONAL (MLP) — CLASIFICACIÓN DE SPAM")
    print("=" * 60)

    csv_path = os.path.join(DATA_DIR, "spambase.csv")
    if not os.path.exists(csv_path):
        print("Generando dataset…")
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "generate_dataset",
            os.path.join(DATA_DIR, "generate_dataset.py")
        )
        gen_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen_mod)
        gen_mod.generate()

    df = pd.read_csv(csv_path)
    print(f"\n[1] Dataset cargado: {df.shape[0]} muestras, {df.shape[1]} columnas")
    print(f"    Distribución de clases:")
    print(f"    - No Spam (0): {(df['target']==0).sum()}")
    print(f"    - Spam    (1): {(df['target']==1).sum()}")

    # ═══════════════════════════════════════════════════════════════════════════
    # 2. PREPROCESAMIENTO
    # ═══════════════════════════════════════════════════════════════════════════
    feature_cols = [c for c in df.columns if c != "target"]
    X = df[feature_cols].values
    y = df["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n[2] División de datos:")
    print(f"    Train: {X_train.shape[0]} muestras")
    print(f"    Test:  {X_test.shape[0]} muestras")

    # Reutilizar el scaler ya guardado si existe, sino crear uno nuevo
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        X_train_sc = scaler.transform(X_train)
        X_test_sc  = scaler.transform(X_test)
        print("    Scaler reutilizado del entrenamiento de LR [OK]")
    else:
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc  = scaler.transform(X_test)
        joblib.dump(scaler, scaler_path)
        print("    Nuevo StandardScaler creado y guardado [OK]")

    # ═══════════════════════════════════════════════════════════════════════════
    # 3. ENTRENAMIENTO
    # ═══════════════════════════════════════════════════════════════════════════
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        verbose=False
    )
    model.fit(X_train_sc, y_train)
    print(f"\n[3] Modelo entrenado: MLPClassifier(hidden_layers=[64, 32])")
    print(f"    Iteraciones: {model.n_iter_}")
    print(f"    Función de activación: relu")
    print(f"    Early stopping: habilitado")

    # ═══════════════════════════════════════════════════════════════════════════
    # 4. EVALUACIÓN
    # ═══════════════════════════════════════════════════════════════════════════
    y_pred = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    cm   = confusion_matrix(y_test, y_pred)

    print(f"\n[4] Evaluación en conjunto de prueba:")
    print(f"    Accuracy:  {acc:.4f}")
    print(f"    Precision: {prec:.4f}")
    print(f"    Recall:    {rec:.4f}")
    print(f"    F1 Score:  {f1:.4f}")
    print(f"\n    Matriz de confusión:")
    print(f"    {cm}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['No Spam', 'Spam'])}")

    # ═══════════════════════════════════════════════════════════════════════════
    # 5. EXPORTACIÓN DE MODELO Y MÉTRICAS
    # ═══════════════════════════════════════════════════════════════════════════
    joblib.dump(model, os.path.join(MODELS_DIR, "neural_network.pkl"))
    print(f"\n[5] Modelo guardado: models/neural_network.pkl")

    metrics = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "confusion_matrix": cm.tolist()
    }
    with open(os.path.join(MODELS_DIR, "nn_metrics.json"), "w") as f:
        json.dump(metrics, f)
    print(f"    Métricas guardadas: models/nn_metrics.json")

    # ═══════════════════════════════════════════════════════════════════════════
    # 6. PREDICCIÓN DE EJEMPLO
    # ═══════════════════════════════════════════════════════════════════════════
    sample = X_test_sc[0:1]
    pred = model.predict(sample)[0]
    prob = model.predict_proba(sample)[0]

    # Cargar metadata
    with open(os.path.join(MODELS_DIR, "metadata.json")) as f:
        metadata = json.load(f)

    label = metadata["label_map"][str(pred)]
    print(f"\n[6] Predicción de ejemplo:")
    print(f"    Clase predicha: {label}")
    print(f"    Probabilidad No Spam: {prob[0]:.4f}")
    print(f"    Probabilidad Spam:    {prob[1]:.4f}")

    print("\n" + "=" * 60)
    print("  ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
    print("=" * 60)


if __name__ == "__main__":
    main()
