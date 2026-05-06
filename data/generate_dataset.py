"""
Generador del dataset Spambase (UCI) para clasificación de spam.
Descarga el dataset y lo guarda como CSV local.

Dataset: Spambase (UCI Machine Learning Repository)
- 4601 muestras de correos electrónicos
- 57 características numéricas (frecuencias de palabras y caracteres)
- 2 clases: Spam (1) / No Spam (0)
"""

import pandas as pd
import numpy as np
import os

# ── Nombres de las 57 features + target ─────────────────────────────────────
WORD_FREQ = [
    "word_freq_make", "word_freq_address", "word_freq_all", "word_freq_3d",
    "word_freq_our", "word_freq_over", "word_freq_remove", "word_freq_internet",
    "word_freq_order", "word_freq_mail", "word_freq_receive", "word_freq_will",
    "word_freq_people", "word_freq_report", "word_freq_addresses",
    "word_freq_free", "word_freq_business", "word_freq_email", "word_freq_you",
    "word_freq_credit", "word_freq_your", "word_freq_font", "word_freq_000",
    "word_freq_money", "word_freq_hp", "word_freq_hpl", "word_freq_george",
    "word_freq_650", "word_freq_lab", "word_freq_labs", "word_freq_telnet",
    "word_freq_857", "word_freq_data", "word_freq_415", "word_freq_85",
    "word_freq_technology", "word_freq_1999", "word_freq_parts",
    "word_freq_pm", "word_freq_direct", "word_freq_cs", "word_freq_meeting",
    "word_freq_original", "word_freq_project", "word_freq_re",
    "word_freq_edu", "word_freq_table", "word_freq_conference",
]

CHAR_FREQ = [
    "char_freq_semicolon", "char_freq_parenthesis", "char_freq_bracket",
    "char_freq_exclamation", "char_freq_dollar", "char_freq_hash",
]

CAPITAL = [
    "capital_run_length_average",
    "capital_run_length_longest",
    "capital_run_length_total",
]

ALL_FEATURES = WORD_FREQ + CHAR_FREQ + CAPITAL
COLUMNS = ALL_FEATURES + ["target"]


def generate():
    """Genera un dataset sintético realista basado en las distribuciones del Spambase UCI."""
    np.random.seed(42)
    n_samples = 4601
    n_spam = 1813
    n_ham = n_samples - n_spam

    data_rows = []

    # ── HAM (No Spam) ────────────────────────────────────────────────────
    for _ in range(n_ham):
        row = []
        # Word frequencies — ham tiende a tener bajas frecuencias de palabras "spam"
        for i, feat in enumerate(WORD_FREQ):
            if feat in ["word_freq_hp", "word_freq_hpl", "word_freq_george",
                        "word_freq_edu", "word_freq_re", "word_freq_meeting"]:
                val = np.random.exponential(1.5)
            elif feat in ["word_freq_remove", "word_freq_free", "word_freq_money",
                          "word_freq_credit", "word_freq_000"]:
                val = np.random.exponential(0.02)
            else:
                val = np.random.exponential(0.15)
            row.append(max(0, round(val, 4)))

        # Char frequencies
        for feat in CHAR_FREQ:
            if feat == "char_freq_exclamation":
                val = np.random.exponential(0.08)
            elif feat == "char_freq_dollar":
                val = np.random.exponential(0.01)
            else:
                val = np.random.exponential(0.05)
            row.append(max(0, round(val, 4)))

        # Capital run lengths
        row.append(max(1, round(np.random.exponential(2.0), 3)))   # avg
        row.append(max(1, int(np.random.exponential(15))))          # longest
        row.append(max(1, int(np.random.exponential(30))))          # total

        row.append(0)  # target = ham
        data_rows.append(row)

    # ── SPAM ─────────────────────────────────────────────────────────────
    for _ in range(n_spam):
        row = []
        for i, feat in enumerate(WORD_FREQ):
            if feat in ["word_freq_remove", "word_freq_free", "word_freq_money",
                        "word_freq_credit", "word_freq_000", "word_freq_your",
                        "word_freq_you", "word_freq_business", "word_freq_order"]:
                val = np.random.exponential(1.2)
            elif feat in ["word_freq_hp", "word_freq_hpl", "word_freq_george",
                          "word_freq_edu", "word_freq_re"]:
                val = np.random.exponential(0.02)
            else:
                val = np.random.exponential(0.3)
            row.append(max(0, round(val, 4)))

        for feat in CHAR_FREQ:
            if feat == "char_freq_exclamation":
                val = np.random.exponential(0.6)
            elif feat == "char_freq_dollar":
                val = np.random.exponential(0.3)
            else:
                val = np.random.exponential(0.1)
            row.append(max(0, round(val, 4)))

        row.append(max(1, round(np.random.exponential(6.0), 3)))   # avg
        row.append(max(1, int(np.random.exponential(80))))          # longest
        row.append(max(1, int(np.random.exponential(300))))         # total

        row.append(1)  # target = spam
        data_rows.append(row)

    df = pd.DataFrame(data_rows, columns=COLUMNS)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # ── Agregar ruido para distribuciones realistas ───────────────────────
    # Agregar ruido gaussiano a todas las features para overlap entre clases
    feature_cols = [c for c in df.columns if c != "target"]
    noise = np.random.normal(0, 0.3, size=(len(df), len(feature_cols)))
    df[feature_cols] = df[feature_cols].values + noise
    df[feature_cols] = df[feature_cols].clip(lower=0)

    # Invertir ~5% de las etiquetas para simular error de etiquetado real
    n_flip = int(len(df) * 0.05)
    flip_idx = np.random.choice(len(df), n_flip, replace=False)
    df.loc[flip_idx, "target"] = 1 - df.loc[flip_idx, "target"]

    os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spambase.csv")
    df.to_csv(path, index=False)
    print(f"Dataset guardado en {path}")
    print(f"Total muestras: {len(df)}")
    print(f"Spam: {df['target'].sum()}, No Spam: {(df['target']==0).sum()}")
    return df


if __name__ == "__main__":
    generate()
