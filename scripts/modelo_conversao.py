# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
df = pd.read_csv(os.path.join(DATA, "ecommerce_conversao.csv"))

# ---------------------------------------------------------------
# Features escolhidas (5 mais importantes) + alvo
# ---------------------------------------------------------------
features = ["desconto_aplicado_percent", "visitante_recorrente",
            "tempo_site_minutos", "dispositivo", "valor_carrinho_reais"]
target = "comprou"

X = df[features].copy()
y = df[target].copy()

# 'dispositivo' eh categorica -> one-hot encoding
X = pd.get_dummies(X, columns=["dispositivo"], drop_first=False)
feat_names = X.columns.tolist()

# ---------------------------------------------------------------
# 1) Treino 80% / Teste 20%
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
print("Treino: {} amostras | Teste: {} amostras".format(len(X_train), len(X_test)))

# ---------------------------------------------------------------
# 2) Modelo: RandomForest
# ---------------------------------------------------------------
model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---------------------------------------------------------------
# 3) Metricas
# ---------------------------------------------------------------
print("\n" + "="*55)
print("3) METRICAS (classe positiva = comprou=1)")
print("="*55)
print("  Acuracia : {:.4f}".format(accuracy_score(y_test, y_pred)))
print("  Precision: {:.4f}".format(precision_score(y_test, y_pred)))
print("  Recall   : {:.4f}".format(recall_score(y_test, y_pred)))
print("  F1-score : {:.4f}".format(f1_score(y_test, y_pred)))

# ---------------------------------------------------------------
# 4) Feature importance
# ---------------------------------------------------------------
print("\n" + "="*55)
print("4) FEATURE IMPORTANCE")
print("="*55)
imp = pd.Series(model.feature_importances_, index=feat_names).sort_values(ascending=False)
for name, val in imp.items():
    print("  {:<32} {:.4f}".format(name, val))
print("\n  >> Feature mais usada: {} ({:.1%})".format(imp.index[0], imp.iloc[0]))

# grafico de feature importance
fig, ax = plt.subplots(figsize=(9, 5))
imp.sort_values().plot.barh(ax=ax, color="#28B463", edgecolor="white")
ax.set_title("Feature Importance - RandomForest", fontweight="bold", fontsize=13)
ax.set_xlabel("Importancia")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "feat_imp.png"), dpi=130)

# ---------------------------------------------------------------
# 5) Matriz de confusao
# ---------------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)
print("\n" + "="*55)
print("5) MATRIZ DE CONFUSAO")
print("="*55)
print("                 Previsto:Nao  Previsto:Sim")
print("  Real: Nao(0)      {:>6}        {:>6}".format(cm[0,0], cm[0,1]))
print("  Real: Sim(1)      {:>6}        {:>6}".format(cm[1,0], cm[1,1]))
tn, fp, fn, tp = cm.ravel()
print("\n  Verdadeiros Negativos (TN): {}".format(tn))
print("  Falsos Positivos     (FP): {}  (previu compra, nao comprou)".format(fp))
print("  Falsos Negativos     (FN): {}  (previu nao, mas comprou)".format(fn))
print("  Verdadeiros Positivos(TP): {}".format(tp))

fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Nao comprou", "Comprou"])
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Matriz de Confusao", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "matriz_conf.png"), dpi=130)

print("\nGraficos salvos: feat_imp.png, matriz_conf.png")
