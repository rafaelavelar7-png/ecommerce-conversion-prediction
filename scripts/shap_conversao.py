# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, shap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
df = pd.read_csv(os.path.join(DATA, "ecommerce_conversao.csv"))

features = ["desconto_aplicado_percent", "visitante_recorrente",
            "tempo_site_minutos", "dispositivo", "valor_carrinho_reais"]
X = pd.get_dummies(df[features].copy(), columns=["dispositivo"], drop_first=False)
y = df["comprou"].copy()
feat_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---------------------------------------------------------------
# 1) SHAP values (TreeExplainer) para a classe positiva (comprou=1)
# ---------------------------------------------------------------
explainer = shap.TreeExplainer(model)
exp = explainer(X_test)            # objeto Explanation
# para classificacao binaria o shap retorna (n, features, classes) -> classe 1
sv_class1 = exp[..., 1]
base_value = float(sv_class1.base_values[0])
print("Valor base (prob. media de compra do modelo): {:.3f}".format(base_value))

def explicar(idx_pos, titulo):
    row = sv_class1[idx_pos]
    contribs = pd.Series(row.values, index=feat_names).sort_values(key=lambda s: s.abs(), ascending=False)
    proba = model.predict_proba(X_test.iloc[[idx_pos]])[0, 1]
    print("\n" + "="*60)
    print(titulo)
    print("="*60)
    print("  Cliente (linha teste #{}) | prob. prevista de compra: {:.1%}".format(idx_pos, proba))
    print("  Valores das features:")
    for f in feat_names:
        print("    - {:<30} = {}".format(f, X_test.iloc[idx_pos][f]))
    print("  Contribuicao SHAP (impacto na prob. de compra):")
    for f, v in contribs.items():
        sinal = "AJUDOU  (+)" if v > 0 else "PREJUDICOU (-)"
        print("    {:<30} {:+.4f}   {}".format(f, v, sinal))
    top = contribs.index[0]
    print("  >> Feature que MAIS pesou: {} ({:+.4f})".format(top, contribs.iloc[0]))
    return row

# ---------------------------------------------------------------
# 2) Exemplo previsto como "VAI COMPRAR" (pred=1)
# ---------------------------------------------------------------
idx_sim = int(np.where(y_pred == 1)[0][0])
row_sim = explicar(idx_sim, "2) CLIENTE PREVISTO COMO 'VAI COMPRAR'")

# ---------------------------------------------------------------
# 3) Exemplo previsto como "NAO VAI COMPRAR" (pred=0)
# ---------------------------------------------------------------
idx_nao = int(np.where(y_pred == 0)[0][0])
row_nao = explicar(idx_nao, "3) CLIENTE PREVISTO COMO 'NAO VAI COMPRAR'")

# waterfall plots dos dois exemplos
for row, nome in [(row_sim, "shap_vai_comprar"), (row_nao, "shap_nao_comprar")]:
    plt.figure()
    shap.plots.waterfall(row, show=False, max_display=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, nome + ".png"), dpi=130, bbox_inches="tight")
    plt.close()

# ---------------------------------------------------------------
# 4) Summary plot - importancia media de cada feature
# ---------------------------------------------------------------
print("\n" + "="*60)
print("4) IMPORTANCIA MEDIA SHAP (|valor| medio sobre o teste)")
print("="*60)
mean_abs = pd.Series(np.abs(sv_class1.values).mean(axis=0), index=feat_names).sort_values(ascending=False)
for f, v in mean_abs.items():
    print("  {:<30} {:.4f}".format(f, v))

plt.figure()
shap.summary_plot(sv_class1.values, X_test, feature_names=feat_names, show=False)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "shap_summary.png"), dpi=130, bbox_inches="tight")
plt.close()

print("\nGraficos salvos: shap_vai_comprar.png, shap_nao_comprar.png, shap_summary.png")
