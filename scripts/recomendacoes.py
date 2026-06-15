# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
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

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# probabilidade prevista de compra para os 200 de teste
proba = model.predict_proba(X_test)[:, 1]
seg = X_test.copy()
seg["prob"] = proba
seg["tempo_site"] = seg["tempo_site_minutos"]

# ---------------------------------------------------------------
# 1) Segmentacao (regras na ordem de prioridade declarada)
# ---------------------------------------------------------------
def classificar(r):
    if r["prob"] > 0.70:
        return "alto_potencial"
    if r["tempo_site"] > 10 and r["prob"] < 0.60:
        return "engajado_mas_hesitante"
    if r["prob"] < 0.40:
        return "baixo_potencial"
    return "intermediario"

seg["grupo"] = seg.apply(classificar, axis=1)

VALOR_CARRINHO = 200.0  # premissa
print("="*64)
print("SEGMENTACAO DOS 200 CLIENTES DE TESTE (valor medio carrinho = R$ {:.0f})".format(VALOR_CARRINHO))
print("="*64)
resumo = seg.groupby("grupo").agg(
    n=("prob", "size"),
    prob_media=("prob", "mean"),
    tempo_medio=("tempo_site", "mean"),
).reindex(["alto_potencial", "engajado_mas_hesitante", "baixo_potencial", "intermediario"])
for g, r in resumo.iterrows():
    if pd.isna(r["n"]):
        continue
    print("  {:<24} n={:>3}  prob_media={:.1%}  tempo_medio={:.1f}min".format(
        g, int(r["n"]), r["prob_media"], r["tempo_medio"]))

# ---------------------------------------------------------------
# 2 + 3) Estrategia + impacto de receita
# uplift assumido de conversao por grupo (pontos percentuais sobre a base)
# ---------------------------------------------------------------
estrategias = {
    "alto_potencial": {
        "uplift": 0.05,
        "estrategia": "Checkout otimizado (1-clique, frete gratis no limiar). NAO dar desconto - ja compram; desconto so corroi margem."
    },
    "engajado_mas_hesitante": {
        "uplift": 0.15,
        "estrategia": "Gatilho de conversao: desconto direcionado/cupom de saida + prova social (reviews) e urgencia (estoque). Sao o maior ROI: ja engajaram, falta empurrao."
    },
    "baixo_potencial": {
        "uplift": 0.08,
        "estrategia": "Nutricao de baixo custo: conteudo/email, retargeting leve. Nao queimar desconto agressivo - ROI baixo."
    },
    "intermediario": {
        "uplift": 0.10,
        "estrategia": "A/B test: oferta leve + remarketing. Observar resposta antes de investir."
    },
}

print("\n" + "="*64)
print("2) ESTRATEGIA + 3) IMPACTO DE RECEITA")
print("="*64)
ganho_total = 0.0
for g, r in resumo.iterrows():
    if pd.isna(r["n"]):
        continue
    n = int(r["n"])
    info = estrategias[g]
    novas_conversoes = n * info["uplift"]
    ganho = novas_conversoes * VALOR_CARRINHO
    ganho_total += ganho
    print("\n[{}]  (n={})".format(g.upper(), n))
    print("  Estrategia : {}".format(info["estrategia"]))
    print("  Uplift assumido         : +{:.0f} pp de conversao".format(info["uplift"]*100))
    print("  Conversoes extras (est.): {:.1f} clientes".format(novas_conversoes))
    print("  Ganho de receita (est.) : R$ {:,.2f}".format(ganho))

print("\n" + "="*64)
print("GANHO DE RECEITA TOTAL (amostra de 200 clientes de teste): R$ {:,.2f}".format(ganho_total))
print("="*64)
# extrapolacao para a base completa de 1000
print("Extrapolado p/ 1000 clientes (x5): R$ {:,.2f}".format(ganho_total*5))
