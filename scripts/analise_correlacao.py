# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
df = pd.read_csv(os.path.join(DATA, "ecommerce_conversao.csv"))

print("="*70)
print("DATASET: {} linhas, {} colunas".format(*df.shape))
print("Taxa de conversao geral: {:.2%}".format(df["comprou"].mean()))
print("="*70)

# ---------------------------------------------------------------
# 1) Correlacao de cada feature numerica com 'comprou'
# ---------------------------------------------------------------
print("\n1) CORRELACAO (Pearson) DAS FEATURES NUMERICAS COM 'comprou'")
print("-"*70)
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
num_cols = [c for c in num_cols if c not in ("comprou", "user_id")]
corr = df[num_cols + ["comprou"]].corr()["comprou"].drop("comprou")
corr = corr.sort_values(key=lambda s: s.abs(), ascending=False)
for feat, val in corr.items():
    print("  {:<32} {:+.4f}".format(feat, val))

# ---------------------------------------------------------------
# 2) Taxa de conversao por 'visitante_recorrente'
# ---------------------------------------------------------------
print("\n2) TAXA DE CONVERSAO POR 'visitante_recorrente'")
print("-"*70)
g2 = df.groupby("visitante_recorrente")["comprou"].agg(["mean", "count"])
for idx, row in g2.iterrows():
    rotulo = "Recorrente (1)" if idx == 1 else "Novo (0)"
    print("  {:<16} conversao={:.2%}   (n={})".format(rotulo, row["mean"], int(row["count"])))

# ---------------------------------------------------------------
# 3) Taxa de conversao por 'horario_compra'
# ---------------------------------------------------------------
print("\n3) TAXA DE CONVERSAO POR 'horario_compra'")
print("-"*70)
g3 = df.groupby("horario_compra")["comprou"].agg(["mean", "count"]).sort_values("mean", ascending=False)
for idx, row in g3.iterrows():
    print("  {:<12} conversao={:.2%}   (n={})".format(idx, row["mean"], int(row["count"])))

# ---------------------------------------------------------------
# 4) Grafico: tempo_site_minutos (buckets) x taxa de conversao
# ---------------------------------------------------------------
print("\n4) TAXA DE CONVERSAO POR FAIXA DE 'tempo_site_minutos'")
print("-"*70)
bins = [-np.inf, 2, 5, 10, np.inf]
labels = ["<2min", "2-5min", "5-10min", ">10min"]
df["faixa_tempo"] = pd.cut(df["tempo_site_minutos"], bins=bins, labels=labels)
g4 = df.groupby("faixa_tempo", observed=True)["comprou"].agg(["mean", "count"]).reindex(labels)
for idx, row in g4.iterrows():
    print("  {:<8} conversao={:.2%}   (n={})".format(idx, row["mean"], int(row["count"])))

fig, ax = plt.subplots(figsize=(9, 5.5))
taxas = (g4["mean"] * 100).values
bars = ax.bar(labels, taxas, color="#2E86C1", edgecolor="white", linewidth=1.5)
for bar, n in zip(bars, g4["count"].values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            "{:.1f}%\n(n={})".format(bar.get_height(), int(n)),
            ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_title("Taxa de Conversao por Tempo no Site", fontsize=14, fontweight="bold")
ax.set_xlabel("Tempo no site", fontsize=11)
ax.set_ylabel("Taxa de conversao (%)", fontsize=11)
ax.set_ylim(0, max(taxas) * 1.2)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
out_png = os.path.join(OUT, "graf_tempo.png")
plt.savefig(out_png, dpi=130)
print("\nGrafico salvo em: {}".format(out_png))
