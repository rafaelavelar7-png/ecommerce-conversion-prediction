# Previsão e Otimização de Conversão em E-commerce

Projeto de ciência de dados que analisa o comportamento de **1.000 sessões de e-commerce**, treina um modelo para prever quem vai comprar, **explica cada previsão** (SHAP) e transforma isso em **estratégias acionáveis com ROI estimado**. O objetivo não é só prever a conversão, mas responder à pergunta de negócio: *em quais clientes vale a pena investir, com qual tática, e quanto isso retorna?*

---

## 1. Dataset & EDA

**Fonte:** `ecommerce_conversao.csv` — 1.000 sessões, 9 colunas. Taxa de conversão geral: **74%** (base desbalanceada).

| Coluna | Descrição |
|---|---|
| `tempo_site_minutos` | tempo de navegação na sessão |
| `paginas_visitadas` | nº de páginas vistas |
| `valor_carrinho_reais` | valor no carrinho |
| `desconto_aplicado_percent` | desconto aplicado |
| `dispositivo` | mobile / desktop |
| `horario_compra` | pico / fora_pico |
| `visitante_recorrente` | 0 = novo, 1 = recorrente |
| `comprou` | **alvo** (0/1) |

**O que descobrimos:**

- **Engajamento manda na conversão.** Quanto mais tempo no site, maior a conversão — relação crescente e consistente:

  | Tempo no site | Conversão |
  |---|---|
  | <2 min | 65% |
  | 2–5 min | 74% |
  | 5–10 min | 79% |
  | >10 min | **82%** |

- **Clientes recorrentes convertem muito mais:** 84% vs. 70% dos novos (+14 pontos) — o fator categórico mais forte.
- **Horário não importa:** pico (73%) vs. fora de pico (75%) é diferença de ruído.
- **Páginas visitadas não prevê compra** (correlação ~0). Quantidade de cliques ≠ intenção de compra.
- Correlações lineares com `comprou` são todas **fracas** (máx. ~0,14 para desconto e recorrência) — sinal de que features sozinhas explicam pouco; o valor está nas combinações.

> Código: `analise_correlacao.py` · Gráfico: `graf_tempo.png`

---

## 2. Modelo

**RandomForest** (300 árvores), split treino/teste 80/20 estratificado. Features: desconto, visitante_recorrente, tempo_site, dispositivo (one-hot) e valor_carrinho.

| Métrica | Valor | Leitura |
|---|---|---|
| Acurácia | 67,5% | acerta ~2 em cada 3 |
| Precision | 74,3% | dos que prevê "vai comprar", 74% compram |
| **Recall** | **85,8%** | **captura 86% de quem realmente compra** |
| F1-score | 79,6% | equilíbrio precision/recall |

**Matriz de confusão (200 clientes de teste):**

|  | Previu: Não | Previu: Sim |
|---|---|---|
| **Real: Não comprou** | 8 | 44 (falsos positivos) |
| **Real: Comprou** | 21 (falsos negativos) | 127 |

**Limitações (leitura honesta):**

- A acurácia (67,5%) fica só ~7 pontos acima de "chutar sempre compra" (74%). As features têm **sinal fraco**, então o teto preditivo é baixo *com os dados atuais*.
- Por causa do desbalanceamento, o modelo tende a "apostar em compra" na dúvida → **44 falsos positivos** é o erro dominante.
- Não houve tuning de hiperparâmetros nem balanceamento de classe — decisões deliberadas para manter o baseline simples e auditável.

> Código: `modelo_conversao.py` · Gráficos: `feat_imp.png`, `matriz_conf.png`

---

## 3. Explicabilidade (SHAP)

Modelo que não se explica não vira decisão de negócio. Usamos **SHAP** para abrir cada previsão: a partir de uma probabilidade-base de **74%** (média do modelo), cada feature empurra a previsão para cima (ajuda a comprar) ou para baixo.

**Exemplo real — cliente previsto como "vai comprar" (prob. 72,7%):**

| Feature | Impacto | Efeito |
|---|---|---|
| desconto = 0% | −0,103 | puxou **contra** |
| dispositivo = desktop | +0,078 | sustentou a previsão |
| valor_carrinho baixo (R$83) | −0,048 | puxou contra |

Mesmo classificado como comprador, a falta de desconto pesou contra — foi **ser desktop** que segurou a previsão positiva. É exatamente esse tipo de nuance que uma média global esconde.

**Por que importa:** a importância "nativa" do modelo dizia que dispositivo era quase irrelevante (~3%). O SHAP revelou que, **nas decisões individuais, o dispositivo tem peso real** (desktop empurra para compra, mobile contra). Sem isso, descartaríamos uma alavanca de UX válida.

> Código: `shap_conversao.py` · Gráficos: `shap_summary.png`, `shap_vai_comprar.png`, `shap_nao_comprar.png`

---

## 4. Segmentação & Estratégias

Os 200 clientes de teste foram divididos pela probabilidade prevista e pelo engajamento:

| Grupo | n | Perfil | Estratégia recomendada |
|---|---|---|---|
| **Alto potencial** (prob >70%) | 119 | já compram | **Checkout otimizado** (1-clique, frete grátis no limiar). *Sem desconto* — só corrói margem. |
| **Engajado mas hesitante** (>10min, prob <60%) | 8 | navegam muito, não fecham | **Gatilho de conversão**: cupom de saída + prova social + urgência. Maior ROI por cliente. |
| **Baixo potencial** (prob <40%) | 14 | baixa intenção | **Nutrição barata**: e-mail/conteúdo, retargeting leve. Não queimar margem. |
| **Intermediário** (demais) | 59 | indefinidos | **A/B test** com oferta leve antes de investir. |

Princípio: **gastar desconto onde ele converte (hesitantes), não onde já compram (alto potencial).**

> Código: `recomendacoes.py`

---

## 5. ROI Calculado

Premissa: ticket médio = **R$ 200**. Uplifts de conversão são **estimativas de planejamento** (a serem validadas em teste controlado), não medições.

| Grupo | n | Uplift assumido | Vendas extras | Ganho |
|---|---|---|---|---|
| Alto potencial | 119 | +5 pp | 6,0 | R$ 1.190 |
| Engajado/hesitante | 8 | +15 pp | 1,2 | R$ 240 |
| Baixo potencial | 14 | +8 pp | 1,1 | R$ 224 |
| Intermediário | 59 | +10 pp | 5,9 | R$ 1.180 |
| **Total (200 clientes)** | | | **~14 vendas** | **R$ 2.834** |

**Extrapolado para a base de 1.000 clientes (×5): ≈ R$ 14.170.**

Nota de leitura: o ganho **total** vem do volume (alto potencial + intermediário), mas o ganho **por cliente** é maior nos hesitantes (R$30/cliente vs R$10) — é onde cada real de desconto rende mais.

---

## 6. Como Reproduzir

Todo o código está em `outputs/`. Requisitos: Python 3.13, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `shap`.

```bash
pip install pandas numpy scikit-learn matplotlib shap

# Executar na ordem (cada script é independente e usa random_state=42)
python analise_correlacao.py   # EDA + gráfico de conversão por tempo
python modelo_conversao.py     # treino, métricas, matriz de confusão
python shap_conversao.py       # explicabilidade SHAP (global + 2 exemplos)
python recomendacoes.py        # segmentação + ROI
```

| Script | Saídas |
|---|---|
| `analise_correlacao.py` | `graf_tempo.png` |
| `modelo_conversao.py` | `feat_imp.png`, `matriz_conf.png` |
| `shap_conversao.py` | `shap_summary.png`, `shap_vai_comprar.png`, `shap_nao_comprar.png` |
| `recomendacoes.py` | tabela de ROI (stdout) |

Reprodutibilidade garantida por `random_state=42` no split e no modelo.

---

## 7. Próximos Passos

**Modelo**
- Balancear classes (`class_weight="balanced"`) e ajustar o threshold de decisão para reduzir os 44 falsos positivos.
- Comparar com LogisticRegression (baseline interpretável) e testar tuning de hiperparâmetros.
- Validação cruzada em vez de um único split, para medir estabilidade das métricas.

**Dados a coletar (maior alavanca de ganho)** — o sinal atual é fraco; novas features tendem a render mais que ajustar o algoritmo:
- Origem do tráfego (orgânico, pago, e-mail), categoria/itens do carrinho, histórico de compras do cliente.
- Sinais de hesitação: abandono de carrinho, idas e voltas ao checkout, tempo na página de pagamento.
- Janela temporal: recência da última visita, frequência de sessões.

**Produto**
- Rodar um **teste A/B controlado** para validar os uplifts assumidos (hoje são premissas).
- Operacionalizar a segmentação: exportar os clientes com grupo + estratégia para o time de CRM/growth.

---

*Projeto de análise exploratória e baseline preditivo. Números de ROI são projeções para priorização, não receita garantida.*
