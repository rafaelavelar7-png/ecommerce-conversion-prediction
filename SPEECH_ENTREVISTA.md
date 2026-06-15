# 🎤 SEU SPEECH DE ENTREVISTA (2-3 minutos)

---

## [QUANDO A PESSOA PEDIR: "Mostre um projeto onde você gerou impacto"]

Perfeito! Tenho um projeto que mostra exatamente isso.

Construí um **modelo de previsão de conversão em e-commerce** em 4 horas. Cenário: você tem 1.000 visitantes no site e precisa saber quem vai comprar — mas com precisão suficiente pra não desperdiçar dinheiro em estratégias genéricas.

**O caminho foi:**

Comecei com **exploração dos dados**. Descobri coisas interessantes: visitantes que ficam mais tempo no site têm 17 pontos de conversão a mais; ser recorrente importa, mas horário da compra é praticamente irrelevante.

Daí treinou um **RandomForest** com esses sinais. A acurácia ficou em 67%, e na hora pareça baixa, mas aqui tá o insight: dados reais não são perfeitos. As features que eu tinha — tempo, desconto, dispositivo — tinham correlação fraca (0.12-0.14). Então 67% **era exatamente o teto esperado**. Não era fracasso, era realista.

O que mudou tudo foi usar **SHAP** pra explicabilidade. Em vez de só ter um modelo que diz "sim" ou "não", consegui entender **por quê**. Exemplo real: um cliente novo que passou 13 minutos navegando — o modelo dizia "não vai comprar" porque era mobile e não tinha desconto. Mas tá super engajado. SHAP mostrou que se eu der um desconto agora, provavelmente converte.

Com essas explicações, consegui **segmentar em 4 grupos**:
- Os que já compram com tudo ótimo? Não dou desconto, otimizo checkout.
- Os super engajados que não converteram? Desconto + urgência.
- Os de baixo engajamento? Nutrição barata, sem gastar margem.

**Resultado:** R$ 14 mil em receita extrapolada pra 1.000 clientes — só mudando **onde** dá desconto, não quanto.

**O learning que mais valeu:**

Não é saber fazer modelo. É conseguir explicar modelo pra alguém não-técnico decidir. Empresa não paga por acurácia; paga por **insight que vira ação que vira dinheiro**.

Código, dados e análise tão no meu GitHub — todo reproduzível.

---

## [VARIAÇÕES SE PERGUNTAREM MAIS]

**"E os 67% de acurácia não é ruim?"**

Não. Explicar por quê: dados reais não dão correlação perfeita. Se tivesse pego só features aleatórias, acurácia seria 74% (chutando sempre "compra"). Os meus 67% vêm de um modelo que entende padrão e consegue segmentar. Métrica errada pro problema. Melhor métrica aqui era recall (86%) — captura 86% de quem realmente compra, que é ouro pra re-marketing.

**"Como você decide que algoritmo usar?"**

Comecei com RandomForest porque é robusto, fácil de explicar (feature importance) e funciona bem com features mistas (numérica + categórica). Se tivesse mais tempo, testaria XGBoost ou regressão logística pra comparar.

**"Que feedback você receberia de um PM?"**

Óbvio: qual feature adicional mais melhora? Tipo, dados demográficos? Histórico de compras prévias? Se tivesse, modelo melhoraria. Também: qual foi o teste real? Implementou em produção?

---

## [DICAS PRA FALAR]

✅ Fale como você PENSA, não como um manual
✅ Pause pra respirar (não é pressa)
✅ Olhe nos olhos (confiança)
✅ Se não souber uma resposta: "Ótima pergunta. Naquele momento fiz X porque Y, mas agora pensaria em Z"
✅ Termine com pergunta: "Faz sentido? Quer que eu detalhe em qual parte?"

---

## [TIMING]

Abertura: 15 seg
Caminho: 60 seg
Resultado: 30 seg
Learning: 15 seg
**Total: ~2 min**

(Sobra tempo pra eles fazerem perguntas — isso é BOM)
