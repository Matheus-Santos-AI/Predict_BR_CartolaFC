# 🧠 Arquitetura e Decisões Técnicas

## Por que GRU?

As **Gated Recurrent Units (GRU)** foram escolhidas por serem uma variante eficiente das redes recorrentes (RNNs), capazes de capturar dependências temporais sem o custo computacional do LSTM completo. No contexto do Cartola FC:

- Cada jogador tem um histórico de desempenho ao longo das rodadas — uma sequência temporal natural
- A GRU aprende padrões como "jogadores em boa fase tendem a manter desempenho" ou "lesões recentes afetam a pontuação"
- Duas camadas GRU permitem capturar padrões de curto e médio prazo simultaneamente

## Janela temporal

O parâmetro `JANELA_TEMPORAL = 5` significa que o modelo recebe as últimas **5 rodadas** de um jogador para prever a próxima. Esse valor foi escolhido pois:

- Rodadas mais distantes têm correlação menor com o desempenho atual
- Janelas muito pequenas (1-2) perdem contexto temporal
- Janelas muito grandes aumentam os requisitos de dados por jogador

## Normalização

Foi usada **normalização Min-Max** (`[0, 1]`) em vez de Z-score porque:

- As features têm distribuições assimétricas (ex: gols — maioria zero com picos)
- A GRU se beneficia de inputs no range `[0, 1]`
- Facilita a desnormalização posterior para interpretação dos resultados

## Regularização

O **Dropout de 30%** após cada camada GRU previne overfitting, especialmente importante dado o tamanho limitado do dataset (poucos jogadores × poucas rodadas por temporada).

O **EarlyStopping** com paciência de 10 épocas monitora a `val_loss` e restaura os melhores pesos, evitando treinamento desnecessário.

## Features utilizadas

As 13 features incluem tanto estatísticas brutas (gols, assistências, etc.) quanto informações contextuais (preço de mercado, média histórica, posição, clube). O preço e a média são proxies importantes da qualidade do jogador e são muito usados pelos participantes do Cartola.

## Limitações conhecidas

- A API pública do Cartola só disponibiliza dados históricos limitados
- Jogadores com menos de 5 rodadas jogadas são excluídos das previsões
- O modelo não considera o adversário da próxima rodada (fator importante no futebol)
- Transferências e mudanças de clube não são tratadas explicitamente
