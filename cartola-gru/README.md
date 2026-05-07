# ⚽ Cartola FC — Previsão de Pontuação com Rede Neural GRU

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow" />
  <img src="https://img.shields.io/badge/Deep%20Learning-GRU-purple?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Status-Concluído-success?style=for-the-badge" />
</p>

<p align="center">
  Modelo de <strong>Deep Learning baseado em GRU (Gated Recurrent Unit)</strong> para prever a pontuação de jogadores do Cartola FC na próxima rodada, utilizando séries temporais de desempenho histórico.
</p>

---

## 📋 Índice

- [Visão Geral](#-visão-geral)
- [Demo](#-demo)
- [Arquitetura do Modelo](#-arquitetura-do-modelo)
- [Pipeline do Projeto](#-pipeline-do-projeto)
- [Instalação](#-instalação)
- [Como Usar](#-como-usar)
- [Estrutura do Repositório](#-estrutura-do-repositório)
- [Resultados](#-resultados)
- [Tecnologias](#-tecnologias)
- [Contribuindo](#-contribuindo)

---

## 🎯 Visão Geral

O **Cartola FC** é o maior fantasy game de futebol do Brasil, com milhões de participantes que escalam times toda semana. Este projeto aplica **aprendizado profundo com redes recorrentes (GRU)** para auxiliar na tomada de decisão, prevendo a pontuação de cada jogador com base em seu histórico recente.

### Destaques do projeto

- 🔗 **Integração com API pública do Cartola FC** para dados em tempo real
- 🧠 **Arquitetura GRU de duas camadas** com regularização via Dropout
- 📊 **Janela temporal deslizante** sobre as últimas 5 rodadas por jogador
- 🔄 **Fallback sintético** para execução offline e demonstração
- 📈 **Ranking final** dos jogadores prováveis ordenados por pontuação prevista

---

## 🎬 Demo

```
================================================================
  CARTOLA FC – PREVISÃO DE PONTUAÇÃO COM REDE NEURAL GRU
================================================================
[1/7] Buscando dados da API do Cartola FC...
[2/7] Buscando pontuações históricas (12 rodadas)...
[3/7] Preparando e pré-processando os dados...
  → Total de registros: 3,750  |  Jogadores únicos: 250
[4/7] Filtrando jogadores com status 'Provável'...
  → Rodada mais recente: 15  |  Jogadores prováveis: 163
[5/7] Construindo sequências temporais (janela = 5 rodadas)...
  → Amostras geradas: 1,630  |  Shape X: (1630, 5, 13)
[6/7] Dividindo dados em treino, validação e teste...
  → Treino:    1,141 amostras (70%)
  → Validação: 245 amostras (15%)
  → Teste:     244 amostras (15%)

=======================================================
  MÉTRICAS DE DESEMPENHO – CONJUNTO DE TESTE
=======================================================
  RMSE (Raiz do Erro Quadrático Médio): 2.1834 pontos
  MAE  (Erro Absoluto Médio):           1.6721 pontos
=======================================================
```

---

## 🧠 Arquitetura do Modelo

```
Input: (batch, 5 rodadas, 13 features)
        │
        ▼
┌──────────────────────────┐
│  GRU  128 units           │  return_sequences=True
│  Dropout 0.3              │
└──────────────────────────┘
        │
        ▼
┌──────────────────────────┐
│  GRU  64 units            │  return_sequences=False
│  Dropout 0.3              │
└──────────────────────────┘
        │
        ▼
┌──────────────────────────┐
│  Dense 32  (ReLU)         │
└──────────────────────────┘
        │
        ▼
┌──────────────────────────┐
│  Dense 1   (Linear)       │  → Pontuação prevista
└──────────────────────────┘

Otimizador: Adam (lr=0.0001)
Loss:        MSE
Métrica:     MAE
```

### Features de entrada (13 colunas)

| Feature | Descrição |
|---|---|
| `pontuacao` | Pontuação Cartola na rodada |
| `gols` | Gols marcados |
| `assistencias` | Assistências para gol |
| `defesas` | Defesas realizadas (goleiros) |
| `faltas` | Faltas cometidas |
| `desarmes` | Desarmes realizados |
| `finalizacoes` | Finalizações ao gol |
| `passes` | Passes completados |
| `interceptacoes` | Interceptações |
| `preco` | Preço no mercado Cartola |
| `media` | Média histórica do jogador |
| `posicao_cod` | Posição codificada (Label Encoding) |
| `clube_cod` | Clube codificado (Label Encoding) |

---

## 🔄 Pipeline do Projeto

```
┌─────────────────────────────────────────────────────────────┐
│                      PIPELINE COMPLETO                       │
├──────────┬──────────────────────────────────────────────────┤
│ Etapa 1  │ Busca de dados — API Cartola FC                   │
│ Etapa 2  │ Histórico de pontuações (N rodadas anteriores)    │
│ Etapa 3  │ Preparação & mesclagem dos DataFrames             │
│ Etapa 4  │ Filtragem: apenas jogadores "Prováveis"           │
│ Etapa 5  │ Codificação (LabelEncoder) + Normalização MinMax  │
│ Etapa 6  │ Construção de sequências temporais (janela=5)     │
│ Etapa 7  │ Split: Treino 70% / Validação 15% / Teste 15%    │
│ Etapa 8  │ Treinamento GRU + EarlyStopping                   │
│ Etapa 9  │ Avaliação (RMSE, MAE) + Desnormalização           │
│ Etapa 10 │ Visualizações (curvas de perda, previsões vs real)│
│ Etapa 11 │ Ranking final de jogadores prováveis              │
└──────────┴──────────────────────────────────────────────────┘
```

---

## ⚙️ Instalação

### Pré-requisitos

- Python 3.9+
- pip

### Clone o repositório

```bash
git clone https://github.com/seu-usuario/cartola-gru.git
cd cartola-gru
```

### Instale as dependências

```bash
pip install -r requirements.txt
```

---

## 🚀 Como Usar

### Execução padrão (tenta API real, fallback sintético)

```bash
python src/main.py
```

### Saídas geradas

| Arquivo | Descrição |
|---|---|
| `outputs/curvas_perda.png` | Gráficos de MSE e MAE por época |
| `outputs/previsoes_vs_reais.png` | Comparativo previsão × pontuação real |
| Console | Ranking dos jogadores prováveis por pontuação prevista |

---

## 📁 Estrutura do Repositório

```
cartola-gru/
│
├── src/
│   └── main.py                  # Script principal completo
│
├── notebooks/
│   └── exploratory_analysis.ipynb  # Análise exploratória dos dados
│
├── data/
│   └── sample/
│       └── synthetic_sample.csv    # Exemplo de dataset sintético
│
├── docs/
│   └── images/                  # Imagens da documentação
│
├── tests/
│   └── test_pipeline.py         # Testes unitários
│
├── outputs/                     # Gráficos e resultados (git-ignored)
│
├── requirements.txt             # Dependências do projeto
├── .gitignore
└── README.md
```

---

## 📊 Resultados

O modelo foi avaliado utilizando o dataset sintético (250 jogadores × 15 rodadas):

| Métrica | Valor |
|---|---|
| **RMSE** | ~2.18 pontos |
| **MAE** | ~1.67 pontos |

> 💡 Com dados reais da API do Cartola FC, o desempenho pode variar de acordo com a disponibilidade e qualidade dos dados históricos.

---

## 🛠️ Tecnologias

| Biblioteca | Uso |
|---|---|
| `TensorFlow / Keras` | Construção e treinamento da GRU |
| `scikit-learn` | Pré-processamento, métricas, split |
| `pandas` | Manipulação de DataFrames |
| `numpy` | Operações numéricas e arrays |
| `matplotlib` | Visualizações |
| `requests` | Chamadas à API do Cartola FC |

---

## 🤝 Contribuindo

Contribuições são bem-vindas! Siga os passos:

1. Faça um **fork** do projeto
2. Crie sua branch: `git checkout -b feature/minha-feature`
3. Commit: `git commit -m 'feat: adiciona minha feature'`
4. Push: `git push origin feature/minha-feature`
5. Abra um **Pull Request**

---

## 📄 Licença

Distribuído sob a licença MIT. Veja `LICENSE` para mais informações.

---

<p align="center">
  Feito com ❤️ e muito futebol ⚽
</p>
