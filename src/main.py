"""
=============================================================================
CARTOLA FC - PREVISÃO DE PONTUAÇÃO COM REDE NEURAL RECORRENTE (GRU)
=============================================================================
Este script busca dados da API do Cartola FC, pré-processa os dados,
constrói e treina um modelo GRU para prever a pontuação dos jogadores
na próxima rodada.

Dependências:
    pip install tensorflow numpy pandas scikit-learn matplotlib requests
=============================================================================
"""

# ─── Importações ─────────────────────────────────────────────────────────────
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import sys

from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Suprimir avisos desnecessários
warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")

# ─── Configurações globais ────────────────────────────────────────────────────
SEMENTE_ALEATORIA = 42
np.random.seed(SEMENTE_ALEATORIA)
tf.random.set_seed(SEMENTE_ALEATORIA)

JANELA_TEMPORAL = 5        # Número de rodadas anteriores usadas como entrada
TAMANHO_LOTE    = 64       # Batch size do treinamento
EPOCAS_MAX      = 150     # Número máximo de épocas
TAXA_APRENDIZADO = 0.0001     # Taxa de aprendizado do Adam
PACIENCIA_ES    = 10        # Paciência do EarlyStopping

# ─── Mapeamento de status dos jogadores ──────────────────────────────────────
STATUS_JOGADOR = {
    "Provável":     7,
    "Dúvida":       6,
    "Suspenso":     5,
    "Contundido":   4,
    "Nulo":         3,
    "Não listado":  2,
}

# =============================================================================
# 1. BUSCA DE DADOS DA API DO CARTOLA FC
# =============================================================================

def buscar_dados_mercado():
    """Busca os dados do mercado atual da API pública do Cartola FC."""
    url = "https://api.cartola.globo.com/atletas/mercado"
    print("\n[1/7] Buscando dados da API do Cartola FC...")
    try:
        resposta = requests.get(url, timeout=10)
        resposta.raise_for_status()
        return resposta.json()
    except requests.exceptions.RequestException as e:
        print(f"  ⚠  Falha ao acessar a API do Cartola: {e}")
        print("       Usando dataset sintético para demonstração...")
        return None


def buscar_pontuacoes_historicas(num_rodadas=15):
    """
    Busca as pontuações históricas de rodadas anteriores.
    Tenta rodadas de 1 até num_rodadas e agrega os resultados.
    """
    print(f"[2/7] Buscando pontuações históricas ({num_rodadas} rodadas)...")
    historico = []

    for rodada in range(1, num_rodadas + 1):
        url = f"https://api.cartola.globo.com/atletas/pontuados/{rodada}"
        try:
            resposta = requests.get(url, timeout=10)
            if resposta.status_code == 200:
                dados = resposta.json()
                atletas = dados.get("atletas", {})
                for atleta_id, info in atletas.items():
                    historico.append({
                        "atleta_id":   int(atleta_id),
                        "rodada":      rodada,
                        "pontuacao":   info.get("pontuacao", 0.0),
                        "apelido":     info.get("apelido", "Desconhecido"),
                        "posicao_id":  info.get("posicao_id", 0),
                        "clube_id":    info.get("clube_id", 0),
                        # Estatísticas individuais (podem vir zeradas se ausentes)
                        "gols":           info.get("scout", {}).get("G",  0),
                        "assistencias":   info.get("scout", {}).get("A",  0),
                        "defesas":        info.get("scout", {}).get("DE", 0),
                        "faltas":         info.get("scout", {}).get("FC", 0),
                        "desarmes":       info.get("scout", {}).get("DS", 0),
                        "finalizacoes":   info.get("scout", {}).get("FT", 0),
                        "passes":         info.get("scout", {}).get("PS", 0),
                        "interceptacoes": info.get("scout", {}).get("I",  0),
                    })
        except Exception:
            pass  # Rodada pode não existir; ignora silenciosamente

    return pd.DataFrame(historico)


def gerar_dataset_sintetico(num_jogadores=200, num_rodadas=15):
    """
    Gera um dataset sintético realista quando a API não está disponível.
    Simula jogadores com pontuações baseadas em seu 'potencial' individual
    mais ruído gaussiano.
    """
    print("  → Gerando dataset sintético para demonstração...")
    registros = []
    np.random.seed(SEMENTE_ALEATORIA)

    for jogador_id in range(1, num_jogadores + 1):
        # Cada jogador tem um potencial base diferente
        potencial = np.random.uniform(2.0, 12.0)
        posicao   = np.random.randint(1, 6)      # 1=GOL, 2=ZAG, 3=LAT, 4=MEI, 5=ATA
        clube     = np.random.randint(1, 21)
        status    = np.random.choice(
            ["Provável", "Dúvida", "Suspenso", "Contundido"],
            p=[0.65, 0.20, 0.08, 0.07]
        )

        for rodada in range(1, num_rodadas + 1):
            # Pontuação com tendência temporal (forma ao longo da temporada)
            tendencia = np.sin(rodada / num_rodadas * np.pi) * 2.0
            pontuacao = max(0.0, potencial + tendencia + np.random.normal(0, 2.5))

            registros.append({
                "atleta_id":      jogador_id,
                "rodada":         rodada,
                "apelido":        f"Jogador_{jogador_id:03d}",
                "posicao_id":     posicao,
                "clube_id":       clube,
                "status":         status,
                "pontuacao":      round(pontuacao, 2),
                "gols":           int(np.random.poisson(0.15 * (posicao == 5))),
                "assistencias":   int(np.random.poisson(0.10)),
                "defesas":        int(np.random.poisson(0.5 * (posicao == 1))),
                "faltas":         int(np.random.poisson(0.3)),
                "desarmes":       int(np.random.poisson(0.4 * (posicao in [2, 3]))),
                "finalizacoes":   int(np.random.poisson(0.2)),
                "passes":         int(np.random.poisson(30)),
                "interceptacoes": int(np.random.poisson(0.2)),
                "preco":          round(np.random.uniform(3.0, 30.0), 2),
                "media":          round(potencial + np.random.normal(0, 1.0), 2),
            })

    return pd.DataFrame(registros)


# =============================================================================
# 2. PREPARAÇÃO E PRÉ-PROCESSAMENTO DOS DADOS
# =============================================================================

def preparar_dataframe(dados_mercado, historico):
    """
    Combina dados do mercado atual com o histórico de pontuações.
    Garante que as colunas essenciais existam e estejam tipadas corretamente.
    """
    print("[3/7] Preparando e pré-processando os dados...")

    if dados_mercado is not None and historico is not None and not historico.empty:
        # ── Extrai informações básicas dos atletas do mercado atual ──────────
        atletas_raw = dados_mercado.get("atletas", [])
        lista_atletas = []
        for a in atletas_raw:
            lista_atletas.append({
                "atleta_id":  a.get("atleta_id"),
                "apelido":    a.get("apelido", "Desconhecido"),
                "posicao_id": a.get("posicao_id", 0),
                "clube_id":   a.get("clube_id", 0),
                "status":     a.get("status_id", 7),   # 7 = Provável
                "preco":      a.get("preco_num", 0.0),
                "media":      a.get("media_num", 0.0),
            })
        df_mercado = pd.DataFrame(lista_atletas)

        # ── Mapeia status numérico → texto ────────────────────────────────
        mapa_status_inv = {v: k for k, v in STATUS_JOGADOR.items()}
        df_mercado["status"] = df_mercado["status"].map(
            lambda x: mapa_status_inv.get(x, "Desconhecido")
        )

        # ── Mescla histórico com mercado ──────────────────────────────────
        df = historico.merge(
            df_mercado[["atleta_id", "status", "preco", "media"]],
            on="atleta_id", how="left"
        )
        df["status"] = df["status"].fillna("Desconhecido")
        df["preco"]  = df["preco"].fillna(df["preco"].median())
        df["media"]  = df["media"].fillna(df["media"].median())

    else:
        # Usa dataset sintético que já tem todas as colunas
        df = historico.copy()

    # ── Garante tipos numéricos ──────────────────────────────────────────────
    colunas_numericas = [
        "pontuacao", "gols", "assistencias", "defesas",
        "faltas", "desarmes", "finalizacoes", "passes",
        "interceptacoes", "preco", "media"
    ]
    for col in colunas_numericas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df = df.sort_values(["atleta_id", "rodada"]).reset_index(drop=True)
    print(f"  → Total de registros: {len(df):,}  |  Jogadores únicos: {df['atleta_id'].nunique():,}")
    return df


def filtrar_provaveis(df):
    """
    Filtra apenas jogadores com status 'Provável' na última rodada disponível,
    mantendo todo o histórico desses jogadores para a sequência temporal.
    """
    print("[4/7] Filtrando jogadores com status 'Provável'...")
    ultima_rodada = df["rodada"].max()

    # IDs dos jogadores com status 'Provável' na última rodada
    ids_provaveis = df.loc[
        (df["rodada"] == ultima_rodada) & (df["status"] == "Provável"),
        "atleta_id"
    ].unique()

    df_filtrado = df[df["atleta_id"].isin(ids_provaveis)].copy()
    print(f"  → Rodada mais recente: {ultima_rodada}  |  Jogadores prováveis: {len(ids_provaveis):,}")
    return df_filtrado


def codificar_e_normalizar(df):
    """
    Codifica variáveis categóricas e normaliza as features numéricas.
    Retorna o DataFrame transformado e os objetos de escala/codificação.
    """
    # ── Codificação de posição e clube (Label Encoding) ──────────────────────
    le_posicao = LabelEncoder()
    le_clube   = LabelEncoder()

    df["posicao_cod"] = le_posicao.fit_transform(df["posicao_id"].astype(str))
    df["clube_cod"]   = le_clube.fit_transform(df["clube_id"].astype(str))

    # ── Colunas de features usadas pelo modelo ────────────────────────────────
    colunas_features = [
        "pontuacao", "gols", "assistencias", "defesas",
        "faltas", "desarmes", "finalizacoes", "passes",
        "interceptacoes", "preco", "media",
        "posicao_cod", "clube_cod"
    ]
    # Remove colunas ausentes
    colunas_features = [c for c in colunas_features if c in df.columns]

    # ── Normalização Min-Max ──────────────────────────────────────────────────
    normalizador = MinMaxScaler()
    df[colunas_features] = normalizador.fit_transform(df[colunas_features])

    return df, colunas_features, normalizador


# =============================================================================
# 3. CONSTRUÇÃO DAS SEQUÊNCIAS TEMPORAIS
# =============================================================================

def construir_sequencias(df, colunas_features, janela=JANELA_TEMPORAL):
    """
    Para cada jogador, cria janelas deslizantes de tamanho `janela`:
      - X: sequência de `janela` rodadas consecutivas (features)
      - y: pontuação normalizada da rodada seguinte (alvo)
    """
    print(f"[5/7] Construindo sequências temporais (janela = {janela} rodadas)...")
    X_lista, y_lista = [], []

    for atleta_id, grupo in df.groupby("atleta_id"):
        grupo = grupo.sort_values("rodada")
        valores = grupo[colunas_features].values
        alvo    = grupo["pontuacao"].values   # pontuação já normalizada

        # Cria janelas deslizantes
        for i in range(len(valores) - janela):
            X_lista.append(valores[i : i + janela])
            y_lista.append(alvo[i + janela])

    X = np.array(X_lista, dtype=np.float32)
    y = np.array(y_lista, dtype=np.float32)

    print(f"  → Amostras geradas: {len(X):,}  |  Shape X: {X.shape}  |  Shape y: {y.shape}")
    return X, y


# =============================================================================
# 4. DIVISÃO EM TREINO, VALIDAÇÃO E TESTE
# =============================================================================

def dividir_dados(X, y, proporcao_teste=0.15, proporcao_val=0.15):
    """
    Divide os dados em conjuntos de treino, validação e teste.
    Primeiro separa o teste, depois divide o restante em treino/validação.
    """
    print("[6/7] Dividindo dados em treino, validação e teste...")

    # Separação treino+val / teste
    X_treino_val, X_teste, y_treino_val, y_teste = train_test_split(
        X, y, test_size=proporcao_teste, random_state=SEMENTE_ALEATORIA, shuffle=True
    )

    # Separação treino / validação
    proporcao_val_ajustada = proporcao_val / (1 - proporcao_teste)
    X_treino, X_val, y_treino, y_val = train_test_split(
        X_treino_val, y_treino_val,
        test_size=proporcao_val_ajustada,
        random_state=SEMENTE_ALEATORIA, shuffle=True
    )

    print(f"  → Treino:    {len(X_treino):,} amostras ({100*(1-proporcao_teste-proporcao_val):.0f}%)")
    print(f"  → Validação: {len(X_val):,} amostras ({100*proporcao_val:.0f}%)")
    print(f"  → Teste:     {len(X_teste):,} amostras ({100*proporcao_teste:.0f}%)")

    return X_treino, X_val, X_teste, y_treino, y_val, y_teste


# =============================================================================
# 5. CONSTRUÇÃO DO MODELO GRU
# =============================================================================

def construir_modelo_gru(forma_entrada):
    """
    Arquitetura:
      GRU(128, return_sequences=True) → Dropout(0.3)
      GRU(64)                         → Dropout(0.3)
      Dense(32, relu)
      Dense(1)          ← saída de regressão (pontuação normalizada)
    """
    print("\n[Modelo] Construindo arquitetura GRU...")

    modelo = Sequential([
        # ── Primeira camada GRU com retorno de sequências ────────────────────
        GRU(128, return_sequences=True, input_shape=forma_entrada,
            name="gru_1"),
        Dropout(0.3, name="dropout_1"),

        # ── Segunda camada GRU ───────────────────────────────────────────────
        GRU(64, return_sequences=False, name="gru_2"),
        Dropout(0.3, name="dropout_2"),

        # ── Camada densa intermediária ────────────────────────────────────────
        Dense(32, activation="relu", name="densa_1"),

        # ── Camada densa de saída (regressão) ────────────────────────────────
        Dense(1, activation="linear", name="saida"),
    ], name="CartolaPFC_GRU")

    # ── Compilação com Adam e MSE ─────────────────────────────────────────────
    otimizador = tf.keras.optimizers.Adam(learning_rate=TAXA_APRENDIZADO)
    modelo.compile(
        optimizer=otimizador,
        loss="mse",                            # Erro Quadrático Médio
        metrics=["mae"]                        # Erro Absoluto Médio (monitoramento)
    )

    return modelo


# =============================================================================
# 6. TREINAMENTO DO MODELO
# =============================================================================

def treinar_modelo(modelo, X_treino, y_treino, X_val, y_val):
    """
    Treina o modelo com EarlyStopping para evitar overfitting.
    Retorna o histórico de treinamento.
    """
    print(f"\n[Treinamento] Iniciando treinamento (máx. {EPOCAS_MAX} épocas)...")

    # Callback de parada antecipada baseada na perda de validação
    parada_antecipada = EarlyStopping(
        monitor="val_loss",
        patience=PACIENCIA_ES,
        restore_best_weights=True,
        verbose=1
    )

    historico = modelo.fit(
        X_treino, y_treino,
        validation_data=(X_val, y_val),
        epochs=EPOCAS_MAX,
        batch_size=TAMANHO_LOTE,
        callbacks=[parada_antecipada],
        verbose=1
    )

    print(f"  → Treinamento concluído em {len(historico.history['loss'])} épocas.")
    return historico


# =============================================================================
# 7. VISUALIZAÇÃO DAS CURVAS DE PERDA
# =============================================================================

def plotar_curvas_perda(historico, caminho_saida="curvas_perda.png"):
    """
    Gera e salva o gráfico das curvas de perda (treino vs validação).
    """
    print("\n[Gráfico] Plotando curvas de perda...")

    perda_treino = historico.history["loss"]
    perda_val    = historico.history["val_loss"]
    epocas       = range(1, len(perda_treino) + 1)

    fig, eixos = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Cartola FC – Treinamento do Modelo GRU", fontsize=14, fontweight="bold")

    # ── Gráfico 1: Perda MSE ─────────────────────────────────────────────────
    eixos[0].plot(epocas, perda_treino, "b-o", markersize=3, label="Treino")
    eixos[0].plot(epocas, perda_val,    "r-o", markersize=3, label="Validação")
    eixos[0].set_title("Perda (MSE)")
    eixos[0].set_xlabel("Época")
    eixos[0].set_ylabel("MSE")
    eixos[0].legend()
    eixos[0].grid(True, alpha=0.3)

    # ── Gráfico 2: MAE ───────────────────────────────────────────────────────
    mae_treino = historico.history.get("mae", historico.history.get("mean_absolute_error", []))
    mae_val    = historico.history.get("val_mae", historico.history.get("val_mean_absolute_error", []))

    if mae_treino:
        eixos[1].plot(epocas, mae_treino, "b-o", markersize=3, label="Treino")
        eixos[1].plot(epocas, mae_val,    "r-o", markersize=3, label="Validação")
        eixos[1].set_title("Erro Absoluto Médio (MAE)")
        eixos[1].set_xlabel("Época")
        eixos[1].set_ylabel("MAE")
        eixos[1].legend()
        eixos[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=150, bbox_inches="tight")
    print(f"  → Gráfico salvo em: {caminho_saida}")
    plt.show()


# =============================================================================
# 8. AVALIAÇÃO NO CONJUNTO DE TESTE
# =============================================================================

def avaliar_modelo(modelo, X_teste, y_teste, normalizador, colunas_features):
    """
    Avalia o modelo no conjunto de teste e imprime as métricas:
    RMSE (Raiz do Erro Quadrático Médio) e MAE (Erro Absoluto Médio).
    Os valores são desnormalizados para a escala original de pontuação.
    """
    print("\n[Avaliação] Calculando métricas no conjunto de teste...")

    # ── Previsões normalizadas ────────────────────────────────────────────────
    previsoes_norm = modelo.predict(X_teste, verbose=0).flatten()

    # ── Desnormalização: recria vetores de features com o alvo substituído ────
    idx_pontuacao = colunas_features.index("pontuacao")
    num_features  = len(colunas_features)

    def desnormalizar(valores_norm):
        """Desnormaliza um vetor de saída usando a escala do normalizador."""
        aux = np.zeros((len(valores_norm), num_features), dtype=np.float32)
        aux[:, idx_pontuacao] = valores_norm
        return normalizador.inverse_transform(aux)[:, idx_pontuacao]

    previsoes_real = desnormalizar(previsoes_norm)
    alvo_real      = desnormalizar(y_teste)

    # ── Métricas ──────────────────────────────────────────────────────────────
    rmse = np.sqrt(mean_squared_error(alvo_real, previsoes_real))
    mae  = mean_absolute_error(alvo_real, previsoes_real)

    print("\n" + "=" * 55)
    print("  MÉTRICAS DE DESEMPENHO – CONJUNTO DE TESTE")
    print("=" * 55)
    print(f"  RMSE (Raiz do Erro Quadrático Médio): {rmse:.4f} pontos")
    print(f"  MAE  (Erro Absoluto Médio):           {mae:.4f} pontos")
    print("=" * 55)

    return previsoes_real, alvo_real


# =============================================================================
# 9. VISUALIZAÇÃO DAS PREVISÕES vs VALORES REAIS
# =============================================================================

def plotar_previsoes(previsoes, reais, n_amostras=100,
                     caminho_saida="previsoes_vs_reais.png"):
    """
    Plota uma amostra das previsões comparadas aos valores reais.
    """
    n = min(n_amostras, len(previsoes))
    indices = np.arange(n)

    fig, eixo = plt.subplots(figsize=(14, 5))
    eixo.plot(indices, reais[:n],      "b-",  linewidth=1.5, label="Pontuação Real",   alpha=0.8)
    eixo.plot(indices, previsoes[:n],  "r--", linewidth=1.5, label="Pontuação Prevista", alpha=0.8)
    eixo.set_title(f"Previsões vs Pontuações Reais (primeiras {n} amostras do teste)",
                   fontsize=13, fontweight="bold")
    eixo.set_xlabel("Amostra")
    eixo.set_ylabel("Pontuação Cartola")
    eixo.legend()
    eixo.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=150, bbox_inches="tight")
    print(f"  → Gráfico salvo em: {caminho_saida}")
    plt.show()


# =============================================================================
# PIPELINE PRINCIPAL
# =============================================================================

def main():
    print("=" * 65)
    print("  CARTOLA FC – PREVISÃO DE PONTUAÇÃO COM REDE NEURAL GRU")
    print("=" * 65)

    # ── 1. Busca de dados ─────────────────────────────────────────────────────
    dados_mercado = buscar_dados_mercado()
    historico     = buscar_pontuacoes_historicas(num_rodadas=12)

    # Se API indisponível ou sem dados históricos suficientes, usa sintético
    usar_sintetico = (
        dados_mercado is None
        or historico is None
        or len(historico) < 100
    )

    if usar_sintetico:
        historico = gerar_dataset_sintetico(num_jogadores=250, num_rodadas=15)

    # ── 2. Preparação e filtragem ─────────────────────────────────────────────
    df = preparar_dataframe(dados_mercado if not usar_sintetico else None, historico)
    df_provaveis = filtrar_provaveis(df)

    if len(df_provaveis) < 50:
        print("  ⚠  Poucos jogadores prováveis. Usando todos os jogadores.")
        df_provaveis = df.copy()

    # ── 3. Codificação e normalização ─────────────────────────────────────────
    df_proc, colunas_features, normalizador = codificar_e_normalizar(df_provaveis)

    # ── 4. Sequências temporais ───────────────────────────────────────────────
    X, y = construir_sequencias(df_proc, colunas_features, janela=JANELA_TEMPORAL)

    if len(X) < 50:
        print("\n  ⚠  Amostras insuficientes para treinar. Encerrando.")
        sys.exit(1)

    # ── 5. Divisão treino / validação / teste ─────────────────────────────────
    X_treino, X_val, X_teste, y_treino, y_val, y_teste = dividir_dados(X, y)

    # ── 6. Construção do modelo ───────────────────────────────────────────────
    forma_entrada = (X_treino.shape[1], X_treino.shape[2])
    modelo = construir_modelo_gru(forma_entrada)
    modelo.summary()

    # ── 7. Treinamento ────────────────────────────────────────────────────────
    historico_treino = treinar_modelo(modelo, X_treino, y_treino, X_val, y_val)

    # ── 8. Gráficos de perda ──────────────────────────────────────────────────
    plotar_curvas_perda(historico_treino)

    # ── 9. Avaliação no teste ─────────────────────────────────────────────────
    previsoes, reais = avaliar_modelo(modelo, X_teste, y_teste, normalizador, colunas_features)

    # ── 10. Gráfico previsões vs reais ────────────────────────────────────────
    plotar_previsoes(previsoes, reais)

    # ── 11. Exemplo de previsão da próxima rodada ─────────────────────────────
    print("\n[Extra] Exemplo – Previsão para a próxima rodada")
    print("-" * 55)
    ultima_seq = X[-1:, :, :]   # Última sequência disponível no dataset
    prev_norm  = modelo.predict(ultima_seq, verbose=0).flatten()[0]

    # Desnormaliza
    aux = np.zeros((1, len(colunas_features)), dtype=np.float32)
    idx_pont = colunas_features.index("pontuacao")
    aux[0, idx_pont] = prev_norm
    prev_real = normalizador.inverse_transform(aux)[0, idx_pont]

    print(f"  Pontuação prevista para a próxima rodada: {prev_real:.2f} pontos")
    print("-" * 55)

    print("\n✔  Pipeline concluído com sucesso!\n")
    # Previsões individualizadas para cada jogador provável
    print("\n[Extra] Previsões individualizadas para jogadores prováveis")
    print("-" * 60)


    # Criar DataFrame vazio fora do loop
    df_final = pd.DataFrame(columns=["Jogador", "Pontuação", "Preço", "posicao_id"])

    for atleta_id, grupo in df_provaveis.groupby("atleta_id"):
        if len(grupo) >= JANELA_TEMPORAL:
            seq = grupo[colunas_features].values[-JANELA_TEMPORAL:]
            seq = np.expand_dims(seq, axis=0)

            prev_norm = modelo.predict(seq, verbose=0).flatten()[0]

            # Desnormaliza
            aux = np.zeros((1, len(colunas_features)), dtype=np.float32)
            idx_pont = colunas_features.index("pontuacao")
            aux[0, idx_pont] = prev_norm
            prev_real = normalizador.inverse_transform(aux)[0, idx_pont]

            # Pega o último vetor normalizado do jogador
            ultimo_vetor_norm = grupo[colunas_features].values[-1].reshape(1, -1)

            # Desnormaliza todas as features
            ultimo_vetor_real = normalizador.inverse_transform(ultimo_vetor_norm)

            # Extrai o preço real
            preco_real = ultimo_vetor_real[0, colunas_features.index("preco")]

            apelido = grupo["apelido"].iloc[-1]
            posicao = grupo ["posicao_id"].iloc[-1]


            # Criar novo dado como DataFrame
            novo_dado = pd.DataFrame([{"Jogador": apelido, "Pontuação": prev_real, "Preço":preco_real, "posicao_id":posicao}])

            # Concatenar sem apagar os anteriores
            df_final = pd.concat([df_final, novo_dado], ignore_index=True)

    # Ordenar em ordem decrescente
    df_final = df_final.sort_values(by="Pontuação", ascending=False).reset_index(drop=True)


    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)

    print(df_final)




            #print(f"{apelido:20s} → previsão: {prev_real:.2f} pontos")






    return modelo, historico_treino




# ─── Ponto de entrada ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    modelo_treinado, historico = main()


