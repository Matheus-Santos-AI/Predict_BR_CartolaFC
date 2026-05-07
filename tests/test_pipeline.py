"""
Testes unitários para as funções do pipeline Cartola GRU.
Execute com: python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pandas as pd
import pytest

from main import (
    gerar_dataset_sintetico,
    preparar_dataframe,
    filtrar_provaveis,
    codificar_e_normalizar,
    construir_sequencias,
    dividir_dados,
    construir_modelo_gru,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def df_sintetico():
    """Dataset sintético pequeno para testes rápidos."""
    return gerar_dataset_sintetico(num_jogadores=30, num_rodadas=10)


@pytest.fixture
def df_processado(df_sintetico):
    """DataFrame após filtragem e codificação."""
    df_prep = preparar_dataframe(None, df_sintetico)
    df_prov = filtrar_provaveis(df_prep)
    return df_prov


# ─── Testes de geração de dados ───────────────────────────────────────────────

class TestGeracaoDados:

    def test_shape_dataset_sintetico(self, df_sintetico):
        """Verifica que o dataset tem o número correto de linhas."""
        assert len(df_sintetico) == 30 * 10

    def test_colunas_obrigatorias(self, df_sintetico):
        """Verifica presença de colunas essenciais."""
        colunas = {"atleta_id", "rodada", "pontuacao", "posicao_id", "clube_id", "status"}
        assert colunas.issubset(set(df_sintetico.columns))

    def test_pontuacao_nao_negativa(self, df_sintetico):
        """Pontuações nunca devem ser negativas."""
        assert (df_sintetico["pontuacao"] >= 0).all()

    def test_rodadas_no_range_correto(self, df_sintetico):
        """Rodadas devem estar entre 1 e num_rodadas."""
        assert df_sintetico["rodada"].min() == 1
        assert df_sintetico["rodada"].max() == 10


# ─── Testes de preparação do DataFrame ───────────────────────────────────────

class TestPreparacaoDataFrame:

    def test_preparar_retorna_dataframe(self, df_sintetico):
        df = preparar_dataframe(None, df_sintetico)
        assert isinstance(df, pd.DataFrame)

    def test_ordenacao_por_atleta_e_rodada(self, df_sintetico):
        df = preparar_dataframe(None, df_sintetico)
        for atleta_id, grupo in df.groupby("atleta_id"):
            rodadas = grupo["rodada"].values
            assert list(rodadas) == sorted(rodadas), \
                f"Rodadas fora de ordem para atleta {atleta_id}"


# ─── Testes de filtragem de prováveis ─────────────────────────────────────────

class TestFiltragemProvaveis:

    def test_filtro_retorna_somente_provaveis(self, df_sintetico):
        df = preparar_dataframe(None, df_sintetico)
        df_prov = filtrar_provaveis(df)
        ultima_rodada = df["rodada"].max()
        status_ultima = df_prov[df_prov["rodada"] == ultima_rodada]["status"].unique()
        assert list(status_ultima) == ["Provável"]

    def test_filtragem_nao_esvazia_dataframe(self, df_sintetico):
        df = preparar_dataframe(None, df_sintetico)
        df_prov = filtrar_provaveis(df)
        assert len(df_prov) > 0


# ─── Testes de codificação e normalização ────────────────────────────────────

class TestCodificacaoNormalizacao:

    def test_normalizacao_no_range_0_1(self, df_processado):
        df_proc, cols, norm = codificar_e_normalizar(df_processado)
        for col in cols:
            assert df_proc[col].between(0.0, 1.0).all(), \
                f"Coluna {col} fora do range [0, 1]"

    def test_colunas_features_nao_vazio(self, df_processado):
        _, cols, _ = codificar_e_normalizar(df_processado)
        assert len(cols) > 0


# ─── Testes de construção de sequências ──────────────────────────────────────

class TestSequencias:

    def test_shape_sequencias(self, df_processado):
        df_proc, cols, _ = codificar_e_normalizar(df_processado)
        janela = 3
        X, y = construir_sequencias(df_proc, cols, janela=janela)
        assert X.ndim == 3
        assert X.shape[1] == janela
        assert X.shape[2] == len(cols)
        assert y.ndim == 1
        assert len(X) == len(y)

    def test_sem_amostras_nan(self, df_processado):
        df_proc, cols, _ = codificar_e_normalizar(df_processado)
        X, y = construir_sequencias(df_proc, cols, janela=3)
        assert not np.isnan(X).any()
        assert not np.isnan(y).any()


# ─── Testes de divisão de dados ───────────────────────────────────────────────

class TestDivisaoDados:

    def test_tamanhos_corretos(self, df_processado):
        df_proc, cols, _ = codificar_e_normalizar(df_processado)
        X, y = construir_sequencias(df_proc, cols, janela=3)
        if len(X) < 10:
            pytest.skip("Amostras insuficientes para esse teste.")
        X_tr, X_val, X_te, y_tr, y_val, y_te = dividir_dados(X, y, 0.15, 0.15)
        total = len(X_tr) + len(X_val) + len(X_te)
        assert total == len(X)


# ─── Testes de construção do modelo ──────────────────────────────────────────

class TestModelo:

    def test_modelo_compilado_corretamente(self):
        forma_entrada = (5, 13)
        modelo = construir_modelo_gru(forma_entrada)
        assert modelo.optimizer is not None
        assert modelo.loss == "mse"

    def test_modelo_prediz_shape_correto(self):
        forma_entrada = (5, 13)
        modelo = construir_modelo_gru(forma_entrada)
        batch = np.random.rand(4, 5, 13).astype(np.float32)
        pred = modelo.predict(batch, verbose=0)
        assert pred.shape == (4, 1)
