"""
Gera o arquivo data/sample/synthetic_sample.csv para demonstração.
Execute este script uma vez a partir da raiz do repositório:

    python data/sample/generate_sample.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from main import gerar_dataset_sintetico

df = gerar_dataset_sintetico(num_jogadores=20, num_rodadas=10)
output_path = os.path.join(os.path.dirname(__file__), "synthetic_sample.csv")
df.to_csv(output_path, index=False)
print(f"Amostra salva em: {output_path}  ({len(df)} linhas)")
