# 🤝 Como Contribuir

Obrigado pelo interesse em contribuir com este projeto! Aqui estão as diretrizes.

## Fluxo de trabalho

1. **Fork** o repositório
2. Crie uma branch com nome descritivo:
   ```bash
   git checkout -b feature/nome-da-feature
   # ou
   git checkout -b fix/descricao-do-bug
   ```
3. Faça suas alterações seguindo os padrões abaixo
4. Adicione ou atualize os testes em `tests/`
5. Confirme que todos os testes passam:
   ```bash
   python -m pytest tests/ -v
   ```
6. Abra um **Pull Request** com uma descrição clara do que foi feito

## Padrões de código

- Siga o estilo do código existente (docstrings em português, comentários explicativos)
- Nomes de variáveis em português (padrão do projeto)
- Funções devem ter docstring descrevendo o propósito e os parâmetros
- Mantenha funções curtas e com responsabilidade única

## Ideias de contribuição

- 🔧 Melhorias na arquitetura do modelo (LSTM, Transformer, etc.)
- 📊 Novas visualizações ou métricas de avaliação
- 🌐 Melhorias na integração com a API do Cartola
- ✅ Ampliação da cobertura de testes
- 📖 Melhorias na documentação

## Dúvidas

Abra uma **Issue** descrevendo sua dúvida ou sugestão.
