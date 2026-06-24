# Projeto Final - Soybean 2025

Este diretório contém uma solução completa para o projeto final de Aprendizado de Máquina usando o dataset Kaggle `Advanced Soybean Agricultural Dataset (2025)`.

## Estrutura

- `analysis.py`: pipeline completo de carga, limpeza, modelagem, avaliação e geração de figuras.
- `data/`: cópia local do dataset usado no projeto.
- `outputs/`: tabelas, métricas, matriz de confusão, dataset limpo e figuras.
- `RELATORIO_PROJETO_FINAL_SOYBEAN.md`: relatório em formato de artigo.
- `RELATORIO_PROJETO_FINAL_SOYBEAN.tex`: versão LaTeX do relatório.

## Como executar

```bash
pip install -r requirements.txt
python -W ignore analysis.py
```

## Decisão metodológica principal

O arquivo do Kaggle contém `55.450` linhas, mas apenas `108` observações únicas. Por isso, o trabalho usa a versão deduplicada da base para evitar inflar artificialmente o desempenho dos modelos.

## Problema definido

A variável contínua `Seed Yield per Unit Area (SYUA)` foi transformada em três classes balanceadas de produtividade:

- `Low`
- `Medium`
- `High`

Essa transformação permitiu tratar o problema como classificação, alinhando o experimento com o roteiro da disciplina.
