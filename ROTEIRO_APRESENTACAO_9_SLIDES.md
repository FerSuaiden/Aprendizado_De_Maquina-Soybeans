# Roteiro de Apresentacao - 9 Slides

## Slide 1 - Apresentacao
**Titulo:** Classificacao de Produtividade em Soja com Aprendizado de Maquina

**Fala sugerida:**
"Boa [tarde/noite]. Nosso projeto aplica aprendizado de maquina ao dataset `Advanced Soybean Agricultural Dataset (2025)`, do Kaggle. A ideia central foi verificar se atributos agronomicos e fisiologicos da planta permitem classificar a produtividade da soja em tres niveis: baixa, media e alta."

## Slide 2 - Problema do Projeto
**Titulo:** O que estamos tentando prever?

**Fala sugerida:**
"A variavel principal da base e `Seed Yield per Unit Area`, que representa a produtividade. Em vez de fazer regressao para prever um valor exato, transformamos esse alvo continuo em tres classes: `Low`, `Medium` e `High`. Entao, o que estamos calculando aqui e uma classificacao supervisionada da produtividade da soja."

## Slide 3 - Base de Dados
**Titulo:** Dataset utilizado

**Fala sugerida:**
"Usamos um dataset com 55.450 linhas e 15 colunas, contendo medidas como altura da planta, numero de vagens, peso biologico, acucares, clorofila, peso de sementes e teor de proteina. Tambem existe uma coluna chamada `Parameters`, que resume fatores experimentais como genotipo, nivel de estresse hidrico e nivel de tratamento."

## Slide 4 - Achado Mais Importante da Auditoria
**Titulo:** Problema de qualidade dos dados

**Fala sugerida:**
"A descoberta mais importante do projeto foi que a base tinha muitas duplicatas. Das 55.450 linhas, apenas 108 eram observacoes unicas. Ou seja, se treinassemos os modelos na base original, as metricas poderiam ficar artificialmente infladas. Por isso, nossa decisao metodologica principal foi remover todas as duplicatas antes da modelagem."

## Slide 5 - Pre-processamento
**Titulo:** Como os dados foram preparados

**Fala sugerida:**
"Depois da deduplicacao, renomeamos as colunas, extraimos de `Parameters` as variaveis `c_level`, `s_level` e `g_level`, e criamos a classe final de produtividade com base em tercis. Tambem aplicamos `StandardScaler` nas variaveis numericas e `OneHotEncoder` na coluna categorica `random_block`. Todo esse fluxo foi organizado em pipeline com `scikit-learn`."

## Slide 6 - Ferramentas e Modelos
**Titulo:** Quais ferramentas de ML foram usadas?

**Fala sugerida:**
"O projeto foi implementado em Python com `pandas`, `numpy`, `matplotlib`, `seaborn` e principalmente `scikit-learn`. Os modelos testados foram `Logistic Regression`, `SVC` com kernel RBF, `Random Forest`, `Gradient Boosting` e `KNN`. Nao foi usada `MLP` nem rede neural neste trabalho."

## Slide 7 - Como avaliamos
**Titulo:** Estrategia de avaliacao

**Fala sugerida:**
"Para comparar os modelos, usamos validacao cruzada estratificada com 5 folds. As metricas calculadas foram `Accuracy`, `Precision macro`, `Recall macro` e `F1-score macro`. Essa escolha e importante porque temos tres classes e queremos uma comparacao equilibrada entre elas."

## Slide 8 - Resultados
**Titulo:** Melhor modelo encontrado

**Fala sugerida:**
"O melhor desempenho foi do `Gradient Boosting`, com `Accuracy` de aproximadamente 0,908 e `F1-score macro` de aproximadamente 0,906. Depois dele vieram `Random Forest` e `SVC`. Isso sugere que o problema tem relacoes nao lineares e que modelos baseados em arvores ou fronteiras nao lineares funcionam melhor que abordagens mais simples."

## Slide 9 - Interpretacao e Conclusao
**Titulo:** O que aprendemos?

**Fala sugerida:**
"As variaveis mais importantes para a classificacao foram `biological_weight`, `sugars`, `plant_height`, `chlorophyll_a663`, `chlorophyll_b649`, `weight_300_seeds`, `num_pods` e `seeds_per_pod`. Entao, concluimos que o projeto consegue classificar produtividade com bom desempenho, mas o principal cuidado foi garantir qualidade metodologica ao remover duplicatas. Sem essa etapa, o resultado pareceria melhor do que realmente e."

## Fechamento opcional
"Em resumo, estamos classificando a produtividade da soja em tres niveis usando aprendizado de maquina supervisionado, com comparacao entre cinco modelos classicos do `scikit-learn`, e o melhor foi `Gradient Boosting`."
