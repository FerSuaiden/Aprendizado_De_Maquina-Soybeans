# Classificação de Produtividade em Soja com Aprendizado de Maquina Usando o Advanced Soybean Agricultural Dataset (2025)

Fernando Alee Suaiden (NUSP 12680836)  
Gabriel Camargo Lopes (NUSP 14783553)

2026

## Resumo

Este trabalho apresenta um estudo de classificação de produtividade em soja com base em atributos agronômicos, fisiológicos e experimentais extraídos do dataset `Advanced Soybean Agricultural Dataset (2025)`, publicado no Kaggle. O objetivo foi investigar se modelos supervisionados de aprendizado de maquina são capazes de distinguir diferentes níveis de rendimento agrícola a partir de variáveis como altura da planta, numero de vagens, peso biológico, teor de açucares, índices de clorofila, peso de sementes e condições experimentais. Embora o arquivo original contenha 55.450 linhas, a auditoria inicial mostrou que apenas 108 observações eram únicas, exigindo um processo de deduplicação para evitar inflação artificial do desempenho. A produtividade continua (`Seed Yield per Unit Area`) foi convertida em um problema de classificação multiclasse com três níveis balanceados: `Low`, `Medium` e `High`. Foram avaliados seis classificadores com validação cruzada estratificada: Logistic Regression, SVC, Random Forest, Gradient Boosting, MLP e KNN. O melhor resultado foi obtido pelo Gradient Boosting, com `Accuracy = 0.9078`, `Precision macro = 0.9200`, `Recall macro = 0.9060` e `F1-score macro = 0.9061`. Os resultados indicam que atributos ligados a biomassa, teores de açúcar, altura da planta e clorofila possuem forte relação com a classe final de produtividade.

## Introdução

A soja ocupa papel central na agricultura mundial, sendo uma das principais culturas para produção de proteína vegetal e óleo, além de ter grande relevância econômica para cadeias de exportação, nutrição animal e industria alimentícia. Em países produtores e em programas de melhoramento genético, a capacidade de antecipar ou classificar o potencial de rendimento de uma cultivar e importante porque auxilia na tomada de decisão sobre manejo, seleção de genótipos, irrigação, estresse hídrico e planejamento de produtividade.

Nos últimos anos, técnicas de aprendizado de maquina tem sido incorporadas a agricultura de precisão para tratar problemas como previsão de rendimento, detecção de doenças, classificação de cultivares, interpretação de imagens de drones e analise de variáveis ambientais. Em especial, a predição de rendimento em soja aparece na literatura como uma tarefa promissora, pois o rendimento final resulta de interações complexas entre fatores biológicos, fisiológicos, genéticos e ambientais.

Neste trabalho, o foco não e estimar diretamente o valor continuo de produtividade, mas classificar cada observação em uma de três faixas de rendimento agrícola. Essa decisão adere ao roteiro da disciplina, que enfatiza o uso de modelos de classificação e a comparação por métricas como Accuracy, Precision, Recall e F1-score. Além disso, facilita a interpretação dos resultados, convertendo o problema em uma tarefa de apoio a decisão: identificar se determinada combinação experimental tende a produzir baixa, media ou alta produtividade.

Outro ponto importante deste projeto e a avaliação critica da qualidade do dataset. A auditoria inicial mostrou que a base disponibilizada possui um volume muito grande de linhas repetidas. Isso muda completamente a estrategia experimental, pois treinar e testar sobre duplicatas pode produzir resultados artificialmente otimistas. Assim, os objetivos deste artigo são verificar a adequação do dataset, realizar um pre-processamento consistente, comparar classificadores, identificar atributos relevantes e produzir um pipeline reprodutível.

Este artigo esta organizado da seguinte forma. A Seção 2 apresenta os trabalhos relacionados sobre predição de produtividade em soja e uso de aprendizado de maquina em dados agronômicos. A Seção 3 descreve o dataset, o pre-processamento, a definição do problema, a seleção de atributos e os modelos investigados. A Seção 4 apresenta os experimentos, os resultados quantitativos e a discussão. Por fim, a Seção 5 resume as conclusões e aponta possibilidades de trabalhos futuros.

## Trabalhos Relacionados

Como o `Advanced Soybean Agricultural Dataset (2025)` e muito recente, ainda ha poucos estudos formais usando exatamente essa mesma base. Por isso, os trabalhos relacionados considerados aqui concentram-se principalmente no mesmo problema cientifico: predição ou estimação de produtividade em soja a partir de variáveis agronômicas, fenotípicas, ambientais ou genômicas.

Li et al. (2024) estudaram a estimação de produtividade com fenotipagem de alta taxa a partir de imagens RGB obtidas de múltiplos ângulos. O trabalho comparou cinco modelos de aprendizado de maquina — CatBoost, LightGBM, Random Forest, GBDT e MLP — após extração e seleção de atributos visuais e morfológicos. Os autores relataram melhor desempenho para o GBDT, com `R² = 0.82`, indicando que modelos não lineares conseguem capturar bem a relação entre fenótipo visível e rendimento.

Lu et al. (2024) investigaram a estimação de produtividade em nível de condado nos Estados Unidos usando dados multiorigem de sensoriamento remoto. O modelo principal combinou CNN, BiGRU, mecanismo de atenção e otimização por GOA, sendo comparado com outras abordagens de aprendizado de maquina e deep learning. O estudo reforça duas ideias importantes para este projeto: a produtividade da soja depende de interações complexas entre múltiplas fontes de informação e modelos mais flexíveis tendem a superar abordagens lineares simples.

Santos et al. (2024), em um estudo com experimentos agronômicos de sistemas de manejo, compararam Random Forest com técnicas estatísticas tradicionais, como regressão linear, para predição de produtividade em soja. Os autores destacam o papel do ajuste de hiperparametros, do tamanho da base e da qualidade do experimento na estabilidade das previsões. Esse trabalho e particularmente próximo do presente artigo porque também utiliza dados experimentais tabulares, em vez de imagens ou series temporais remotas.

Van der Laan et al. (2024) compararam abordagens genômicas e fenômicas para prever produtividade, proteína e óleo em soja. Segundo os autores, a predicao fenomica apresentou o melhor desempenho para produtividade de sementes, enquanto a predição genômica foi mais competitiva para proteína e óleo. Esse resultado e relevante porque mostra que o desempenho preditivo depende fortemente do tipo de atributo disponível; no nosso caso, a base e composta por medidas fenotípicas/agronômicas diretamente observadas em experimento.

Serafin-Andrzejewska et al. (2026) analisaram o rendimento e a composição das sementes de 13 cultivares de soja em 10 locais no norte da Polônia, com delineamento em blocos casualizados e três repetições. O estudo mostrou que a variabilidade climática, especialmente temperatura e precipitação, teve maior influencia que a própria cultivar em vários resultados. Embora não seja um artigo de classificação, ele reforça a relevância da interação entre genótipo e ambiente, algo coerente com a estrutura experimental codificada em `Parameters`.

Sharma et al. (2025) realizaram uma revisão sistemática especificamente sobre predição de produtividade em milho e soja com aprendizado de maquina. A revisão analisou 82 artigos e mostrou que Random Forest, redes neurais artificiais, SVM e XGBoost estão entre os algoritmos mais utilizados, enquanto temperatura, precipitação, produtividade histórica, NDVI e pH do solo aparecem entre os atributos mais frequentes. Os autores também destacam desafios recorrentes ligados a qualidade dos dados, disponibilidade de observações e inclusão de fatores de manejo, pontos diretamente relacionados a discussão metodológica deste trabalho.

Também merece destaque o artigo de Chaves et al. (2025), que descreve uma base de ensaios multiambientais com 292 experimentos, 138 locais e 366 variedades de soja na Africa. Embora esse trabalho seja centrado na disponibilização da base e não em classificação supervisionada, ele exemplifica como conjuntos experimentais ricos em genótipo, ambiente e manejo podem sustentar analises mais robustas do que bases pequenas ou estruturalmente ambíguas.

Em síntese, a literatura recente converge em três pontos: a produtividade da soja e um problema multifatorial; modelos não lineares costumam apresentar melhor desempenho do que alternativas lineares simples; e a qualidade estrutural da base influencia decisivamente a confiabilidade dos resultados. A contribuição deste artigo esta justamente em aplicar essa perspectiva metodológica a uma base recente de Kaggle, enfatizando a auditoria e o pre-processamento antes da etapa de modelagem.

## Material e Métodos

### Descrição do Dataset

Foi utilizado o dataset `Advanced Soybean Agricultural Dataset (2025)`, disponibilizado no Kaggle por Wisam Dawood Abdullah. Segundo a pagina da base, o conjunto foi compilado em 2025 como parte de uma pesquisa colaborativa vinculada ao College of Agriculture da University of Tikrit, no Iraque.

O arquivo original possui 55.450 linhas e 15 colunas. As variáveis disponibilizadas são: `Parameters`, `Random`, `Plant Height`, `Number of Pods`, `Biological Weight`, `Sugars`, `Relative Water Content in Leaves`, `ChlorophyllA663`, `Chlorophyllb649`, `Protein Percentage`, `Weight of 300 Seeds`, `Leaf Area Index`, `Seed Yield per Unit Area`, `Number of Seeds per Pod` e `Protein Content`.

A descrição da base informa ainda que a coluna `Parameters` codifica três fatores experimentais: `G` (genótipo da soja), `C` (nível de acido salicílico) e `S` (nível de estresse hídrico). Isso torna o conjunto especialmente interessante para este trabalho, pois as variáveis são interpretáveis e permitem uma discussão agronômica concreta.

### Exploração Inicial e Auditoria

A exploração inicial revelou que a base não possui valores ausentes. Entretanto, a auditoria mostrou um problema estrutural importante: das 55.450 linhas originais, apenas 108 eram observações únicas, o que significa a existência de 55.342 linhas duplicadas.

Essa descoberta teve impacto direto no desenho experimental. Se as duplicatas fossem mantidas, os modelos poderiam memorizar amostras repetidas e obter métricas artificialmente elevadas em validação cruzada. Por isso, foi adotada como decisão metodológica a remoção completa das duplicatas. Depois da deduplicação, a base final passou a ter 108 observações únicas, 35 combinações distintas em `Parameters` e 3 blocos aleatorios (`R1`, `R2` e `R3`).

### Definição do Problema

A base original apresenta `Seed Yield per Unit Area (SYUA)` como variável continua. Como o roteiro da disciplina enfatiza modelos de classificação, a produtividade foi discretizada em três faixas por tercis:

- `Low`
- `Medium`
- `High`

Os pontos de corte encontrados foram aproximadamente 3939.2 e 4838.5, gerando uma distribuição perfeitamente balanceada com 36 observações em cada classe.

### Pre-processamento

O pipeline de pre-processamento incluiu leitura do CSV, padronização dos nomes das colunas, remoção de duplicatas, renomeação para nomes simplificados, extração dos fatores `c_level`, `s_level` e `g_level` a partir de `Parameters`, conversão da produtividade continua em `yield_class`, separação entre atributos numéricos e categóricos, padronização dos atributos numéricos com `StandardScaler` e codificação one-hot da coluna `random_block` com `OneHotEncoder`.

### Seleção de Atributos

Para avaliar a relevância individual das variáveis em relação a classe de produtividade, foi usada a técnica de `mutual information`. O ranking obtido indicou como atributos mais relevantes: `biological_weight`, `sugars`, `seeds_per_pod`, `chlorophyll_a663`, `g_level`, `num_pods` e `weight_300_seeds`. Testes preliminares com redução do numero de atributos não melhoraram o melhor modelo, de modo que os experimentos finais mantiveram todas as features apos o pre-processamento.

### Modelos Investigados

Foram avaliados seis modelos implementados com `scikit-learn`:

1. Logistic Regression
2. SVC com kernel RBF
3. Random Forest
4. Gradient Boosting
5. MLP
6. K-Nearest Neighbors

Os hiperparametros adotados foram: Logistic Regression com `max_iter=2000` e `class_weight="balanced"`; SVC com `kernel="rbf"`, `C=2`, `gamma="scale"` e `class_weight="balanced"`; Random Forest com `n_estimators=200`, `random_state=42` e `class_weight="balanced"`; Gradient Boosting com `random_state=42`; MLP com duas camadas ocultas de tamanhos 32 e 16, ativação ReLU, otimizador Adam, `alpha=10^{-3}`, `learning_rate_init=10^{-3}`, `max_iter=2000` e `random_state=42`; e KNN com `n_neighbors=5`.

### Implementação e Avaliação

Toda a implementação foi realizada em Python, com uso de `pandas`, `numpy`, `scikit-learn`, `matplotlib` e `seaborn`. Para comparação dos modelos, foi utilizada validação cruzada estratificada 5-fold com `shuffle=True` e `random_state=42`. As métricas empregadas foram Accuracy, Precision macro, Recall macro e F1-score macro. Também foi gerada uma matriz de confusão via `cross_val_predict` para o melhor classificador.

## Experimentos e Resultados

### Estatísticas Descritivas

Na base deduplicada, `Plant Height` apresentou media de aproximadamente 49.96, `Number of Pods` media de 144.94, `Biological Weight` media de 114.53, `Protein Percentage` media de 36.04 e `Seed Yield per Unit Area` media de 4388.53. Em termos de correlação linear com `SYUA`, os maiores coeficientes positivos apareceram em `Biological Weight` (0.5743), `Weight of 300 Seeds` (0.4380), `Number of Seeds per Pod` (0.3530), `Plant Height` (0.2481) e `Number of Pods` (0.2173).

### Comparação entre Modelos

**Tabela 1. Desempenho médio dos classificadores na base deduplicada**

| Modelo | Accuracy | Desv. Acc. | Precision | Recall | F1-score | Desv. F1 |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.9078 | 0.0281 | 0.9200 | 0.9060 | 0.9061 | 0.0281 |
| Random Forest | 0.8710 | 0.0831 | 0.8760 | 0.8702 | 0.8678 | 0.0898 |
| SVC (RBF) | 0.8615 | 0.0398 | 0.8707 | 0.8631 | 0.8580 | 0.0434 |
| MLP | 0.7693 | 0.0762 | 0.8009 | 0.7702 | 0.7653 | 0.0797 |
| Logistic Regression | 0.7320 | 0.0586 | 0.7555 | 0.7333 | 0.7320 | 0.0546 |
| KNN | 0.6580 | 0.0723 | 0.6913 | 0.6571 | 0.6436 | 0.0662 |

Os resultados mostram uma hierarquia clara de desempenho. O Gradient Boosting obteve a melhor combinação entre estabilidade e acurácia, seguido por Random Forest e SVC. A MLP apresentou desempenho intermediário: superou Logistic Regression e KNN, mas ficou abaixo dos melhores modelos baseados em arvores e margens. Isso sugere que o problema apresenta relações não lineares entre variáveis e classes, mas que, nesta base tabular pequena, ensembles e SVC foram mais adequados do que a rede neural testada. O KNN foi o pior modelo, possivelmente devido ao tamanho reduzido da base efetiva apos deduplicacao.

### Analise do Melhor Modelo

O melhor modelo foi o Gradient Boosting. O relatório de classificação obtido por validação cruzada mostrou:

- Classe `Low`: `precision = 0.9706`, `recall = 0.9167`, `f1 = 0.9429`
- Classe `Medium`: `precision = 0.9118`, `recall = 0.8611`, `f1 = 0.8857`
- Classe `High`: `precision = 0.8500`, `recall = 0.9444`, `f1 = 0.8947`

### Matriz de Confusão

A matriz de confusão do melhor modelo foi:

| Classe real \ Classe predita | Low | Medium | High |
|---|---:|---:|---:|
| Low | 33 | 1 | 2 |
| Medium | 1 | 31 | 4 |
| High | 0 | 2 | 34 |

Os erros se concentram principalmente entre `Medium` e `High`, o que e coerente com a proximidade entre observações situadas perto dos limiares de tercis.

### Importância dos Atributos

A importância das features no Gradient Boosting apontou como atributos mais influentes: `biological_weight`, `sugars`, `plant_height`, `chlorophyll_a663`, `chlorophyll_b649`, `weight_300_seeds`, `num_pods` e `seeds_per_pod`. Esse resultado combina variáveis de crescimento estrutural e fisiologia da planta, sugerindo que o modelo capturou tanto o vigor vegetativo quanto aspectos ligados a composição e formação de sementes.

![Comparação dos modelos por macro F1-score](model_comparison_f1.png)

![Matriz de confusão do melhor modelo](confusion_matrix_best_model.png)

![Importância das principais variáveis no Gradient Boosting](gradient_boosting_feature_importance.png)

### Discussão

Os resultados obtidos são consistentes com a literatura recente sobre produtividade em soja. Trabalhos baseados em fenotipagem, sensoriamento remoto e dados experimentais costumam mostrar vantagem para modelos não lineares, especialmente ensembles baseados em arvores. Neste estudo, o Gradient Boosting confirmou essa tendencia.

Entretanto, e importante interpretar o desempenho a luz do contexto da base. Embora a acurácia seja alta, o numero efetivo de observações únicas e relativamente pequeno (108). Isso não invalida o experimento, mas impõe cautela na generalização. O projeto deve ser entendido como um estudo consistente de classificação sobre a base disponível, e não como prova definitiva de generalização ampla para qualquer experimento com soja.

O principal achado metodológico do projeto e que a etapa de auditoria de dados foi tao importante quanto a etapa de modelagem. Se as duplicatas não fossem removidas, os resultados seriam muito menos confiáveis.

## Conclusão

Este trabalho mostrou que o dataset `Advanced Soybean Agricultural Dataset (2025)` se adequa ao projeto final de Aprendizado de Maquina, desde que seja tratado com rigor metodológico. A base possui atributos interpretáveis, tema relevante e bom potencial para discussão agrícola. O principal problema encontrado não foi a natureza das variáveis, mas a presença massiva de duplicatas, o que reduziu a amostra efetiva para 108 observações únicas.

Com base na versão deduplicada, foi formulado um problema de classificação multiclasse em três níveis de produtividade. Entre os seis classificadores avaliados, o Gradient Boosting apresentou o melhor desempenho geral, com F1-score macro = 0.9061, seguido por Random Forest e SVC. A MLP teve desempenho intermediário e não superou os melhores modelos. Os atributos mais importantes estiveram ligados a biomassa, açucares, clorofila, altura da planta e componentes de sementes.

Como trabalhos futuros, recomenda-se explorar uma versão expandida da base com mais observações independentes, formular um problema de regressão direta para `SYUA`, investigar técnicas de interpretabilidade como SHAP, integrar variáveis externas de clima e solo e ampliar a validação experimental.

## Referencias

1. Kaggle. *Advanced Soybean Agricultural Dataset (2025)*. Disponivel em: https://www.kaggle.com/datasets/wisam1985/advanced-soybean-agricultural-dataset-2025
2. Li X., Chen M., He S. et al. *Estimation of soybean yield based on high-throughput phenotyping and machine learning*. Frontiers in Plant Science, 2024. Disponivel em: https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2024.1395760/full
3. Huang Y. et al. *GOA-optimized deep learning for soybean yield estimation using multi-source remote sensing data*. Scientific Reports, 2024. Disponivel em: https://www.nature.com/articles/s41598-024-57278-6
4. *Soybean yield prediction using machine learning algorithms under a cover crop management system*. 2024. Disponivel em: https://repository.lsu.edu/ag_exst_pubs/54/
5. Van der Laan L., Parmley K., Saadati M. et al. *Genomic and phenomic prediction for soybean seed yield, protein, and oil*. The Plant Genome, 2024. Disponivel em: https://doi.org/10.1002/tpg2.70002
6. Serafin-Andrzejewska M. et al. *Assessment of soybean cultivars' responses to diverse climatic conditions in Northern Poland in terms of yield and seed composition*. Scientific Reports, 2026. Disponivel em: https://www.nature.com/articles/s41598-025-31124-9
7. Chaves, S. et al. *High-resolution soybean trial data supporting the expansion of agriculture in Africa*. Scientific Data, 2025. Disponivel em: https://www.nature.com/articles/s41597-025-06190-3
8. *Maize and soybean yield prediction using machine learning methods: a systematic literature review*. Discover Agriculture, 2025. Disponivel em: https://link.springer.com/article/10.1007/s44279-025-00215-6
