# Classificacao de Produtividade em Soja com Aprendizado de Maquina Usando o Advanced Soybean Agricultural Dataset (2025)

## Resumo

Este trabalho apresenta um estudo de classificacao de produtividade em soja com base em atributos agronomicos, fisiologicos e experimentais extraidos do dataset `Advanced Soybean Agricultural Dataset (2025)`, publicado no Kaggle. O objetivo foi investigar se modelos supervisionados de aprendizado de maquina sao capazes de distinguir diferentes niveis de rendimento agricola a partir de variaveis como altura da planta, numero de vagens, peso biologico, teor de acucares, indices de clorofila, peso de sementes e condicoes experimentais. Embora o arquivo original contenha `55.450` linhas, a auditoria inicial mostrou que apenas `108` observacoes eram unicas, exigindo um processo de deduplicacao para evitar inflacao artificial do desempenho. A produtividade continua (`Seed Yield per Unit Area`) foi convertida em um problema de classificacao multiclasse com tres niveis balanceados: `Low`, `Medium` e `High`. Foram avaliados cinco classificadores com validacao cruzada estratificada: Logistic Regression, SVC, Random Forest, Gradient Boosting e KNN. O melhor resultado foi obtido pelo `Gradient Boosting`, com `Accuracy = 0.9078`, `Precision macro = 0.9200`, `Recall macro = 0.9060` e `F1-score macro = 0.9061`. Os resultados indicam que atributos ligados a biomassa, teores de acucar, altura da planta e clorofila possuem forte relacao com a classe final de produtividade. O estudo tambem reforca a importancia da auditoria de qualidade de dados em projetos de aprendizado de maquina aplicados a bases publicas.

**Palavras-chave:** soja, produtividade agricola, classificacao, aprendizado de maquina, agricultura de precisao, feature selection.

## I. Introducao

A soja ocupa papel central na agricultura mundial, sendo uma das principais culturas para producao de proteina vegetal e oleo, alem de ter grande relevancia economica para cadeias de exportacao, nutricao animal e industria alimenticia. Em paises produtores e em programas de melhoramento genetico, a capacidade de antecipar ou classificar o potencial de rendimento de uma cultivar e particularmente importante, pois auxilia na tomada de decisao sobre manejo, selecao de genotipos, irrigacao, estresse hidrico e planejamento de produtividade.

Nos ultimos anos, tecnicas de aprendizado de maquina tem sido incorporadas a agricultura de precisao para tratar problemas como previsao de rendimento, deteccao de doencas, classificacao de cultivares, interpretacao de imagens de drones e analise de variaveis ambientais. Em especial, a predicao de rendimento em soja aparece na literatura como uma tarefa promissora, pois o rendimento final resulta de interacoes complexas entre fatores biologicos, fisiologicos, geneticos e ambientais. Isso faz com que modelos nao lineares frequentemente superem abordagens tradicionais em cenarios com muitas variaveis correlacionadas.

Neste trabalho, o foco nao e estimar diretamente o valor continuo de produtividade, mas classificar cada observacao em uma de tres faixas de rendimento agricola. Essa decisao tem duas vantagens. A primeira e aderir melhor ao roteiro da disciplina, que enfatiza explicitamente o uso de modelos de classificacao e a comparacao por metricas como Accuracy, Precision, Recall e F1-score. A segunda e facilitar a interpretacao dos resultados, convertendo a tarefa em um problema mais proximo de um apoio a decisao: identificar se determinada combinacao experimental tende a produzir baixa, media ou alta produtividade.

Outro ponto importante deste projeto e a avaliacao critica da qualidade do dataset. Muitas vezes, trabalhos de aprendizado de maquina em bases abertas se concentram apenas em treinar modelos, sem verificar cuidadosamente a estrutura dos dados. No presente caso, a auditoria inicial mostrou que a base disponibilizada possui um volume muito grande de linhas repetidas. Isso muda completamente a estrategia experimental, pois treinar e testar sobre duplicatas pode produzir resultados artificialmente otimistas e metodologicamente invalidos.

Assim, os objetivos deste artigo sao:

1. Verificar a adequacao do dataset para um estudo de AM supervisionado.
2. Realizar uma auditoria e um pre-processamento consistentes.
3. Comparar diferentes classificadores para a tarefa de classificacao de produtividade.
4. Identificar quais atributos parecem mais relevantes para a discriminacao entre classes.
5. Produzir um pipeline reprodutivel e um relatorio aderente ao roteiro da disciplina.

O restante do texto esta organizado da seguinte forma. A Secao II discute trabalhos relacionados ao problema de produtividade em soja e ao uso de aprendizado de maquina em agricultura. A Secao III descreve o dataset, o pre-processamento, a engenharia de atributos, a selecao de features e os modelos avaliados. A Secao IV apresenta os experimentos, as metricas e uma analise dos resultados. Por fim, a Secao V resume as conclusoes e sugere trabalhos futuros.

## II. Trabalhos Relacionados

Mesmo que o dataset utilizado neste trabalho seja recente e pouco explorado, o problema de predicao ou classificacao de produtividade em soja tem recebido crescente atencao na literatura recente.

Li et al. (2024) investigaram a estimacao de produtividade de soja usando fenotipagem de alta taxa e aprendizado de maquina a partir de imagens RGB multiangulo. O estudo mostrou que atributos visuais e morfologicos extraidos de diferentes vistas da planta possuem bom poder preditivo e que modelos de machine learning sao capazes de capturar relacoes relevantes entre fenotipo e rendimento. Esse trabalho e importante porque reforca a ideia de que caracteristicas fisiologicas e estruturais da planta carregam informacao valiosa sobre produtividade.

Huang et al. (2024) propuseram um modelo de deep learning otimizado para estimativa de rendimento de soja com dados multiorigem de sensoriamento remoto. Os autores argumentam que a produtividade depende de uma combinacao de fatores espaciais, temporais e biofisicos, e que modelos mais flexiveis conseguem integrar essas relacoes de forma mais eficiente. Embora o presente trabalho nao use imagens nem sensoriamento remoto, a conclusao sobre a utilidade de modelos nao lineares e bastante pertinente.

O estudo `Soybean yield prediction using machine learning algorithms under a cover crop management system` (2024) comparou algoritmos de aprendizado de maquina sobre dados oriundos de experimentos agronomicos controlados. Os resultados mostraram destaque para modelos baseados em arvores, especialmente Random Forest, e sugeriram que datasets experimentais, mesmo relativamente pequenos, podem ser uteis quando bem estruturados e avaliados com cuidado.

Wang e Guo (2025) investigaram predicao de produtividade e teor proteico em soja usando modelos de machine learning aplicados a dados genomicos e fenotipicos. O artigo destaca que o uso de modelos de aprendizado de maquina pode acelerar processos de melhoramento e selecao, sobretudo quando os atributos apresentam interacoes complexas e nao lineares. Alem disso, os autores ressaltam a importancia da interpretabilidade para decisoes biologicas e agronomicas.

Serafin-Andrzejewska et al. (2025) analisaram a resposta de cultivares de soja a diferentes condicoes climaticas no norte da Polonia, focando em rendimento e composicao das sementes. Embora o artigo nao seja estritamente um estudo de classificacao supervisionada, ele reforca que produtividade e composicao dependem fortemente da interacao entre genotipo e ambiente, algo coerente com a presenca de fatores experimentais como `G`, `C` e `S` no dataset utilizado aqui.

Outro trabalho relevante e o artigo `High-resolution soybean trial data supporting the expansion of agriculture in Africa` (2025), que evidencia a relevancia de bases estruturadas para estudos de interacao genotipo x ambiente x manejo. Esse tipo de perspectiva mostra que a modelagem preditiva em soja nao depende apenas de bons algoritmos, mas tambem de dados experimentais de qualidade e bem documentados.

Por fim, a revisao sistematica `Maize and soybean yield prediction using machine learning methods` (2025) mostra que algoritmos como Random Forest, SVM, gradient boosting e redes profundas aparecem com frequencia em problemas de rendimento agricola. A revisao tambem destaca que a escolha das variaveis de entrada, o tratamento de ruido e a avaliacao experimental sao tao importantes quanto o modelo final.

Em relacao a esses trabalhos, a contribuicao deste artigo nao esta em propor um novo algoritmo, mas em aplicar um pipeline metodologicamente cuidadoso a uma base recente de Kaggle, destacando um aspecto que frequentemente passa despercebido: a qualidade estrutural dos dados. O principal diferencial do presente trabalho e mostrar que a etapa de auditoria e indispensavel, especialmente quando um dataset aparentemente grande pode, na pratica, conter um numero reduzido de observacoes unicas.

## III. Material e Metodos

### A. Descricao do Dataset

Foi utilizado o dataset `Advanced Soybean Agricultural Dataset (2025)`, disponibilizado no Kaggle por Wisam Dawood Abdullah. Segundo a pagina da base, o conjunto foi compilado em 2025 como parte de uma pesquisa colaborativa vinculada ao College of Agriculture da University of Tikrit, no Iraque.

O arquivo original possui `55.450` linhas e `15` colunas. As variaveis disponibilizadas sao:

1. `Parameters`
2. `Random`
3. `Plant Height (PH)`
4. `Number of Pods (NP)`
5. `Biological Weight (BW)`
6. `Sugars (Su)`
7. `Relative Water Content in Leaves (RWCL)`
8. `ChlorophyllA663`
9. `Chlorophyllb649`
10. `Protein Percentage (PPE)`
11. `Weight of 300 Seeds (W3S)`
12. `Leaf Area Index (LAI)`
13. `Seed Yield per Unit Area (SYUA)`
14. `Number of Seeds per Pod (NSP)`
15. `Protein Content (PCO)`

A propria descricao do dataset informa que a coluna `Parameters` codifica tres fatores experimentais:

- `G`: genotipo da soja
- `C`: nivel de acido salicilico
- `S`: nivel de estresse hidrico

Isso torna a base interessante para o trabalho, porque, ao contrario de datasets altamente anonimizados, os atributos sao interpretaveis e permitem uma discussao agronomica realista.

### B. Exploracao Inicial e Auditoria da Base

A exploracao inicial revelou que a base nao possui valores ausentes. Esse e um ponto positivo, pois reduz a necessidade de estrategias complexas de imputacao. Entretanto, a auditoria tambem revelou um problema estrutural importante: das `55.450` linhas originais, apenas `108` eram observacoes unicas. Em outras palavras, havia `55.342` linhas duplicadas.

Essa descoberta teve impacto direto no desenho experimental. Se as duplicatas fossem mantidas, modelos poderiam memorizar amostras repetidas e obter metricas artificialmente elevadas em validacao cruzada, sem refletir real capacidade de generalizacao. Por isso, foi adotada como decisao metodologica obrigatoria a remocao completa das duplicatas.

Depois da deduplicacao, a base final passou a ter:

- `108` observacoes unicas
- `35` combinacoes distintas na coluna `Parameters`
- `3` blocos aleatorios (`R1`, `R2`, `R3`)

Cada bloco `Random` ficou com exatamente `36` observacoes, o que sugere certa simetria no desenho experimental subjacente.

### C. Definicao do Problema de Classificacao

A base original apresenta `Seed Yield per Unit Area (SYUA)` como variavel continua. Como o roteiro da disciplina enfatiza modelos de classificacao, a produtividade foi discretizada em tres faixas de mesmo tamanho por meio de tercis:

- `Low`
- `Medium`
- `High`

Os pontos de corte encontrados foram aproximadamente:

- limite inferior para `Medium`: `3939.2`
- limite inferior para `High`: `4838.5`

Essa discretizacao gerou uma distribuicao perfeitamente balanceada:

- `Low`: `36` observacoes
- `Medium`: `36` observacoes
- `High`: `36` observacoes

Do ponto de vista metodologico, esse balanceamento e vantajoso porque reduz vieses de classe e torna as metricas macro mais informativas.

### D. Pre-processamento

O pipeline de pre-processamento adotado incluiu as seguintes etapas:

1. Leitura do arquivo CSV e padronizacao dos nomes das colunas.
2. Remocao completa de linhas duplicadas.
3. Renomeacao das colunas para nomes mais simples em ingles, facilitando a implementacao do pipeline.
4. Extracao dos fatores `c_level`, `s_level` e `g_level` a partir da coluna `Parameters`.
5. Conversao da produtividade continua em `yield_class`.
6. Separacao entre atributos numericos e categoricos.
7. Padronizacao dos atributos numericos com `StandardScaler`.
8. Codificacao one-hot da coluna categorica `random_block` com `OneHotEncoder`.

Embora nao houvesse valores ausentes, foi mantido no pipeline um `SimpleImputer`, tanto para robustez quanto para reprodutibilidade em eventuais extensoes da base.

### E. Selecao de Atributos

Para avaliar a relevancia individual das variaveis em relacao a classe de produtividade, foi usada a tecnica de `mutual information`. O ranking obtido indicou os seguintes atributos como mais relevantes:

1. `biological_weight` (`0.4114`)
2. `sugars` (`0.3071`)
3. `seeds_per_pod` (`0.2348`)
4. `chlorophyll_a663` (`0.1893`)
5. `g_level` (`0.1623`)
6. `num_pods` (`0.1308`)
7. `weight_300_seeds` (`0.0982`)
8. `relative_water_content` (`0.0506`)
9. `c_level` (`0.0468`)
10. `s_level` (`0.0460`)

Tambem foram realizados testes preliminares com reducao do numero de atributos (`k = 5, 8, 10, 12, 14`), mas o melhor desempenho do Gradient Boosting nao melhorou com uma selecao agressiva. Assim, os experimentos finais foram conduzidos com todas as variaveis disponiveis apos o pre-processamento.

### F. Modelos de Classificacao Investigados

Foram avaliados cinco modelos de classificacao implementados com `scikit-learn`:

1. `Logistic Regression`
2. `SVC` com kernel RBF
3. `Random Forest`
4. `Gradient Boosting`
5. `K-Nearest Neighbors`

Os hiperparametros adotados nos experimentos finais foram:

- `Logistic Regression`: `max_iter=2000`, `class_weight="balanced"`
- `SVC`: `kernel="rbf"`, `C=2`, `gamma="scale"`, `class_weight="balanced"`
- `Random Forest`: `n_estimators=200`, `random_state=42`, `class_weight="balanced"`
- `Gradient Boosting`: `random_state=42`
- `KNN`: `n_neighbors=5`

Esses modelos foram escolhidos para representar familias diferentes de classificadores: linear, baseado em margem, ensemble baseado em arvores e metodo por vizinhanca.

### G. Implementacao e Estrategia de Avaliacao

Toda a implementacao foi realizada em Python, com apoio das bibliotecas:

- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `seaborn`

Para comparacao dos modelos, foi utilizada validacao cruzada estratificada `5-fold` com embaralhamento e `random_state=42`. As metricas utilizadas foram:

- `Accuracy`
- `Precision macro`
- `Recall macro`
- `F1-score macro`

Foi escolhida a versao `macro` das metricas para valorizar igualmente as tres classes de produtividade. Alem disso, uma matriz de confusao foi gerada por `cross_val_predict` para o melhor classificador, permitindo inspecionar os tipos de erro cometidos.

## IV. Experimentos e Resultados

### IV.1. Estatisticas Descritivas

Antes da modelagem, foram observadas algumas caracteristicas importantes da base deduplicada:

- `Plant Height (PH)` apresentou media proxima de `49.96`
- `Number of Pods (NP)` teve media de aproximadamente `144.94`
- `Biological Weight (BW)` teve media de `114.53`
- `Protein Percentage (PPE)` apresentou media de `36.04`
- `Seed Yield per Unit Area (SYUA)` teve media de `4388.53`

Do ponto de vista de correlacao linear com `SYUA`, os maiores coeficientes positivos apareceram em:

1. `Biological Weight (BW)` (`0.5743`)
2. `Weight of 300 Seeds (W3S)` (`0.4380`)
3. `Number of Seeds per Pod (NSP)` (`0.3530`)
4. `Plant Height (PH)` (`0.2481`)
5. `Number of Pods (NP)` (`0.2173`)

Esses resultados sao coerentes com o conhecimento agronomico, pois biomassa, peso de sementes e componentes estruturais da planta costumam estar associados ao rendimento final.

### IV.2. Comparacao entre Modelos

A Tabela 1 apresenta o desempenho medio dos classificadores avaliados.

**Tabela 1. Desempenho medio dos classificadores na base deduplicada**

| Modelo | Accuracy | Desvio Accuracy | Precision | Recall | F1-score | Desvio F1 |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.9078 | 0.0281 | 0.9200 | 0.9060 | 0.9061 | 0.0281 |
| Random Forest | 0.8710 | 0.0831 | 0.8760 | 0.8702 | 0.8678 | 0.0898 |
| SVC (RBF) | 0.8615 | 0.0398 | 0.8707 | 0.8631 | 0.8580 | 0.0434 |
| Logistic Regression | 0.7320 | 0.0586 | 0.7555 | 0.7333 | 0.7320 | 0.0546 |
| KNN | 0.6580 | 0.0723 | 0.6913 | 0.6571 | 0.6436 | 0.0662 |

Os resultados mostram uma hierarquia clara de desempenho. O `Gradient Boosting` obteve a melhor combinacao entre estabilidade e acuracia, seguido por `Random Forest` e `SVC`. Isso sugere que o problema apresenta relacoes nao lineares entre variaveis e classes, algo que modelos baseados em arvores e margens conseguem capturar melhor do que um classificador linear simples.

O `KNN` foi o pior modelo testado. Uma possivel explicacao e o tamanho reduzido da base efetiva apos deduplicacao, o que pode tornar a nocao de vizinhanca mais instavel, especialmente quando ha combinacoes experimentais com caracteristicas proximas, mas classes diferentes de produtividade.

### IV.3. Analise do Melhor Modelo

O melhor modelo foi o `Gradient Boosting`. O relatorio de classificacao obtido por validacao cruzada mostrou:

- Classe `Low`: `precision = 0.9706`, `recall = 0.9167`, `f1 = 0.9429`
- Classe `Medium`: `precision = 0.9118`, `recall = 0.8611`, `f1 = 0.8857`
- Classe `High`: `precision = 0.8500`, `recall = 0.9444`, `f1 = 0.8947`

A acuracia global foi de aproximadamente `0.9074`, com media macro de `precision = 0.9108`, `recall = 0.9074` e `f1 = 0.9078` quando observada diretamente pela matriz de previsoes cruzadas.

### IV.4. Matriz de Confusao

A matriz de confusao do melhor modelo foi:

| Classe real \ Classe predita | Low | Medium | High |
|---|---:|---:|---:|
| Low | 33 | 1 | 2 |
| Medium | 1 | 31 | 4 |
| High | 0 | 2 | 34 |

Essa matriz mostra que os erros se concentram principalmente entre `Medium` e `High`, o que faz sentido, dado que as classes foram criadas por tercis de uma variavel continua. Em problemas desse tipo, observacoes proximas aos limiares de corte podem naturalmente ser mais ambiguas.

Por outro lado, a classe `Low` foi identificada com desempenho particularmente bom. Isso pode indicar que combinacoes experimentais de baixa produtividade apresentam um padrao mais distintivo em termos de biomassa, acucar, numero de sementes ou clorofila.

### IV.5. Importancia dos Atributos

A importancia das features no `Gradient Boosting` apontou os seguintes atributos como mais influentes:

1. `biological_weight`
2. `sugars`
3. `plant_height`
4. `chlorophyll_a663`
5. `chlorophyll_b649`
6. `weight_300_seeds`
7. `num_pods`
8. `seeds_per_pod`

Esse resultado e interessante porque combina variaveis diretamente relacionadas ao crescimento estrutural da planta (`biological_weight`, `plant_height`, `num_pods`) com variaveis fisiologicas (`sugars`, `chlorophyll_a663`, `chlorophyll_b649`). Em outras palavras, o modelo parece capturar tanto o estado de desenvolvimento quanto o vigor fisiologico como sinais associados ao rendimento.

### IV.6. Discussao dos Resultados

Os resultados obtidos sao consistentes com a literatura recente sobre produtividade em soja. Trabalhos baseados em fenotipagem, sensoriamento remoto e dados experimentais costumam mostrar vantagem para modelos nao lineares, especialmente ensembles baseados em arvores. Neste estudo, o `Gradient Boosting` confirmou essa tendencia.

Entretanto, e importante interpretar o desempenho a luz do contexto da base. Embora a acuracia seja alta, o numero efetivo de observacoes unicas e relativamente pequeno (`108`). Isso nao invalida o experimento, mas impõe cautela na generalizacao. O projeto deve ser entendido como um estudo consistente de classificacao sobre a base disponivel, nao como prova definitiva de capacidade de generalizacao ampla para qualquer experimento com soja.

Outro aspecto importante e que o problema foi formulado como classificacao por tercis. Essa escolha foi adequada ao trabalho, mas tambem significa que pequenas variacoes em torno dos limiares podem levar a trocas de classe sem grandes diferencas agronomicas reais. Ainda assim, a formulacao se mostrou util para comparacao entre classificadores e produziu um experimento bem alinhado ao roteiro da disciplina.

Por fim, o principal achado metodologico do projeto e que a etapa de auditoria de dados foi tao importante quanto a etapa de modelagem. Se as duplicatas nao fossem removidas, os resultados seriam muito menos confiaveis. Isso mostra que, em AM aplicado, pre-processamento e avaliacao critica da base sao componentes essenciais do processo cientifico.

## V. Conclusao

Este trabalho mostrou que o dataset `Advanced Soybean Agricultural Dataset (2025)` se adequa ao projeto final de Aprendizado de Maquina, desde que seja tratado com rigor metodologico. A base possui atributos interpretaveis, tema relevante e bom potencial para discussao agricola. O principal problema encontrado nao foi a natureza das variaveis, mas a presenca massiva de duplicatas, o que reduziu a amostra efetiva para `108` observacoes unicas.

Com base na versao deduplicada, foi formulado um problema de classificacao multiclasse em tres niveis de produtividade. Entre os cinco classificadores avaliados, o `Gradient Boosting` apresentou o melhor desempenho geral, com `F1-score macro = 0.9061`, seguido por `Random Forest` e `SVC`. Os atributos mais importantes estiveram ligados a biomassa, acucares, clorofila, altura da planta e componentes de sementes, sugerindo que esses fatores concentram forte sinal informativo sobre o rendimento.

Do ponto de vista do roteiro da disciplina, o trabalho atendeu aos pontos centrais:

1. contextualizacao do problema
2. levantamento de trabalhos relacionados recentes
3. descricao clara do dataset
4. exploracao e pre-processamento
5. selecao de atributos
6. comparacao entre multiplos modelos
7. uso de metricas padrao de classificacao
8. analise dos resultados

Como trabalhos futuros, recomenda-se:

1. Explorar uma versao expandida da base com mais observacoes independentes.
2. Formular um problema de regressao direta para `SYUA`.
3. Investigar tecnicas de interpretabilidade como SHAP ou permutation importance.
4. Integrar variaveis externas de clima, solo ou manejo.
5. Avaliar a estabilidade dos resultados com repeticoes adicionais de validacao cruzada.

## VI. Referencias

1. Kaggle. *Advanced Soybean Agricultural Dataset (2025)*. Disponivel em: https://www.kaggle.com/datasets/wisam1985/advanced-soybean-agricultural-dataset-2025
2. Li X., Chen M., He S. et al. *Estimation of soybean yield based on high-throughput phenotyping and machine learning*. Frontiers in Plant Science, 2024. Disponivel em: https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2024.1395760/full
3. Huang Y. et al. *GOA-optimized deep learning for soybean yield estimation using multi-source remote sensing data*. Scientific Reports, 2024. Disponivel em: https://www.nature.com/articles/s41598-024-57278-6
4. *Soybean yield prediction using machine learning algorithms under a cover crop management system*. 2024. Disponivel em: https://repository.lsu.edu/ag_exst_pubs/54/
5. Wang X.D., Guo T.X. *Genomic Prediction of Yield and Protein Traits in Soybean Using Machine Learning Models*. Legume Genomics and Genetics, 2025. Disponivel em: https://www.cropscipublisher.com/index.php/lgg/article/html/4174/
6. Serafin-Andrzejewska M. et al. *Assessment of soybean cultivars' responses to diverse climatic conditions in Northern Poland in terms of yield and seed composition*. Scientific Reports, 2025. Disponivel em: https://pmc.ncbi.nlm.nih.gov/articles/PMC12800084/
7. Chaves, S. et al. *High-resolution soybean trial data supporting the expansion of agriculture in Africa*. Scientific Data, 2025. Disponivel em: https://www.nature.com/articles/s41597-025-06190-3
8. *Maize and soybean yield prediction using machine learning methods: a systematic literature review*. Discover Agriculture, 2025. Disponivel em: https://link.springer.com/article/10.1007/s44279-025-00215-6
