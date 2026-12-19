# Pós-escrito: Depuração de modelos de aprendizagem automática com componentes do painel de IA responsável
 

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/)
 
## Introdução

A aprendizagem automática tem impacto no nosso dia a dia. A IA está a integrar alguns dos sistemas mais importantes que afetam tanto cada um de nós como a sociedade, desde os cuidados de saúde, as finanças, a educação e o emprego. Por exemplo, os sistemas e os modelos são utilizados em tarefas de tomada de decisões diárias, como diagnósticos médicos ou deteção de fraude. Consequentemente, os avanços na IA e a sua adoção acelerada têm sido acompanhados por expectativas sociais em evolução e por uma regulamentação crescente. Vemos constantemente áreas em que os sistemas de IA continuam a não corresponder às expectativas: expõem novos desafios e os governos começam a regulamentar as soluções de IA. Por isso, é importante analisar estes modelos para obter resultados equitativos, fiáveis, inclusivos, transparentes e responsáveis para todos.

Neste currículo, vamos analisar ferramentas práticas que podem ser utilizadas para avaliar se um modelo apresenta problemas relacionados com IA responsável. As técnicas tradicionais de depuração da aprendizagem automática tendem a basear-se em cálculos quantitativos, como a precisão agregada ou a perda média de erro. Imagine o que pode acontecer quando os dados utilizados para criar estes modelos não incluem determinados grupos demográficos, como os definidos por raça, género, orientação política ou religião, ou representam esses grupos de forma desproporcionada. E se os resultados do modelo forem interpretados de modo a favorecer um determinado grupo demográfico? Isto pode levar a uma representação excessiva ou insuficiente destes grupos de características sensíveis, causando problemas de equidade, inclusão ou fiabilidade no modelo. Outro fator é o facto de os modelos de aprendizagem automática serem considerados caixas negras, o que dificulta a compreensão e a explicação do que determina as previsões de um modelo. Estes são alguns dos desafios enfrentados pelos cientistas de dados e pelos programadores de IA quando não dispõem de ferramentas adequadas para depurar e avaliar a equidade ou a fiabilidade de um modelo.

Nesta lição, vai aprender a depurar os seus modelos utilizando:

-	**Análise de erros**: identificar as áreas da distribuição dos dados em que o modelo apresenta taxas de erro elevadas.
-	**Descrição geral do modelo**: realizar análises comparativas entre diferentes coortes de dados para detetar disparidades nas métricas de desempenho do modelo.
-	**Análise de dados**: investigar onde pode existir uma representação excessiva ou insuficiente dos dados que leve o modelo a favorecer um grupo demográfico em detrimento de outro.
-	**Importância das características**: compreender quais as características que determinam as previsões do modelo, a nível global ou local.

## Pré-requisito

Como pré-requisito, consulte a análise [Ferramentas de IA responsável para programadores](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF sobre ferramentas de IA responsável](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Análise de erros

As métricas tradicionais de desempenho dos modelos utilizadas para medir a precisão são, na sua maioria, cálculos baseados em previsões corretas e incorretas. Por exemplo, considerar que um modelo tem 89% de precisão e uma perda de erro de 0,001 pode ser visto como um bom desempenho. Os erros não estão muitas vezes distribuídos uniformemente no conjunto de dados subjacente. Pode obter uma pontuação de precisão de 89% para o modelo e descobrir, ainda assim, que existem diferentes regiões dos dados em que o modelo falha 42% das vezes. As consequências destes padrões de falha em determinados grupos de dados podem levar a problemas de equidade ou fiabilidade. É essencial compreender as áreas em que o modelo tem um bom ou mau desempenho. As regiões dos dados em que o modelo apresenta muitas imprecisões podem corresponder a um grupo demográfico importante.  

![Analisar e depurar erros do modelo](../../../../translated_images/pt-PT/ea-error-distribution.117452e1177c1dd8.webp)

O componente Análise de erros do painel de IA responsável ilustra, através de uma visualização em árvore, como as falhas do modelo se distribuem por várias coortes. Isto é útil para identificar características ou áreas do conjunto de dados em que a taxa de erro é elevada. Ao ver de onde provém a maioria das imprecisões do modelo, pode começar a investigar a causa principal. Também pode criar coortes de dados para analisar. Estas coortes ajudam no processo de depuração, permitindo determinar por que razão o desempenho do modelo é bom numa coorte, mas apresenta erros noutra.   

![Análise de erros](../../../../translated_images/pt-PT/ea-error-cohort.6886209ea5d438c4.webp)

Os indicadores visuais no mapa em árvore ajudam a localizar mais rapidamente as áreas problemáticas. Por exemplo, quanto mais escura for a tonalidade de vermelho de um nó da árvore, maior será a taxa de erro.  

O mapa de calor é outra funcionalidade de visualização que os utilizadores podem utilizar para investigar a taxa de erro com uma ou duas características e encontrar fatores que contribuem para os erros do modelo em todo o conjunto de dados ou em determinadas coortes.

![Mapa de calor da análise de erros](../../../../translated_images/pt-PT/ea-heatmap.8d27185e28cee383.webp)

Utilize a análise de erros quando precisar de:

* Compreender em profundidade como as falhas do modelo se distribuem por um conjunto de dados e por várias dimensões de entrada e de características.
* Decompor as métricas de desempenho agregadas para detetar automaticamente coortes com erros e orientar medidas de mitigação específicas.

## Descrição geral do modelo

Avaliar o desempenho de um modelo de aprendizagem automática exige uma compreensão abrangente do seu comportamento. Para tal, pode analisar mais do que uma métrica, como a taxa de erro, a precisão, a revocação, a precisão ou o MAE (Erro Absoluto Médio) para encontrar disparidades entre métricas de desempenho. Uma métrica de desempenho pode parecer excelente, mas as imprecisões podem ser reveladas por outra métrica. Além disso, a comparação das métricas para detetar disparidades em todo o conjunto de dados ou entre coortes ajuda a perceber em que áreas o modelo tem um bom ou mau desempenho. Isto é especialmente importante para observar o desempenho do modelo relativamente a características sensíveis e não sensíveis (por exemplo, raça, género ou idade do paciente) e identificar potenciais situações de injustiça no modelo. Por exemplo, descobrir que o modelo apresenta mais erros numa coorte com características sensíveis pode revelar uma possível injustiça no modelo.

O componente Descrição geral do modelo do painel de IA responsável não só ajuda a analisar as métricas de desempenho da representação dos dados numa coorte, como também permite aos utilizadores comparar o comportamento do modelo entre diferentes coortes.

![Coortes do conjunto de dados — descrição geral do modelo no painel de IA responsável](../../../../translated_images/pt-PT/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

A funcionalidade de análise baseada em características do componente permite aos utilizadores restringir a análise a subgrupos de dados de uma determinada característica, para identificar anomalias a um nível granular. Por exemplo, o painel tem inteligência integrada para gerar automaticamente coortes com base numa característica selecionada pelo utilizador (por exemplo, *"time_in_hospital < 3"* ou *"time_in_hospital >= 7"*). Isto permite ao utilizador isolar uma característica específica de um grupo de dados mais vasto para verificar se esta influencia de forma determinante os resultados erróneos do modelo.

![Coortes de características — descrição geral do modelo no painel de IA responsável](../../../../translated_images/pt-PT/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

O componente Descrição geral do modelo suporta duas classes de métricas de disparidade:

**Disparidade no desempenho do modelo**: Estes conjuntos de métricas calculam a disparidade (diferença) nos valores da métrica de desempenho selecionada entre subgrupos de dados. Eis alguns exemplos:

* Disparidade na taxa de precisão
* Disparidade na taxa de erro
* Disparidade na precisão
* Disparidade na revocação
* Disparidade no erro absoluto médio (MAE)

**Disparidade na taxa de seleção**: Esta métrica corresponde à diferença na taxa de seleção (previsão favorável) entre subgrupos. Um exemplo é a disparidade nas taxas de aprovação de empréstimos. A taxa de seleção corresponde à fração de pontos de dados de cada classe classificados como 1 (em classificação binária) ou à distribuição dos valores previstos (em regressão).

## Análise de dados

> «Se torturarmos os dados durante tempo suficiente, eles confessam qualquer coisa» — Ronald Coase

Esta afirmação parece extrema, mas é verdade que os dados podem ser manipulados para apoiar qualquer conclusão. Por vezes, essa manipulação pode ocorrer sem intenção. Enquanto seres humanos, todos temos preconceitos e é muitas vezes difícil perceber conscientemente quando estamos a introduzir preconceitos nos dados. Garantir a equidade na IA e na aprendizagem automática continua a ser um desafio complexo. 

Os dados constituem um enorme ponto cego nas métricas tradicionais de desempenho dos modelos. Pode obter pontuações de precisão elevadas, mas isso nem sempre reflete os preconceitos subjacentes nos dados do seu conjunto de dados. Por exemplo, se um conjunto de dados de trabalhadores indicar que 27% dos cargos executivos de uma empresa são ocupados por mulheres e 73% por homens, um modelo de IA para anúncios de emprego treinado com esses dados poderá direcionar-se sobretudo a homens para cargos de nível sénior. Este desequilíbrio nos dados enviesou as previsões do modelo, levando-o a favorecer um género. Isto revela um problema de equidade: existe um preconceito de género no modelo de IA.  

O componente Análise de dados do painel de IA responsável ajuda a identificar áreas em que existe uma representação excessiva ou insuficiente no conjunto de dados. Ajuda os utilizadores a diagnosticar a causa principal dos erros e dos problemas de equidade introduzidos por desequilíbrios nos dados ou pela falta de representação de um determinado grupo de dados. Permite aos utilizadores visualizar conjuntos de dados com base nos resultados previstos e reais, nos grupos de erros e em características específicas. Por vezes, descobrir um grupo de dados sub-representado também pode revelar que o modelo não está a aprender bem, o que explica o elevado número de imprecisões. Um modelo com enviesamento nos dados não constitui apenas um problema de equidade: também demonstra que o modelo não é inclusivo nem fiável.

![Componente Análise de dados no painel de IA responsável](../../../../translated_images/pt-PT/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Utilize a análise de dados quando precisar de:

* Explorar as estatísticas do conjunto de dados, selecionando diferentes filtros para dividir os dados em dimensões distintas (também conhecidas como coortes).
* Compreender a distribuição do conjunto de dados entre diferentes coortes e grupos de características.
* Determinar se as conclusões relacionadas com a equidade, a análise de erros e a causalidade (obtidas a partir de outros componentes do painel) resultam da distribuição do conjunto de dados.
* Decidir em que áreas recolher mais dados para atenuar os erros decorrentes de problemas de representação, ruído nos rótulos, ruído nas características, enviesamento dos rótulos e fatores semelhantes.

## Interpretabilidade do modelo

Os modelos de aprendizagem automática tendem a ser caixas negras. Pode ser difícil compreender quais são as principais características dos dados que determinam as previsões de um modelo. É importante explicar de forma transparente por que razão um modelo faz uma determinada previsão. Por exemplo, se um sistema de IA prever que um paciente diabético corre o risco de voltar a ser internado num hospital em menos de 30 dias, deverá ser capaz de apresentar os dados que sustentam essa previsão. A existência de indicadores de suporte baseados em dados promove a transparência e ajuda os médicos ou os hospitais a tomar decisões bem fundamentadas. Além disso, explicar por que razão um modelo fez uma previsão sobre um determinado paciente permite assegurar a responsabilização no âmbito da regulamentação dos cuidados de saúde. Quando se utilizam modelos de aprendizagem automática de formas que afetam a vida das pessoas, é fundamental compreender e explicar o que influencia o comportamento de um modelo. A explicabilidade e a interpretabilidade dos modelos ajudam a responder a perguntas em cenários como:

* Depuração do modelo: Porque é que o meu modelo cometeu este erro? Como posso melhorar o meu modelo?
* Colaboração entre pessoas e IA: Como posso compreender e confiar nas decisões do modelo?
* Conformidade regulamentar: O meu modelo cumpre os requisitos legais?

O componente Importância das características do painel de IA responsável ajuda a depurar o modelo e a compreender de forma abrangente como este faz previsões. É também uma ferramenta útil para os profissionais de aprendizagem automática e para os decisores explicarem e demonstrarem que características influenciam o comportamento de um modelo, no âmbito da conformidade regulamentar. Em seguida, os utilizadores podem explorar explicações globais e locais para validar quais as características que determinam as previsões de um modelo. As explicações globais apresentam as principais características que afetaram a previsão geral de um modelo. As explicações locais mostram quais as características que levaram à previsão do modelo num caso individual. A possibilidade de avaliar explicações locais também é útil para depurar ou auditar um caso específico, de modo a compreender e interpretar melhor por que razão o modelo fez uma previsão correta ou incorreta. 

![Componente Importância das características do painel de IA responsável](../../../../translated_images/pt-PT/9-feature-importance.cd3193b4bba3fd4b.webp)

* Explicações globais: por exemplo, que características afetam o comportamento geral de um modelo que prevê o regresso de pacientes diabéticos ao hospital?
* Explicações locais: por exemplo, por que razão se previu que um paciente diabético com mais de 60 anos e internamentos anteriores voltaria ou não a ser internado num hospital nos 30 dias seguintes?

No processo de depuração, ao analisar o desempenho de um modelo entre diferentes coortes, a funcionalidade Importância das características mostra o nível de impacto de uma característica em cada coorte. Ajuda a revelar anomalias ao comparar o grau de influência que a característica exerce na origem das previsões erróneas do modelo. O componente Importância das características pode mostrar quais os valores de uma característica que influenciaram positiva ou negativamente o resultado do modelo. Por exemplo, se o modelo tiver feito uma previsão incorreta, o componente permite aprofundar a análise e identificar as características ou os valores das características que determinaram essa previsão. Este nível de detalhe não só ajuda na depuração, como também proporciona transparência e responsabilização em situações de auditoria. Por último, o componente pode ajudar a identificar problemas de equidade. Por exemplo, se uma característica sensível, como a etnia ou o género, tiver uma influência elevada na previsão do modelo, isso poderá indicar um preconceito racial ou de género no modelo.

![Importância das características](../../../../translated_images/pt-PT/9-features-influence.3ead3d3f68a84029.webp)

Utilize a interpretabilidade quando precisar de:

* Determinar até que ponto as previsões do seu sistema de IA são fiáveis, compreendendo quais as características mais importantes para essas previsões.
* Abordar a depuração do seu modelo começando por compreendê-lo e identificando se utiliza características relevantes ou apenas correlações espúrias.
* Detetar possíveis fontes de injustiça, compreendendo se o modelo baseia as previsões em características sensíveis ou em características altamente correlacionadas com estas.
* Inspirar confiança nas decisões do seu modelo, gerando explicações locais que ilustrem os resultados.
* Realizar uma auditoria regulamentar de um sistema de IA para validar os modelos e monitorizar o impacto das decisões dos modelos nas pessoas.

## Conclusão

Todos os componentes do painel de IA responsável são ferramentas práticas que ajudam a criar modelos de aprendizagem automática menos prejudiciais e mais fiáveis para a sociedade. Contribuem para prevenir ameaças aos direitos humanos, a discriminação ou a exclusão de determinados grupos de oportunidades de vida e o risco de danos físicos ou psicológicos. Também ajudam a inspirar confiança nas decisões do modelo, gerando explicações locais que ilustram os resultados. Alguns dos possíveis danos podem ser classificados como:

- **Atribuição**, quando, por exemplo, um género ou uma etnia é favorecido em detrimento de outro.
- **Qualidade do serviço**. Se treinar os dados para um cenário específico, mas a realidade for muito mais complexa, o serviço terá um desempenho fraco.
- **Estereotipagem**. Associar um determinado grupo a atributos predefinidos.
- **Difamação**. Criticar e rotular injustamente algo ou alguém.
- **Sobre-representação ou sub-representação**. A ideia é que determinado grupo não esteja representado numa determinada profissão, e que qualquer serviço ou funcionalidade que continue a promover essa situação esteja a contribuir para causar danos.

### Painel RAI do Azure
 
[Painel RAI do Azure](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) é desenvolvido com base em ferramentas de código aberto criadas pelas principais instituições académicas e organizações, incluindo a Microsoft, e que são fundamentais para os cientistas de dados e os programadores de IA compreenderem melhor o comportamento dos modelos e descobrirem e mitigarem problemas indesejáveis nos modelos de IA.

- Saiba como utilizar os diferentes componentes consultando a [documentação](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Consulte alguns [blocos de notas de exemplo do painel RAI](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) para depurar cenários de IA mais responsável no Azure Machine Learning. 
  
---
## 🚀 Desafio 
 
Para evitar, desde o início, a introdução de enviesamentos estatísticos ou nos dados, devemos: 

- garantir diversidade de origens e perspetivas entre as pessoas que trabalham em sistemas 
- investir em conjuntos de dados que reflitam a diversidade da nossa sociedade 
- desenvolver melhores métodos para detetar e corrigir enviesamentos quando ocorrem 

Pense em situações da vida real em que a injustiça é evidente na criação e utilização de modelos. Que mais devemos ter em conta? 

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/)
## Revisão e estudo autónomo 
 
Nesta aula, aprendeu a utilizar algumas das ferramentas práticas para incorporar a IA responsável na aprendizagem automática.  

Veja este workshop para aprofundar os temas: 

- Painel de IA Responsável: solução única para operacionalizar a IA responsável na prática, por Besmira Nushi e Mehrnoosh Sameki

[![Painel de IA Responsável: solução única para operacionalizar a IA responsável na prática](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Clique na imagem acima para ver um vídeo: Painel de IA Responsável: solução única para operacionalizar a IA responsável na prática, por Besmira Nushi e Mehrnoosh Sameki
 
Consulte os seguintes materiais para saber mais sobre IA responsável e como criar modelos mais fiáveis: 

- Ferramentas do painel RAI da Microsoft para depurar modelos de aprendizagem automática: [Recursos sobre as ferramentas de IA responsável](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Explore o conjunto de ferramentas de IA responsável: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Centro de recursos de IA responsável da Microsoft: [Recursos de IA responsável – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupo de investigação FATE da Microsoft: [FATE: imparcialidade, responsabilização, transparência e ética na IA – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Trabalho

[Explore o painel RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->