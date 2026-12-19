# Posfácio: aprendizagem automática no mundo real


![Resumo da aprendizagem automática no mundo real, num esquema visual](../../../../translated_images/pt-PT/ml-realworld.26ee274671615577.webp)
> Esquema visual de [Tomomi Imura](https://www.twitter.com/girlie_mac)

Neste currículo, aprendeu muitas formas de preparar dados para treino e criar modelos de aprendizagem automática. Criou uma série de modelos clássicos de regressão, agrupamento, classificação, processamento de linguagem natural e séries temporais. Parabéns! Agora, talvez se esteja a perguntar para que serve tudo isto... quais são as aplicações destes modelos no mundo real?

Embora a IA, que normalmente recorre à aprendizagem profunda, tenha despertado muito interesse na indústria, continuam a existir aplicações valiosas para os modelos clássicos de aprendizagem automática. É possível que até já utilize algumas destas aplicações! Nesta lição, vai explorar a forma como oito setores e domínios especializados diferentes utilizam estes tipos de modelos para tornar as suas aplicações mais eficazes, fiáveis, inteligentes e valiosas para os utilizadores.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finanças

O setor financeiro oferece muitas oportunidades para a aprendizagem automática. Muitos problemas nesta área podem ser modelados e resolvidos com aprendizagem automática.

### Deteção de fraude com cartões de crédito

Aprendemos sobre [agrupamento k-means](../../5-Clustering/2-K-Means/README.md) anteriormente no curso, mas como pode ser utilizado para resolver problemas relacionados com fraudes com cartões de crédito?

O agrupamento k-means é útil numa técnica de deteção de fraude com cartões de crédito denominada **deteção de valores atípicos**. Os valores atípicos, ou desvios nas observações de um conjunto de dados, podem indicar-nos se um cartão de crédito está a ser utilizado normalmente ou se está a acontecer algo invulgar. Como se mostra no artigo indicado abaixo, é possível ordenar os dados dos cartões de crédito através de um algoritmo de agrupamento k-means e atribuir cada transação a um grupo com base no seu grau de atipicidade. Depois, pode avaliar os grupos de maior risco para identificar transações fraudulentas ou legítimas.
[Referência](https://ijariie.com/manuscript/4783)

### Gestão de património

Na gestão de património, uma pessoa ou empresa gere investimentos em nome dos seus clientes. O seu trabalho consiste em preservar e aumentar o património a longo prazo, pelo que é essencial escolher investimentos com bom desempenho.

Uma forma de avaliar o desempenho de um determinado investimento é através da regressão estatística. [A regressão linear](../../2-Regression/1-Tools/README.md) é uma ferramenta valiosa para compreender o desempenho de um fundo em relação a um índice de referência. Também podemos deduzir se os resultados da regressão são estatisticamente significativos e qual seria o seu impacto nos investimentos de um cliente. Poderia até aprofundar a análise utilizando a regressão múltipla, que permite ter em conta fatores de risco adicionais. Para ver um exemplo de como isto funcionaria para um fundo específico, consulte o artigo abaixo sobre a avaliação do desempenho de fundos com regressão.
[Referência](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Educação

O setor da educação também é uma área muito interessante para aplicar a aprendizagem automática. Há problemas interessantes a resolver, como detetar fraude em testes ou ensaios, ou gerir enviesamentos, intencionais ou não, no processo de avaliação.

### Previsão do comportamento dos estudantes

[A Coursera](https://www.coursera.org/), uma plataforma de cursos online abertos, tem um excelente blogue técnico onde aborda várias decisões de engenharia. Neste estudo de caso, traçaram uma linha de regressão para tentar explorar uma possível correlação entre uma classificação NPS baixa (Net Promoter Score) e a retenção ou desistência dos cursos.
[Referência](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Redução de enviesamentos

[A Grammarly](https://grammarly.com), um assistente de escrita que verifica erros ortográficos e gramaticais, utiliza sistemas sofisticados de [processamento de linguagem natural](../../6-NLP/README.md) nos seus produtos. Publicaram um estudo de caso interessante no seu blogue técnico sobre a forma como lidaram com o enviesamento de género na aprendizagem automática, que aprendeu na nossa [lição introdutória sobre equidade](../../1-Introduction/3-fairness/README.md).
[Referência](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Retalho

O setor do retalho pode certamente beneficiar da utilização da aprendizagem automática, desde a criação de uma melhor experiência para o cliente até à otimização dos níveis de inventário.

### Personalização da experiência do cliente

Na Wayfair, uma empresa que vende artigos para o lar, como mobiliário, é fundamental ajudar os clientes a encontrar os produtos certos para os seus gostos e necessidades. Neste artigo, os engenheiros da empresa descrevem como utilizam a aprendizagem automática e o processamento de linguagem natural para «apresentar os resultados certos aos clientes». Em particular, o seu motor de intenção de consulta foi concebido para utilizar a extração de entidades, o treino de classificadores, a extração de atributos e opiniões e a identificação de sentimentos em avaliações de clientes. Este é um caso de utilização clássico do processamento de linguagem natural no retalho online.
[Referência](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Gestão de inventário

Empresas inovadoras e ágeis, como a [StitchFix](https://stitchfix.com), um serviço de caixas que envia roupa aos consumidores, dependem fortemente da aprendizagem automática para fazer recomendações e gerir o inventário. As equipas de estilismo trabalham, de facto, em conjunto com as equipas de merchandising: «um dos nossos cientistas de dados experimentou um algoritmo genético e aplicou-o ao vestuário para prever que peça de roupa, ainda inexistente, poderia ter sucesso. Apresentámos a ideia à equipa de merchandising e agora podem utilizá-la como ferramenta».
[Referência](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Cuidados de saúde

O setor da saúde pode recorrer à aprendizagem automática para otimizar tarefas de investigação e também problemas logísticos, como o reinternamento de doentes ou a prevenção da propagação de doenças.

### Gestão de ensaios clínicos

A toxicidade nos ensaios clínicos é uma preocupação importante para os fabricantes de medicamentos. Que nível de toxicidade é tolerável? Neste estudo, a análise de vários métodos de ensaios clínicos levou ao desenvolvimento de uma nova abordagem para prever as probabilidades dos resultados dos ensaios. Mais concretamente, conseguiram utilizar florestas aleatórias para criar um [classificador](../../4-Classification/README.md) capaz de distinguir entre grupos de medicamentos.
[Referência](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Gestão de reinternamentos hospitalares

Os cuidados hospitalares são dispendiosos, sobretudo quando os doentes têm de ser reinternados. Este artigo aborda uma empresa que utiliza a aprendizagem automática para prever a probabilidade de reinternamento através de algoritmos de [agrupamento](../../5-Clustering/README.md) . Estes grupos ajudam os analistas a «descobrir grupos de reinternamentos que podem ter uma causa comum».
[Referência](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Gestão de doenças

Durante a pandemia de COVID-19, os investigadores compararam os modelos SIR, de regressão linear, de função logística e ARIMA para prever o número de casos.
[Referência](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ecologia e tecnologias verdes

A natureza e a ecologia são constituídas por muitos sistemas sensíveis, nos quais a interação entre os animais e a natureza ganha destaque. É importante conseguir medir estes sistemas com precisão e agir de forma adequada quando acontece algo, como um incêndio florestal ou uma diminuição da população animal.

### Gestão florestal

Aprendeu sobre [aprendizagem por reforço](../../8-Reinforcement/README.md) em lições anteriores. Pode ser muito útil para prever padrões na natureza. Em particular, pode ser utilizada para acompanhar problemas ecológicos, como incêndios florestais e a propagação de espécies invasoras. No Canadá, um grupo de investigadores utilizou a aprendizagem por reforço para criar modelos da dinâmica dos incêndios florestais com base em imagens de satélite. Através de um inovador «processo de propagação espacial (SSP)», imaginaram um incêndio florestal como «o agente em qualquer célula da paisagem». «O conjunto de ações que o incêndio pode realizar a partir de um local, em qualquer momento, inclui propagar-se para norte, sul, este ou oeste, ou não se propagar.

Esta abordagem inverte a configuração habitual da aprendizagem por reforço, uma vez que a dinâmica do correspondente processo de decisão de Markov (MDP) é uma função conhecida da propagação imediata do incêndio florestal.» Saiba mais sobre os algoritmos clássicos utilizados por este grupo através da ligação abaixo.
[Referência](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Deteção dos movimentos dos animais

Embora a aprendizagem profunda tenha revolucionado o acompanhamento visual dos movimentos dos animais (pode criar o seu próprio [rastreador de ursos-polares](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) aqui), a aprendizagem automática clássica continua a ter lugar nesta tarefa.

Os sensores para acompanhar os movimentos de animais de criação e a IoT utilizam este tipo de processamento visual, mas as técnicas mais básicas de aprendizagem automática são úteis para pré-processar os dados. Por exemplo, neste artigo, as posturas das ovelhas foram monitorizadas e analisadas através de vários algoritmos de classificação. Talvez reconheça a curva ROC na página 335.
[Referência](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Gestão de energia
  
Nas nossas lições sobre [previsão de séries temporais](../../7-TimeSeries/README.md), recorremos ao conceito de parquímetros inteligentes para gerar receitas para uma cidade com base na compreensão da oferta e da procura. Este artigo explica em detalhe como o agrupamento, a regressão e a previsão de séries temporais foram combinados para ajudar a prever o consumo futuro de energia na Irlanda, com base em contadores inteligentes.
[Referência](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Seguros

O setor dos seguros é outro setor que utiliza a aprendizagem automática para construir e otimizar modelos financeiros e atuariais viáveis. 

### Gestão da volatilidade

A MetLife, uma seguradora de vida, explica abertamente a forma como analisa e reduz a volatilidade nos seus modelos financeiros. Neste artigo, poderá observar visualizações de classificação binária e ordinal. Também encontrará visualizações de previsões.
[Referência](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (cópia arquivada)

## 🎨 Artes, cultura e literatura

Nas artes, por exemplo no jornalismo, existem muitos problemas interessantes. A deteção de notícias falsas é um enorme desafio, pois está comprovado que influencia a opinião das pessoas e pode até derrubar democracias. Os museus também podem beneficiar da aprendizagem automática em tarefas que vão desde encontrar ligações entre artefactos até ao planeamento de recursos.

### Deteção de notícias falsas

A deteção de notícias falsas tornou-se um jogo do gato e do rato nos meios de comunicação atuais. Neste artigo, os investigadores sugerem que é possível testar um sistema que combine várias das técnicas de aprendizagem automática que estudámos e implementar o melhor modelo: «Este sistema baseia-se no processamento de linguagem natural para extrair características dos dados, que são depois utilizadas para treinar classificadores de aprendizagem automática, como Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)e Logistic Regression(LR)."
[Referência](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Este artigo mostra como a combinação de diferentes domínios da aprendizagem automática pode produzir resultados interessantes que ajudam a impedir a propagação de notícias falsas e os danos reais que estas causam; neste caso, o motivo foi a propagação de rumores sobre tratamentos para a COVID, que incitaram à violência de multidões.

### Aprendizagem automática nos museus

Os museus estão à beira de uma revolução da IA, na qual a catalogação e digitalização de coleções e a descoberta de ligações entre artefactos se tornam mais fáceis à medida que a tecnologia avança. Projetos como o [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) estão a ajudar a desvendar os mistérios de coleções inacessíveis, como os Arquivos do Vaticano. Mas a atividade dos museus também beneficia dos modelos de aprendizagem automática.

Por exemplo, o Art Institute of Chicago criou modelos para prever o que interessa ao público e quando este visitará as exposições. O objetivo é proporcionar experiências personalizadas e otimizadas aos visitantes em cada visita ao museu. «No ano fiscal de 2017, o modelo previu a afluência e as entradas com uma precisão de 1%, afirma Andrew Simnick, vice-presidente sénior do Art Institute.»
[Referência](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentação de clientes

As estratégias de marketing mais eficazes dirigem-se aos clientes de formas diferentes, com base em vários agrupamentos. A análise de agrupamentos pode ajudar a identificar grupos de clientes para um marketing mais direcionado. Saiba mais nesta [visão geral da análise de agrupamentos em marketing](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Desafio

Identifique outro setor que beneficie de algumas das técnicas que aprendeu neste currículo e descubra como utiliza a aprendizagem automática.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Revisão e estudo autónomo

A equipa de ciência de dados da Wayfair tem vários vídeos interessantes sobre a forma como utiliza a aprendizagem automática na empresa. Vale a pena [dar uma vista de olhos](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Trabalho

[Uma caça ao tesouro da aprendizagem automática](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->