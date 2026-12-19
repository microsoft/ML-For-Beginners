# Pós-escrito: Aprendizado de máquina no mundo real


![Resumo do aprendizado de máquina no mundo real em uma sketchnote](../../../../translated_images/pt-BR/ml-realworld.26ee274671615577.webp)
> Sketchnote de [Tomomi Imura](https://www.twitter.com/girlie_mac)

Neste currículo, você aprendeu várias maneiras de preparar dados para treinamento e criar modelos de aprendizado de máquina. Você criou uma série de modelos clássicos de regressão, agrupamento, classificação, processamento de linguagem natural e séries temporais. Parabéns! Agora, talvez você esteja se perguntando para que tudo isso serve... quais são as aplicações desses modelos no mundo real?

Embora a IA, que geralmente aproveita o aprendizado profundo, tenha despertado muito interesse no setor, ainda existem aplicações valiosas para os modelos clássicos de aprendizado de máquina. Talvez você até use algumas dessas aplicações hoje! Nesta lição, você vai explorar como oito setores e áreas de especialização diferentes usam esses tipos de modelos para tornar suas aplicações mais eficientes, confiáveis, inteligentes e valiosas para os usuários.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finanças

O setor financeiro oferece muitas oportunidades para o aprendizado de máquina. Muitos problemas dessa área podem ser modelados e resolvidos com ML.

### Detecção de fraudes com cartão de crédito

Aprendemos sobre [agrupamento k-means](../../5-Clustering/2-K-Means/README.md) anteriormente no curso, mas como ele pode ser usado para resolver problemas relacionados a fraudes com cartão de crédito?

O agrupamento k-means é útil em uma técnica de detecção de fraudes com cartão de crédito chamada **detecção de valores atípicos**. Valores atípicos, ou desvios nas observações de um conjunto de dados, podem nos dizer se um cartão de crédito está sendo usado normalmente ou se algo incomum está acontecendo. Como mostra o artigo indicado abaixo, você pode organizar dados de cartões de crédito usando um algoritmo de agrupamento k-means e atribuir cada transação a um grupo com base no quanto ela parece ser atípica. Em seguida, você pode avaliar os grupos de maior risco para identificar transações fraudulentas e legítimas.
[Referência](https://ijariie.com/manuscript/4783)

### Gestão de patrimônio

Na gestão de patrimônio, uma pessoa ou empresa administra investimentos em nome de seus clientes. Seu trabalho é preservar e aumentar o patrimônio a longo prazo, por isso é essencial escolher investimentos com bom desempenho.

Uma maneira de avaliar o desempenho de um determinado investimento é por meio da regressão estatística. [Regressão linear](../../2-Regression/1-Tools/README.md) é uma ferramenta valiosa para entender o desempenho de um fundo em relação a algum índice de referência. Também podemos deduzir se os resultados da regressão são estatisticamente significativos ou quanto afetariam os investimentos de um cliente. Você pode até ampliar sua análise usando regressão múltipla, que permite levar em conta fatores de risco adicionais. Para ver um exemplo de como isso funcionaria para um fundo específico, confira o artigo abaixo sobre como avaliar o desempenho de fundos usando regressão.
[Referência](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Educação

O setor educacional também é uma área muito interessante para aplicar ML. Há problemas interessantes a serem resolvidos, como detectar trapaças em provas ou trabalhos e gerenciar vieses, intencionais ou não, no processo de correção.

### Previsão do comportamento dos alunos

[A Coursera](https://www.coursera.org/), uma provedora de cursos abertos on-line, tem um ótimo blog de tecnologia onde discute várias decisões de engenharia. Neste estudo de caso, eles traçaram uma linha de regressão para tentar investigar uma possível correlação entre uma pontuação NPS baixa (Net Promoter Score) e a permanência ou desistência em um curso.
[Referência](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Mitigação de vieses

[A Grammarly](https://grammarly.com), uma assistente de escrita que verifica erros de ortografia e gramática, usa sofisticados [sistemas de processamento de linguagem natural](../../6-NLP/README.md) em seus produtos. A empresa publicou um estudo de caso interessante em seu blog de tecnologia sobre como lidou com o viés de gênero no aprendizado de máquina, tema que você estudou em nossa [lição introdutória sobre equidade](../../1-Introduction/3-fairness/README.md).
[Referência](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Varejo

O setor varejista certamente pode se beneficiar do uso de ML, desde a criação de uma jornada melhor para o cliente até o abastecimento otimizado do estoque.

### Personalização da jornada do cliente

Na Wayfair, uma empresa que vende artigos para casa, como móveis, ajudar os clientes a encontrar os produtos certos para seus gostos e necessidades é fundamental. Neste artigo, engenheiros da empresa descrevem como usam ML e PLN para “apresentar os resultados certos aos clientes”. Vale destacar que o Query Intent Engine foi desenvolvido para usar extração de entidades, treinamento de classificadores, extração de atributos e opiniões e identificação de sentimento em avaliações de clientes. Este é um exemplo clássico de como o PLN funciona no varejo on-line.
[Referência](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Gestão de estoque

Empresas inovadoras e ágeis como a [StitchFix](https://stitchfix.com), um serviço de caixas que envia roupas aos consumidores, dependem muito de ML para recomendações e gestão de estoque. Na verdade, suas equipes de estilo trabalham em conjunto com as equipes de merchandising: “um de nossos cientistas de dados experimentou um algoritmo genético e o aplicou a roupas para prever qual peça de roupa, ainda inexistente, teria sucesso. Levamos isso à equipe de merchandising e agora ela pode usar essa ferramenta.”
[Referência](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Saúde

O setor de saúde pode aproveitar o ML para otimizar tarefas de pesquisa e também problemas logísticos, como readmitir pacientes ou impedir a disseminação de doenças.

### Gestão de ensaios clínicos

A toxicidade em ensaios clínicos é uma grande preocupação para os fabricantes de medicamentos. Qual nível de toxicidade é tolerável? Neste estudo, a análise de vários métodos de ensaios clínicos levou ao desenvolvimento de uma nova abordagem para prever as chances dos resultados dos ensaios clínicos. Especificamente, foi possível usar random forest para produzir um [classificador](../../4-Classification/README.md) capaz de distinguir entre grupos de medicamentos.
[Referência](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Gestão de readmissões hospitalares

O atendimento hospitalar é caro, especialmente quando os pacientes precisam ser readmitidos. Este artigo discute uma empresa que usa ML para prever a possibilidade de readmissão com algoritmos de [agrupamento](../../5-Clustering/README.md) . Esses grupos ajudam os analistas a “descobrir grupos de readmissões que podem ter uma causa em comum”.
[Referência](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Gestão de doenças

Durante a pandemia de COVID-19, pesquisadores compararam modelos SIR, de regressão linear, de função logística e ARIMA para prever casos.
[Referência](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ecologia e tecnologia verde

A natureza e a ecologia são compostas por muitos sistemas sensíveis, nos quais as interações entre os animais e a natureza ganham destaque. É importante poder medir esses sistemas com precisão e agir adequadamente quando algo acontece, como um incêndio florestal ou uma redução na população animal.

### Gestão florestal

Você aprendeu sobre [Aprendizado por Reforço](../../8-Reinforcement/README.md) em lições anteriores. Ele pode ser muito útil para tentar prever padrões na natureza. Em particular, pode ser usado para acompanhar problemas ecológicos, como incêndios florestais e a disseminação de espécies invasoras. No Canadá, um grupo de pesquisadores usou Aprendizado por Reforço para criar modelos da dinâmica de incêndios florestais a partir de imagens de satélite. Usando um inovador “processo de propagação espacial (SSP)”, eles imaginaram um incêndio florestal como “o agente em qualquer célula da paisagem”. “O conjunto de ações que o fogo pode realizar a partir de um local, em qualquer momento, inclui se propagar para o norte, sul, leste ou oeste, ou não se propagar.

Essa abordagem inverte a configuração habitual de Aprendizado por Reforço, pois a dinâmica do Processo de Decisão de Markov correspondente (MDP) é uma função conhecida de propagação imediata do incêndio florestal.” Saiba mais sobre os algoritmos clássicos usados por esse grupo no link abaixo.
[Referência](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Detecção de movimento de animais

Embora o aprendizado profundo tenha revolucionado o acompanhamento visual dos movimentos dos animais (você pode criar seu próprio [rastreador de ursos-polares](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) aqui), o ML clássico ainda tem seu lugar nessa tarefa.

Sensores para acompanhar os movimentos de animais de fazenda e a IoT usam esse tipo de processamento visual, mas técnicas mais básicas de ML são úteis para pré-processar dados. Por exemplo, neste artigo, as posturas de ovelhas foram monitoradas e analisadas usando vários algoritmos de classificação. Talvez você reconheça a curva ROC na página 335.
[Referência](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Gestão de energia
  
Em nossas lições sobre [previsão de séries temporais](../../7-TimeSeries/README.md), apresentamos o conceito de parquímetros inteligentes para gerar receita para uma cidade com base na compreensão da oferta e da demanda. Este artigo discute em detalhes como o agrupamento, a regressão e a previsão de séries temporais foram combinados para ajudar a prever o consumo futuro de energia na Irlanda, com base em medidores inteligentes.
[Referência](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Seguros

O setor de seguros é outro setor que usa ML para construir e otimizar modelos financeiros e atuariais viáveis. 

### Gestão da volatilidade

A MetLife, uma seguradora de vida, explica abertamente como analisa e mitiga a volatilidade em seus modelos financeiros. Neste artigo, você verá visualizações de classificação binária e ordinal. Também encontrará visualizações de previsão.
[Referência](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (cópia arquivada)

## 🎨 Artes, cultura e literatura

Nas artes, por exemplo no jornalismo, existem muitos problemas interessantes. Detectar notícias falsas é um grande desafio, pois já se comprovou que elas influenciam a opinião das pessoas e podem até derrubar democracias. Os museus também podem se beneficiar do uso de ML em tudo, desde encontrar relações entre artefatos até planejar recursos.

### Detecção de notícias falsas

Detectar notícias falsas se tornou um jogo de gato e rato na mídia atual. Neste artigo, pesquisadores sugerem que um sistema que combine várias das técnicas de ML que estudamos pode ser testado, e que o melhor modelo seja implantado: “Este sistema se baseia no processamento de linguagem natural para extrair atributos dos dados; em seguida, esses atributos são usados no treinamento de classificadores de aprendizado de máquina, como Naive Bayes, Máquina de Vetores de Suporte (SVM), Random Forest (RF), Gradiente Descendente Estocástico (SGD)e Regressão Logística(LR)."
[Referência](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Este artigo mostra como a combinação de diferentes áreas de ML pode gerar resultados interessantes que ajudam a impedir a disseminação de notícias falsas e danos reais; neste caso, o motivo foi a propagação de rumores sobre tratamentos para COVID que incitaram violência coletiva.

### ML em museus

Os museus estão à beira de uma revolução da IA, na qual catalogar e digitalizar coleções e encontrar relações entre artefatos está ficando mais fácil à medida que a tecnologia avança. Projetos como o [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) estão ajudando a desvendar os mistérios de coleções inacessíveis, como os Arquivos do Vaticano. Mas a área administrativa dos museus também se beneficia dos modelos de ML.

Por exemplo, o Art Institute of Chicago criou modelos para prever os interesses do público e quando as pessoas visitarão as exposições. O objetivo é criar experiências personalizadas e otimizadas para cada visitante em cada visita ao museu. “Durante o ano fiscal de 2017, o modelo previu o público e as admissões com uma precisão de 1%, afirma Andrew Simnick, vice-presidente sênior do Art Institute.”
[Referência](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentação de clientes

As estratégias de marketing mais eficazes abordam os clientes de maneiras diferentes, com base em vários agrupamentos. A análise de agrupamentos pode ajudar a identificar grupos de clientes para um marketing mais direcionado. Saiba mais nesta [visão geral da análise de agrupamentos em marketing](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Desafio

Identifique outro setor que se beneficie de algumas das técnicas que você aprendeu neste currículo e descubra como ele usa ML.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Revisão e estudo individual

A equipe de ciência de dados da Wayfair tem vários vídeos interessantes sobre como usa ML na empresa. Vale a pena [dar uma olhada](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Tarefa

[Uma caça ao tesouro de ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->