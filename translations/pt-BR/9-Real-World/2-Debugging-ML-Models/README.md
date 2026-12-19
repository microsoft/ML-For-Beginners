# Pós-escrito: depuração de modelos em aprendizado de máquina usando componentes do painel de IA responsável
 

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/)
 
## Introdução

O aprendizado de máquina impacta nosso cotidiano. A IA está sendo incorporada a alguns dos sistemas mais importantes que afetam tanto cada um de nós quanto a sociedade, em áreas como saúde, finanças, educação e emprego. Por exemplo, sistemas e modelos participam de tarefas cotidianas de tomada de decisão, como diagnósticos de saúde ou detecção de fraudes. Consequentemente, os avanços da IA e sua adoção acelerada vêm sendo acompanhados por expectativas sociais em evolução e por uma regulamentação crescente em resposta a eles. Constantemente, vemos áreas em que os sistemas de IA continuam não atendendo às expectativas; eles revelam novos desafios; e os governos estão começando a regulamentar soluções de IA. Portanto, é importante analisar esses modelos para garantir resultados justos, confiáveis, inclusivos, transparentes e responsáveis para todos.

Neste currículo, veremos ferramentas práticas que podem ser usadas para avaliar se um modelo apresenta problemas relacionados à IA responsável. As técnicas tradicionais de depuração de aprendizado de máquina tendem a se basear em cálculos quantitativos, como a precisão agregada ou o erro médio. Imagine o que pode acontecer quando os dados usados para criar esses modelos não incluem determinados grupos demográficos, como pessoas de certas raças, gêneros, opiniões políticas ou religiões, ou os representam de forma desproporcional. E quando a saída do modelo é interpretada de modo a favorecer determinado grupo demográfico? Isso pode levar à representação excessiva ou insuficiente desses grupos de atributos sensíveis, resultando em problemas de equidade, inclusão ou confiabilidade do modelo. Outro fator é que os modelos de aprendizado de máquina são considerados caixas-pretas, o que dificulta entender e explicar o que determina uma previsão do modelo. Esses são alguns dos desafios enfrentados por cientistas de dados e desenvolvedores de IA quando não dispõem de ferramentas adequadas para depurar e avaliar a equidade ou a confiabilidade de um modelo.

Nesta lição, você aprenderá a depurar seus modelos usando:

-	**Análise de erros**: identificar em que partes da distribuição dos dados o modelo apresenta altas taxas de erro.
-	**Visão geral do modelo**: realizar análises comparativas entre diferentes coortes de dados para descobrir disparidades nas métricas de desempenho do modelo.
-	**Análise de dados**: investigar onde pode haver representação excessiva ou insuficiente dos dados, o que pode fazer o modelo favorecer um grupo demográfico em detrimento de outro.
-	**Importância das características**: entender quais características determinam as previsões do modelo em nível global ou local.

## Pré-requisito

Como pré-requisito, faça a revisão de [Ferramentas de IA responsável para desenvolvedores](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF sobre ferramentas de IA responsável](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Análise de erros

As métricas tradicionais de desempenho de modelos usadas para medir a precisão são, em sua maioria, cálculos baseados em previsões corretas versus incorretas. Por exemplo, considerar que um modelo tem 89% de precisão e uma perda de erro de 0,001 pode ser visto como um bom desempenho. Os erros geralmente não se distribuem de maneira uniforme no conjunto de dados subjacente. Você pode obter uma pontuação de precisão de 89% para o modelo e, ainda assim, descobrir que há diferentes regiões dos dados em que o modelo falha 42% das vezes. As consequências desses padrões de falha em determinados grupos de dados podem levar a problemas de equidade ou confiabilidade. É essencial entender em quais áreas o modelo tem um bom ou mau desempenho. As regiões dos dados em que há muitas imprecisões no modelo podem corresponder a um grupo demográfico importante.  

![Analise e depure erros do modelo](../../../../translated_images/pt-BR/ea-error-distribution.117452e1177c1dd8.webp)

O componente de Análise de erros do painel de IA responsável ilustra, por meio de uma visualização em árvore, como as falhas do modelo se distribuem entre várias coortes. Isso é útil para identificar características ou áreas do conjunto de dados em que a taxa de erro é alta. Ao observar de onde vêm a maioria das imprecisões do modelo, você pode começar a investigar a causa raiz. Também é possível criar coortes de dados para análise. Essas coortes ajudam no processo de depuração, permitindo determinar por que o desempenho do modelo é bom em uma coorte, mas apresenta erros em outra.   

![Análise de erros](../../../../translated_images/pt-BR/ea-error-cohort.6886209ea5d438c4.webp)

Os indicadores visuais no mapa em árvore ajudam a localizar mais rapidamente as áreas problemáticas. Por exemplo, quanto mais escura a tonalidade de vermelho de um nó da árvore, maior a taxa de erro.  

O mapa de calor é outra funcionalidade de visualização que os usuários podem utilizar para investigar a taxa de erro usando uma ou duas características e encontrar fatores que contribuem para os erros do modelo em todo o conjunto de dados ou em coortes.

![Mapa de calor da análise de erros](../../../../translated_images/pt-BR/ea-heatmap.8d27185e28cee383.webp)

Use a análise de erros quando precisar:

* Entender em profundidade como as falhas do modelo se distribuem por um conjunto de dados e por várias dimensões de entrada e características.
* Decompor as métricas agregadas de desempenho para descobrir automaticamente coortes com erros e orientar ações de mitigação direcionadas.

## Visão geral do modelo

Avaliar o desempenho de um modelo de aprendizado de máquina requer uma compreensão holística de seu comportamento. Isso pode ser feito examinando mais de uma métrica, como taxa de erro, precisão, revocação, precisão positiva ou erro absoluto médio (Erro Absoluto Médio) para encontrar disparidades entre as métricas de desempenho. Uma métrica de desempenho pode parecer ótima, mas as imprecisões podem ficar evidentes em outra métrica. Além disso, comparar as métricas para identificar disparidades em todo o conjunto de dados ou entre coortes ajuda a esclarecer em quais áreas o modelo tem um bom ou mau desempenho. Isso é especialmente importante para observar o desempenho do modelo entre características sensíveis e não sensíveis (por exemplo, raça, gênero ou idade do paciente) e descobrir possíveis injustiças do modelo. Por exemplo, descobrir que o modelo apresenta mais erros em uma coorte que contém características sensíveis pode revelar possíveis injustiças.

O componente Visão geral do modelo do painel de IA responsável ajuda não apenas a analisar as métricas de desempenho da representação dos dados em uma coorte, mas também permite que os usuários comparem o comportamento do modelo entre diferentes coortes.

![Coortes do conjunto de dados — visão geral do modelo no painel de IA responsável](../../../../translated_images/pt-BR/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

A funcionalidade de análise baseada em características do componente permite que os usuários delimitem subgrupos de dados dentro de uma característica específica para identificar anomalias em nível granular. Por exemplo, o painel tem inteligência integrada para gerar automaticamente coortes para uma característica selecionada pelo usuário (por exemplo, *"time_in_hospital < 3"* ou *"time_in_hospital >= 7"*). Isso permite que o usuário isole uma característica específica de um grupo maior de dados para verificar se ela é um fator importante nos resultados errôneos do modelo.

![Coortes de características — visão geral do modelo no painel de IA responsável](../../../../translated_images/pt-BR/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

O componente Visão geral do modelo oferece suporte a duas classes de métricas de disparidade:

**Disparidade no desempenho do modelo**: Esses conjuntos de métricas calculam a disparidade (diferença) nos valores da métrica de desempenho selecionada entre subgrupos de dados. Veja alguns exemplos:

* Disparidade na taxa de precisão
* Disparidade na taxa de erro
* Disparidade na precisão positiva
* Disparidade na revocação
* Disparidade no erro absoluto médio (EAM)

**Disparidade na taxa de seleção**: Essa métrica representa a diferença na taxa de seleção (previsão favorável) entre subgrupos. Um exemplo disso é a disparidade nas taxas de aprovação de empréstimos. A taxa de seleção corresponde à fração de pontos de dados de cada classe classificados como 1 (em classificação binária) ou à distribuição dos valores previstos (em regressão).

## Análise de dados

> “Se você torturar os dados por tempo suficiente, eles confessarão qualquer coisa” — Ronald Coase

Essa afirmação parece extrema, mas é verdade que os dados podem ser manipulados para sustentar qualquer conclusão. Às vezes, essa manipulação pode ocorrer sem intenção. Como seres humanos, todos temos vieses, e muitas vezes é difícil perceber conscientemente quando estamos introduzindo um viés nos dados. Garantir a equidade em IA e aprendizado de máquina continua sendo um desafio complexo. 

Os dados são um enorme ponto cego nas métricas tradicionais de desempenho de modelos. Você pode ter altas pontuações de precisão, mas isso nem sempre reflete os vieses subjacentes nos dados que podem existir no conjunto de dados. Por exemplo, se um conjunto de dados de funcionários de uma empresa tiver 27% de mulheres e 73% de homens em cargos executivos, um modelo de IA para anúncios de emprego treinado com esses dados poderá direcionar seus anúncios principalmente ao público masculino para vagas de nível sênior. Esse desequilíbrio nos dados distorceu as previsões do modelo, favorecendo um gênero. Isso revela um problema de equidade: há viés de gênero no modelo de IA.  

O componente Análise de dados do painel de IA responsável ajuda a identificar áreas em que há representação excessiva ou insuficiente no conjunto de dados. Ele ajuda os usuários a diagnosticar a causa raiz de erros e problemas de equidade decorrentes de desequilíbrios nos dados ou da falta de representação de determinado grupo de dados. Com isso, os usuários podem visualizar os conjuntos de dados com base nos resultados previstos e reais, nos grupos de erro e em características específicas. Às vezes, descobrir um grupo de dados sub-representado também pode revelar que o modelo não está aprendendo bem, o que explica o alto número de imprecisões. Um modelo com viés nos dados não apresenta apenas um problema de equidade: isso também indica que ele não é inclusivo nem confiável.

![Componente Análise de dados no painel de IA responsável](../../../../translated_images/pt-BR/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Use a análise de dados quando precisar:

* Explorar as estatísticas do conjunto de dados selecionando diferentes filtros para dividir os dados em dimensões distintas (também conhecidas como coortes).
* Entender a distribuição do conjunto de dados entre diferentes coortes e grupos de características.
* Determinar se suas descobertas relacionadas à equidade, à análise de erros e à causalidade (derivadas de outros componentes do painel) são resultado da distribuição do conjunto de dados.
* Decidir em quais áreas coletar mais dados para mitigar erros decorrentes de problemas de representação, ruído nos rótulos, ruído nas características, viés nos rótulos e fatores semelhantes.

## Interpretabilidade do modelo

Os modelos de aprendizado de máquina tendem a ser caixas-pretas. Pode ser difícil entender quais características importantes dos dados determinam as previsões de um modelo. É importante explicar por que um modelo faz determinada previsão. Por exemplo, se um sistema de IA prevê que um paciente diabético corre o risco de ser readmitido em um hospital em menos de 30 dias, ele deve ser capaz de apresentar os dados que embasaram essa previsão. A apresentação de indicadores de dados que sustentam a previsão oferece transparência e ajuda médicos ou hospitais a tomar decisões bem fundamentadas. Além disso, poder explicar por que um modelo fez uma previsão para um paciente específico permite prestar contas em relação às regulamentações de saúde. Ao usar modelos de aprendizado de máquina de maneiras que afetam a vida das pessoas, é fundamental entender e explicar o que influencia o comportamento do modelo. A explicabilidade e a interpretabilidade do modelo ajudam a responder a perguntas em situações como:

* Depuração de modelos: por que meu modelo cometeu esse erro? Como posso melhorá-lo?
* Colaboração entre humanos e IA: como posso entender e confiar nas decisões do modelo?
* Conformidade regulatória: meu modelo atende aos requisitos legais?

O componente Importância das características do painel de IA responsável ajuda a depurar e a compreender de forma abrangente como um modelo faz previsões. Também é uma ferramenta útil para profissionais de aprendizado de máquina e tomadores de decisão explicarem e apresentarem evidências das características que influenciam o comportamento de um modelo, para fins de conformidade regulatória. Em seguida, os usuários podem explorar explicações globais e locais para validar quais características determinam as previsões do modelo. As explicações globais listam as principais características que afetaram as previsões gerais de um modelo. As explicações locais mostram quais características levaram à previsão do modelo em um caso individual. A capacidade de avaliar explicações locais também é útil para depurar ou auditar um caso específico, a fim de entender e interpretar melhor por que um modelo fez uma previsão correta ou incorreta. 

![Componente Importância das características do painel de IA responsável](../../../../translated_images/pt-BR/9-feature-importance.cd3193b4bba3fd4b.webp)

* Explicações globais: por exemplo, quais características afetam o comportamento geral de um modelo de readmissão hospitalar de pacientes com diabetes?
* Explicações locais: por exemplo, por que se previu que um paciente diabético com mais de 60 anos e hospitalizações anteriores seria ou não readmitido em um hospital nos 30 dias seguintes?

No processo de depuração que examina o desempenho de um modelo entre diferentes coortes, o componente Importância das características mostra o nível de impacto de uma característica em cada coorte. Ele ajuda a revelar anomalias ao comparar o nível de influência que a característica exerce sobre as previsões errôneas do modelo. O componente Importância das características pode mostrar quais valores de uma característica influenciaram positiva ou negativamente o resultado do modelo. Por exemplo, se um modelo fez uma previsão incorreta, o componente permite investigar em detalhe e identificar quais características ou valores de características determinaram essa previsão. Esse nível de detalhe ajuda não apenas na depuração, mas também oferece transparência e responsabilização em auditorias. Por fim, o componente pode ajudar a identificar problemas de equidade. Por exemplo, se uma característica sensível, como etnia ou gênero, tiver grande influência na previsão do modelo, isso pode ser um indício de viés racial ou de gênero no modelo.

![Importância das características](../../../../translated_images/pt-BR/9-features-influence.3ead3d3f68a84029.webp)

Use a interpretabilidade quando precisar:

* Determinar o nível de confiabilidade das previsões do sistema de IA entendendo quais características são mais importantes para elas.
* Abordar a depuração do modelo começando por entendê-lo e identificando se ele usa características adequadas ou apenas correlações falsas.
* Descobrir possíveis fontes de injustiça entendendo se o modelo baseia suas previsões em características sensíveis ou em características altamente correlacionadas com elas.
* Gerar confiança nas decisões do modelo criando explicações locais que ilustrem seus resultados.
* Concluir uma auditoria regulatória de um sistema de IA para validar modelos e monitorar o impacto das decisões do modelo sobre as pessoas.

## Conclusão

Todos os componentes do painel de IA responsável são ferramentas práticas que ajudam a criar modelos de aprendizado de máquina menos prejudiciais e mais confiáveis para a sociedade. Eles ajudam a prevenir ameaças aos direitos humanos; a discriminação ou exclusão de determinados grupos de oportunidades de vida; e o risco de danos físicos ou psicológicos. Também ajudam a gerar confiança nas decisões do modelo por meio de explicações locais que ilustram seus resultados. Alguns danos potenciais podem ser classificados como:

- **Alocação**, quando, por exemplo, um gênero ou grupo étnico é favorecido em detrimento de outro.
- **Qualidade do serviço**. Treinar os dados para um cenário específico, quando a realidade é muito mais complexa, leva a um serviço com desempenho ruim.
- **Estereotipagem**. Associar determinado grupo a atributos predefinidos.
- **Difamação**. Criticar e rotular injustamente algo ou alguém.
- **Representação excessiva ou insuficiente**. A ideia é que um determinado grupo não seja visto em determinada profissão, e qualquer serviço ou função que continue promovendo isso contribui para causar danos.

### Painel RAI do Azure
 
[Painel RAI do Azure](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) é baseado em ferramentas de código aberto desenvolvidas pelas principais instituições acadêmicas e organizações, incluindo a Microsoft, que são fundamentais para ajudar cientistas de dados e desenvolvedores de IA a compreender melhor o comportamento dos modelos e identificar e mitigar problemas indesejáveis nos modelos de IA.

- Saiba como usar os diferentes componentes consultando o [manual do painel RAI.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Confira alguns [notebooks de exemplo](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) para depurar cenários de IA mais responsável no Azure Machine Learning. 
  
---
## 🚀 Desafio 
 
Para evitar que vieses estatísticos ou de dados sejam introduzidos desde o início, devemos: 

- garantir diversidade de origens e perspectivas entre as pessoas que trabalham nos sistemas 
- investir em conjuntos de dados que reflitam a diversidade da nossa sociedade 
- desenvolver métodos melhores para detectar e corrigir vieses quando eles ocorrerem 

Pense em situações da vida real em que a injustiça seja evidente na criação e no uso de modelos. O que mais devemos considerar? 

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/)
## Revisão e estudo individual 
 
Nesta aula, você aprendeu algumas ferramentas práticas para incorporar IA responsável ao aprendizado de máquina.  

Assista a este workshop para se aprofundar nos tópicos: 

- Painel de IA Responsável: solução completa para operacionalizar a IA responsável na prática, por Besmira Nushi e Mehrnoosh Sameki

[![Painel de IA Responsável: solução completa para operacionalizar a IA responsável na prática](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Clique na imagem acima para assistir ao vídeo: Painel de IA Responsável: solução completa para operacionalizar a IA responsável na prática, por Besmira Nushi e Mehrnoosh Sameki
 
Consulte os materiais a seguir para saber mais sobre IA responsável e como criar modelos mais confiáveis: 

- Ferramentas do painel RAI da Microsoft para depurar modelos de ML: [recursos das ferramentas de IA responsável](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Conheça o kit de ferramentas de IA responsável: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Centro de recursos de IA responsável da Microsoft: [Recursos de IA responsável – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupo de pesquisa FATE da Microsoft: [FATE: Justiça, responsabilidade, transparência e ética em IA — Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Tarefa

[Conheça o painel RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->