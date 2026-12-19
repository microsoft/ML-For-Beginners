# Criando soluções de aprendizado de máquina com IA responsável
 
![Resumo da IA responsável em aprendizado de máquina em uma sketchnote](../../../../translated_images/pt-BR/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote de [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introdução

Neste currículo, você começará a descobrir como o aprendizado de máquina pode impactar — e já está impactando — nosso cotidiano. Mesmo agora, sistemas e modelos participam de tarefas diárias de tomada de decisão, como diagnósticos médicos, aprovação de empréstimos ou detecção de fraudes. Por isso, é importante que esses modelos funcionem bem para gerar resultados confiáveis. Assim como qualquer aplicativo de software, os sistemas de IA podem não atender às expectativas ou produzir resultados indesejáveis. É por isso que é essencial compreender e explicar o comportamento de um modelo de IA. 

Imagine o que pode acontecer quando os dados usados para criar esses modelos não incluem certos grupos demográficos, como os definidos por raça, gênero, posicionamento político ou religião, ou representam esses grupos de forma desproporcional. E quando a saída do modelo é interpretada de modo a favorecer algum grupo demográfico? Quais são as consequências para o aplicativo? Além disso, o que acontece quando o modelo produz um resultado adverso e prejudica as pessoas? Quem é responsável pelo comportamento dos sistemas de IA? Essas são algumas das perguntas que exploraremos neste currículo. 

Nesta lição, você vai: 

- Ampliar sua consciência sobre a importância da imparcialidade no aprendizado de máquina e dos danos relacionados à falta de imparcialidade.
- Familiarizar-se com a prática de explorar valores atípicos e cenários incomuns para garantir confiabilidade e segurança
- Compreender a necessidade de empoderar todas as pessoas por meio da criação de sistemas inclusivos
- Explorar a importância de proteger a privacidade e a segurança dos dados e das pessoas
- Entender a importância de adotar uma abordagem de caixa de vidro para explicar o comportamento dos modelos de IA
- Ter em mente que a responsabilização é essencial para gerar confiança nos sistemas de IA

## Pré-requisito

Como pré-requisito, faça o percurso de aprendizagem "Princípios de IA responsável" e assista ao vídeo abaixo sobre o tema:

Saiba mais sobre IA responsável seguindo este [Percurso de aprendizagem](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![A abordagem da Microsoft para IA responsável](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Clique na imagem acima para assistir ao vídeo: A abordagem da Microsoft para IA responsável

## Imparcialidade

Os sistemas de IA devem tratar todas as pessoas com imparcialidade e evitar afetar grupos semelhantes de maneiras diferentes. Por exemplo, quando os sistemas de IA dão orientações sobre tratamentos médicos, solicitações de empréstimo ou emprego, devem fazer as mesmas recomendações a todas as pessoas com sintomas, condições financeiras ou qualificações profissionais semelhantes. Todos nós carregamos vieses herdados que afetam nossas decisões e ações. Esses vieses podem estar presentes nos dados que usamos para treinar sistemas de IA. Às vezes, essa manipulação pode ocorrer sem intenção. Muitas vezes, é difícil perceber conscientemente quando estamos introduzindo um viés nos dados. 

**“A falta de imparcialidade”** abrange impactos negativos, ou “danos”, para um grupo de pessoas, como aqueles definidos por raça, gênero, idade ou condição de deficiência. Os principais danos relacionados à falta de imparcialidade podem ser classificados como: 

- **Alocação**, quando, por exemplo, um gênero ou grupo étnico é favorecido em relação a outro.
- **Qualidade do serviço**. Se você treinar os dados para um cenário específico, mas a realidade for muito mais complexa, o serviço terá um desempenho insatisfatório. Por exemplo, um dispensador de sabonete líquido que aparentemente não conseguia detectar pessoas de pele escura. [Referência](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Difamação**. Criticar e rotular algo ou alguém de forma injusta. Por exemplo, uma tecnologia de rotulagem de imagens notoriamente classificou incorretamente imagens de pessoas de pele escura como gorilas.
- **Representação excessiva ou insuficiente**. A ideia é que um determinado grupo não seja visto em uma certa profissão, e todo serviço ou função que continue promovendo isso contribui para causar danos.
- **Estereótipos**. Associar um determinado grupo a atributos predefinidos. Por exemplo, um sistema de tradução entre inglês e turco pode apresentar imprecisões devido a palavras com associações estereotipadas de gênero.

![tradução para o turco](../../../../translated_images/pt-BR/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> tradução para o turco

![tradução de volta para o inglês](../../../../translated_images/pt-BR/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> tradução de volta para o inglês

Ao projetar e testar sistemas de IA, precisamos garantir que a IA seja imparcial e não seja programada para tomar decisões tendenciosas ou discriminatórias, algo que também é proibido para os seres humanos. Garantir a imparcialidade na IA e no aprendizado de máquina continua sendo um desafio sociotécnico complexo. 

### Confiabilidade e segurança

Para gerar confiança, os sistemas de IA precisam ser confiáveis, seguros e consistentes em condições normais e inesperadas. É importante saber como os sistemas de IA se comportarão em diversas situações, especialmente em casos atípicos. Ao criar soluções de IA, é preciso dar bastante atenção a como lidar com uma ampla variedade de circunstâncias que elas poderão encontrar. Por exemplo, um carro autônomo precisa priorizar a segurança das pessoas. Por isso, a IA que controla o carro precisa considerar todos os cenários possíveis que ele pode encontrar, como dirigir à noite, enfrentar tempestades ou nevascas, crianças atravessando a rua, animais de estimação, obras na estrada etc. A capacidade de um sistema de IA de lidar de forma confiável e segura com uma ampla gama de condições reflete o nível de antecipação considerado pelo cientista de dados ou desenvolvedor de IA durante a concepção ou os testes do sistema.  

> [🎥 Clique aqui para assistir ao vídeo: Confiabilidade e segurança em IA](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inclusão

Os sistemas de IA devem ser projetados para envolver e empoderar todas as pessoas. Ao projetar e implementar sistemas de IA, cientistas de dados e desenvolvedores de IA identificam e abordam possíveis barreiras no sistema que poderiam excluir pessoas sem intenção. Por exemplo, há 1 bilhão de pessoas com deficiência no mundo. Com o avanço da IA, elas podem acessar com mais facilidade uma ampla variedade de informações e oportunidades no dia a dia. Ao eliminar essas barreiras, criamos oportunidades para inovar e desenvolver produtos de IA com experiências melhores, que beneficiem todas as pessoas. 

> [🎥 Clique aqui para assistir ao vídeo: Inclusão em IA](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Segurança e privacidade 

Os sistemas de IA devem ser seguros e respeitar a privacidade das pessoas. As pessoas confiam menos em sistemas que colocam sua privacidade, suas informações ou suas vidas em risco. Ao treinar modelos de aprendizado de máquina, dependemos dos dados para produzir os melhores resultados. Ao fazer isso, é preciso considerar a origem e a integridade dos dados. Por exemplo, os dados foram enviados pelos usuários ou estavam disponíveis publicamente? Além disso, ao trabalhar com os dados, é fundamental desenvolver sistemas de IA que protejam informações confidenciais e resistam a ataques. À medida que a IA se torna mais difundida, proteger a privacidade e garantir a segurança de informações pessoais e comerciais importantes fica cada vez mais essencial e complexo. As questões de privacidade e segurança dos dados exigem atenção especial em IA, pois o acesso aos dados é essencial para que os sistemas de IA façam previsões e tomem decisões precisas e bem fundamentadas sobre as pessoas. 

> [🎥 Clique aqui para assistir ao vídeo: Segurança em IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Como setor, fizemos avanços significativos em privacidade e segurança, impulsionados em grande medida por regulamentações como o GDPR (Regulamento Geral sobre a Proteção de Dados). 
- Ainda assim, com os sistemas de IA, precisamos reconhecer a tensão entre a necessidade de mais dados pessoais para tornar os sistemas mais personalizados e eficazes e a privacidade. 
- Assim como aconteceu com o surgimento de computadores conectados à internet, também estamos vendo um grande aumento no número de problemas de segurança relacionados à IA. 
- Ao mesmo tempo, vimos a IA ser usada para melhorar a segurança. Por exemplo, hoje a maioria dos antivírus modernos é baseada em heurísticas de IA. 
- Precisamos garantir que nossos processos de ciência de dados se integrem harmoniosamente às práticas mais recentes de privacidade e segurança. 


### Transparência
Os sistemas de IA devem ser compreensíveis. Uma parte essencial da transparência é explicar o comportamento dos sistemas de IA e de seus componentes. Para melhorar a compreensão dos sistemas de IA, as partes interessadas precisam entender como e por que eles funcionam, para que possam identificar possíveis problemas de desempenho, questões de segurança e privacidade, vieses, práticas excludentes ou resultados não intencionais. Também acreditamos que quem usa sistemas de IA deve ser honesto e transparente sobre quando, por que e como decide implementá-los, bem como sobre as limitações dos sistemas utilizados. Por exemplo, se um banco usa um sistema de IA para apoiar suas decisões de concessão de crédito ao consumidor, é importante analisar os resultados e entender quais dados influenciam as recomendações do sistema. Governos estão começando a regulamentar a IA em diversos setores; por isso, cientistas de dados e organizações precisam explicar se um sistema de IA atende aos requisitos regulatórios, especialmente quando há um resultado indesejável. 

> [🎥 Clique aqui para assistir ao vídeo: Transparência em IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Como os sistemas de IA são tão complexos, é difícil entender como funcionam e interpretar os resultados. 
- Essa falta de compreensão afeta a maneira como esses sistemas são gerenciados, operacionalizados e documentados. 
- Mais importante ainda, essa falta de compreensão afeta as decisões tomadas com base nos resultados produzidos por esses sistemas. 

### Responsabilização 
 
As pessoas que projetam e implementam sistemas de IA devem ser responsabilizadas pela forma como esses sistemas operam. A responsabilização é especialmente crucial no caso de tecnologias de uso sensível, como o reconhecimento facial. Recentemente, a demanda por tecnologia de reconhecimento facial cresceu, especialmente por parte de órgãos de segurança pública que veem o potencial da tecnologia em usos como encontrar crianças desaparecidas. No entanto, essas tecnologias poderiam ser usadas por um governo para colocar em risco as liberdades fundamentais de seus cidadãos, por exemplo, permitindo a vigilância contínua de indivíduos específicos. Portanto, cientistas de dados e organizações precisam ser responsáveis pelo impacto de seus sistemas de IA sobre indivíduos ou a sociedade.

[![Pesquisador líder em IA alerta para a vigilância em massa por meio do reconhecimento facial](../../../../translated_images/pt-BR/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Clique na imagem acima para assistir ao vídeo: Alertas sobre a vigilância em massa por meio do reconhecimento facial 

Em última análise, uma das maiores questões para a nossa geração — a primeira a levar a IA à sociedade — é como garantir que os computadores continuem sendo responsabilizados perante as pessoas e que aqueles que projetam computadores sejam responsabilizados perante todas as outras pessoas.

## Avaliação de impacto 

Antes de treinar um modelo de aprendizado de máquina, é importante realizar uma avaliação de impacto para compreender a finalidade do sistema de IA; qual é o uso pretendido; onde ele será implementado; e quem interagirá com o sistema. Isso ajuda o revisore(s) ou testadores que avaliam o sistema a saber quais fatores devem levar em consideração ao identificar possíveis riscos e consequências esperadas.

Estas são as áreas a serem consideradas durante uma avaliação de impacto:

* **Impacto adverso sobre indivíduos**.  É fundamental estar ciente de quaisquer restrições ou requisitos, usos não compatíveis ou limitações conhecidas que prejudiquem o desempenho do sistema, para garantir que ele não seja usado de uma maneira que possa causar danos às pessoas.
* **Requisitos de dados**.  Compreender como e onde o sistema usará os dados permite que os revisores analisem os requisitos de dados que devem ser considerados (por exemplo, as regulamentações de dados GDPR ou HIPAA). Além disso, avalie se a origem ou a quantidade de dados é suficiente para o treinamento.
* **Resumo do impacto**.  Reúna uma lista de possíveis danos que poderiam surgir do uso do sistema. Ao longo do ciclo de vida do aprendizado de máquina, verifique se os problemas identificados foram mitigados ou resolvidos.
* **Objetivos aplicáveis** para cada um dos seis princípios fundamentais. Avalie se os objetivos de cada princípio foram alcançados e se há lacunas.


## Depuração com IA responsável  

Assim como na depuração de um aplicativo de software, depurar um sistema de IA é um processo necessário para identificar e resolver problemas no sistema. Muitos fatores podem fazer com que um modelo não tenha o desempenho esperado ou não opere de forma responsável. A maioria das métricas tradicionais de desempenho de modelos consiste em agregações quantitativas de seu desempenho, que não são suficientes para analisar como um modelo viola os princípios de IA responsável. Além disso, um modelo de aprendizado de máquina é uma caixa-preta, o que dificulta entender o que determina seus resultados ou explicar por que ele comete um erro. Mais adiante neste curso, aprenderemos a usar o painel de IA responsável para ajudar a depurar sistemas de IA. O painel oferece uma ferramenta abrangente para que cientistas de dados e desenvolvedores de IA realizem:

* **Análise de erros**.  Identificar a distribuição dos erros do modelo que podem afetar a imparcialidade ou a confiabilidade do sistema.
* **Visão geral do modelo**. Descobrir onde há disparidades no desempenho do modelo entre diferentes grupos de dados.
* **Análise de dados**.  Compreender a distribuição dos dados e identificar possíveis vieses que possam levar a problemas de imparcialidade, inclusão e confiabilidade.
* **Interpretabilidade do modelo**. Compreender o que afeta ou influencia as previsões do modelo. Isso ajuda a explicar o comportamento do modelo, o que é importante para a transparência e a responsabilização.


## 🚀 Desafio 
 
Para evitar que danos sejam causados desde o início, devemos: 

- reunir pessoas com diferentes origens e perspectivas nas equipes que trabalham nos sistemas 
- investir em conjuntos de dados que reflitam a diversidade da nossa sociedade 
- desenvolver métodos melhores ao longo de todo o ciclo de vida do aprendizado de máquina para detectar e corrigir casos de IA irresponsável quando ocorrerem 

Pense em situações da vida real em que a falta de confiabilidade de um modelo fica evidente durante sua criação e seu uso. O que mais devemos considerar? 

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Revisão e estudo individual 
 
Nesta lição, você aprendeu alguns conceitos básicos de imparcialidade e falta de imparcialidade no aprendizado de máquina.  
 
Assista a este workshop para se aprofundar nos temas: 

- Em busca de uma IA responsável: transformando princípios em prática, por Besmira Nushi, Mehrnoosh Sameki e Amit Sharma

[![Caixa de ferramentas de IA responsável: uma estrutura de código aberto para desenvolver IA responsável](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Clique na imagem acima para assistir a um vídeo: Caixa de ferramentas de IA responsável: uma estrutura de código aberto para desenvolver IA responsável, por Besmira Nushi, Mehrnoosh Sameki e Amit Sharma

Leia também: 

- Central de recursos de IA responsável da Microsoft: [Recursos de IA responsável – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupo de pesquisa FATE da Microsoft: [FATE: Justiça, responsabilidade, transparência e ética em IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Repositório do Responsible AI Toolbox no GitHub](https://github.com/microsoft/responsible-ai-toolbox)

Leia sobre as ferramentas do Azure Machine Learning para garantir a equidade:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Tarefa

[Explore o RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->