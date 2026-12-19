# Criar soluções de aprendizagem automática com IA responsável
 
![Resumo da IA responsável na aprendizagem automática numa sketchnote](../../../../translated_images/pt-PT/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote de [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Questionário antes da aula](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introdução

Neste currículo, vai começar a descobrir como a aprendizagem automática pode afetar — e afeta — o nosso quotidiano. Mesmo agora, os sistemas e os modelos estão envolvidos em tarefas de tomada de decisão diárias, como diagnósticos de saúde, aprovação de empréstimos ou deteção de fraude. Por isso, é importante que estes modelos funcionem bem para produzir resultados fiáveis. Tal como qualquer aplicação de software, os sistemas de IA podem não corresponder às expectativas ou produzir resultados indesejáveis. É por isso essencial compreender e explicar o comportamento de um modelo de IA. 

Imagine o que pode acontecer quando os dados utilizados para criar estes modelos não incluem determinados grupos demográficos, como os definidos por raça, género, opinião política ou religião, ou os representam de forma desproporcionada. E se os resultados do modelo forem interpretados de forma a favorecer determinado grupo demográfico? Quais são as consequências para a aplicação? Além disso, o que acontece quando o modelo produz um resultado adverso e prejudica as pessoas? Quem é responsável pelo comportamento dos sistemas de IA? Estas são algumas das questões que vamos explorar neste currículo. 

Nesta lição, vai: 

- Compreender melhor a importância da equidade na aprendizagem automática e os danos relacionados com a falta de equidade.
- Familiarizar-se com a prática de explorar valores atípicos e cenários invulgares para garantir a fiabilidade e a segurança
- Compreender a necessidade de capacitar todas as pessoas através da conceção de sistemas inclusivos
- Explorar a importância vital de proteger a privacidade e a segurança dos dados e das pessoas
- Perceber a importância de adotar uma abordagem de caixa de vidro para explicar o comportamento dos modelos de IA
- Ter presente que a responsabilização é essencial para criar confiança nos sistemas de IA

## Pré-requisito

Como pré-requisito, faça o percurso de aprendizagem «Princípios de IA responsável» e veja o vídeo abaixo sobre o tema:

Saiba mais sobre IA responsável seguindo este [Percurso de aprendizagem](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![A abordagem da Microsoft à IA responsável](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Clique na imagem acima para ver um vídeo: A abordagem da Microsoft à IA responsável

## Equidade

Os sistemas de IA devem tratar todas as pessoas de forma justa e evitar afetar grupos de pessoas semelhantes de maneiras diferentes. Por exemplo, quando os sistemas de IA dão orientações sobre tratamentos médicos, pedidos de empréstimo ou emprego, devem fazer as mesmas recomendações a todas as pessoas com sintomas, situações financeiras ou qualificações profissionais semelhantes. Todos nós, enquanto seres humanos, trazemos connosco preconceitos herdados que afetam as nossas decisões e ações. Estes preconceitos podem estar presentes nos dados que utilizamos para treinar os sistemas de IA. Por vezes, essa manipulação pode ocorrer sem intenção. Muitas vezes, é difícil perceber conscientemente quando estamos a introduzir enviesamento nos dados. 

**“A falta de equidade”** abrange impactos negativos, ou «danos», para um grupo de pessoas, como os definidos em termos de raça, género, idade ou deficiência. Os principais danos relacionados com a equidade podem ser classificados como: 

- **Atribuição**, por exemplo, quando um género ou grupo étnico é favorecido em relação a outro.
- **Qualidade do serviço**. Se treinar os dados para um cenário específico, mas a realidade for muito mais complexa, o serviço terá um desempenho fraco. Por exemplo, um doseador de sabonete líquido que aparentemente não conseguia detetar pessoas com pele escura. [Referência](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Difamação**. Criticar e rotular algo ou alguém de forma injusta. Por exemplo, uma tecnologia de identificação de imagens ficou infamemente conhecida por classificar erradamente imagens de pessoas de pele escura como gorilas.
- **Representação excessiva ou insuficiente**. A ideia é que determinado grupo não seja visto numa certa profissão, e qualquer serviço ou funcionalidade que continue a promover essa situação contribui para causar danos.
- **Estereotipagem**. Associar um determinado grupo a atributos predefinidos. Por exemplo, um sistema de tradução entre inglês e turco pode conter imprecisões devido a palavras com associações estereotipadas a género.

![tradução para turco](../../../../translated_images/pt-PT/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> tradução para turco

![tradução de volta para inglês](../../../../translated_images/pt-PT/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> tradução de volta para inglês

Ao conceber e testar sistemas de IA, temos de garantir que a IA é equitativa e não está programada para tomar decisões enviesadas ou discriminatórias, decisões que também são proibidas aos seres humanos. Garantir a equidade na IA e na aprendizagem automática continua a ser um desafio sociotécnico complexo. 

### Fiabilidade e segurança

Para gerar confiança, os sistemas de IA têm de ser fiáveis, seguros e consistentes em condições normais e inesperadas. É importante saber como os sistemas de IA se comportarão em diversas situações, sobretudo quando estas forem invulgares. Ao criar soluções de IA, é necessário dedicar uma atenção considerável à forma de lidar com uma grande variedade de circunstâncias que estas soluções poderão encontrar. Por exemplo, um automóvel autónomo tem de colocar a segurança das pessoas em primeiro lugar. Por conseguinte, a IA que controla o automóvel tem de considerar todos os cenários possíveis que este poderá encontrar, como a noite, trovoadas ou nevões, crianças a atravessar a rua, animais de estimação, obras na estrada, etc. A capacidade de um sistema de IA lidar com fiabilidade e segurança com uma ampla variedade de condições reflete o nível de antecipação considerado pelo cientista de dados ou programador de IA durante a conceção ou os testes do sistema.  

> [🎥 Clique aqui para ver um vídeo: Fiabilidade e segurança na IA](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inclusividade

Os sistemas de IA devem ser concebidos para envolver e capacitar todas as pessoas. Ao conceber e implementar sistemas de IA, os cientistas de dados e os programadores de IA identificam e eliminam potenciais barreiras no sistema que poderiam excluir pessoas inadvertidamente. Por exemplo, há mil milhões de pessoas com deficiência em todo o mundo. Com o avanço da IA, estas pessoas podem aceder mais facilmente a uma ampla variedade de informações e oportunidades no seu quotidiano. Ao eliminar as barreiras, criam-se oportunidades para inovar e desenvolver produtos de IA com experiências melhores, que beneficiem todas as pessoas. 

> [🎥 Clique aqui para ver um vídeo: Inclusividade na IA](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Segurança e privacidade 

Os sistemas de IA devem ser seguros e respeitar a privacidade das pessoas. As pessoas confiam menos nos sistemas que colocam em risco a sua privacidade, informações ou vida. Ao treinar modelos de aprendizagem automática, dependemos dos dados para obter os melhores resultados. Para isso, é necessário ter em conta a origem e a integridade dos dados. Por exemplo, foram os dados enviados pelos utilizadores ou estavam disponíveis publicamente? Além disso, ao trabalhar com os dados, é fundamental desenvolver sistemas de IA capazes de proteger informações confidenciais e resistir a ataques. À medida que a IA se torna mais comum, a proteção da privacidade e a segurança de informações pessoais e empresariais importantes tornam-se mais críticas e complexas. As questões de privacidade e segurança dos dados exigem uma atenção particularmente cuidada no caso da IA, porque o acesso aos dados é essencial para que os sistemas de IA façam previsões e tomem decisões precisas e informadas sobre as pessoas. 

> [🎥 Clique aqui para ver um vídeo: Segurança na IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Enquanto setor, fizemos avanços significativos em matéria de privacidade e segurança, em grande parte impulsionados por regulamentos como o RGPD (Regulamento Geral sobre a Proteção de Dados). 
- No entanto, com os sistemas de IA, temos de reconhecer a tensão entre a necessidade de mais dados pessoais para tornar os sistemas mais personalizados e eficazes e a privacidade. 
- Tal como aconteceu com o aparecimento dos computadores ligados à Internet, também estamos a assistir a um enorme aumento dos problemas de segurança relacionados com a IA. 
- Ao mesmo tempo, temos visto a IA ser utilizada para melhorar a segurança. Por exemplo, atualmente, a maioria dos antivírus modernos utiliza heurísticas baseadas em IA. 
- Temos de garantir que os nossos processos de ciência de dados se articulam harmoniosamente com as práticas mais recentes de privacidade e segurança. 


### Transparência
Os sistemas de IA devem ser compreensíveis. Uma parte essencial da transparência consiste em explicar o comportamento dos sistemas de IA e dos seus componentes. Melhorar a compreensão dos sistemas de IA exige que as partes interessadas percebam como e por que motivo funcionam, para poderem identificar potenciais problemas de desempenho, questões de segurança e privacidade, enviesamentos, práticas de exclusão ou resultados não intencionais. Acreditamos também que quem utiliza sistemas de IA deve ser honesto e transparente quanto ao momento, aos motivos e à forma como decide implementá-los, bem como quanto às limitações dos sistemas utilizados. Por exemplo, se um banco utilizar um sistema de IA para apoiar as decisões relativas à concessão de crédito aos seus clientes, é importante analisar os resultados e compreender que dados influenciam as recomendações do sistema. Os governos estão a começar a regulamentar a IA em vários setores, pelo que os cientistas de dados e as organizações têm de explicar se um sistema de IA cumpre os requisitos regulamentares, sobretudo quando ocorre um resultado indesejável. 

> [🎥 Clique aqui para ver um vídeo: Transparência na IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Como os sistemas de IA são tão complexos, é difícil compreender o seu funcionamento e interpretar os resultados. 
- Esta falta de compreensão afeta a forma como estes sistemas são geridos, operacionalizados e documentados. 
- Mais importante ainda, esta falta de compreensão afeta as decisões tomadas com base nos resultados produzidos por estes sistemas. 

### Responsabilização 
 
As pessoas que concebem e implementam sistemas de IA têm de ser responsáveis pelo funcionamento dos seus sistemas. A responsabilização é particularmente crucial no caso de tecnologias de utilização sensível, como o reconhecimento facial. Recentemente, tem havido uma procura crescente de tecnologia de reconhecimento facial, sobretudo por parte das forças da lei, que veem potencial na sua utilização para encontrar crianças desaparecidas. No entanto, os governos poderiam utilizar estas tecnologias para pôr em risco as liberdades fundamentais dos seus cidadãos, por exemplo, permitindo a vigilância contínua de pessoas específicas. Por isso, os cientistas de dados e as organizações têm de ser responsáveis pelo impacto dos seus sistemas de IA nas pessoas ou na sociedade.

[![Investigador de IA de referência alerta para a vigilância em massa através do reconhecimento facial](../../../../translated_images/pt-PT/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Clique na imagem acima para ver um vídeo: Alertas sobre a vigilância em massa através do reconhecimento facial 

Em última análise, uma das maiores questões para a nossa geração — a primeira a introduzir a IA na sociedade — é como garantir que os computadores continuem a prestar contas às pessoas e que quem concebe computadores continue a ser responsável perante todas as outras pessoas.

## Avaliação de impacto 

Antes de treinar um modelo de aprendizagem automática, é importante realizar uma avaliação de impacto para compreender a finalidade do sistema de IA, qual é a utilização prevista, onde será implementado e quem irá interagir com o sistema. Estes aspetos são úteis para o revisor(es) ou os responsáveis pelos testes que avaliam o sistema, para saberem que fatores devem ter em conta ao identificar potenciais riscos e consequências previstas.

As áreas a considerar durante uma avaliação de impacto incluem:

* **Impacto adverso nas pessoas**.  É essencial estar ciente de quaisquer restrições ou requisitos, utilizações não suportadas ou limitações conhecidas que prejudiquem o desempenho do sistema, para garantir que este não é utilizado de uma forma que possa causar danos às pessoas.
* **Requisitos dos dados**.  Compreender como e onde o sistema utilizará os dados permite aos revisores explorar quaisquer requisitos de dados que devam ter em conta (por exemplo, os regulamentos de dados do RGPD ou da HIPAA). Além disso, examine se a origem ou a quantidade de dados é suficiente para o treino.
* **Resumo do impacto**.  Reúna uma lista de potenciais danos que possam resultar da utilização do sistema. Ao longo do ciclo de vida da aprendizagem automática, verifique se os problemas identificados são mitigados ou resolvidos.
* **Objetivos aplicáveis** a cada um dos seis princípios fundamentais. Avalie se os objetivos de cada princípio são cumpridos e se existem lacunas.


## Depuração com IA responsável  

Tal como na depuração de uma aplicação de software, a depuração de um sistema de IA é um processo necessário para identificar e resolver problemas no sistema. Há muitos fatores que podem fazer com que um modelo não tenha o desempenho esperado ou não funcione de forma responsável. A maioria das métricas tradicionais de desempenho dos modelos são agregações quantitativas do desempenho, insuficientes para analisar de que forma um modelo viola os princípios da IA responsável. Além disso, um modelo de aprendizagem automática é uma caixa negra, o que dificulta a compreensão do que determina os seus resultados ou a explicação dos seus erros. Mais adiante neste curso, vamos aprender a utilizar o dashboard de IA responsável para ajudar a depurar sistemas de IA. O dashboard disponibiliza uma ferramenta abrangente que permite aos cientistas de dados e aos programadores de IA realizar:

* **Análise de erros**.  Identificar a distribuição dos erros do modelo que pode afetar a equidade ou a fiabilidade do sistema.
* **Visão geral do modelo**. Descobrir em que áreas existem disparidades no desempenho do modelo entre grupos de dados.
* **Análise de dados**.  Compreender a distribuição dos dados e identificar potenciais enviesamentos nos dados que possam originar problemas de equidade, inclusividade e fiabilidade.
* **Interpretabilidade do modelo**. Compreender o que afeta ou influencia as previsões do modelo. Isto ajuda a explicar o comportamento do modelo, o que é importante para a transparência e a responsabilização.


## 🚀 Desafio 
 
Para evitar que os danos ocorram desde o início, devemos: 

- reunir pessoas com diversos percursos e perspetivas para trabalhar nos sistemas 
- investir em conjuntos de dados que reflitam a diversidade da nossa sociedade 
- desenvolver melhores métodos ao longo do ciclo de vida da aprendizagem automática para detetar e corrigir a IA irresponsável quando esta ocorre 

Pense em situações da vida real em que a falta de fiabilidade de um modelo é evidente durante a sua criação e utilização. Que mais devemos considerar? 

## [Questionário após a aula](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Revisão e estudo autónomo 
 
Nesta lição, aprendeu alguns conceitos básicos de equidade e falta de equidade na aprendizagem automática.  
 
Veja este workshop para aprofundar os temas: 

- Em busca de uma IA responsável: passar dos princípios à prática, por Besmira Nushi, Mehrnoosh Sameki e Amit Sharma

[![Caixa de ferramentas de IA responsável: uma framework de código aberto para criar IA responsável](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Clique na imagem acima para ver um vídeo: RAI Toolbox: uma framework de código aberto para criar IA responsável, por Besmira Nushi, Mehrnoosh Sameki e Amit Sharma

Leia também: 

- Centro de recursos de IA responsável da Microsoft: [Recursos de IA responsável – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupo de investigação FATE da Microsoft: [FATE: Equidade, responsabilização, transparência e ética na IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Repositório GitHub da RAI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Leia sobre as ferramentas do Azure Machine Learning para garantir a equidade:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Atividade

[Explore a RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->