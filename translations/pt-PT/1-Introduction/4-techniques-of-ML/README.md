# Técnicas de aprendizagem automática

O processo de criação, utilização e manutenção de modelos de aprendizagem automática e dos dados que estes utilizam é muito diferente de muitos outros fluxos de trabalho de desenvolvimento. Nesta lição, vamos desmistificar o processo e apresentar as principais técnicas que precisa de conhecer. Vai:

- Compreender, a um nível geral, os processos que sustentam a aprendizagem automática.
- Explorar conceitos básicos como «modelos», «previsões» e «dados de treino».

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Aprendizagem automática para principiantes — Técnicas de aprendizagem automática](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Clique na imagem acima para ver um breve vídeo sobre esta lição.

## Introdução

Em termos gerais, o processo de criação de modelos de aprendizagem automática (ML) é composto por várias etapas:

1. **Decidir qual é a pergunta**. A maioria dos processos de ML começa com uma pergunta que não pode ser respondida por um simples programa condicional ou por um motor baseado em regras. Estas perguntas giram muitas vezes em torno de previsões baseadas num conjunto de dados.
2. **Recolher e preparar os dados**. Para poder responder à sua pergunta, precisa de dados. A qualidade e, por vezes, a quantidade dos seus dados determinará até que ponto consegue responder à pergunta inicial. A visualização dos dados é um aspeto importante desta fase. Esta fase também inclui a divisão dos dados num conjunto de treino e num conjunto de teste para criar um modelo.
3. **Escolher um método de treino**. Consoante a sua pergunta e a natureza dos seus dados, terá de escolher como pretende treinar um modelo para que represente melhor os seus dados e faça previsões precisas com base neles. Esta é a parte do processo de ML que exige conhecimentos especializados e, muitas vezes, bastante experimentação.
4. **Treinar o modelo**. Com os seus dados de treino, utilizará vários algoritmos para treinar um modelo a reconhecer padrões nos dados. O modelo poderá recorrer a pesos internos que podem ser ajustados para dar prioridade a determinadas partes dos dados em detrimento de outras, criando assim um modelo melhor.
5. **Avaliar o modelo**. Utiliza dados que o modelo nunca viu (os seus dados de teste) do conjunto que recolheu para verificar o desempenho do modelo.
6. **Ajustar os parâmetros**. Com base no desempenho do seu modelo, pode repetir o processo utilizando diferentes parâmetros ou variáveis que controlam o comportamento dos algoritmos usados para treinar o modelo.
7. **Fazer previsões**. Utilize novas entradas para testar a precisão do seu modelo.

## Que pergunta fazer

Os computadores são particularmente bons a descobrir padrões ocultos nos dados. Esta capacidade é muito útil para investigadores que têm perguntas sobre uma determinada área às quais não é fácil responder criando um motor de regras condicionais. Por exemplo, perante uma tarefa atuarial, um cientista de dados poderá criar regras artesanais sobre a mortalidade de fumadores em comparação com não fumadores.

No entanto, quando se incluem muitas outras variáveis na equação, um modelo de ML poderá ser mais eficiente a prever as taxas de mortalidade futuras com base no historial de saúde. Um exemplo mais animador seria fazer previsões meteorológicas para o mês de abril num determinado local, com base em dados que incluem a latitude, a longitude, as alterações climáticas, a proximidade do oceano, os padrões da corrente de jato, entre outros.

✅ Esta [apresentação](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) sobre modelos meteorológicos oferece uma perspetiva histórica da utilização de ML na análise meteorológica.  

## Tarefas preparatórias

Antes de começar a criar o seu modelo, há várias tarefas que precisa de concluir. Para testar a sua pergunta e formular uma hipótese com base nas previsões de um modelo, terá de identificar e configurar vários elementos.

### Dados

Para poder responder à sua pergunta com algum grau de certeza, precisa de uma quantidade suficiente de dados do tipo certo. Nesta fase, há duas coisas a fazer:

- **Recolher dados**. Tendo em conta a lição anterior sobre equidade na análise de dados, recolha os seus dados com cuidado. Tenha em atenção as fontes desses dados, quaisquer enviesamentos inerentes que possam ter e documente a sua origem.
- **Preparar os dados**. O processo de preparação dos dados inclui várias etapas. Poderá ter de reunir dados e normalizá-los se forem provenientes de fontes diversas. Pode melhorar a qualidade e a quantidade dos dados através de vários métodos, como converter cadeias de caracteres em números (como fazemos em [Agrupamento](../../5-Clustering/1-Visualize/README.md)). Poderá também gerar novos dados com base nos dados originais, (como fazemos em [Classificação](../../4-Classification/1-Introduction/README.md)). Pode limpar e editar os dados (como faremos antes da lição sobre a [Aplicação Web](../../3-Web-App/README.md) lição). Por fim, também poderá ter de os aleatorizar e baralhar, consoante as técnicas de treino utilizadas.

✅ Depois de recolher e processar os dados, reserve um momento para verificar se a sua estrutura lhe permitirá abordar a pergunta pretendida. É possível que os dados não sejam adequados à tarefa em questão, como descobrimos nas nossas lições de [Agrupamento](../../5-Clustering/1-Visualize/README.md) .!

### Características e alvo

Uma [característica](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) é uma propriedade mensurável dos seus dados. Em muitos conjuntos de dados, é representada por um cabeçalho de coluna, como «data», «tamanho» ou «cor». A variável de característica, normalmente representada por `X` no código, corresponde à variável de entrada que será utilizada para treinar um modelo.

Um alvo é aquilo que está a tentar prever. O alvo, normalmente representado por `y` no código, corresponde à resposta à pergunta que pretende fazer aos seus dados: em dezembro, que **cor** terão as abóboras mais baratas? Em São Francisco, que bairros terão os melhores preços de imóveis **preços**? Por vezes, também se chama atributo de etiqueta ao alvo.

### Selecionar a variável de característica

🎓 **Seleção e extração de características** Como sabe que variável escolher ao criar um modelo? Provavelmente, terá de passar por um processo de seleção ou extração de características para escolher as variáveis certas e obter o modelo com melhor desempenho. No entanto, não são a mesma coisa: «A extração de características cria novas características a partir de funções das características originais, enquanto a seleção de características devolve um subconjunto das características.» ([fonte](https://wikipedia.org/wiki/Feature_selection))

### Visualizar os seus dados

Um aspeto importante do conjunto de ferramentas de um cientista de dados é a capacidade de visualizar dados com várias bibliotecas excelentes, como Seaborn ou MatPlotLib. Representar visualmente os seus dados poderá permitir-lhe descobrir correlações ocultas de que pode tirar partido. As visualizações também poderão ajudá-lo a descobrir enviesamentos ou dados desequilibrados (como descobrimos em [Classificação](../../4-Classification/2-Classifiers-1/README.md)).

### Dividir o conjunto de dados

Antes do treino, terá de dividir o conjunto de dados em duas ou mais partes de dimensões diferentes que continuem a representar bem os dados.

- **Treino**. Esta parte do conjunto de dados é utilizada para treinar o modelo. Este conjunto constitui a maioria do conjunto de dados original.
- **Teste**. Um conjunto de dados de teste é um grupo independente de dados, muitas vezes recolhido a partir dos dados originais, que utiliza para confirmar o desempenho do modelo criado.
- **Validação**. Um conjunto de validação é um grupo independente mais pequeno de exemplos que utiliza para ajustar os hiperparâmetros ou a arquitetura do modelo e melhorar o seu desempenho. Consoante a dimensão dos seus dados e a pergunta que está a fazer, poderá não precisar de criar este terceiro conjunto (como referimos em [Previsão de séries temporais](../../7-TimeSeries/1-Introduction/README.md)).

## Criar um modelo

Com os seus dados de treino, o seu objetivo é criar um modelo, ou uma representação estatística dos seus dados, utilizando vários algoritmos para o **treinar** . O treino de um modelo expõe-no aos dados e permite-lhe formular pressupostos sobre os padrões que deteta, valida e aceita ou rejeita.

### Decidir qual o método de treino

Consoante a sua pergunta e a natureza dos seus dados, escolherá um método para o treinar. Ao percorrer a documentação do [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) — que utilizamos neste curso — poderá explorar muitas formas de treinar um modelo. Consoante a sua experiência, poderá ter de experimentar vários métodos diferentes para criar o melhor modelo. É provável que passe por um processo em que os cientistas de dados avaliam o desempenho de um modelo fornecendo-lhe dados que este não conhece, verificando a precisão, os enviesamentos e outros problemas que prejudicam a qualidade, e selecionando o método de treino mais adequado à tarefa em questão.

### Treinar um modelo

Com os seus dados de treino, está pronto para os «ajustar» e criar um modelo. Em muitas bibliotecas de ML, encontrará o código «model.fit»; é nesta altura que fornece a variável de característica como uma matriz de valores (normalmente «X») e uma variável-alvo (normalmente «y»).

### Avaliar o modelo

Quando o processo de treino estiver concluído (poderá ser necessário realizar muitas iterações, ou «épocas», para treinar um modelo de grandes dimensões), poderá avaliar a qualidade do modelo utilizando dados de teste para medir o seu desempenho. Estes dados são um subconjunto dos dados originais que o modelo ainda não analisou. Pode apresentar uma tabela de métricas sobre a qualidade do modelo.

🎓 **Ajuste do modelo**

No contexto da aprendizagem automática, o ajuste do modelo refere-se à precisão da função subjacente do modelo quando este tenta analisar dados que não conhece.

🎓 **Subajustamento** e **sobreajustamento** são problemas comuns que prejudicam a qualidade do modelo, pois este ajusta-se de forma insuficiente ou excessiva. Isto faz com que o modelo produza previsões demasiado próximas ou demasiado afastadas dos seus dados de treino. Um modelo sobreajustado prevê os dados de treino demasiado bem porque aprendeu demasiado bem os detalhes e o ruído dos dados. Um modelo subajustado não é preciso, pois não consegue analisar com precisão nem os dados de treino nem os dados que ainda não «viu».

![modelo sobreajustado](../../../../translated_images/pt-PT/overfitting.1c132d92bfd93cb6.webp)
> Infografia de [Jen Looper](https://twitter.com/jenlooper)

## Ajustar os parâmetros

Quando o treino inicial estiver concluído, observe a qualidade do modelo e considere melhorá-lo ajustando os seus «hiperparâmetros». Saiba mais sobre o processo [na documentação](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Previsão

É neste momento que pode utilizar dados completamente novos para testar a precisão do seu modelo. Num contexto de ML «aplicado», em que está a criar recursos Web para utilizar o modelo em produção, este processo poderá envolver a recolha de dados fornecidos pelo utilizador (por exemplo, o acionamento de um botão) para definir uma variável e enviá-la para o modelo para inferência ou avaliação.

Nestas lições, irá descobrir como utilizar estas etapas para preparar, criar, testar, avaliar e fazer previsões — todas as tarefas de um cientista de dados e muito mais — à medida que avança no seu percurso para se tornar engenheiro de ML «full stack».

---

## 🚀 Desafio

Desenhe um fluxograma que represente as etapas seguidas por um profissional de ML. Em que ponto do processo se encontra neste momento? Onde prevê que terá dificuldades? O que lhe parece fácil?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Revisão e estudo autónomo

Pesquise na Internet entrevistas com cientistas de dados que falem sobre o seu trabalho diário. Aqui está [uma](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Trabalho

[Entreviste um cientista de dados](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->