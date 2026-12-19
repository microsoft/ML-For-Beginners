# Criar um modelo de regressão com Scikit-learn: preparar e visualizar dados

![Infografia sobre visualização de dados](../../../../translated_images/pt-PT/data-visualization.54e56dded7c1a804.webp)

Infografia de [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Esta lição está disponível em R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Introdução

Agora que tem as ferramentas necessárias para começar a criar modelos de aprendizagem automática com Scikit-learn, está pronto para começar a fazer perguntas aos seus dados. Ao trabalhar com dados e aplicar soluções de aprendizagem automática, é muito importante saber fazer as perguntas certas para desbloquear devidamente o potencial do seu conjunto de dados.

Nesta lição, vai aprender:

- Como preparar os dados para criar modelos.
- Como utilizar Matplotlib para visualizar dados.
- Como utilizar Seaborn para criar visualizações de dados mais expressivas.

## Fazer as perguntas certas aos seus dados

A pergunta à qual precisa de obter resposta determinará o tipo de algoritmos de aprendizagem automática que irá utilizar. E a qualidade da resposta que obtiver dependerá em grande medida da natureza dos seus dados.

Observe os [dados](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) disponibilizados para esta lição. Pode abrir este ficheiro .csv no VS Code. Uma rápida leitura mostra logo que existem células vazias e uma mistura de cadeias de caracteres e dados numéricos. Existe também uma coluna estranha chamada 'Package', que contém uma mistura de valores como 'sacks', 'bins' e outros. Na verdade, os dados estão um pouco desorganizados.

[![Aprendizagem automática para principiantes - Como analisar e limpar um conjunto de dados](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Clique na imagem acima para ver um vídeo breve sobre a preparação dos dados para esta lição.

Na verdade, não é muito comum receber um conjunto de dados totalmente pronto a utilizar na criação de um modelo de aprendizagem automática. Nesta lição, vai aprender a preparar um conjunto de dados em bruto com bibliotecas Python padrão. Também vai aprender várias técnicas para visualizar os dados.

## Estudo de caso: «o mercado das abóboras»

Nesta pasta, encontrará um ficheiro .csv na pasta de raiz `data` chamado [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) que inclui 1757 linhas de dados sobre o mercado das abóboras, agrupadas por cidade. Estes são dados em bruto extraídos dos [Relatórios padrão dos mercados terminais de culturas especializadas](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) distribuídos pelo Departamento de Agricultura dos Estados Unidos.

### Preparar os dados

Estes dados são de domínio público. Podem ser descarregados em vários ficheiros separados, um por cidade, a partir do site do USDA. Para evitar ter demasiados ficheiros separados, concatenámos todos os dados das cidades numa única folha de cálculo, pelo que já _preparámos_ um pouco os dados. De seguida, vamos analisá-los mais atentamente.

### Os dados das abóboras: primeiras conclusões

O que nota nestes dados? Já viu que existe uma mistura de cadeias de caracteres, números, células vazias e valores estranhos que precisa de interpretar.

Que pergunta pode fazer a estes dados utilizando uma técnica de regressão? Que tal «Prever o preço de uma abóbora à venda num determinado mês»? Ao voltar a analisar os dados, verá que tem de fazer algumas alterações para criar a estrutura de dados necessária para esta tarefa.
## Exercício - analisar os dados das abóboras

Vamos utilizar [Pandas](https://pandas.pydata.org/), (o nome significa `Python Data Analysis`) uma ferramenta muito útil para estruturar, analisar e preparar estes dados das abóboras.

### Primeiro, verifique se há datas em falta

Primeiro, terá de tomar medidas para verificar se há datas em falta:

1. Converta as datas para o formato de mês (estas são datas dos EUA, por isso o formato é `MM/DD/YYYY`).
2. Extraia o mês para uma nova coluna.

Abra o ficheiro _notebook.ipynb_ no Visual Studio Code e importe a folha de cálculo para um novo dataframe Pandas.

1. Utilize a `head()` função para ver as primeiras cinco linhas.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Que função utilizaria para ver as últimas cinco linhas?

1. Verifique se há dados em falta no dataframe atual:

    ```python
    pumpkins.isnull().sum()
    ```

    Há dados em falta, mas talvez isso não seja relevante para a tarefa em questão.

1. Para facilitar o trabalho com o dataframe, selecione apenas as colunas necessárias, utilizando a `loc` função que extrai do dataframe original um grupo de linhas (passado como primeiro parâmetro) e colunas (passado como segundo parâmetro). A expressão `:` no exemplo abaixo significa «todas as linhas».

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Segundo, determine o preço médio das abóboras

Pense em como determinar o preço médio de uma abóbora num determinado mês. Que colunas escolheria para esta tarefa? Sugestão: vai precisar de 3 colunas.

Solução: calcule a média das colunas `Low Price` e `High Price` para preencher a nova coluna Price e converta a coluna Date para apresentar apenas o mês. Felizmente, segundo a verificação acima, não há dados em falta nas datas nem nos preços.

1. Para calcular a média, adicione o seguinte código:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Se quiser, imprima quaisquer dados que pretenda verificar utilizando `print(month)`.

2. Agora, copie os dados convertidos para um dataframe Pandas novo:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Ao imprimir o dataframe, verá um conjunto de dados limpo e organizado no qual poderá criar o novo modelo de regressão.

### Mas espere! Há aqui algo estranho

Se observar a coluna `Package` , verá que as abóboras são vendidas em muitos formatos diferentes. Algumas são vendidas em medidas de '1 1/9 bushels', outras em medidas de '1/2 bushels'; algumas são vendidas à unidade, outras à libra e outras ainda em grandes caixas com larguras variadas.

> Parece ser muito difícil pesar as abóboras de forma consistente

Ao analisar os dados originais, é curioso que tudo o que tem `Unit of Sale` igual a 'EACH' ou 'PER BIN' também tenha o tipo `Package` por polegada, por caixa ou «cada». Parece ser muito difícil pesar as abóboras de forma consistente, por isso vamos filtrá-las, selecionando apenas as que têm a cadeia de caracteres «bushel» na coluna `Package` .

1. Adicione um filtro no início do ficheiro, por baixo da importação inicial do .csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Se imprimir os dados agora, verá que está a obter apenas cerca de 415 linhas de dados com abóboras vendidas por bushel.

### Mas espere! Ainda falta mais uma coisa

Reparou que a quantidade em bushels varia de linha para linha? Tem de normalizar os preços para os apresentar por bushel, por isso faça alguns cálculos para os uniformizar.

1. Adicione estas linhas depois do bloco que cria o dataframe new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ De acordo com [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), o peso de um bushel depende do tipo de produto, pois trata-se de uma medida de volume. «Um bushel de tomates, por exemplo, deverá pesar 56 libras... As folhas e as verduras ocupam mais espaço e pesam menos, por isso um bushel de espinafres pesa apenas 20 libras.» É tudo bastante complicado! Não vamos preocupar-nos em converter bushels em libras; em vez disso, vamos calcular o preço por bushel. Todo este estudo dos bushels de abóboras serve, porém, para mostrar como é importante compreender a natureza dos seus dados!

Agora, pode analisar os preços por unidade com base na medida em bushels. Se voltar a imprimir os dados, verá que estão uniformizados.

✅ Reparou que as abóboras vendidas em meios bushels são muito caras? Consegue perceber porquê? Sugestão: as abóboras pequenas são muito mais caras do que as grandes, provavelmente porque cabem muitas mais num bushel, devido ao espaço não utilizado que uma grande abóbora oca para tartes ocupa.

## Estratégias de visualização

Uma das funções de um cientista de dados é demonstrar a qualidade e a natureza dos dados com que trabalha. Para isso, cria frequentemente visualizações interessantes, como gráficos e diagramas, que mostram diferentes aspetos dos dados. Desta forma, consegue apresentar visualmente relações e lacunas que, de outro modo, seriam difíceis de detetar.

[![Aprendizagem automática para principiantes - Como visualizar dados com Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Clique na imagem acima para ver um vídeo breve sobre a visualização dos dados desta lição.

As visualizações também podem ajudar a determinar a técnica de aprendizagem automática mais adequada aos dados. Por exemplo, um gráfico de dispersão que parece seguir uma linha indica que os dados são adequados para um exercício de regressão linear.

Uma biblioteca de visualização de dados que funciona bem em notebooks Jupyter é a [Matplotlib](https://matplotlib.org/) (que também viu na lição anterior).

> Pratique mais a visualização de dados com [estes tutoriais](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Exercício - experimentar com Matplotlib

Experimente criar alguns gráficos básicos para apresentar o novo dataframe que acabou de criar. O que mostraria um gráfico de linhas básico?

1. Importe Matplotlib no início do ficheiro, por baixo da importação de Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Volte a executar o notebook inteiro para atualizar os dados.
1. Na parte inferior do notebook, adicione uma célula para representar os dados num diagrama de caixa:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Gráfico de dispersão que mostra a relação entre o preço e o mês](../../../../translated_images/pt-PT/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Torne-o útil

Para que os gráficos apresentem dados úteis, geralmente é necessário agrupar os dados de alguma forma. Vamos tentar criar um gráfico em que o eixo y apresenta os meses e os dados mostram a distribuição dos valores.

1. Adicione uma célula para criar um gráfico de barras agrupadas:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Gráfico de barras que mostra a relação entre o preço e o mês](../../../../translated_images/pt-PT/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Exercício - experimentar com Seaborn

Matplotlib é uma ferramenta poderosa, mas pode exigir muito código para produzir um gráfico bem apresentado. [Seaborn](https://seaborn.pydata.org/) é uma biblioteca criada _sobre a_ Matplotlib, concebida para a visualização estatística de dados. Funciona diretamente com dataframes Pandas, aplica estilos predefinidos apelativos e permite criar gráficos informativos com muito menos código. Como Seaborn devolve objetos Matplotlib, continua a poder utilizar tudo o que já sabe sobre Matplotlib para aperfeiçoar o resultado.

> Se ainda não tiver Seaborn instalado, instale-o com `pip install seaborn`.

1. Importe Seaborn no início do notebook, por baixo das outras importações. Por convenção, é importado como `sns`:

    ```python
    import seaborn as sns
    ```

### Gráficos de dispersão para mostrar relações

Uma parte importante da exploração dos dados antes de criar um modelo consiste em procurar _relações_ entre variáveis. Um [gráfico de dispersão](https://en.wikipedia.org/wiki/Scatter_plot) é uma das melhores ferramentas para isso: se os pontos parecerem seguir uma linha, as duas variáveis poderão estar correlacionadas, o que é um bom indício de que um modelo de regressão linear poderá funcionar.

1. Recrie o gráfico de dispersão da relação entre o preço e o mês apresentado anteriormente, desta vez utilizando o [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (gráfico relacional)do Seaborn, que funciona diretamente com as colunas do dataframe:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Gráfico de dispersão do Seaborn que mostra a relação entre o preço e o mês](../../../../translated_images/pt-PT/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Pode mudar para um gráfico de linhas passando `kind="line"`. O Seaborn também desenha uma faixa sombreada que mostra o intervalo de confiança em torno da linha:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Gráfico de linhas do Seaborn que mostra a relação entre o preço e o mês](../../../../translated_images/pt-PT/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Gráficos de barras para mostrar distribuições

Anteriormente, agrupou os dados manualmente para criar um gráfico de barras com o Matplotlib. O [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (gráfico categórico) pode fazer o agrupamento e a agregação por si. Por predefinição, `kind="bar"` mostra a média de cada categoria, juntamente com uma linha preta que indica o intervalo de confiança.

1. Crie um gráfico de barras do preço médio por mês:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Um gráfico de barras do Seaborn que mostra a distribuição dos preços por mês](../../../../translated_images/pt-PT/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Mapas de calor para mostrar correlações

Os gráficos de dispersão comparam duas variáveis de cada vez. Quando tem várias colunas numéricas, um [mapa de calor](https://en.wikipedia.org/wiki/Heat_map) permite-lhe ver a intensidade da relação entre _cada_ par de colunas de uma só vez. Esta é uma forma comum de identificar as características mais correlacionadas antes de escolher quais fornecer a um modelo (e o mesmo tipo de gráfico é utilizado mais tarde para apresentar matrizes de confusão em tarefas de classificação).

1. Crie uma matriz de correlação com o Pandas e, em seguida, represente-a com o [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)do Seaborn. A opção `annot=True` apresenta os valores de correlação em cada célula:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Um mapa de calor do Seaborn que mostra as correlações entre as colunas numéricas](../../../../translated_images/pt-PT/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib ou Seaborn?

Vale a pena conhecer ambas as bibliotecas:

- **O Matplotlib** oferece-lhe um controlo minucioso sobre cada elemento de um gráfico e é a base sobre a qual se apoiam quase todas as outras bibliotecas de gráficos Python.
- **O Seaborn** disponibiliza funções de nível superior e predefinições apelativas para gráficos estatísticos, funciona diretamente com DataFrames e é muitas vezes mais rápido para a análise exploratória de dados.

Um fluxo de trabalho comum consiste em recorrer ao Seaborn para explorar rapidamente os dados e, depois, passar para o Matplotlib quando precisar de personalizar os detalhes.

---

## 🚀Desafio

Explore os diferentes tipos de visualização disponibilizados pelo Matplotlib e pelo Seaborn. Que tipos são mais adequados para problemas de regressão?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Revisão e estudo autónomo

Explore as muitas formas de visualizar dados. Faça uma lista das várias bibliotecas disponíveis e indique quais são as melhores para cada tipo de tarefa, por exemplo, visualizações 2D ou 3D. O que descobre?

## Trabalho prático

[Explorar a visualização de dados](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->