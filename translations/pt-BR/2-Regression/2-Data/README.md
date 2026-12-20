# Crie um modelo de regressão usando Scikit-learn: prepare e visualize os dados

![Infográfico sobre visualização de dados](../../../../translated_images/pt-BR/data-visualization.54e56dded7c1a804.webp)

Infográfico por [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Esta aula está disponível em R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Introdução

Agora que você já tem as ferramentas necessárias para começar a criar modelos de aprendizado de máquina com Scikit-learn, está pronto para fazer perguntas aos seus dados. Ao trabalhar com dados e aplicar soluções de ML, é muito importante saber como fazer a pergunta certa para aproveitar ao máximo o potencial do seu conjunto de dados.

Nesta aula, você aprenderá:

- Como preparar seus dados para criar modelos.
- Como usar Matplotlib para visualizar dados.
- Como usar Seaborn para criar visualizações de dados mais expressivas.

## Fazendo a pergunta certa aos seus dados

A pergunta que você precisa responder determinará que tipos de algoritmos de ML você usará. E a qualidade da resposta obtida dependerá muito da natureza dos seus dados.

Dê uma olhada nos [dados](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) fornecidos para esta aula. Você pode abrir este arquivo .csv no VS Code. Uma rápida análise já mostra que há campos em branco e uma mistura de strings e dados numéricos. Também há uma coluna estranha chamada 'Package', na qual os dados misturam 'sacks', 'bins' e outros valores. Na verdade, os dados estão um pouco bagunçados.

[![ML para iniciantes - Como analisar e limpar um conjunto de dados](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Clique na imagem acima para assistir a um vídeo curto que mostra como preparar os dados para esta aula.

Na verdade, não é muito comum receber um conjunto de dados totalmente pronto para criar um modelo de ML. Nesta aula, você aprenderá a preparar um conjunto de dados brutos usando bibliotecas padrão do Python. Você também aprenderá várias técnicas para visualizar os dados.

## Estudo de caso: 'o mercado de abóboras'

Nesta pasta, você encontrará um arquivo .csv na pasta raiz `data` chamado [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) que contém 1.757 linhas de dados sobre o mercado de abóboras, agrupados por cidade. Esses dados brutos foram extraídos dos [Relatórios padrão dos mercados terminais de culturas especializadas](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) distribuídos pelo Departamento de Agricultura dos Estados Unidos.

### Preparação dos dados

Esses dados são de domínio público. É possível baixá-los em vários arquivos separados, um para cada cidade, no site do USDA. Para evitar tantos arquivos separados, concatenamos os dados de todas as cidades em uma única planilha; portanto, já _preparamos_ um pouco os dados. Agora, vamos examiná-los mais de perto.

### Os dados das abóboras - primeiras conclusões

O que você percebe nesses dados? Você já viu que há uma mistura de strings, números, campos em branco e valores estranhos que precisa entender.

Que pergunta você pode fazer a esses dados usando uma técnica de regressão? Que tal "Prever o preço de uma abóbora à venda em um determinado mês"? Ao analisar os dados novamente, você verá que precisa fazer algumas alterações para criar a estrutura de dados necessária para essa tarefa.
## Exercício - análise dos dados das abóboras

Vamos usar [Pandas](https://pandas.pydata.org/), (o nome significa `Python Data Analysis`) uma ferramenta muito útil para estruturar dados, analisar e preparar esses dados das abóboras.

### Primeiro, verifique se há datas ausentes

Primeiro, você precisará verificar se há datas ausentes:

1. Converta as datas para o formato de mês (estas são datas dos EUA, então o formato é `MM/DD/YYYY`).
2. Extraia o mês para uma nova coluna.

Abra o arquivo _notebook.ipynb_ no Visual Studio Code e importe a planilha para um novo dataframe do Pandas.

1. Use a `head()` função para visualizar as cinco primeiras linhas.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Que função você usaria para visualizar as cinco últimas linhas?

1. Verifique se há dados ausentes no dataframe atual:

    ```python
    pumpkins.isnull().sum()
    ```

    Há dados ausentes, mas talvez isso não importe para a tarefa em questão.

1. Para facilitar o trabalho com seu dataframe, selecione apenas as colunas necessárias usando a `loc` função que extrai do dataframe original um grupo de linhas (passado como primeiro parâmetro) e colunas (passadas como segundo parâmetro). A expressão `:` no exemplo abaixo significa "todas as linhas".

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Segundo, determine o preço médio das abóboras

Pense em como determinar o preço médio de uma abóbora em um determinado mês. Quais colunas você escolheria para essa tarefa? Dica: você precisará de 3 colunas.

Solução: calcule a média das colunas `Low Price` e `High Price` para preencher a nova coluna Price e converta a coluna Date para exibir apenas o mês. Felizmente, de acordo com a verificação anterior, não há dados ausentes nas datas nem nos preços.

1. Para calcular a média, adicione o seguinte código:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Fique à vontade para exibir quaisquer dados que queira conferir usando `print(month)`.

2. Agora, copie os dados convertidos para um novo dataframe do Pandas:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Ao exibir seu dataframe, você verá um conjunto de dados limpo e organizado, sobre o qual poderá criar seu novo modelo de regressão.

### Mas espere! Há algo estranho aqui

Se você olhar a coluna `Package` , as abóboras são vendidas em muitas unidades diferentes. Algumas são vendidas em medidas de '1 1/9 bushels', outras em medidas de '1/2 bushels'; algumas são vendidas por abóbora, outras por libra, e outras em caixas grandes de larguras variadas.

> Parece muito difícil pesar abóboras de forma consistente

Ao analisar os dados originais, é interessante notar que tudo que tem `Unit of Sale` igual a 'EACH' ou 'PER BIN' também tem o tipo `Package` por polegada, por caixa ou 'cada'. Parece muito difícil pesar abóboras de forma consistente, então vamos filtrá-las selecionando apenas as que têm a string 'bushel' na coluna `Package` .

1. Adicione um filtro no início do arquivo, abaixo da importação inicial do .csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Se você exibir os dados agora, verá que está obtendo apenas cerca de 415 linhas com abóboras vendidas por bushel.

### Mas espere! Ainda falta mais uma coisa

Você percebeu que a quantidade em bushels varia em cada linha? É preciso normalizar os preços para exibi-los por bushel; então, faça alguns cálculos para padronizá-los.

1. Adicione estas linhas depois do bloco que cria o dataframe new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ De acordo com [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), o peso de um bushel depende do tipo de produto, pois é uma medida de volume. "Por exemplo, espera-se que um bushel de tomates pese 56 libras... Folhas e verduras ocupam mais espaço e pesam menos, então um bushel de espinafre pesa apenas 20 libras." É tudo bem complicado! Vamos deixar de lado a conversão de bushels para libras e, em vez disso, calcular o preço por bushel. Todo esse estudo sobre bushels de abóboras, porém, mostra como é importante entender a natureza dos seus dados!

Agora, você pode analisar os preços por unidade com base na medida em bushels. Se exibir os dados mais uma vez, verá como eles foram padronizados.

✅ Você percebeu que as abóboras vendidas por meio bushel são muito caras? Consegue descobrir por quê? Dica: abóboras pequenas custam bem mais do que as grandes, provavelmente porque há muito mais delas por bushel, já que uma grande abóbora oca para torta ocupa espaço sem preenchê-lo.

## Estratégias de visualização

Uma das funções de um cientista de dados é demonstrar a qualidade e a natureza dos dados com que trabalha. Para isso, ele costuma criar visualizações interessantes, como diagramas, gráficos e tabelas, que mostram diferentes aspectos dos dados. Assim, é possível revelar visualmente relações e lacunas que, de outra forma, seriam difíceis de identificar.

[![ML para iniciantes - Como visualizar dados com Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Clique na imagem acima para assistir a um vídeo curto que mostra como visualizar os dados desta aula.

As visualizações também podem ajudar a determinar qual técnica de aprendizado de máquina é mais adequada para os dados. Um gráfico de dispersão que parece seguir uma linha, por exemplo, indica que os dados são bons candidatos para um exercício de regressão linear.

Uma biblioteca de visualização de dados que funciona bem nos notebooks Jupyter é [Matplotlib](https://matplotlib.org/) (que você também conheceu na aula anterior).

> Aprenda mais sobre visualização de dados nestes [tutoriais](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Exercício - experimente o Matplotlib

Tente criar alguns gráficos básicos para exibir o novo dataframe que você acabou de criar. O que um gráfico de linhas básico mostraria?

1. Importe Matplotlib no início do arquivo, abaixo da importação do Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Execute novamente o notebook inteiro para atualizá-lo.
1. Na parte inferior do notebook, adicione uma célula para representar os dados em um boxplot:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Um gráfico de dispersão mostrando a relação entre preço e mês](../../../../translated_images/pt-BR/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Torne-o útil

Para que os gráficos exibam dados úteis, geralmente é preciso agrupar os dados de alguma forma. Vamos tentar criar um gráfico em que o eixo y mostre os meses e os dados demonstrem a distribuição dos valores.

1. Adicione uma célula para criar um gráfico de barras agrupadas:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Um gráfico de barras mostrando a relação entre preço e mês](../../../../translated_images/pt-BR/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Exercício - experimente o Seaborn

Matplotlib é poderoso, mas pode exigir muito código para produzir um gráfico bem acabado. [Seaborn](https://seaborn.pydata.org/) é uma biblioteca criada _sobre o_ Matplotlib, projetada para visualização estatística de dados. Ela funciona diretamente com dataframes do Pandas, aplica estilos padrão atraentes e permite criar gráficos informativos com muito menos código. Como o Seaborn retorna objetos do Matplotlib, você ainda pode usar tudo o que já sabe sobre Matplotlib para ajustar o resultado.

> Se ainda não tiver o Seaborn instalado, instale-o com `pip install seaborn`.

1. Importe Seaborn no início do notebook, abaixo das outras importações. Por convenção, ele é importado como `sns`:

    ```python
    import seaborn as sns
    ```

### Gráficos de dispersão para mostrar relações

Uma parte importante da exploração dos dados antes de criar um modelo é procurar _relações_ entre as variáveis. Um [gráfico de dispersão](https://en.wikipedia.org/wiki/Scatter_plot) é uma das melhores ferramentas para isso: se os pontos parecerem seguir uma linha, as duas variáveis podem estar correlacionadas, o que é um bom sinal de que um modelo de regressão linear pode funcionar.

1. Refaça o gráfico de dispersão da relação entre preço e mês criado anteriormente, desta vez usando o [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (gráfico relacional)do Seaborn, que funciona diretamente com as colunas do dataframe:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Um gráfico de dispersão do Seaborn mostrando a relação entre preço e mês](../../../../translated_images/pt-BR/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Você pode mudar para um gráfico de linhas passando `kind="line"`. O Seaborn também desenha uma faixa sombreada que mostra o intervalo de confiança em torno da linha:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Um gráfico de linhas do Seaborn mostrando a relação entre preço e mês](../../../../translated_images/pt-BR/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Gráficos de barras para mostrar distribuições

Antes, você agrupou os dados manualmente para criar um gráfico de barras com o Matplotlib. O [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (gráfico categórico) pode fazer o agrupamento e a agregação por você. Por padrão, `kind="bar"` mostra a média de cada categoria junto com uma linha preta que indica o intervalo de confiança.

1. Crie um gráfico de barras do preço médio por mês:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Um gráfico de barras do Seaborn mostrando a distribuição dos preços por mês](../../../../translated_images/pt-BR/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Mapas de calor para mostrar correlações

Gráficos de dispersão comparam duas variáveis por vez. Quando você tem várias colunas numéricas, um [mapa de calor](https://en.wikipedia.org/wiki/Heat_map) permite visualizar a intensidade da relação entre _cada_ par de colunas de uma só vez. Essa é uma forma comum de identificar quais atributos são mais correlacionados antes de escolher o que fornecer a um modelo (e o mesmo tipo de gráfico é usado mais tarde para exibir matrizes de confusão em tarefas de classificação).

1. Crie uma matriz de correlação com o Pandas e, em seguida, desenhe-a com o [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). A `annot=True` opção imprime os valores de correlação em cada célula:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Um mapa de calor do Seaborn mostrando as correlações entre as colunas numéricas](../../../../translated_images/pt-BR/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib ou Seaborn?

Vale a pena conhecer as duas bibliotecas:

- **Matplotlib** oferece controle minucioso sobre cada elemento de um gráfico e é a base sobre a qual quase todas as outras bibliotecas de gráficos do Python são construídas.
- **Seaborn** oferece funções de nível mais alto e padrões atraentes para gráficos estatísticos, funciona diretamente com dataframes e costuma ser mais rápido para a análise exploratória de dados.

Um fluxo de trabalho comum é recorrer ao Seaborn para explorar seus dados rapidamente e, depois, usar o Matplotlib quando precisar personalizar os detalhes.

---

## 🚀Desafio

Explore os diferentes tipos de visualização oferecidos pelo Matplotlib e pelo Seaborn. Quais tipos são mais adequados para problemas de regressão?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Revisão e estudo autônomo

Confira as muitas maneiras de visualizar dados. Faça uma lista das várias bibliotecas disponíveis e anote quais são melhores para determinados tipos de tarefas, por exemplo, visualizações 2D em comparação com visualizações 3D. O que você descobriu?

## Tarefa

[Explorando visualizações](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->