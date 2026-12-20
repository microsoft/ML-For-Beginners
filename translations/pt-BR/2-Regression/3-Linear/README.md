# Crie um modelo de regressão usando Scikit-learn: regressão de quatro maneiras

## Nota para iniciantes

A regressão linear é usada quando queremos prever um **valor numérico** (por exemplo, preço de imóveis, temperatura ou vendas).
Ela funciona encontrando uma linha reta que melhor representa a relação entre os recursos de entrada e a saída.

Nesta lição, vamos nos concentrar em entender o conceito antes de explorar técnicas de regressão mais avançadas.
![Infográfico sobre regressão linear versus polinomial](../../../../translated_images/pt-BR/linear-polynomial.5523c7cb6576ccab.webp)
> Infográfico de [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Esta lição está disponível em R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Introdução 

Até agora, você explorou o que é regressão usando dados de exemplo coletados do conjunto de dados de preços de abóboras que usaremos ao longo desta lição. Você também visualizou esses dados usando o Matplotlib.

Agora você está pronto para se aprofundar na regressão para ML. Embora a visualização ajude a compreender os dados, o verdadeiro poder do aprendizado de máquina vem do _treinamento de modelos_. Os modelos são treinados com dados históricos para capturar automaticamente as dependências entre os dados e permitem prever resultados para novos dados, que o modelo ainda não viu.

Nesta lição, você aprenderá mais sobre dois tipos de regressão: _regressão linear básica_ e _regressão polinomial_, além de um pouco da matemática por trás dessas técnicas. Esses modelos nos permitirão prever os preços das abóboras com base em diferentes dados de entrada. 

[![ML para iniciantes - Entendendo a regressão linear](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Clique na imagem acima para assistir a uma breve apresentação em vídeo sobre regressão linear.

> Ao longo deste currículo, presumimos que você tenha conhecimentos básicos de matemática e buscamos tornar o conteúdo acessível a estudantes de outras áreas. Por isso, fique atento às notas, aos destaques 🧮, aos diagramas e a outros recursos didáticos que ajudam na compreensão.

### Pré-requisito

A esta altura, você já deve estar familiarizado com a estrutura dos dados de abóboras que estamos analisando. Eles estão pré-carregados e pré-processados no _notebook.ipynb_ desta lição. Nesse arquivo, o preço das abóboras é apresentado por bushel em um novo dataframe. Certifique-se de conseguir executar esses notebooks em kernels no Visual Studio Code.

### Preparação

Como lembrete, você está carregando esses dados para fazer perguntas a eles. 

- Qual é a melhor época para comprar abóboras? 
- Que preço posso esperar pagar por uma caixa de abóboras em miniatura?
- Devo comprá-las em cestos de meio bushel ou em caixas de/9 bushels?
Vamos continuar explorando esses dados.

Na lição anterior, você criou um dataframe do Pandas e o preencheu com parte do conjunto de dados original, padronizando os preços por bushel. No entanto, com isso, você conseguiu coletar apenas cerca de 400 pontos de dados, e somente para os meses de outono. 

Confira os dados pré-carregados no notebook que acompanha esta lição. Os dados já estão carregados, e um gráfico de dispersão inicial mostra os dados por mês. Talvez possamos entender um pouco melhor a natureza dos dados fazendo uma limpeza mais detalhada.

## Uma linha de regressão linear

Como você aprendeu na Lição 1, o objetivo de um exercício de regressão linear é conseguir traçar uma linha para:

- **Mostrar relações entre variáveis**. Mostrar a relação entre variáveis
- **Fazer previsões**. Fazer previsões precisas sobre onde um novo ponto de dados ficaria em relação a essa linha. 
 
É comum que a **Regressão dos Mínimos Quadrados** trace esse tipo de linha. O termo "Mínimos Quadrados" se refere ao processo de minimizar o erro total do nosso modelo. Para cada ponto de dados, medimos a distância vertical (chamada de resíduo) entre o ponto real e nossa linha de regressão.  

Elevamos essas distâncias ao quadrado por dois motivos principais:  

1. **Magnitude em vez de direção:** Queremos tratar um erro de -5 da mesma forma que um erro de +5. Elevar ao quadrado torna todos os valores positivos.  

2. **Penalização de valores atípicos:** Elevar ao quadrado dá mais peso aos erros maiores, fazendo com que a linha fique mais próxima dos pontos distantes.  

Em seguida, somamos todos esses valores ao quadrado. Nosso objetivo é encontrar a linha específica para a qual essa soma final seja a menor possível (o menor valor possível)— daí o nome "Mínimos Quadrados".  

> **🧮 Mostre a matemática** 
> 
> Essa linha, chamada de _linha de melhor ajuste_ pode ser expressa por [uma equação](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` é a 'variável explicativa'. `Y` é a 'variável dependente'. A inclinação da linha é `b` e `a` é o intercepto em y, que corresponde ao valor de `Y` quando `X = 0`. 
>
>![calcular a inclinação](../../../../translated_images/pt-BR/slope.f3c9d5910ddbfcf9.webp)
>
> Primeiro, calcule a inclinação `b`. Infográfico de [Jen Looper](https://twitter.com/jenlooper)
>
> Em outras palavras, considerando a pergunta original sobre nossos dados de abóboras: "prever o preço de uma abóbora por bushel com base no mês", `X` corresponderia ao preço e `Y` corresponderia ao mês da venda. 
>
>![complete a equação](../../../../translated_images/pt-BR/calculation.a209813050a1ddb1.webp)
>
> Calcule o valor de Y. Se você estiver pagando cerca de $4, deve ser abril! Infográfico de [Jen Looper](https://twitter.com/jenlooper)
>
> A matemática usada para calcular a linha precisa demonstrar a inclinação, que também depende do intercepto, ou seja, de onde `Y` está situado quando `X = 0`.
>
> Você pode conferir o método de cálculo desses valores no site [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Visite também [esta calculadora de mínimos quadrados](https://www.mathsisfun.com/data/least-squares-calculator.html) para ver como os valores dos números afetam a linha.

## Correlação

Mais um termo que precisamos entender é o **coeficiente de correlação** entre as variáveis X e Y fornecidas. Com um gráfico de dispersão, você pode visualizar esse coeficiente rapidamente. Um gráfico com pontos de dados dispersos ao longo de uma linha bem definida tem alta correlação, enquanto um gráfico com pontos dispersos por toda parte entre X e Y tem baixa correlação.

Um bom modelo de regressão linear terá um (mais próximo de 1 do que de 0) coeficiente de correlação usando o método de regressão dos mínimos quadrados com uma linha de regressão.

✅ Execute o notebook que acompanha esta lição e observe o gráfico de dispersão de Mês e Preço. De acordo com sua interpretação visual do gráfico, os dados que relacionam o mês ao preço das vendas de abóboras parecem ter correlação alta ou baixa? Isso muda se você usar uma medida mais detalhada em vez de `Month`, por exemplo, *dia do ano* (isto é, o número de dias desde o início do ano)?

No código abaixo, vamos supor que limpamos os dados e obtivemos um dataframe chamado `new_pumpkins`, semelhante ao seguinte:

ID | Mês | DiaDoAno | Variedade | Cidade | Embalagem | Preço mínimo | Preço máximo | Preço
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | TIPO DE TORTA | BALTIMORE | 1 1/caixas de 9 bushels | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | TIPO DE TORTA | BALTIMORE | 1 1/caixas de 9 bushels | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | TIPO DE TORTA | BALTIMORE | 1 1/caixas de 9 bushels | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | TIPO DE TORTA | BALTIMORE | 1 1/caixas de 9 bushels | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | TIPO DE TORTA | BALTIMORE | 1 1/caixas de 9 bushels | 15.0 | 15.0 | 13.636364

> O código para limpar os dados está disponível em [`notebook.ipynb`](notebook.ipynb). Fizemos as mesmas etapas de limpeza da lição anterior e calculamos a coluna `DayOfYear` usando a seguinte expressão: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Agora que você entende a matemática por trás da regressão linear, vamos criar um modelo de regressão para ver se conseguimos prever qual embalagem de abóboras terá os melhores preços. Alguém que esteja comprando abóboras para um canteiro festivo de abóboras pode querer essas informações para otimizar as compras de embalagens para o canteiro.

## Buscando correlação

[![ML para iniciantes - Buscando correlação: a chave para a regressão linear](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Clique na imagem acima para assistir a uma breve apresentação em vídeo sobre correlação.

Na lição anterior, você provavelmente viu que o preço médio em diferentes meses é parecido com isto:

<img alt="Average price by month" src="../../../../translated_images/pt-BR/barchart.a833ea9194346d76.webp" width="50%"/>

Isso sugere que deve haver alguma correlação, e podemos tentar treinar um modelo de regressão linear para prever a relação entre `Month` e `Price`, ou entre `DayOfYear` e `Price`. Aqui está o gráfico de dispersão que mostra a segunda relação:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pt-BR/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Vamos verificar se há correlação usando a função `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

A correlação parece ser bem pequena: -0,15 por `Month` e -0,17 pelo `DayOfYear`, mas pode haver outra relação importante. Parece haver diferentes grupos de preços correspondentes a diferentes variedades de abóbora. Para confirmar essa hipótese, vamos plotar cada categoria de abóbora usando uma cor diferente. Ao passar um parâmetro `ax` para a função de `scatter` plotagem, podemos representar todos os pontos no mesmo gráfico:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pt-BR/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Nossa análise sugere que a variedade afeta o preço geral mais do que a data de venda. Podemos ver isso em um gráfico de barras:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/pt-BR/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Por enquanto, vamos nos concentrar apenas em uma variedade de abóbora, a 'tipo torta', e ver como a data afeta o preço:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pt-BR/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Se agora calcularmos a correlação entre `Price` e `DayOfYear` usando a função `corr` , obteremos algo parecido com `-0.27` — o que significa que faz sentido treinar um modelo preditivo.

> Antes de treinar um modelo de regressão linear, é importante garantir que nossos dados estejam limpos. A regressão linear não funciona bem com valores ausentes, por isso faz sentido remover todas as células vazias:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Outra abordagem seria preencher esses valores vazios com as médias da coluna correspondente.

## Regressão linear simples

[![ML para iniciantes - Regressão linear e polinomial usando Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Clique na imagem acima para assistir a uma breve apresentação em vídeo sobre regressão linear e polinomial.

Para treinar nosso modelo de regressão linear, usaremos a biblioteca **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Começamos separando os valores de entrada (recursos) e a saída esperada (rótulo) em arrays numpy separados:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Observe que tivemos que aplicar `reshape` aos dados de entrada para que o pacote de regressão linear os interpretasse corretamente. A regressão linear espera um array 2D como entrada, em que cada linha do array corresponde a um vetor de recursos de entrada. No nosso caso, como temos apenas uma entrada, precisamos de um array com formato N&times;1, em que N é o tamanho do conjunto de dados.

Em seguida, precisamos dividir os dados em conjuntos de treinamento e teste para que possamos validar nosso modelo após o treinamento:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Por fim, treinar o modelo de regressão linear propriamente dito requer apenas duas linhas de código. Definimos o objeto `LinearRegression` e o ajustamos aos nossos dados usando o método `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

O `LinearRegression` objeto após `fit`-te contém todos os coeficientes da regressão, que podem ser acessados usando a `.coef_` propriedade. No nosso caso, há apenas um coeficiente, que deve ser aproximadamente `-0.017`. Isso significa que os preços parecem cair um pouco com o passar do tempo, mas não muito: cerca de 2 centavos por dia. Também podemos acessar o ponto de interseção da regressão com o eixo Y usando `lin_reg.intercept_` — ele será aproximadamente `21` no nosso caso, indicando o preço no início do ano.

Para ver o quanto nosso modelo é preciso, podemos prever os preços em um conjunto de dados de teste e, em seguida, medir o quão próximas nossas previsões estão dos valores esperados. Isso pode ser feito usando a raiz do erro quadrático médio (RMSE) , que é a raiz da média de todas as diferenças ao quadrado entre os valores esperados e os previstos.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Nosso erro parece ser de cerca de 2 pontos, ou seja, ~17%. Não é muito bom. Outro indicador da qualidade do modelo é o **coeficiente de determinação**, , que pode ser obtido assim:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Se o valor for 0, isso significa que o modelo não leva os dados de entrada em consideração e funciona como o *pior preditor linear*, , que é simplesmente a média do resultado. O valor 1 significa que podemos prever perfeitamente todos os resultados esperados. No nosso caso, o coeficiente é de aproximadamente 0,06, o que é bem baixo.

Também podemos plotar os dados de teste junto com a linha de regressão para ver melhor como a regressão funciona no nosso caso:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/pt-BR/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Regressão polinomial

Outro tipo de regressão linear é a regressão polinomial. Embora às vezes haja uma relação linear entre as variáveis — quanto maior o volume da abóbora, maior o preço —, às vezes essas relações não podem ser representadas por um plano ou uma linha reta. 

✅ Aqui estão [mais alguns exemplos](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) de dados que poderiam usar regressão polinomial

Observe novamente a relação entre Data e Price. Este gráfico de dispersão parece necessariamente adequado para uma análise com uma linha reta? Os preços não podem oscilar? Nesse caso, você pode experimentar a regressão polinomial.

✅ Polinômios são expressões matemáticas que podem consistir em uma ou mais variáveis e coeficientes

A regressão polinomial cria uma linha curva para se ajustar melhor aos dados não lineares. No nosso caso, se incluirmos uma variável ao quadrado `DayOfYear` nos dados de entrada, poderemos ajustar nossos dados a uma curva parabólica, que terá um mínimo em determinado ponto do ano.

O Scikit-learn inclui uma útil [API de pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) para combinar diferentes etapas do processamento de dados. Um **pipeline** é uma cadeia de **estimadores**. No nosso caso, criaremos um pipeline que primeiro adiciona recursos polinomiais ao nosso modelo e, em seguida, treina a regressão:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Usar `PolynomialFeatures(2)` significa que incluiremos todos os polinômios de segundo grau dos dados de entrada. No nosso caso, isso significará apenas `DayOfYear`<sup>2</sup>, mas, dados dois parâmetros de entrada X e Y, isso adicionará X<sup>2</sup>, XY e Y<sup>2</sup>. Também podemos usar polinômios de grau mais alto, se quisermos.

Os pipelines podem ser usados da mesma forma que o objeto `LinearRegression` original, ou seja, podemos `fit` o pipeline e, em seguida, usar `predict` para obter os resultados da previsão:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Para plotar a curva de aproximação suave, usamos `np.linspace` para criar um intervalo uniforme de valores de entrada, em vez de plotar diretamente os dados de teste não ordenados (que produziriam uma linha em zigue-zague):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Veja o gráfico com os dados de teste e a curva de aproximação:

<img alt="Polynomial regression" src="../../../../translated_images/pt-BR/poly-results.ee587348f0f1f60b.webp" width="50%" />

Com a regressão polinomial, podemos obter um RMSE um pouco menor e um coeficiente de determinação mais alto, mas a diferença não é significativa. Precisamos levar outros recursos em consideração!

> Você pode ver que os preços mínimos das abóboras são observados em algum momento próximo ao Halloween. Como você explica isso? 

🎃 Parabéns, você acabou de criar um modelo que pode ajudar a prever o preço das abóboras para torta. Provavelmente, você poderia repetir o mesmo procedimento para todos os tipos de abóbora, mas isso seria trabalhoso. Vamos aprender agora a levar em conta a variedade da abóbora no nosso modelo!

## Recursos categóricos

No mundo ideal, queremos poder prever os preços de diferentes variedades de abóbora usando o mesmo modelo. No entanto, a `Variety` coluna é um pouco diferente de colunas como `Month`, porque contém valores não numéricos. Essas colunas são chamadas de **categóricas**.

[![Aprendizado de máquina para iniciantes — previsões com recursos categóricos usando regressão linear](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Clique na imagem acima para ver um breve resumo em vídeo sobre o uso de recursos categóricos.

Aqui você pode ver como o preço médio depende da variedade:

<img alt="Average price by variety" src="../../../../translated_images/pt-BR/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Para levar a variedade em conta, primeiro precisamos convertê-la para um formato numérico, ou **codificá-la** . Há várias maneiras de fazer isso:

* A simples **codificação numérica** criará uma tabela com as diferentes variedades e, em seguida, substituirá o nome da variedade por um índice nessa tabela. Essa não é a melhor ideia para a regressão linear, porque ela usa o valor numérico real do índice e o adiciona ao resultado, multiplicando-o por algum coeficiente. No nosso caso, a relação entre o número do índice e o preço é claramente não linear, mesmo que nos certifiquemos de ordenar os índices de uma maneira específica.
* **A codificação one-hot** substituirá a coluna `Variety` por 4 colunas diferentes, uma para cada variedade. Cada coluna conterá `1` se a linha correspondente for de uma determinada variedade e `0` caso contrário. Isso significa que haverá quatro coeficientes na regressão linear, um para cada variedade de abóbora, responsáveis pelo “preço inicial” (ou, melhor dizendo, pelo “preço adicional”) para aquela variedade específica.

O código abaixo mostra como podemos fazer a codificação one-hot de uma variedade:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Para treinar a regressão linear usando a variedade codificada com one-hot como entrada, basta inicializar `X` e `y` os dados corretamente:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

O restante do código é igual ao que usamos acima para treinar a regressão linear. Se você experimentar, verá que o erro quadrático médio é praticamente o mesmo, mas obtemos um coeficiente de determinação bem maior (~77%). Para obter previsões ainda mais precisas, podemos levar em conta mais recursos categóricos, além de recursos numéricos, como `Month` ou `DayOfYear`. Para obter um único array grande de recursos, podemos usar `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Aqui também levamos em conta `City` e `Package` o tipo, o que nos dá um RMSE de 2,84 (10.5%)e um coeficiente de determinação de 0,94!

## Juntando tudo

Para criar o melhor modelo, podemos usar dados combinados (categóricos codificados com one-hot e numéricos) do exemplo acima junto com a regressão polinomial. Veja o código completo para sua conveniência:

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Isso deve nos dar o melhor coeficiente de determinação, de quase 97%, e RMSE = 2,23 (~8% de erro de previsão).

| Modelo | RMSE | Determinação |
|-------|-----|---------------|
| `DayOfYear` Linear | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinomial | 2.73 (17.0%) | 0.08 |
| `Variety` Linear | 5.24 (19.7%) | 0.77 |
| Linear com todos os recursos | 2.84 (10.5%) | 0.94 |
| Polinomial com todos os recursos | 2.23 (8.25%) | 0.97 |

🏆 Muito bem! Você criou quatro modelos de regressão em uma única lição e melhorou a qualidade do modelo para 97%. Na seção final sobre regressão, você aprenderá sobre regressão logística para determinar categorias. 

---
## 🚀Desafio

Teste várias variáveis diferentes neste notebook para ver como a correlação corresponde à precisão do modelo.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Revisão e estudo individual

Nesta lição, aprendemos sobre regressão linear. Existem outros tipos importantes de regressão. Leia sobre as técnicas Stepwise, Ridge, Lasso e Elasticnet. Um bom curso para aprender mais é o [Curso de aprendizado estatístico de Stanford](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Tarefa 

[Crie um modelo](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->