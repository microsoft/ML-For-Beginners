# Criar um modelo de regressão com Scikit-learn: quatro formas de regressão

## Nota para principiantes

A regressão linear é utilizada quando queremos prever um **valor numérico** (por exemplo, o preço de uma casa, a temperatura ou as vendas).
Funciona encontrando uma linha reta que representa melhor a relação entre as características de entrada e o resultado.

Nesta lição, vamos concentrar-nos em compreender o conceito antes de explorarmos técnicas de regressão mais avançadas.
![Infografia sobre regressão linear e polinomial](../../../../translated_images/pt-PT/linear-polynomial.5523c7cb6576ccab.webp)
> Infografia de [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Esta lição está disponível em R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Introdução 

Até agora, explorou o que é a regressão com dados de exemplo recolhidos do conjunto de dados de preços de abóboras que utilizaremos ao longo desta lição. Também os visualizou com o Matplotlib.

Agora está pronto para aprofundar a regressão para ML. A visualização permite-lhe compreender os dados, mas o verdadeiro poder da aprendizagem automática vem do _treino de modelos_. Os modelos são treinados com dados históricos para captarem automaticamente as dependências dos dados e permitem-lhe prever resultados para novos dados que o modelo ainda não viu.

Nesta lição, vai aprender mais sobre dois tipos de regressão: _regressão linear básica_ e _regressão polinomial_, bem como alguma da matemática subjacente a estas técnicas. Estes modelos permitir-nos-ão prever os preços das abóboras com base em diferentes dados de entrada. 

[![ML para principiantes - Compreender a regressão linear](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Clique na imagem acima para ver uma breve introdução em vídeo à regressão linear.

> Ao longo deste currículo, partimos do princípio de que tem conhecimentos mínimos de matemática e procuramos torná-lo acessível a estudantes de outras áreas. Por isso, esteja atento às notas, aos apontamentos 🧮, aos diagramas e a outras ferramentas de aprendizagem que ajudam à compreensão.

### Pré-requisitos

A esta altura, já deverá estar familiarizado com a estrutura dos dados sobre abóboras que estamos a analisar. Estes dados estão pré-carregados e pré-limpos no ficheiro _notebook.ipynb_ desta lição. Nesse ficheiro, o preço das abóboras é apresentado por alqueire num novo quadro de dados. Certifique-se de que consegue executar estes notebooks nos kernels do Visual Studio Code.

### Preparação

Como recordatório, está a carregar estes dados para lhes fazer perguntas. 

- Qual é a melhor altura para comprar abóboras? 
- Que preço posso esperar pagar por uma caixa de abóboras miniatura?
- Devo comprá-las em cestos de meio alqueire ou numa caixa de 1 1/9 alqueires?
Vamos continuar a explorar estes dados.

Na lição anterior, criou um quadro de dados Pandas e preencheu-o com parte do conjunto de dados original, uniformizando os preços por alqueire. No entanto, dessa forma, só conseguiu recolher cerca de 400 pontos de dados, e apenas relativos aos meses de outono. 

Veja os dados pré-carregados no notebook que acompanha esta lição. Os dados estão pré-carregados e foi criado um gráfico de dispersão inicial para apresentar os dados mensais. Talvez possamos obter mais alguns detalhes sobre a natureza dos dados se os limparmos melhor.

## Uma linha de regressão linear

Como aprendeu na Lição 1, o objetivo de um exercício de regressão linear é conseguir traçar uma linha para:

- **Mostrar relações entre variáveis**. Mostrar a relação entre variáveis
- **Fazer previsões**. Fazer previsões precisas sobre a posição de um novo ponto de dados em relação a essa linha. 
 
É habitual utilizar a **regressão dos mínimos quadrados** para traçar este tipo de linha. O termo «mínimos quadrados» refere-se ao processo de minimizar o erro total do nosso modelo. Para cada ponto de dados, medimos a distância vertical (designada por resíduo) entre o ponto real e a nossa linha de regressão.  

Elevamos estas distâncias ao quadrado por duas razões principais:  

1. **Magnitude em vez de direção:** Queremos tratar um erro de -5 da mesma forma que um erro de +5. Elevar ao quadrado torna todos os valores positivos.  

2. **Penalização dos valores atípicos:** Elevar ao quadrado atribui mais peso aos erros maiores, obrigando a linha a ficar mais perto dos pontos que estão longe.  

Depois, somamos todos estes valores elevados ao quadrado. O nosso objetivo é encontrar a linha específica para a qual esta soma final é a menor possível (o menor valor possível)— daí o nome «mínimos quadrados».  

> **🧮 Mostre-me a matemática** 
> 
> Esta linha, designada por _linha de melhor ajuste_ pode ser expressa através de [uma equação](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` é a «variável explicativa». `Y` é a «variável dependente». O declive da linha é `b` e `a` é a ordenada na origem, que corresponde ao valor de `Y` quando `X = 0`. 
>
>![calcular o declive](../../../../translated_images/pt-PT/slope.f3c9d5910ddbfcf9.webp)
>
> Primeiro, calcule o declive `b`. Infografia de [Jen Looper](https://twitter.com/jenlooper)
>
> Por outras palavras, e retomando a pergunta original sobre os nossos dados de abóboras: «prever o preço de uma abóbora por alqueire em função do mês», `X` corresponderia ao preço e `Y` corresponderia ao mês da venda. 
>
>![completar a equação](../../../../translated_images/pt-PT/calculation.a209813050a1ddb1.webp)
>
> Calcule o valor de Y. Se estiver a pagar cerca de $4, tem de ser abril! Infografia de [Jen Looper](https://twitter.com/jenlooper)
>
> A matemática utilizada para calcular a linha tem de demonstrar o declive da linha, que também depende da ordenada na origem, ou seja, da posição de `Y` quando `X = 0`.
>
> Pode consultar o método de cálculo destes valores no sítio Web [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Visite também [esta calculadora dos mínimos quadrados](https://www.mathsisfun.com/data/least-squares-calculator.html) para ver como os valores dos números afetam a linha.

## Correlação

Outro termo que importa compreender é o **coeficiente de correlação** entre as variáveis X e Y. Com um gráfico de dispersão, pode visualizar rapidamente este coeficiente. Um gráfico com pontos de dados distribuídos numa linha bem definida tem uma correlação elevada, mas um gráfico com pontos de dados dispersos por todo o lado entre X e Y tem uma correlação baixa.

Um bom modelo de regressão linear terá um (mais próximo de 1 do que de 0) coeficiente de correlação, utilizando o método de regressão dos mínimos quadrados com uma linha de regressão.

✅ Execute o notebook que acompanha esta lição e observe o gráfico de dispersão do mês em função do preço. Na sua interpretação visual do gráfico, os dados que relacionam o mês com o preço das vendas de abóboras parecem ter uma correlação elevada ou baixa? Isso muda se utilizar uma medida mais detalhada em vez de `Month`, por exemplo, *dia do ano* (ou seja, o número de dias desde o início do ano)?

No código abaixo, vamos partir do princípio de que limpámos os dados e obtivemos um quadro de dados denominado `new_pumpkins`, semelhante ao seguinte:

ID | Month | DayOfYear | Variety | City | Package | Low Price | High Price | Price
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> O código para limpar os dados está disponível em [`notebook.ipynb`](notebook.ipynb). Efetuámos os mesmos passos de limpeza da lição anterior e calculámos a `DayOfYear` coluna através da seguinte expressão: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Agora que compreende a matemática por detrás da regressão linear, vamos criar um modelo de regressão para ver se conseguimos prever que embalagem de abóboras terá os melhores preços. Quem comprar abóboras para um campo de abóboras destinado a uma festa poderá querer esta informação para otimizar as compras de embalagens de abóboras para o campo.

## À procura de correlação

[![ML para principiantes - À procura de correlação: a chave para a regressão linear](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Clique na imagem acima para ver uma breve introdução em vídeo à correlação.

Na lição anterior, provavelmente viu que o preço médio nos diferentes meses tem este aspeto:

<img alt="Average price by month" src="../../../../translated_images/pt-PT/barchart.a833ea9194346d76.webp" width="50%"/>

Isto sugere que poderá haver alguma correlação e podemos tentar treinar um modelo de regressão linear para prever a relação entre `Month` e `Price`, ou entre `DayOfYear` e `Price`. Aqui está o gráfico de dispersão que apresenta esta última relação:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pt-PT/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Vamos ver se existe uma correlação utilizando a função `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

A correlação parece ser bastante reduzida: -0,15 segundo `Month` e -0,17 segundo `DayOfYear`, mas poderá existir outra relação importante. Parece haver diferentes grupos de preços correspondentes a diferentes variedades de abóbora. Para confirmar esta hipótese, vamos representar cada categoria de abóbora com uma cor diferente. Ao passarmos um parâmetro `ax` para a função de `scatter` representação gráfica, podemos apresentar todos os pontos no mesmo gráfico:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pt-PT/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

A nossa análise sugere que a variedade tem mais influência no preço geral do que a data efetiva da venda. Podemos ver isso num gráfico de barras:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/pt-PT/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Por enquanto, vamos concentrar-nos apenas numa variedade de abóbora, a «pie type», e ver o efeito da data no preço:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pt-PT/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Se agora calcularmos a correlação entre `Price` e `DayOfYear` utilizando a função `corr` , obteremos algo semelhante a `-0.27` — o que significa que faz sentido treinar um modelo preditivo.

> Antes de treinar um modelo de regressão linear, é importante garantir que os nossos dados estão limpos. A regressão linear não funciona bem com valores em falta, pelo que faz sentido eliminar todas as células vazias:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Outra abordagem seria preencher esses valores em falta com os valores médios da coluna correspondente.

## Regressão linear simples

[![ML para principiantes - Regressão linear e polinomial com Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Clique na imagem acima para ver uma breve introdução em vídeo à regressão linear e polinomial.

Para treinar o nosso modelo de regressão linear, vamos utilizar a biblioteca **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Começamos por separar os valores de entrada (características) e o resultado esperado (rótulo) em matrizes numpy distintas:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Repare que tivemos de aplicar `reshape` aos dados de entrada para que o pacote de regressão linear os interpretasse corretamente. A regressão linear espera como entrada uma matriz 2D, em que cada linha da matriz corresponde a um vetor de características de entrada. No nosso caso, como só temos uma entrada, precisamos de uma matriz com a forma N&times;×1, em que N é o tamanho do conjunto de dados.

Em seguida, temos de dividir os dados em conjuntos de treino e de teste, para podermos validar o modelo após o treino:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Por fim, treinar o modelo de regressão linear propriamente dito requer apenas duas linhas de código. Definimos o objeto `LinearRegression` e ajustamo-lo aos nossos dados utilizando o método `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

O `LinearRegression` objeto após `fit`-ting contém todos os coeficientes da regressão, que podem ser acedidos usando `.coef_` propriedade. No nosso caso, existe apenas um coeficiente, que deverá ser cerca de `-0.017`. Isto significa que os preços parecem baixar um pouco com o passar do tempo, mas não muito: cerca de 2 cêntimos por dia. Também podemos aceder ao ponto de interseção da regressão com o eixo Y usando `lin_reg.intercept_` — será cerca de `21` no nosso caso, indicando o preço no início do ano.

Para vermos a precisão do nosso modelo, podemos prever os preços num conjunto de dados de teste e, em seguida, medir a proximidade das nossas previsões aos valores esperados. Isto pode ser feito usando a raiz do erro quadrático médio ((RMSE)) métrica, que é a raiz da média de todas as diferenças ao quadrado entre os valores esperados e previstos.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

O nosso erro parece ser de cerca de 2 pontos, o que corresponde a ~17%. Não é muito bom. Outro indicador da qualidade do modelo é o **coeficiente de determinação**, que pode ser obtido da seguinte forma:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Se o valor for 0, significa que o modelo não tem em conta os dados de entrada e funciona como o *pior preditor linear*, que é simplesmente a média do resultado. O valor 1 significa que conseguimos prever na perfeição todos os resultados esperados. No nosso caso, o coeficiente é de cerca de 0,06, o que é bastante baixo.

Também podemos representar graficamente os dados de teste juntamente com a reta de regressão para vermos melhor como funciona a regressão no nosso caso:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/pt-PT/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Regressão polinomial

Outro tipo de regressão linear é a regressão polinomial. Embora por vezes exista uma relação linear entre variáveis — quanto maior for o volume da abóbora, maior será o preço —, por vezes estas relações não podem ser representadas por um plano ou por uma reta. 

✅ Eis [mais alguns exemplos](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) de dados que poderiam beneficiar da regressão polinomial

Volte a observar a relação entre a data e o preço. Este gráfico de dispersão parece ser necessariamente adequado a uma análise com uma reta? Os preços não podem flutuar? Neste caso, pode experimentar a regressão polinomial.

✅ Os polinómios são expressões matemáticas que podem ser constituídas por uma ou mais variáveis e coeficientes

A regressão polinomial cria uma linha curva para se ajustar melhor a dados não lineares. No nosso caso, se incluirmos uma variável ao quadrado `DayOfYear` nos dados de entrada, deveremos conseguir ajustar os nossos dados com uma curva parabólica, que terá um mínimo num determinado momento do ano.

O Scikit-learn inclui uma API [de pipelines](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) útil para combinar diferentes etapas do processamento de dados. Um **pipeline** é uma cadeia de **estimadores**. No nosso caso, vamos criar um pipeline que primeiro adiciona características polinomiais ao nosso modelo e, em seguida, treina a regressão:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Usar `PolynomialFeatures(2)` significa que vamos incluir todos os polinómios de segundo grau dos dados de entrada. No nosso caso, isso significa apenas `DayOfYear`<sup>2</sup>, mas, para duas variáveis de entrada X e Y, isto adicionará X<sup>2</sup>, XY e Y<sup>2</sup>. Também podemos usar polinómios de grau superior, se quisermos.

Os pipelines podem ser usados da mesma forma que o objeto `LinearRegression` original, ou seja, podemos `fit` o pipeline e, em seguida, usar `predict` para obter os resultados da previsão:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Para representar graficamente a curva de aproximação suave, usamos `np.linspace` para criar um intervalo uniforme de valores de entrada, em vez de representar diretamente os dados de teste sem ordenação (o que produziria uma linha em ziguezague):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Eis o gráfico que apresenta os dados de teste e a curva de aproximação:

<img alt="Polynomial regression" src="../../../../translated_images/pt-PT/poly-results.ee587348f0f1f60b.webp" width="50%" />

Com a regressão polinomial, conseguimos obter um RMSE ligeiramente inferior e um coeficiente de determinação mais elevado, mas a diferença não é significativa. Precisamos de ter em conta outras características!

> Pode ver que os preços mínimos das abóboras se verificam por volta do Halloween. Como explica isso? 

🎃 Parabéns, acabou de criar um modelo que pode ajudar a prever o preço das abóboras para tartes. Provavelmente, poderia repetir o mesmo processo para todos os tipos de abóbora, mas isso seria fastidioso. Vamos agora aprender a ter em conta a variedade da abóbora no nosso modelo!

## Características categóricas

No mundo ideal, queremos conseguir prever os preços de diferentes variedades de abóbora usando o mesmo modelo. No entanto, a coluna `Variety` é um pouco diferente de colunas como `Month`, porque contém valores não numéricos. Estas colunas chamam-se **categóricas**.

[![Aprendizagem automática para principiantes — previsões com características categóricas usando regressão linear](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Clique na imagem acima para ver uma breve introdução em vídeo à utilização de características categóricas.

Aqui pode ver como o preço médio varia consoante a variedade:

<img alt="Average price by variety" src="../../../../translated_images/pt-PT/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Para ter em conta a variedade, primeiro precisamos de a converter para um formato numérico, ou **codificá-la** . Existem várias formas de o fazer:

* A codificação **numérica simples** cria uma tabela com as diferentes variedades e, em seguida, substitui o nome da variedade pelo respetivo índice nessa tabela. Esta não é a melhor opção para a regressão linear, porque esta considera o valor numérico efetivo do índice e adiciona-o ao resultado, multiplicando-o por um coeficiente. No nosso caso, a relação entre o número do índice e o preço é claramente não linear, mesmo que nos certifiquemos de que os índices estão ordenados de uma determinada forma.
* **A codificação one-hot** substitui a coluna `Variety` por 4 colunas diferentes, uma para cada variedade. Cada coluna conterá `1` se a linha correspondente pertencer a uma determinada variedade e `0` caso contrário. Isto significa que haverá quatro coeficientes na regressão linear, um para cada variedade de abóbora, responsáveis pelo «preço inicial» (ou, mais precisamente, pelo «preço adicional») dessa variedade específica.

O código abaixo mostra como podemos aplicar a codificação one-hot a uma variedade:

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

Para treinar a regressão linear usando como entrada a variedade codificada com one-hot, só precisamos de inicializar `X` e `y` corretamente os dados:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

O resto do código é igual ao que usámos acima para treinar a regressão linear. Se experimentar, verá que o erro quadrático médio é aproximadamente o mesmo, mas obtemos um coeficiente de determinação muito mais elevado (~77%). Para obter previsões ainda mais precisas, podemos ter em conta mais características categóricas, bem como características numéricas, como `Month` ou `DayOfYear`. Para obter uma única matriz grande de características, podemos usar `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Aqui também temos em conta `City` e `Package` tipo, o que nos dá um RMSE de 2,84 (10.5%)e um coeficiente de determinação de 0,94!

## Juntar tudo

Para criar o melhor modelo, podemos combinar dados (categóricos codificados com one-hot + numéricos) do exemplo acima com a regressão polinomial. Eis o código completo, para sua conveniência:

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

Isto deverá dar-nos o melhor coeficiente de determinação, de quase 97%, e um RMSE=2,23 (~erro de previsão de 8%).

| Modelo | RMSE | Coeficiente de determinação |
|-------|-----|---------------|
| `DayOfYear` Linear | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinomial | 2.73 (17.0%) | 0.08 |
| `Variety` Linear | 5.24 (19.7%) | 0.77 |
| Linear com todas as características | 2.84 (10.5%) | 0.94 |
| Polinomial com todas as características | 2.23 (8.25%) | 0.97 |

🏆 Muito bem! Criou quatro modelos de regressão numa única lição e melhorou a qualidade do modelo para 97%. Na secção final sobre regressão, aprenderá sobre a regressão logística para determinar categorias. 

---
## 🚀Desafio

Teste várias variáveis diferentes neste bloco de notas para ver como a correlação corresponde à precisão do modelo.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Revisão e estudo autónomo

Nesta lição, aprendemos sobre regressão linear. Existem outros tipos importantes de regressão. Leia sobre as técnicas Stepwise, Ridge, Lasso e Elasticnet. Um bom curso para aprofundar o tema é o [curso de aprendizagem estatística de Stanford](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Trabalho 

[Crie um modelo](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->