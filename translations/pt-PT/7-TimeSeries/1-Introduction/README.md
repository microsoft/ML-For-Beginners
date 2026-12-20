# Introdução à previsão de séries temporais

![Resumo sobre séries temporais em apontamento visual](../../../../translated_images/pt-PT/ml-timeseries.fb98d25f1013fc0c.webp)

> Apontamento visual de [Tomomi Imura](https://www.twitter.com/girlie_mac)

Nesta lição e na seguinte, aprenderá um pouco sobre a previsão de séries temporais, uma parte interessante e valiosa do repertório de um cientista de aprendizagem automática, embora menos conhecida do que outros tópicos. A previsão de séries temporais é uma espécie de «bola de cristal»: com base no desempenho passado de uma variável, como o preço, é possível prever o seu potencial valor futuro.

[![Introdução à previsão de séries temporais](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Clique na imagem acima para ver um vídeo sobre a previsão de séries temporais

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/41)

É uma área útil e interessante, com valor real para as empresas, dada a sua aplicação direta a problemas de preços, inventário e cadeia de abastecimento. Embora as técnicas de aprendizagem profunda comecem a ser utilizadas para obter mais informações e prever melhor o desempenho futuro, a previsão de séries temporais continua a ser uma área bastante influenciada pelas técnicas clássicas de aprendizagem automática.

> O útil programa curricular de séries temporais da Penn State pode ser encontrado [aqui](https://online.stat.psu.edu/stat510/Lesson01)

## Introdução

Imagine que gere um conjunto de parquímetros inteligentes que fornecem dados sobre a frequência e a duração da sua utilização ao longo do tempo.

> E se pudesse prever, com base no desempenho passado do parquímetro, o seu valor futuro de acordo com as leis da oferta e da procura?

Prever com precisão quando agir para alcançar o seu objetivo é um desafio que pode ser abordado através da previsão de séries temporais. As pessoas não ficariam satisfeitas se lhes fossem cobrados preços mais elevados nas horas de maior procura, quando procuram um lugar para estacionar, mas seria uma forma segura de gerar receitas para limpar as ruas!

Vamos explorar alguns tipos de algoritmos de séries temporais e começar um notebook para limpar e preparar alguns dados. Os dados que irá analisar foram retirados da competição de previsão GEFCom2014. Consistem em valores horários de carga elétrica e temperatura ao longo de 3 anos, entre 2012 e 2014. Com base nos padrões históricos da carga elétrica e da temperatura, é possível prever valores futuros da carga elétrica.

Nesta lição, irá representar graficamente a carga histórica, em vez de fazer uma previsão. Para uma previsão simples com uma hora de antecedência, poderia usar a carga desta hora como previsão para a hora seguinte. Isto constitui uma **referência**: uma previsão simples com a qual comparar um modelo.

## Algumas definições

Ao encontrar o termo «série temporal», é importante compreender a sua utilização em vários contextos diferentes.

🎓 **Série temporal**

Em matemática, «uma série temporal é uma sequência de pontos de dados indexados (ou listados ou representados graficamente) por ordem cronológica. Mais frequentemente, uma série temporal é uma sequência obtida em momentos sucessivos igualmente espaçados.» Um exemplo de série temporal é o valor de fecho diário do [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). A utilização de gráficos de séries temporais e de modelos estatísticos é frequente no processamento de sinais, na previsão meteorológica, na previsão de sismos e noutras áreas em que ocorrem eventos e os pontos de dados podem ser representados ao longo do tempo.

🎓 **Análise de séries temporais**

A análise de séries temporais consiste na análise dos dados de séries temporais acima referidos. Os dados de séries temporais podem assumir formas distintas, incluindo «séries temporais interrompidas», que detetam padrões na evolução de uma série temporal antes e depois de um evento que a interrompe. O tipo de análise necessário depende da natureza dos dados. Os próprios dados de séries temporais podem assumir a forma de sequências de números ou de caracteres.

A análise a realizar utiliza vários métodos, incluindo métodos no domínio da frequência e no domínio do tempo, lineares e não lineares, entre outros. [Saiba mais](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) sobre as muitas formas de analisar este tipo de dados.

🎓 **Previsão de séries temporais**

A previsão de séries temporais consiste na utilização de um modelo para prever valores futuros com base nos padrões apresentados pelos dados recolhidos anteriormente. Embora seja possível utilizar modelos de regressão para explorar dados de séries temporais, usando índices temporais como variáveis x num gráfico, estes dados são mais bem analisados com tipos de modelos específicos.

Os dados de séries temporais são uma lista de observações ordenadas, ao contrário dos dados que podem ser analisados por regressão linear. O mais comum é o ARIMA, sigla de «Autoregressive Integrated Moving Average» (média móvel integrada autorregressiva).

[Os modelos ARIMA](https://online.stat.psu.edu/stat510/Lesson01) «relacionam o valor atual de uma série com valores anteriores e erros de previsão passados». São mais adequados para analisar dados no domínio do tempo, nos quais os dados estão ordenados cronologicamente.

> Existem vários tipos de modelos ARIMA, sobre os quais pode aprender [aqui](https://people.duke.edu/~rnau/411arim.htm) e que irá abordar na próxima lição.

Na próxima lição, irá criar um modelo ARIMA usando [séries temporais univariadas](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), que se centram numa variável cujo valor muda ao longo do tempo. Um exemplo deste tipo de dados é [este conjunto de dados](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) que regista a concentração mensal de C02 no Observatório de Mauna Loa:

|  CO2   | YearMonth | Year  | Month |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Identifique a variável que muda ao longo do tempo neste conjunto de dados

## Características dos dados de séries temporais a considerar

Ao observar dados de séries temporais, poderá notar que apresentam [determinadas características](https://online.stat.psu.edu/stat510/Lesson01) que é necessário ter em conta e atenuar para compreender melhor os seus padrões. Se considerar que os dados de séries temporais podem fornecer um «sinal» que pretende analisar, estas características podem ser entendidas como «ruído». Muitas vezes, terá de reduzir este «ruído», compensando algumas destas características com recurso a técnicas estatísticas.

Eis alguns conceitos que deve conhecer para trabalhar com séries temporais:

🎓 **Tendências**

As tendências são definidas como aumentos e diminuições mensuráveis ao longo do tempo. [Leia mais](https://machinelearningmastery.com/time-series-trends-in-python). No contexto das séries temporais, trata-se de saber como utilizar e, se necessário, remover tendências das séries temporais.

🎓 **[Sazonalidade](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

A sazonalidade é definida como flutuações periódicas, como, por exemplo, a afluência durante as épocas festivas, que pode afetar as vendas. [Veja](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) como diferentes tipos de gráficos apresentam a sazonalidade nos dados.

🎓 **Valores atípicos**

Os valores atípicos afastam-se bastante da variação padrão dos dados.

🎓 **Ciclo de longo prazo**

Independentemente da sazonalidade, os dados podem apresentar um ciclo de longo prazo, como uma recessão económica que dure mais de um ano.

🎓 **Variância constante**

Ao longo do tempo, alguns dados apresentam flutuações constantes, como o consumo de energia durante o dia e a noite.

🎓 **Alterações abruptas**

Os dados podem apresentar uma alteração abrupta que poderá exigir uma análise mais aprofundada. Por exemplo, o encerramento abrupto de empresas devido à COVID provocou alterações nos dados.

✅ Eis um [exemplo de gráfico de série temporal](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) que mostra os gastos diários em moeda do jogo ao longo de alguns anos. Consegue identificar neste conjunto de dados alguma das características acima indicadas?

![Gastos em moeda do jogo](../../../../translated_images/pt-PT/currency.e7429812bfc8c608.webp)

## Exercício — primeiros passos com dados de consumo de energia

Vamos procurar padrões no consumo de energia passado que nos possam ajudar a prever o consumo futuro.

> Os dados deste exemplo foram retirados da competição de previsão GEFCom2014. Consistem em valores horários de carga elétrica e temperatura ao longo de 3 anos, entre 2012 e 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli e Rob J. Hyndman, «Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond», International Journal of Forecasting, vol. 32, n.º 3, pp. 896–913, julho-setembro de 2016.

1. Na `working` desta lição, abra o _notebook.ipynb_ ficheiro. Comece por adicionar bibliotecas que o ajudarão a carregar e visualizar os dados

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Nota: está a utilizar os ficheiros da pasta `common` incluída, que configuram o seu ambiente e tratam da transferência dos dados.

2. Em seguida, examine os dados como um dataframe, chamando `load_data()` e `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Pode ver que existem duas colunas, que representam a data e a carga:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Agora, represente os dados graficamente, chamando `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![gráfico de energia](../../../../translated_images/pt-PT/energy-plot.5fdac3f397a910bc.webp)

4. Agora, represente graficamente a primeira semana de julho de 2014, fornecendo-a como entrada para `energy` no padrão `[from date]: [to date]` :

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![julho](../../../../translated_images/pt-PT/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

Na próxima lição, irá criar um modelo ARIMA para gerar algumas previsões.

---

## 🚀 Desafio

Faça uma lista de todos os setores e áreas de investigação que lhe ocorram e que poderiam beneficiar da previsão de séries temporais. Consegue pensar numa aplicação destas técnicas nas artes? Na econometria? Na ecologia? No comércio a retalho? Na indústria? Nas finanças? Em que outras áreas?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Revisão e estudo autónomo

Embora não as abordemos aqui, por vezes utilizam-se redes neuronais para melhorar os métodos clássicos de previsão de séries temporais. Saiba mais sobre elas [neste artigo](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Trabalho

[Visualize mais algumas séries temporais](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->