# Introdução à previsão de séries temporais

![Resumo de séries temporais em um sketchnote](../../../../translated_images/pt-BR/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote por [Tomomi Imura](https://www.twitter.com/girlie_mac)

Nesta lição e na próxima, você aprenderá um pouco sobre previsão de séries temporais, uma parte interessante e valiosa do repertório de um cientista de ML, embora menos conhecida do que outros tópicos. A previsão de séries temporais é uma espécie de “bola de cristal”: com base no desempenho passado de uma variável, como o preço, você pode prever seu possível valor futuro.

[![Introdução à previsão de séries temporais](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Clique na imagem acima para assistir a um vídeo sobre previsão de séries temporais

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/41)

É uma área útil e interessante, com valor real para os negócios, dada sua aplicação direta a problemas de precificação, estoque e cadeia de suprimentos. Embora técnicas de deep learning tenham começado a ser usadas para obter mais insights e prever melhor o desempenho futuro, a previsão de séries temporais continua sendo uma área bastante orientada por técnicas clássicas de ML.

> O útil currículo de séries temporais da Penn State pode ser encontrado [aqui](https://online.stat.psu.edu/stat510/Lesson01)

## Introdução

Imagine que você mantenha um conjunto de parquímetros inteligentes que fornecem dados sobre a frequência e a duração do uso ao longo do tempo.

> E se você pudesse prever, com base no desempenho passado do parquímetro, seu valor futuro de acordo com as leis da oferta e da demanda?

Prever com precisão quando agir para alcançar seu objetivo é um desafio que pode ser enfrentado com a previsão de séries temporais. As pessoas não ficariam felizes em pagar mais nos horários de pico, quando procuram uma vaga, mas essa seria uma maneira garantida de gerar receita para limpar as ruas!

Vamos explorar alguns tipos de algoritmos de séries temporais e começar um notebook para limpar e preparar alguns dados. Os dados que você analisará foram obtidos da competição de previsão GEFCom2014. Eles consistem em valores horários de carga elétrica e temperatura ao longo de 3 anos, entre 2012 e 2014. Com base nos padrões históricos de carga elétrica e temperatura, você pode prever valores futuros de carga elétrica.

Nesta lição, você vai plotar a carga histórica em vez de fazer uma previsão. Para uma previsão simples com uma hora de antecedência, você poderia usar a carga desta hora como previsão para a próxima hora. Isso fornece uma **referência**: previsão simples para comparar com um modelo.

## Algumas definições

Ao encontrar o termo “série temporal”, você precisa entender seu uso em vários contextos diferentes.

🎓 **Série temporal**

Em matemática, “uma série temporal é uma sequência de pontos de dados indexados (ou listados ou representados em gráfico) em ordem cronológica. Mais comumente, uma série temporal é uma sequência obtida em pontos sucessivos e igualmente espaçados no tempo.” Um exemplo de série temporal é o valor diário de fechamento do [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). O uso de gráficos de séries temporais e de modelagem estatística é comum no processamento de sinais, na previsão do tempo, na previsão de terremotos e em outras áreas nas quais os eventos ocorrem e os pontos de dados podem ser representados ao longo do tempo.

🎓 **Análise de séries temporais**

A análise de séries temporais é a análise dos dados de séries temporais mencionados acima. Os dados de séries temporais podem assumir formas distintas, incluindo “séries temporais interrompidas”, que detectam padrões na evolução de uma série temporal antes e depois de um evento que a interrompe. O tipo de análise necessário para a série temporal depende da natureza dos dados. Os próprios dados de séries temporais podem assumir a forma de sequências de números ou caracteres.

A análise a ser realizada usa uma variedade de métodos, incluindo métodos no domínio da frequência e no domínio do tempo, lineares e não lineares, entre outros. [Saiba mais](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) sobre as muitas maneiras de analisar esse tipo de dado.

🎓 **Previsão de séries temporais**

A previsão de séries temporais consiste em usar um modelo para prever valores futuros com base nos padrões exibidos por dados coletados anteriormente. Embora seja possível usar modelos de regressão para explorar dados de séries temporais, com índices de tempo como variáveis x em um gráfico, esses dados são mais bem analisados usando tipos especiais de modelos.

Os dados de séries temporais são uma lista de observações ordenadas, ao contrário dos dados que podem ser analisados por regressão linear. O tipo mais comum é ARIMA, sigla de “Autoregressive Integrated Moving Average” (média móvel integrada autorregressiva).

[Os modelos ARIMA](https://online.stat.psu.edu/stat510/Lesson01) “relacionam o valor atual de uma série aos valores passados e aos erros de previsão anteriores”. Eles são mais adequados para analisar dados no domínio do tempo, nos quais os dados são ordenados ao longo do tempo.

> Há vários tipos de modelos ARIMA, sobre os quais você pode aprender [aqui](https://people.duke.edu/~rnau/411arim.htm) e que você verá na próxima lição.

Na próxima lição, você criará um modelo ARIMA usando [Séries temporais univariadas](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), que se concentram em uma variável cujo valor muda ao longo do tempo. Um exemplo desse tipo de dado é [este conjunto de dados](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) que registra a concentração mensal de CO2 no Observatório de Mauna Loa:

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

Ao observar dados de séries temporais, você pode notar que eles têm [certas características](https://online.stat.psu.edu/stat510/Lesson01) que precisam ser levadas em conta e atenuadas para que seus padrões sejam mais bem compreendidos. Se você considerar que os dados de séries temporais podem fornecer um “sinal” que deseja analisar, essas características podem ser consideradas “ruído”. Muitas vezes, será necessário reduzir esse “ruído”, compensando algumas dessas características com técnicas estatísticas.

Aqui estão alguns conceitos que você deve conhecer para trabalhar com séries temporais:

🎓 **Tendências**

As tendências são definidas como aumentos e diminuições mensuráveis ao longo do tempo. [Leia mais](https://machinelearningmastery.com/time-series-trends-in-python). No contexto de séries temporais, trata-se de como identificar e, se necessário, remover tendências da sua série temporal.

🎓 **[Sazonalidade](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

A sazonalidade é definida como flutuações periódicas, como a correria das festas de fim de ano que pode afetar as vendas, por exemplo. [Confira](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) como diferentes tipos de gráficos apresentam a sazonalidade nos dados.

🎓 **Valores discrepantes**

Os valores discrepantes estão muito distantes da variação padrão dos dados.

🎓 **Ciclo de longo prazo**

Independentemente da sazonalidade, os dados podem apresentar um ciclo de longo prazo, como uma recessão econômica que dure mais de um ano.

🎓 **Variância constante**

Com o tempo, alguns dados apresentam flutuações constantes, como o consumo de energia durante o dia e a noite.

🎓 **Mudanças abruptas**

Os dados podem apresentar uma mudança abrupta que talvez precise de uma análise mais aprofundada. Por exemplo, o fechamento repentino de empresas devido à COVID causou mudanças nos dados.

✅ Aqui está um [gráfico de série temporal de exemplo](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) que mostra a quantidade diária de moeda gasta no jogo ao longo de alguns anos. Você consegue identificar nesse dado alguma das características listadas acima?

![Gasto de moeda no jogo](../../../../translated_images/pt-BR/currency.e7429812bfc8c608.webp)

## Exercício — começando com dados de consumo de energia

Vamos procurar padrões no consumo de energia passado que possam nos ajudar a prever o consumo futuro.

> Os dados deste exemplo foram obtidos da competição de previsão GEFCom2014. Eles consistem em valores horários de carga elétrica e temperatura ao longo de 3 anos, entre 2012 e 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli e Rob J. Hyndman, “Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond”, International Journal of Forecasting, vol. 32, nº 3, pp. 896–913, julho–setembro de 2016.

1. Na `working` pasta desta lição, abra o _notebook.ipynb_ arquivo. Comece adicionando bibliotecas que ajudarão você a carregar e visualizar os dados

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Observação: você está usando os arquivos da `common` pasta incluída, que configura seu ambiente e cuida do download dos dados.

2. Em seguida, examine os dados como um dataframe chamando `load_data()` e `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Você pode ver que há duas colunas que representam a data e a carga:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Agora, plote os dados chamando `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![gráfico de energia](../../../../translated_images/pt-BR/energy-plot.5fdac3f397a910bc.webp)

4. Agora, plote a primeira semana de julho de 2014, fornecendo-a como entrada para o `energy` em `[from date]: [to date]` padrão:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![julho](../../../../translated_images/pt-BR/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

Na próxima lição, você criará um modelo ARIMA para gerar algumas previsões.

---

## 🚀 Desafio

Faça uma lista de todos os setores e áreas de investigação que você consegue imaginar que se beneficiariam da previsão de séries temporais. Você consegue pensar em uma aplicação dessas técnicas nas artes? Em econometria? Ecologia? Varejo? Indústria? Finanças? Em que outros campos?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Revisão e estudo individual

Embora não sejam abordadas aqui, às vezes as redes neurais são usadas para aprimorar métodos clássicos de previsão de séries temporais. Leia mais sobre elas [neste artigo](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Tarefa

[Visualize mais algumas séries temporais](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->