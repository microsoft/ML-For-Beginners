# Previsão de séries temporais com ARIMA

Na lição anterior, aprendeu um pouco sobre a previsão de séries temporais e carregou um conjunto de dados que mostra as flutuações da carga elétrica ao longo de um período.

[![Introdução ao ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Clique na imagem acima para ver um vídeo: uma breve introdução aos modelos ARIMA. O exemplo é feito em R, mas os conceitos são universais.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Introdução

Nesta lição, vai descobrir uma forma específica de criar modelos com [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Os modelos ARIMA são particularmente adequados para ajustar dados que apresentam [não estacionariedade](https://wikipedia.org/wiki/Stationary_process).

## Conceitos gerais

Para poder trabalhar com ARIMA, há alguns conceitos que precisa de conhecer:

- 🎓 **Estacionariedade**. Do ponto de vista estatístico, a estacionariedade refere-se a dados cuja distribuição não se altera quando são deslocados no tempo. Os dados não estacionários apresentam, por isso, flutuações causadas por tendências que têm de ser transformadas para poderem ser analisadas. A sazonalidade, por exemplo, pode introduzir flutuações nos dados e pode ser eliminada através de um processo de «diferenciação sazonal».

- 🎓 **[Diferenciação](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Do ponto de vista estatístico, a diferenciação dos dados refere-se ao processo de transformar dados não estacionários em dados estacionários, removendo a tendência não constante. «A diferenciação elimina as alterações no nível de uma série temporal, removendo a tendência e a sazonalidade e, consequentemente, estabilizando a média da série temporal.» [Artigo de Shixiong et al.](https://arxiv.org/abs/1904.07632)

## ARIMA no contexto das séries temporais

Vamos analisar as partes do ARIMA para compreender melhor como nos ajuda a modelar séries temporais e a fazer previsões com base nelas.

- **AR — de autorregressivo**. Os modelos autorregressivos, como o nome indica, olham para trás no tempo para analisar valores anteriores dos dados e fazer suposições sobre eles. Estes valores anteriores chamam-se «desfasamentos». Um exemplo seriam dados que mostram as vendas mensais de lápis. O total de vendas de cada mês seria considerado uma «variável evolutiva» no conjunto de dados. Este modelo é construído como «a variável evolutiva de interesse é regredida sobre os seus próprios valores desfasados (isto é, valores) anteriores». [Wikipédia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — de integrado**. Ao contrário dos modelos semelhantes «ARMA», o «I» em ARIMA refere-se ao seu aspeto *[integrado](https://wikipedia.org/wiki/Order_of_integration)* . Os dados são «integrados» quando se aplicam etapas de diferenciação para eliminar a não estacionariedade.

- **MA — de média móvel**. O [aspeto de média móvel](https://wikipedia.org/wiki/Moving-average_model) deste modelo refere-se à variável de saída, que é determinada através da observação dos valores atuais e anteriores dos desfasamentos.

Em suma: o ARIMA é utilizado para ajustar um modelo, tanto quanto possível, à forma específica dos dados de séries temporais.

## Exercício — criar um modelo ARIMA

Abra a pasta [_/de trabalho_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) desta lição e localize o ficheiro [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Execute o notebook para carregar a biblioteca `statsmodels` de Python; vai precisar dela para os modelos ARIMA.

1. Carregue as bibliotecas necessárias

1. Agora, carregue mais algumas bibliotecas úteis para representar os dados:

    ```python
    import os
    import warnings
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import datetime as dt
    import math

    from pandas.plotting import autocorrelation_plot
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.preprocessing import MinMaxScaler
    from common.utils import load_data, mape
    from IPython.display import Image

    %matplotlib inline
    pd.options.display.float_format = '{:,.2f}'.format
    np.set_printoptions(precision=2)
    warnings.filterwarnings("ignore") # specify to ignore warning messages
    ```

1. Carregue os dados do ficheiro `/data/energy.csv` para um dataframe do Pandas e observe-os:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Represente todos os dados de energia disponíveis, de janeiro de 2012 a dezembro de 2014. Não deverá haver surpresas, pois já vimos estes dados na lição anterior:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Agora, vamos criar um modelo!

### Criar conjuntos de treino e teste

Separe as leituras horárias por tempo, sem as baralhar. Comece pelas leituras mais antigas para o treino e, em seguida, verifique as previsões com base em leituras posteriores, que ainda não estavam disponíveis quando cada previsão foi feita.

1. Utilize os dados de 1 de novembro a 29 de dezembro de 2014 para o treino. Reserve as últimas 48 horas, 30 e 31 de dezembro, para o teste:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Visualize as diferenças:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![dados de treino e de teste](../../../../translated_images/pt-PT/train-test.8928d14e5b91fc94.webp)

### Preparar os dados para o treino

Agora, tem de preparar os dados para o treino através da filtragem e do escalonamento. Filtre o conjunto de dados para incluir apenas os períodos e as colunas necessários e escale os dados para garantir que são mapeados para o intervalo 0,1.

1. Filtre o conjunto de dados original para incluir apenas os períodos anteriormente indicados em cada conjunto e apenas a coluna necessária «load», além da data:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Pode ver a forma dos dados:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Escale os dados para ficarem no intervalo (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Visualize os dados originais e os dados escalados:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![originais](../../../../translated_images/pt-PT/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/pt-PT/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Agora que escalou os dados de treino, pode escalar os dados de teste:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implementar o ARIMA

Está na altura de implementar o ARIMA! Agora, vai utilizar a biblioteca `statsmodels` que instalou anteriormente.

Agora, tem de seguir várias etapas

   1. Defina o modelo chamando `SARIMAX()` e transmitindo os parâmetros do modelo: p, d e q, e P, D e Q.
   2. Prepare o modelo para os dados de treino chamando a função fit() .
   3. Faça previsões chamando a função `forecast()` e especificando o número de etapas (que `horizon`) deve prever.

> 🎓 Para que servem todos estes parâmetros? Num modelo ARIMA, há 3 parâmetros utilizados para ajudar a modelar os principais aspetos de uma série temporal: sazonalidade, tendência e ruído. Estes parâmetros são:

`p`: o parâmetro associado ao aspeto autorregressivo do modelo, que incorpora os valores *passados* .
`d`: o parâmetro associado à parte integrada do modelo, que afeta a quantidade de *diferenciação* (🎓 lembra-se da diferenciação 👆?) a aplicar a uma série temporal.
`q`: o parâmetro associado à parte de média móvel do modelo.

> Nota: se os seus dados tiverem uma componente sazonal — como é o caso —, utilizamos um modelo ARIMA sazonal (SARIMA). Nesse caso, tem de utilizar outro conjunto de parâmetros: `P`, `D`, e `Q` que descrevem as mesmas relações que `p`, `d`, e `q`, mas correspondem às componentes sazonais do modelo.

1. Comece por definir o horizonte que preferir. Vamos experimentar 3 horas:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Selecionar os melhores valores para os parâmetros de um modelo ARIMA pode ser difícil, pois é algo subjetivo e demorado. Pode considerar a utilização de uma função `auto_arima()` da biblioteca [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Por agora, experimente algumas seleções manuais para encontrar um bom modelo.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    É apresentada uma tabela de resultados.

Criou o seu primeiro modelo! Agora, precisamos de encontrar uma forma de o avaliar.

### Avaliar o modelo

O resumo acima descreve um ajuste aos dados de treino. Para ver até que ponto o modelo prevê bem as horas seguintes, utilize a **avaliação progressiva**. O ciclo abaixo ajusta um modelo às 720 leituras horárias mais recentes e prevê as três horas seguintes, antes de conhecer os valores de carga dessas horas.

Após cada previsão, adicione apenas a primeira carga recém-observada e remova a leitura mais antiga. A previsão seguinte começa uma hora mais tarde, não três horas mais tarde. Isto mantém o tamanho da janela de treino, embora reajustar o modelo em cada etapa demore algum tempo.

1. Primeiro, crie um ponto de dados de teste para cada etapa HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | carga | carga+1 | carga+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Faça previsões para os dados de teste utilizando esta abordagem de janela deslizante num ciclo com o comprimento dos dados de teste:

    ```python
    %%time
    training_window = 720 # dedicate 30 days (720 hours) for training

    train_ts = train['load']
    test_ts = test_shifted

    history = [x for x in train_ts]
    history = history[(-training_window):]

    predictions = list()

    order = (2, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    for t in range(test_ts.shape[0]):
        model = SARIMAX(endog=history, order=order, seasonal_order=seasonal_order)
        model_fit = model.fit()
        yhat = model_fit.forecast(steps = HORIZON)
        predictions.append(yhat)
        obs = list(test_ts.iloc[t])
        # move the training window
        history.append(obs[0])
        history.pop(0)
        print(test_ts.index[t])
        print(t+1, ': predicted =', yhat, 'expected =', obs)
    ```

    Pode acompanhar o processo de treino:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Compare as previsões com a carga real:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Resultado
    |     |            | carimbo de data/hora | h   | previsão | real   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Verificar a precisão do modelo

Verifique a precisão do modelo testando o erro percentual absoluto médio (MAPE) para todas as previsões.

> **🧮 Mostre-me a matemática**
>
> ![MAPE](../../../../translated_images/pt-PT/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) é utilizado para indicar a precisão da previsão como um rácio definido pela fórmula acima. A diferença entre o valor real<sub>t</sub> e o valor previsto<sub>t</sub> é dividida pelo valor real<sub>t</sub>. «O valor absoluto deste cálculo é somado para cada instante previsto e dividido pelo número de pontos ajustados n.» [Wikipédia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Expresse a equação em código:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Calcule o MAPE de uma etapa:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE da previsão de uma etapa:  0.5570581332313952 %

1. Apresente o MAPE da previsão de várias etapas:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Um MAPE mais baixo é melhor. Como referência, experimente prever a última carga observada para todas as três horas de cada previsão. Compare o erro dessa abordagem com o erro do modelo para as mesmas horas de teste, um horizonte de previsão de cada vez.

1. Mas, como sempre, é mais fácil ver este tipo de medição da precisão visualmente, por isso vamos representá-la num gráfico:

    ```python
    if(HORIZON == 1):
        ## Plotting single step forecast
        eval_df.plot(x='timestamp', y=['actual', 'prediction'], style=['r', 'b'], figsize=(15, 8))

    else:
        ## Plotting multi step forecast
        plot_df = eval_df[(eval_df.h=='t+1')][['timestamp', 'actual']]
        for t in range(1, HORIZON+1):
            plot_df['t+'+str(t)] = eval_df[(eval_df.h=='t+'+str(t))]['prediction'].values

        fig = plt.figure(figsize=(15, 8))
        ax = fig.add_subplot(111)
        ax.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![um modelo de série temporal](../../../../translated_images/pt-PT/accuracy.2c47fe1bf15f44b3.webp)

Em que pontos é que a previsão acompanha de perto a carga e em que pontos falha um pico?

---

## 🚀Desafio

Explore as formas de testar a precisão de um modelo de séries temporais. Nesta lição, abordamos o MAPE, mas haverá outros métodos que possa utilizar? Pesquise-os e faça anotações. Pode encontrar um documento útil [aqui](https://otexts.com/fpp2/accuracy.html)

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Revisão e estudo autónomo

Esta lição aborda apenas os conceitos básicos da previsão de séries temporais com ARIMA. Dedique algum tempo a aprofundar os seus conhecimentos explorando [este repositório](https://microsoft.github.io/forecasting/) e os seus vários tipos de modelos para aprender outras formas de criar modelos de séries temporais.

## Tarefa

[Um novo modelo ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->