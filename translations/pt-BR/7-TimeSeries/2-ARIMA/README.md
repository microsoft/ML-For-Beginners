# Previsão de séries temporais com ARIMA

Na lição anterior, você aprendeu um pouco sobre previsão de séries temporais e carregou um conjunto de dados que mostra as flutuações da carga elétrica ao longo de um período.

[![Introdução ao ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Clique na imagem acima para assistir a um vídeo: Uma breve introdução aos modelos ARIMA. O exemplo é feito em R, mas os conceitos são universais.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Introdução

Nesta lição, você conhecerá uma maneira específica de criar modelos com [ARIMA: *A*uto*R*egressivo *I*ntegrado *M*óvel *M*édia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Os modelos ARIMA são particularmente adequados para ajustar dados que apresentam [não estacionariedade](https://wikipedia.org/wiki/Stationary_process).

## Conceitos gerais

Para trabalhar com ARIMA, você precisa conhecer alguns conceitos:

- 🎓 **Estacionariedade**. No contexto estatístico, estacionariedade se refere a dados cuja distribuição não muda quando deslocada no tempo. Dados não estacionários, portanto, apresentam flutuações devido a tendências que precisam ser transformadas para serem analisadas. A sazonalidade, por exemplo, pode introduzir flutuações nos dados e pode ser eliminada por um processo de "diferenciação sazonal".

- 🎓 **[Diferenciação](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. No contexto estatístico, a diferenciação de dados é o processo de transformar dados não estacionários em estacionários, removendo sua tendência não constante. "A diferenciação remove as mudanças no nível de uma série temporal, eliminando tendência e sazonalidade e, consequentemente, estabilizando a média da série temporal." [Artigo de Shixiong et al.](https://arxiv.org/abs/1904.07632)

## ARIMA no contexto de séries temporais

Vamos analisar as partes do ARIMA para entender melhor como ele nos ajuda a modelar séries temporais e fazer previsões com base nelas.

- **AR — de autorregressivo**. Modelos autorregressivos, como o nome sugere, olham para trás no tempo para analisar valores anteriores dos dados e fazer suposições sobre eles. Esses valores anteriores são chamados de "defasagens". Um exemplo seriam dados que mostram as vendas mensais de lápis. O total de vendas de cada mês seria considerado uma "variável em evolução" no conjunto de dados. Esse modelo é construído como "a variável em evolução de interesse é regredida sobre seus próprios valores defasados (isto é, valores) anteriores". [Wikipédia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — de integrado**. Ao contrário dos modelos "ARMA", semelhantes a ele, o "I" em ARIMA se refere ao seu aspecto *[integrado](https://wikipedia.org/wiki/Order_of_integration)* . Os dados são "integrados" quando etapas de diferenciação são aplicadas para eliminar a não estacionariedade.

- **MA — de média móvel**. O aspecto de [média móvel](https://wikipedia.org/wiki/Moving-average_model) desse modelo se refere à variável de saída, que é determinada pela observação dos valores atuais e passados das defasagens.

Em resumo: o ARIMA é usado para ajustar um modelo à forma específica dos dados de séries temporais da maneira mais próxima possível.

## Exercício — criar um modelo ARIMA

Abra a pasta [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) desta lição e encontre o arquivo [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Execute o notebook para carregar a biblioteca `statsmodels` Python; você precisará dela para os modelos ARIMA.

1. Carregue as bibliotecas necessárias

1. Agora, carregue mais algumas bibliotecas úteis para plotar os dados:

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

1. Carregue os dados do arquivo `/data/energy.csv` em um dataframe do Pandas e dê uma olhada:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Plote todos os dados de energia disponíveis de janeiro de 2012 a dezembro de 2014. Não deve haver surpresas, pois vimos esses dados na última lição:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Agora, vamos criar um modelo!

### Crie conjuntos de dados de treinamento e teste

Divida as leituras horárias por tempo, sem embaralhá-las. Comece com as leituras mais antigas para o treinamento e, em seguida, compare as previsões com leituras posteriores, que ainda não estavam disponíveis quando cada previsão foi feita.

1. Use o período de 1º de novembro a 29 de dezembro de 2014 para o treinamento. Reserve as 48 horas finais, 30 e 31 de dezembro, para o teste:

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

    ![dados de treinamento e teste](../../../../translated_images/pt-BR/train-test.8928d14e5b91fc94.webp)

### Prepare os dados para o treinamento

Agora, prepare os dados para o treinamento filtrando e escalando os dados. Filtre o conjunto de dados para incluir apenas os períodos e as colunas necessários e faça o escalonamento para que os dados sejam projetados no intervalo de 0 a 1.

1. Filtre o conjunto de dados original para incluir apenas os períodos mencionados para cada conjunto e somente a coluna necessária, 'load', além da data:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Você pode ver as dimensões dos dados:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Escale os dados para que fiquem no intervalo (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Visualize os dados originais e os escalados:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![originais](../../../../translated_images/pt-BR/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/pt-BR/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Agora que você calibraram os dados escalados, também pode escalar os dados de teste:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implemente o ARIMA

É hora de implementar o ARIMA! Agora você usará a biblioteca `statsmodels` que instalou anteriormente.

Agora, siga algumas etapas

   1. Defina o modelo chamando `SARIMAX()` e passando os parâmetros do modelo: p, d e q, além de P, D e Q.
   2. Prepare o modelo para os dados de treinamento chamando a função fit() .
   3. Faça previsões chamando a função `forecast()` e especificando o número de etapas (que `horizon`) serão previstas.

> 🎓 Para que servem todos esses parâmetros? Em um modelo ARIMA, são usados 3 parâmetros para ajudar a modelar os principais aspectos de uma série temporal: sazonalidade, tendência e ruído. Esses parâmetros são:

`p`: o parâmetro associado ao aspecto autorregressivo do modelo, que incorpora valores *passados* .
`d`: o parâmetro associado à parte integrada do modelo, que afeta a quantidade de *diferenciação* (🎓 lembra da diferenciação 👆?) a ser aplicada a uma série temporal.
`q`: o parâmetro associado à parte de média móvel do modelo.

> Observação: se os seus dados tiverem um aspecto sazonal — como é o caso aqui —, usamos um modelo ARIMA sazonal (SARIMA). Nesse caso, você precisará usar outro conjunto de parâmetros: `P`, `D`, e `Q` que descrevem as mesmas associações que `p`, `d`, e `q`, mas correspondem aos componentes sazonais do modelo.

1. Comece definindo o valor do horizonte desejado. Vamos tentar 3 horas:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Escolher os melhores valores para os parâmetros de um modelo ARIMA pode ser desafiador, pois é um processo um tanto subjetivo e demorado. Você pode considerar usar uma função `auto_arima()` da biblioteca [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Por enquanto, tente algumas seleções manuais para encontrar um bom modelo.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Uma tabela de resultados será exibida.

Você criou seu primeiro modelo! Agora precisamos encontrar uma maneira de avaliá-lo.

### Avalie seu modelo

O resumo acima descreve um ajuste aos dados de treinamento. Para ver como o modelo prevê as horas seguintes, use a avaliação **walk-forward**. O loop abaixo ajusta um modelo às 720 leituras horárias mais recentes e prevê as três horas seguintes antes de conhecer qualquer uma das respectivas cargas.

Depois de cada previsão, adicione apenas a primeira carga recém-observada e remova a leitura mais antiga. A próxima previsão começa uma hora depois, não três horas depois. Isso mantém o mesmo tamanho da janela de treinamento, embora reajustar o modelo a cada etapa leve tempo.

1. Primeiro, crie um ponto de dados de teste para cada etapa de HORIZON.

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

1. Faça previsões com os dados de teste usando essa abordagem de janela deslizante em um loop com o tamanho do comprimento dos dados de teste:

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

    Você pode acompanhar o treinamento:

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

    Saída
    |     |            | carimbo de data/hora | h   | previsão | real   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Verifique a precisão do modelo

Verifique a precisão do modelo testando o erro percentual absoluto médio (MAPE) de todas as previsões.

> **🧮 Mostre a matemática**
>
> ![MAPE](../../../../translated_images/pt-BR/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) é usado para mostrar a precisão das previsões como uma proporção definida pela fórmula acima. A diferença entre o valor real<sub>t</sub> e o previsto<sub>t</sub> é dividida pelo valor real<sub>t</sub>. "O valor absoluto desse cálculo é somado para cada ponto previsto no tempo e dividido pelo número de pontos ajustados n." [Wikipédia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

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

1. Imprima o MAPE da previsão de várias etapas:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Quanto menor o MAPE, melhor. Como referência, tente prever a última carga observada para as três horas de cada previsão. Compare o erro com o do modelo para as mesmas horas de teste, um horizonte de previsão de cada vez.

1. Mas, como sempre, é mais fácil visualizar esse tipo de medida de precisão. Então, vamos plotá-la:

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

    ![um modelo de série temporal](../../../../translated_images/pt-BR/accuracy.2c47fe1bf15f44b3.webp)

Em quais pontos a previsão acompanha de perto a carga e em quais deixa de captar um pico?

---

## 🚀Desafio

Investigue maneiras de testar a precisão de um modelo de série temporal. Nesta lição, abordamos o MAPE, mas será que há outros métodos que você poderia usar? Pesquise-os e faça anotações. Você pode encontrar um documento útil [aqui](https://otexts.com/fpp2/accuracy.html)

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Revisão e estudo individual

Esta lição aborda apenas o básico da previsão de séries temporais com ARIMA. Reserve um tempo para aprofundar seus conhecimentos explorando [este repositório](https://microsoft.github.io/forecasting/) e seus vários tipos de modelos para aprender outras maneiras de criar modelos de séries temporais.

## Atividade

[Um novo modelo ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->