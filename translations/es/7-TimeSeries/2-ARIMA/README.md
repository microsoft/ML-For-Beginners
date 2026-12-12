# Pronóstico de series temporales con ARIMA

En la lección anterior, aprendiste un poco sobre el pronóstico de series temporales y cargaste un conjunto de datos que muestra las fluctuaciones de la carga eléctrica durante un período de tiempo.

[![Introducción a ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Haz clic en la imagen de arriba para ver un video: una breve introducción a los modelos ARIMA. El ejemplo está hecho en R, pero los conceptos son universales.

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Introducción

En esta lección, descubrirás una forma específica de crear modelos con [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Los modelos ARIMA son especialmente adecuados para ajustar datos que muestran [no estacionariedad](https://wikipedia.org/wiki/Stationary_process).

## Conceptos generales

Para poder trabajar con ARIMA, hay algunos conceptos que debes conocer:

- 🎓 **Estacionariedad**. En el contexto estadístico, la estacionariedad se refiere a datos cuya distribución no cambia al desplazarse en el tiempo. Por lo tanto, los datos no estacionarios muestran fluctuaciones debidas a tendencias que deben transformarse para poder analizarlos. La estacionalidad, por ejemplo, puede introducir fluctuaciones en los datos y se puede eliminar mediante un proceso de «diferenciación estacional».

- 🎓 **[Diferenciación](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. En el contexto estadístico, la diferenciación de datos se refiere al proceso de transformar datos no estacionarios para hacerlos estacionarios, eliminando su tendencia no constante. «La diferenciación elimina los cambios en el nivel de una serie temporal, suprimiendo la tendencia y la estacionalidad y, por consiguiente, estabilizando la media de la serie temporal». [Artículo de Shixiong et al.](https://arxiv.org/abs/1904.07632)

## ARIMA en el contexto de las series temporales

Desglosemos las partes de ARIMA para entender mejor cómo nos ayuda a modelar series temporales y a hacer predicciones sobre ellas.

- **AR: autorregresivo (AutoRegressive)**. Los modelos autorregresivos, como su nombre indica, miran «hacia atrás» en el tiempo para analizar valores anteriores de los datos y hacer suposiciones sobre ellos. Estos valores anteriores se llaman «retardos». Por ejemplo, supongamos que los datos muestran las ventas mensuales de lápices. El total de ventas de cada mes se consideraría una «variable evolutiva» en el conjunto de datos. Este modelo se construye como «la variable evolutiva de interés se regresa sobre sus propios valores retardados (es decir, valores anteriores) .» [Wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I: integrado (Integrated)**. A diferencia de los modelos «ARMA», que son similares, la «I» de ARIMA se refiere a su *[aspecto integrado](https://wikipedia.org/wiki/Order_of_integration)* . Los datos están «integrados» cuando se aplican pasos de diferenciación para eliminar la no estacionariedad.

- **MA: media móvil (Moving Average)**. El [aspecto de media móvil](https://wikipedia.org/wiki/Moving-average_model) de este modelo se refiere a la variable de salida, que se determina observando los valores actuales y anteriores de los retardos.

En resumen: ARIMA se utiliza para ajustar un modelo lo mejor posible a la forma particular de los datos de series temporales.

## Ejercicio: crear un modelo ARIMA

Abre la [_/carpeta de trabajo_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) de esta lección y busca el archivo [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Ejecuta el cuaderno para cargar la `statsmodels` biblioteca de Python; la necesitarás para los modelos ARIMA.

1. Carga las bibliotecas necesarias

1. Ahora, carga algunas bibliotecas más que sirven para graficar datos:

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

1. Carga los datos del `/data/energy.csv` archivo en un dataframe de Pandas y échales un vistazo:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Grafica todos los datos de energía disponibles desde enero de 2012 hasta diciembre de 2014. No debería haber sorpresas, ya que vimos estos datos en la lección anterior:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Ahora, creemos un modelo!

### Crea conjuntos de entrenamiento y prueba

Ahora que has cargado los datos, puedes separarlos en conjuntos de entrenamiento y prueba. Entrenarás el modelo con el conjunto de entrenamiento. Como siempre, cuando el modelo haya terminado de entrenarse, evaluarás su precisión con el conjunto de prueba. Debes asegurarte de que el conjunto de prueba abarque un período posterior al del conjunto de entrenamiento, para que el modelo no obtenga información de períodos futuros.

1. Asigna al conjunto de entrenamiento un período de dos meses, del 1 de septiembre al 31 de octubre de 2014. El conjunto de prueba incluirá los dos meses comprendidos entre el 1 de noviembre y el 31 de diciembre de 2014:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

    Como estos datos reflejan el consumo diario de energía, presentan un patrón estacional marcado, pero el consumo se parece más al de los días más recientes.

1. Visualiza las diferencias:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![datos de entrenamiento y de prueba](../../../../translated_images/es/train-test.8928d14e5b91fc94.webp)

    Therefore, using a relatively small window of time for training the data should be sufficient.

    > Note: Since the function we use to fit the ARIMA model uses in-sample validation during fitting, we will omit validation data.

### Prepara los datos para el entrenamiento

Ahora debes preparar los datos para el entrenamiento, filtrándolos y escalándolos. Filtra el conjunto de datos para incluir solo los períodos y las columnas que necesitas, y escala los datos para que queden dentro del intervalo de 0 a 1.

1. Filtra el conjunto de datos original para incluir únicamente los períodos mencionados para cada conjunto y solo la columna necesaria, «load», además de la fecha:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Puedes ver la forma de los datos:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Escala los datos para que estén dentro del rango (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Visualiza los datos originales y los escalados:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![originales](../../../../translated_images/es/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/es/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Ahora que has ajustado la escala de los datos, puedes escalar los datos de prueba:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implementa ARIMA

Es hora de implementar ARIMA! Ahora usarás la biblioteca `statsmodels` que instalaste antes.

Ahora debes seguir varios pasos

   1. Define el modelo llamando a `SARIMAX()` y pasando los parámetros del modelo: p, d y q, así como P, D y Q.
   2. Prepara el modelo para los datos de entrenamiento llamando a la función() fit
   3. Haz predicciones llamando a la función `forecast()` y especificando el número de pasos (que `horizon`) se pronosticarán.

> 🎓 ¿Para qué sirven todos estos parámetros? En un modelo ARIMA se usan 3 parámetros para modelar los principales aspectos de una serie temporal: estacionalidad, tendencia y ruido. Estos parámetros son:

`p`: el parámetro asociado al componente autorregresivo del modelo, que incorpora *valores* anteriores.
`d`: el parámetro asociado a la parte integrada del modelo, que determina la cantidad de *diferenciación* (🎓 ¿Recuerdas la diferenciación 👆?) que se aplica a una serie temporal.
`q`: el parámetro asociado al componente de media móvil del modelo.

> Nota: Si tus datos tienen un componente estacional —como ocurre en este caso—, usamos un modelo ARIMA estacional (SARIMA). En ese caso, debes usar otro conjunto de parámetros: `P`, `D`, y `Q` que describen las mismas asociaciones que `p`, `d`, y `q`, pero corresponden a los componentes estacionales del modelo.

1. Empieza por establecer el horizonte que prefieras. Probemos con 3 horas:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Elegir los mejores valores para los parámetros de un modelo ARIMA puede ser complicado, ya que es algo subjetivo y requiere mucho tiempo. Podrías considerar usar una función `auto_arima()` de la biblioteca [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Por ahora, prueba algunas opciones manualmente para encontrar un buen modelo.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Se imprime una tabla de resultados.

Has creado tu primer modelo! Ahora necesitamos encontrar una forma de evaluarlo.

### Evalúa tu modelo

Para evaluar tu modelo, puedes realizar la llamada `walk forward` validación. En la práctica, los modelos de series temporales se vuelven a entrenar cada vez que hay nuevos datos disponibles. Esto permite que el modelo haga el mejor pronóstico en cada paso temporal.

Con esta técnica, empieza por el comienzo de la serie temporal y entrena el modelo con el conjunto de entrenamiento. Después, haz una predicción para el siguiente paso temporal. La predicción se evalúa comparándola con el valor conocido. Luego, se amplía el conjunto de entrenamiento para incluir el valor conocido y se repite el proceso.

> Nota: Para que el entrenamiento sea más eficiente, conviene mantener fija la ventana del conjunto de entrenamiento. Así, cada vez que agregues una nueva observación al conjunto, eliminarás la observación del principio.

Este proceso proporciona una estimación más sólida del rendimiento del modelo en la práctica. Sin embargo, el costo computacional de crear tantos modelos es elevado. Esto es aceptable si los datos son pocos o si el modelo es sencillo, pero podría ser un problema a gran escala.

La validación de avance progresivo es el método de referencia para evaluar modelos de series temporales y se recomienda para tus propios proyectos.

1. Primero, crea un punto de datos de prueba para cada paso de HORIZON.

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

1. Haz predicciones sobre los datos de prueba con este enfoque de ventana deslizante, en un bucle cuyo tamaño sea igual a la longitud de los datos de prueba:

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

    Puedes observar cómo se realiza el entrenamiento:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Compara las predicciones con la carga real:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Salida
    |     |            | marca de tiempo | h   | predicción | real   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Comprobar la precisión del modelo

Comprueba la precisión de tu modelo calculando el error porcentual absoluto medio (MAPE) en todas las predicciones.

> **🧮 Muéstrame las matemáticas**
>
> ![MAPE](../../../../translated_images/es/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) se utiliza para mostrar la precisión de las predicciones como una proporción definida por la fórmula anterior. La diferencia entre el valor real<sub>t</sub> y el valor predicho<sub>t</sub> se divide por el valor real<sub>t</sub>. «El valor absoluto de este cálculo se suma para cada punto temporal pronosticado y se divide entre el número de puntos ajustados n». [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Expresa la ecuación en código:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Calcula el MAPE de un paso:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE de la predicción de un paso:  0.5570581332313952 %

1. Imprime el MAPE de la predicción de varios pasos:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Lo mejor es que sea un número bajo: ten en cuenta que una predicción con un MAPE de 10 se desvía un 10%.

1. Pero, como siempre, es más fácil ver este tipo de medida de precisión de forma visual, así que vamos a graficarla:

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

    ![un modelo de series temporales](../../../../translated_images/es/accuracy.2c47fe1bf15f44b3.webp)

🏆 Un gráfico muy bueno que muestra un modelo con buena precisión. ¡Bien hecho!!

---

## 🚀Desafío

Profundiza en las formas de comprobar la precisión de un modelo de series temporales. En esta lección abordamos MAPE, pero ¿hay otros métodos que podrías usar? Investígalos y anótalos. Puedes encontrar un documento útil [aquí](https://otexts.com/fpp2/accuracy.html)

## [Cuestionario posterior a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Repaso y estudio autónomo

Esta lección aborda solo los conceptos básicos de la predicción de series temporales con ARIMA. Dedica un tiempo a profundizar tus conocimientos explorando [este repositorio](https://microsoft.github.io/forecasting/) y sus diversos tipos de modelos para aprender otras formas de crear modelos de series temporales.

## Tarea

[Un nuevo modelo ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->