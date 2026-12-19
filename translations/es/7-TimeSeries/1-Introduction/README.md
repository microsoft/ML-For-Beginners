# Introducción a la previsión de series temporales

![Resumen de las series temporales en un apunte visual](../../../../translated_images/es/ml-timeseries.fb98d25f1013fc0c.webp)

> Apunte visual de [Tomomi Imura](https://www.twitter.com/girlie_mac)

En esta lección y en la siguiente, aprenderás un poco sobre la previsión de series temporales, una parte interesante y valiosa del repertorio de un científico de aprendizaje automático, aunque menos conocida que otros temas. La previsión de series temporales es una especie de «bola de cristal»: basándote en el rendimiento pasado de una variable, como el precio, puedes predecir su posible valor futuro.

[![Introducción a la previsión de series temporales](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Haz clic en la imagen de arriba para ver un vídeo sobre la previsión de series temporales

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Es un campo útil e interesante con valor real para las empresas, dada su aplicación directa a problemas de fijación de precios, inventario y cadena de suministro. Aunque se han empezado a utilizar técnicas de aprendizaje profundo para obtener más información y predecir mejor el rendimiento futuro, la previsión de series temporales sigue siendo un campo que se basa mucho en técnicas clásicas de aprendizaje automático.

> El útil plan de estudios de series temporales de Penn State se encuentra [aquí](https://online.stat.psu.edu/stat510/Lesson01)

## Introducción

Supongamos que mantienes una red de parquímetros inteligentes que proporcionan datos sobre la frecuencia y la duración de su uso a lo largo del tiempo.

> ¿Y si pudieras predecir, basándote en el rendimiento pasado del parquímetro, su valor futuro según las leyes de la oferta y la demanda?

Predecir con precisión cuándo actuar para lograr tu objetivo es un desafío que se podría abordar con la previsión de series temporales. A la gente no le haría gracia que le cobraran más en las horas de mayor actividad, cuando busca un lugar para aparcar, pero sería una forma segura de generar ingresos para limpiar las calles!

Exploremos algunos tipos de algoritmos de series temporales y empecemos un cuaderno para limpiar y preparar algunos datos. Los datos que analizarás proceden del concurso de previsión GEFCom2014. Consisten en valores horarios de carga eléctrica y temperatura de 3 años, entre 2012 y 2014. A partir de los patrones históricos de la carga eléctrica y la temperatura, puedes predecir los valores futuros de la carga eléctrica.

En esta lección, representarás gráficamente la carga histórica en lugar de hacer una previsión. Para una previsión sencilla con un horizonte de una hora, podrías usar la carga de esta hora como predicción para la hora siguiente. Esto proporciona una **referencia**: previsión sencilla con la que comparar un modelo.

## Algunas definiciones

Al encontrar el término «serie temporal», debes comprender su uso en varios contextos diferentes.

🎓 **Serie temporal**

En matemáticas, «una serie temporal es una serie de puntos de datos indexados (o enumerados o representados gráficamente) en orden cronológico. Por lo general, una serie temporal es una secuencia obtenida en puntos sucesivos y equidistantes en el tiempo». Un ejemplo de serie temporal es el valor de cierre diario del [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). El uso de gráficos de series temporales y modelos estadísticos es frecuente en el procesamiento de señales, la previsión meteorológica, la predicción de terremotos y otros campos en los que ocurren eventos y se pueden representar datos a lo largo del tiempo.

🎓 **Análisis de series temporales**

El análisis de series temporales es el análisis de los datos de series temporales mencionados anteriormente. Los datos de series temporales pueden adoptar formas distintas, incluidas las «series temporales interrumpidas», que detectan patrones en la evolución de una serie temporal antes y después de un evento que la interrumpe. El tipo de análisis necesario depende de la naturaleza de los datos. Los propios datos de series temporales pueden consistir en secuencias de números o caracteres.

El análisis que se realiza emplea diversos métodos, incluidos los del dominio de la frecuencia y del tiempo, lineales y no lineales, entre otros. [Más información](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) sobre las muchas formas de analizar este tipo de datos.

🎓 **Previsión de series temporales**

La previsión de series temporales consiste en usar un modelo para predecir valores futuros a partir de patrones observados en datos recopilados anteriormente. Aunque es posible usar modelos de regresión para explorar datos de series temporales, empleando índices temporales como variables x en un gráfico, estos datos se analizan mejor con tipos de modelos especializados.

Los datos de series temporales son una lista de observaciones ordenadas, a diferencia de los datos que pueden analizarse mediante regresión lineal. El más común es ARIMA, sigla de «Autoregressive Integrated Moving Average» (media móvil integrada autorregresiva).

[Modelos ARIMA](https://online.stat.psu.edu/stat510/Lesson01) «relacionan el valor actual de una serie con los valores pasados y los errores de predicción pasados». Son los más apropiados para analizar datos del dominio temporal, donde los datos están ordenados en el tiempo.

> Hay varios tipos de modelos ARIMA; puedes informarte sobre ellos [aquí](https://people.duke.edu/~rnau/411arim.htm) y los verás en la próxima lección.

En la próxima lección, crearás un modelo ARIMA usando [series temporales univariantes](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), que se centran en una variable cuyo valor cambia con el tiempo. Un ejemplo de este tipo de datos es [este conjunto de datos](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) que registra la concentración mensual de CO2 en el Observatorio de Mauna Loa:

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

✅ Identifica la variable que cambia con el tiempo en este conjunto de datos

## Características de los datos de series temporales que conviene tener en cuenta

Al observar datos de series temporales, quizá notes que tienen [ciertas características](https://online.stat.psu.edu/stat510/Lesson01) que debes tener en cuenta y mitigar para comprender mejor sus patrones. Si consideras que los datos de series temporales pueden proporcionar una «señal» que quieres analizar, estas características pueden considerarse «ruido». A menudo tendrás que reducir este «ruido» compensando algunas de estas características mediante técnicas estadísticas.

Estos son algunos conceptos que debes conocer para trabajar con series temporales:

🎓 **Tendencias**

Las tendencias se definen como aumentos y disminuciones cuantificables a lo largo del tiempo. [Más información](https://machinelearningmastery.com/time-series-trends-in-python). En el contexto de las series temporales, se trata de cómo usar las tendencias y, si es necesario, eliminarlas de la serie temporal.

🎓 **[Estacionalidad](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

La estacionalidad se define como fluctuaciones periódicas, como los aumentos de actividad durante las fiestas, que pueden afectar a las ventas, por ejemplo. [Echa un vistazo](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) a cómo distintos tipos de gráficos muestran la estacionalidad en los datos.

🎓 **Valores atípicos**

Los valores atípicos se encuentran muy lejos de la variación estándar de los datos.

🎓 **Ciclo de largo plazo**

Independientemente de la estacionalidad, los datos pueden mostrar un ciclo de largo plazo, como una recesión económica que dura más de un año.

🎓 **Varianza constante**

Con el tiempo, algunos datos muestran fluctuaciones constantes, como el consumo de energía durante el día y la noche.

🎓 **Cambios abruptos**

Los datos pueden mostrar un cambio abrupto que quizá requiera un análisis más profundo. Por ejemplo, el cierre repentino de empresas debido a la COVID provocó cambios en los datos.

✅ Aquí tienes un [gráfico de una serie temporal de ejemplo](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) que muestra el gasto diario de moneda del juego a lo largo de unos años. ¿Puedes identificar en estos datos alguna de las características mencionadas arriba?

![Gasto de moneda del juego](../../../../translated_images/es/currency.e7429812bfc8c608.webp)

## Ejercicio: primeros pasos con datos de consumo eléctrico

Busquemos patrones en el consumo eléctrico pasado que puedan ayudarnos a predecir el consumo futuro.

> Los datos de este ejemplo proceden del concurso de previsión GEFCom2014. Consisten en valores horarios de carga eléctrica y temperatura de 3 años, entre 2012 y 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli y Rob J. Hyndman, «Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond», International Journal of Forecasting, vol. 32, n.º 3, págs. 896-913, julio-septiembre de 2016.

1. En la `working` carpeta de esta lección, abre el _notebook.ipynb_ archivo. Empieza añadiendo bibliotecas que te ayuden a cargar y visualizar datos

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Nota: estás usando los archivos de la `common` carpeta incluida, que configura tu entorno y se encarga de descargar los datos.

2. A continuación, examina los datos como un dataframe usando `load_data()` y `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Puedes ver que hay dos columnas que representan la fecha y la carga:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Ahora, representa gráficamente los datos usando `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![gráfico de energía](../../../../translated_images/es/energy-plot.5fdac3f397a910bc.webp)

4. Ahora, representa gráficamente la primera semana de julio de 2014, proporcionándola como entrada a `energy` con el patrón `[from date]: [to date]` :

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![julio](../../../../translated_images/es/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

En la próxima lección, crearás un modelo ARIMA para generar algunas previsiones.

---

## 🚀Desafío

Haz una lista de todas las industrias y áreas de investigación que se te ocurran y que podrían beneficiarse de la previsión de series temporales. ¿Se te ocurre alguna aplicación de estas técnicas en las artes? ¿En econometría? ¿En ecología? ¿En el comercio minorista? ¿En la industria? ¿En las finanzas? ¿En qué otros ámbitos?

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Repaso y estudio autónomo

Aunque no los veremos aquí, a veces se usan redes neuronales para mejorar los métodos clásicos de previsión de series temporales. Lee más sobre ellas [en este artículo](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Tarea

[Visualiza más series temporales](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->