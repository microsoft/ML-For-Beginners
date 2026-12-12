# Introducción a la clasificación

En estas cuatro lecciones, explorarás un enfoque fundamental del aprendizaje automático clásico: _la clasificación_. Veremos cómo usar varios algoritmos de clasificación con un conjunto de datos sobre las brillantes cocinas de Asia e India. ¡Esperamos que tengas hambre!

![solo una pizca!](../../../../translated_images/es/pinch.1b035ec9ba7e0d40.webp)

> Celebra las cocinas panasiáticas en estas lecciones! Imagen de [Jen Looper](https://twitter.com/jenlooper)

La clasificación es una forma de [aprendizaje supervisado](https://wikipedia.org/wiki/Supervised_learning) que tiene mucho en común con las técnicas de regresión. Si el aprendizaje automático consiste en predecir valores o nombres para elementos usando conjuntos de datos, la clasificación generalmente se divide en dos grupos: _clasificación binaria_ y _clasificación multiclase_.

[![Introducción a la clasificación](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Haz clic en la imagen de arriba para ver un video: John Guttag, del MIT, presenta la clasificación

Recuerda:

- **La regresión lineal** te ayudó a predecir relaciones entre variables y a hacer predicciones precisas sobre dónde se ubicaría un nuevo punto de datos con respecto a esa línea. Así, podrías predecir _cuánto costaría una calabaza en septiembre frente a diciembre_, por ejemplo.
- **La regresión logística** te ayudó a descubrir «categorías binarias»: a este precio, _¿esta calabaza es naranja o no es naranja_?

La clasificación usa varios algoritmos para determinar otras formas de establecer la etiqueta o clase de un punto de datos. Trabajemos con estos datos sobre cocinas para averiguar si, al observar un conjunto de ingredientes, podemos determinar la cocina de origen.

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Esta lección está disponible en R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Introducción

La clasificación es una de las actividades fundamentales de quienes investigan el aprendizaje automático y trabajan con ciencia de datos. Desde la clasificación básica de un valor binario («¿este correo electrónico es spam o no?»), hasta la clasificación y segmentación complejas de imágenes mediante visión artificial, siempre es útil poder organizar los datos en clases y hacerles preguntas.

Dicho de forma más científica, el método de clasificación crea un modelo predictivo que te permite representar la relación entre las variables de entrada y las variables de salida.

![clasificación binaria frente a multiclase](../../../../translated_images/es/binary-multiclass.b56d0c86c81105a6.webp)

> Problemas binarios y multiclase que deben resolver los algoritmos de clasificación. Infografía de [Jen Looper](https://twitter.com/jenlooper)

Antes de empezar a limpiar los datos, visualizarlos y prepararlos para nuestras tareas de aprendizaje automático, conozcamos un poco las distintas formas en que se puede aprovechar el aprendizaje automático para clasificar datos.

Derivada de la [estadística](https://wikipedia.org/wiki/Statistical_classification), la clasificación mediante aprendizaje automático clásico usa características, como `smoker`, `weight`y `age` para determinar la _probabilidad de desarrollar la enfermedad X_. Al igual que en los ejercicios de regresión que hiciste antes, esta técnica de aprendizaje supervisado usa datos etiquetados, y los algoritmos de aprendizaje automático utilizan esas etiquetas para clasificar y predecir las clases (o «características») de un conjunto de datos y asignarlas a un grupo o resultado.

✅ Tómate un momento para imaginar un conjunto de datos sobre cocinas. ¿A qué preguntas podría responder un modelo multiclase? ¿Y un modelo binario? ¿Y si quisieras determinar si es probable que una cocina determinada use fenogreco? ¿Y si quisieras saber si, con una bolsa de la compra llena de anís estrellado, alcachofas, coliflor y rábano picante, podrías preparar un plato típico de la India?

[![Cestas misteriosas y disparatadas](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Haz clic en la imagen de arriba para ver un video. Toda la premisa del programa «Chopped» es la «cesta misteriosa», en la que los chefs tienen que preparar un plato con una selección aleatoria de ingredientes. Seguro que un modelo de aprendizaje automático habría sido de ayuda!

## Hola, «clasificador»

La pregunta que queremos hacer sobre este conjunto de datos de cocinas es, en realidad, una pregunta **multiclase**, porque tenemos varias cocinas nacionales posibles. Dado un conjunto de ingredientes, ¿a cuál de estas clases pertenecerían los datos?

Scikit-learn ofrece varios algoritmos distintos para clasificar datos, según el tipo de problema que quieras resolver. En las dos lecciones siguientes, conocerás algunos de estos algoritmos.

## Ejercicio: limpia y equilibra tus datos

La primera tarea, antes de empezar este proyecto, es limpiar los datos y explorar cómo **equilibrarlos** . Empieza con el archivo en blanco _notebook.ipynb_ que se encuentra en la raíz de esta carpeta.

Lo primero que hay que instalar es [imblearn](https://imbalanced-learn.org/stable/). Este paquete de Scikit-learn te permitirá equilibrar mejor los datos (; dentro de un momento aprenderás más sobre esta tarea).

1. Para instalarlo `imblearn`, ejecuta `pip install`, así:

    ```python
    pip install imblearn
    ```

1. Importa los paquetes que necesitas para importar y visualizar los datos; importa también `SMOTE` de `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Ahora ya puedes importar los datos y leerlos.

1. La siguiente tarea será importar los datos:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Con `read_csv()` se leerá el contenido del archivo csv _cusines.csv_ y se colocará en la variable `df`.

1. Comprueba la forma de los datos:

    ```python
    df.head()
    ```

   Las primeras cinco filas se ven así:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Obtén información sobre estos datos llamando a `info()`:

    ```python
    df.info()
    ```

    El resultado se parece a esto:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Ejercicio: aprende sobre las cocinas

Ahora empieza a ponerse más interesante. Descubramos la distribución de los datos por cocina 

1. Representa los datos en un gráfico de barras llamando a `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![distribución de los datos por cocina](../../../../translated_images/es/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Averigua cuántos datos hay disponibles por cocina e imprímelos:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    el resultado se ve así:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Descubre los ingredientes

Ahora puedes profundizar en los datos y averiguar cuáles son los ingredientes típicos de cada cocina. Deberías eliminar los datos recurrentes que generan confusión entre las cocinas; aprendamos sobre este problema.

1. Crea una función `create_ingredient()` en Python para crear un dataframe de ingredientes. Esta función empezará por eliminar una columna que no aporta información y organizará los ingredientes según su frecuencia:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Ahora puedes usar esa función para hacerte una idea de los diez ingredientes más populares de cada cocina.

1. Llama a `create_ingredient()` y crea el gráfico llamando a `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![tailandesa](../../../../translated_images/es/thai.0269dbab2e78bd38.webp)

1. Haz lo mismo con los datos japoneses:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japonesa](../../../../translated_images/es/japanese.30260486f2a05c46.webp)

1. Ahora, los ingredientes chinos:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![china](../../../../translated_images/es/chinese.e62cafa5309f111a.webp)

1. Representa gráficamente los ingredientes indios:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![india](../../../../translated_images/es/indian.2c4292002af1a1f9.webp)

1. Por último, representa gráficamente los ingredientes coreanos:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![coreana](../../../../translated_images/es/korean.4a4f0274f3d9805a.webp)

1. Ahora elimina los ingredientes más comunes que generan confusión entre las distintas cocinas; para ello, llama a `drop()`: 

   A todo el mundo le encantan el arroz, el ajo y el jengibre!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Equilibra el conjunto de datos

Ahora que ya limpiaste los datos, usa [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) —«Synthetic Minority Over-sampling Technique» (técnica de sobremuestreo de minorías sintéticas)— para equilibrarlos.

Esto es solo una demostración: guardaremos los datos originales ya limpios, no estas muestras sintéticas. En las lecciones siguientes, primero divide los datos y aplica SMOTE solo al conjunto de entrenamiento. El remuestreo antes de dividir los datos filtra información entre las muestras de entrenamiento y de prueba y puede inflar las puntuaciones de evaluación. El conjunto de prueba debe contener únicamente muestras originales con su distribución natural de clases. Para la validación cruzada, usa una `imblearn` canalización para que SMOTE se ejecute solo dentro de cada partición de entrenamiento.

1. Llama a `fit_resample()`, esta estrategia genera muestras nuevas mediante interpolación.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Al equilibrar los datos, obtendrás mejores resultados al clasificarlos. Piensa en una clasificación binaria. Si la mayoría de tus datos pertenece a una clase, es más probable que un modelo de aprendizaje automático prediga esa clase, simplemente porque hay más datos de ella. Equilibrar los datos corrige los sesgos y ayuda a eliminar este desequilibrio. 

1. Ahora puedes comprobar la cantidad de etiquetas por ingrediente:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    El resultado se ve así:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    Los datos están limpios, equilibrados y son muy apetitosos! 

1. El último paso es combinar las etiquetas originales con las características limpias, conservando los datos no equilibrados para las lecciones futuras:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Puedes echar un último vistazo a los datos usando `cleaned_df.head()` y `cleaned_df.info()`. Guarda una copia de estos datos para usarlos en futuras lecciones:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Este nuevo archivo CSV ya está en la carpeta raíz de datos.

---

## 🚀Desafío

Este programa de estudios contiene varios conjuntos de datos interesantes. Explora las `data` carpetas y comprueba si alguna contiene conjuntos de datos adecuados para una clasificación binaria o multiclase. ¿Qué preguntas harías sobre este conjunto de datos?

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Repaso y estudio autónomo

Explora la API de SMOTE. ¿Para qué casos de uso es más adecuada? ¿Qué problemas resuelve?

## Tarea 

[Explora los métodos de clasificación](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->