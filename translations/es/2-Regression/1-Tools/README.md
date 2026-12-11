# Empieza con Python y Scikit-learn para crear modelos de regresión

![Resumen de regresiones en un apunte visual](../../../../translated_images/es/ml-regression.4e4f70e3b3ed446e.webp)

> Apunte visual de [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Esta lección está disponible en R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Introducción

En estas cuatro lecciones descubrirás cómo crear modelos de regresión. Enseguida hablaremos de para qué sirven. Pero antes de empezar, asegúrate de tener las herramientas adecuadas para iniciar el proceso!

En esta lección aprenderás a:

- Configurar tu computadora para realizar tareas de aprendizaje automático localmente.
- Trabajar con cuadernos de Jupyter.
- Usar Scikit-learn, incluida su instalación.
- Explorar la regresión lineal con un ejercicio práctico.

## Instalación y configuración

[![Aprendizaje automático para principiantes: prepara tus herramientas para crear modelos de aprendizaje automático](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Haz clic en la imagen de arriba para ver un breve video sobre cómo configurar tu computadora para el aprendizaje automático.

1. **Instalar Python**. Asegúrate de que [Python](https://www.python.org/downloads/) esté instalado en tu computadora. Usarás Python para muchas tareas de ciencia de datos y aprendizaje automático. La mayoría de los sistemas informáticos ya incluyen una instalación de Python. También hay útiles [paquetes de programación de Python](https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott) disponibles para facilitar la configuración a algunos usuarios.

   Sin embargo, algunos usos de Python requieren una versión del software, mientras que otros necesitan una versión diferente. Por este motivo, es útil trabajar en un [entorno virtual](https://docs.python.org/3/library/venv.html).

2. **Instalar Visual Studio Code**. Asegúrate de tener Visual Studio Code instalado en tu computadora. Sigue estas instrucciones para [instalar Visual Studio Code](https://code.visualstudio.com/) con la instalación básica. En este curso usarás Python en Visual Studio Code, así que quizá quieras repasar cómo [configurar Visual Studio Code](https://docs.microsoft.com/learn/modules/python-install-vscode?WT.mc_id=academic-77952-leestott) para desarrollar en Python.

   > Familiarízate con Python con esta colección de [módulos de aprendizaje](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Configurar Python con Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Haz clic en la imagen de arriba para ver un video sobre cómo usar Python en VS Code.

3. **Instalar Scikit-learn**, siguiendo [estas instrucciones](https://scikit-learn.org/stable/install.html). Como debes asegurarte de usar Python 3, se recomienda utilizar un entorno virtual. Nota: si instalas esta biblioteca en una Mac M1, encontrarás instrucciones especiales en la página enlazada arriba.

1. **Instalar Jupyter Notebook**. Tendrás que [instalar el paquete Jupyter](https://pypi.org/project/jupyter/).

## Tu entorno de creación de modelos de aprendizaje automático

Vas a usar **cuadernos** para desarrollar tu código Python y crear modelos de aprendizaje automático. Este tipo de archivo es una herramienta habitual para los científicos de datos y se identifica por su sufijo o extensión `.ipynb`.

Los cuadernos son un entorno interactivo que permite al desarrollador escribir código, añadir notas y documentarlo. Esto resulta muy útil en proyectos experimentales o de investigación.

[![Aprendizaje automático para principiantes: configura cuadernos de Jupyter para empezar a crear modelos de regresión](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Haz clic en la imagen de arriba para ver un breve video sobre cómo realizar este ejercicio.

### Ejercicio: trabaja con un cuaderno

En esta carpeta encontrarás el archivo _notebook.ipynb_.

1. Abre _notebook.ipynb_ en Visual Studio Code.

   Se iniciará un servidor de Jupyter con Python 3 o posterior. Encontrarás áreas del cuaderno en las que puedes `run`, fragmentos de código. Puedes ejecutar un bloque de código seleccionando el icono que parece un botón de reproducción.

1. Selecciona el `md` icono y añade un poco de Markdown, y luego escribe el siguiente texto **# Te damos la bienvenida a tu cuaderno**.

   A continuación, añade algo de código Python.

1. Escribe **print('hello notebook')** en el bloque de código.
1. Selecciona la flecha para ejecutar el código.

   Deberías ver la instrucción impresa:

    ```output
    hello notebook
    ```

![VS Code con un cuaderno abierto](../../../../translated_images/es/notebook.4a3ee31f396b8832.webp)

Puedes intercalar comentarios en el código para documentar el cuaderno.

✅ Tómate un minuto para pensar en las diferencias entre el entorno de trabajo de un desarrollador web y el de un científico de datos.

## En marcha con Scikit-learn

Ahora que Python está configurado en tu entorno local y ya te sientes cómodo con los cuadernos de Jupyter, familiaricémonos también con Scikit-learn (se pronuncia `sci` como en `science`). Scikit-learn ofrece una [API extensa](https://scikit-learn.org/stable/modules/classes.html#api-ref) para ayudarte a realizar tareas de aprendizaje automático.

Según su [sitio web](https://scikit-learn.org/stable/getting_started.html), «Scikit-learn es una biblioteca de aprendizaje automático de código abierto que admite el aprendizaje supervisado y no supervisado. También ofrece diversas herramientas para ajustar modelos, preprocesar datos, seleccionar y evaluar modelos, además de muchas otras utilidades».

En este curso, usarás Scikit-learn y otras herramientas para crear modelos de aprendizaje automático con los que realizar tareas de lo que llamamos «aprendizaje automático tradicional». Hemos evitado deliberadamente las redes neuronales y el aprendizaje profundo, ya que se tratan mejor en nuestro próximo plan de estudios «IA para principiantes».

Scikit-learn facilita la creación de modelos y su evaluación para utilizarlos. Se centra principalmente en el uso de datos numéricos e incluye varios conjuntos de datos listos para usar como herramientas de aprendizaje. También incluye modelos prediseñados que los estudiantes pueden probar. Exploremos el proceso de cargar datos preempaquetados y usar un estimador integrado para crear tu primer modelo de aprendizaje automático con Scikit-learn a partir de algunos datos básicos.

## Ejercicio: tu primer cuaderno de Scikit-learn

> Este tutorial se inspiró en el [ejemplo de regresión lineal](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) del sitio web de Scikit-learn.


[![Aprendizaje automático para principiantes: tu primer proyecto de regresión lineal en Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Haz clic en la imagen de arriba para ver un breve video sobre cómo realizar este ejercicio.

En el archivo _notebook.ipynb_ asociado a esta lección, borra todas las celdas haciendo clic en el icono de la papelera.

En esta sección trabajarás con un pequeño conjunto de datos sobre la diabetes integrado en Scikit-learn con fines didácticos. Imagina que quisieras probar un tratamiento para pacientes diabéticos. Los modelos de aprendizaje automático podrían ayudarte a determinar qué pacientes responderían mejor al tratamiento, en función de combinaciones de variables. Incluso un modelo de regresión muy básico, al visualizarse, podría mostrar información sobre variables que te ayudarían a organizar tus ensayos clínicos teóricos.

✅ Hay muchos tipos de métodos de regresión, y el que elijas dependerá de la respuesta que estés buscando. Si quieres predecir la estatura probable de una persona de una edad determinada, usarías la regresión lineal, ya que buscas un **valor numérico**. Si te interesa averiguar si un tipo de cocina debe considerarse vegana o no, buscas una **asignación de categoría** por lo que usarías la regresión logística. Más adelante aprenderás más sobre la regresión logística. Piensa un poco en algunas preguntas que puedes hacer sobre los datos y en cuál de estos métodos sería más adecuado.

Empecemos con esta tarea.

### Importar bibliotecas

Para esta tarea importaremos algunas bibliotecas:

- **matplotlib**. Es una útil [herramienta para crear gráficos](https://matplotlib.org/) y la usaremos para crear un gráfico de líneas.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) es una biblioteca útil para trabajar con datos numéricos en Python.
- **sklearn**. Esta es la biblioteca [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Importa algunas bibliotecas que te ayuden con tus tareas.

1. Añade las importaciones escribiendo el siguiente código:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Arriba estás importando `matplotlib`, `numpy` y estás importando `datasets`, `linear_model` y `model_selection` de `sklearn`. `model_selection` se usa para dividir los datos en conjuntos de entrenamiento y prueba.

### El conjunto de datos sobre diabetes

El conjunto integrado de datos sobre [diabetes](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) incluye 442 muestras de datos sobre la diabetes, con 10 variables características, algunas de las cuales son:

- edad: edad en años
- bmi: índice de masa corporal
- bp: presión arterial promedio
- s1 tc: células T (un tipo de glóbulo blanco)

✅ Este conjunto de datos incluye el concepto de «sexo» como variable característica importante para la investigación sobre la diabetes. Muchos conjuntos de datos médicos incluyen este tipo de clasificación binaria. Piensa un poco en cómo categorías como esta podrían excluir a ciertas partes de la población de los tratamientos.

Ahora, carga los datos X e y.

> 🎓 Recuerda que esto es aprendizaje supervisado y necesitamos un objetivo denominado «y».

En una nueva celda de código, carga el conjunto de datos sobre diabetes llamando a `load_diabetes()`. La entrada `return_X_y=True` indica que `X` será una matriz de datos y que `y` será el objetivo de la regresión.

1. Añade algunos comandos de impresión para mostrar la forma de la matriz de datos y su primer elemento:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    La respuesta que obtienes es una tupla. Lo que haces es asignar los dos primeros valores de la tupla a `X` y `y` respectivamente. Obtén más información [sobre las tuplas](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Piensa un poco en la relación entre los datos y el objetivo de la regresión. La regresión lineal predice relaciones entre la característica X y la variable objetivo y. ¿Puedes encontrar el [objetivo](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) del conjunto de datos sobre diabetes en la documentación? ¿Qué demuestra este conjunto de datos, dado ese objetivo?

2. A continuación, selecciona una parte de este conjunto de datos para graficarla eligiendo la tercera columna. Puedes hacerlo usando el `:` operador para seleccionar todas las filas y luego la tercera columna mediante el índice (2). También puedes remodelar los datos para que sean una matriz 2D, como se requiere para graficarlos, usando `reshape(n_rows, n_columns)`. Si uno de los parámetros es -1, la dimensión correspondiente se calcula automáticamente.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ En cualquier momento, imprime los datos para comprobar su forma.

3. Ahora que tienes los datos listos para graficar, puedes comprobar si una máquina puede ayudarte a encontrar una separación lógica entre los números de este conjunto de datos. Para ello, debes dividir tanto los datos (X) como el objetivo (y) en conjuntos de prueba y de entrenamiento. Scikit-learn ofrece una forma sencilla de hacerlo: puedes dividir los datos de prueba en un punto determinado.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Ahora estás listo para entrenar tu modelo! Carga el modelo de regresión lineal y entrénalo con tus conjuntos de entrenamiento X e y usando `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` es una función que encontrarás en muchas bibliotecas de aprendizaje automático, como TensorFlow

5. Luego, crea una predicción usando los datos de prueba con la función `predict()`. Esto se usará para dibujar la línea entre los grupos de datos

    ```python
    y_pred = model.predict(X_test)
    ```

6. Ahora es el momento de mostrar los datos en un gráfico. Matplotlib es una herramienta muy útil para esta tarea. Crea un gráfico de dispersión con todos los datos de prueba X e y y usa la predicción para dibujar una línea en el lugar más apropiado, entre los grupos de datos del modelo.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![un gráfico de dispersión que muestra puntos de datos sobre la diabetes](../../../../translated_images/es/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Piensa un poco en lo que está pasando aquí. Una línea recta atraviesa muchos pequeños puntos de datos, pero ¿qué está haciendo exactamente? ¿Ves cómo podrías usar esta línea para predecir dónde debería ubicarse un nuevo punto de datos, aún no observado, con respecto al eje y del gráfico? Intenta expresar con palabras el uso práctico de este modelo.

¡Felicitaciones! Has creado tu primer modelo de regresión lineal, has hecho una predicción con él y la has mostrado en un gráfico!

---
## 🚀Desafío

Grafica una variable diferente de este conjunto de datos. Pista: modifica esta línea: `X = X[:,2]`. Dado el objetivo de este conjunto de datos, ¿qué puedes descubrir sobre la progresión de la diabetes como enfermedad?
## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Repaso y estudio autónomo

En este tutorial trabajaste con regresión lineal simple, en lugar de regresión lineal univariante o múltiple. Lee un poco sobre las diferencias entre estos métodos o mira [este video](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Lee más sobre el concepto de regresión y piensa qué tipos de preguntas se pueden responder con esta técnica. Haz este [tutorial](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) para profundizar tus conocimientos.

## Tarea

[Un conjunto de datos diferente](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->