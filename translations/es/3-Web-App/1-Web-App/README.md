# Crear una aplicación web para usar un modelo de ML

En esta lección, entrenarás un modelo de ML con un conjunto de datos fuera de este mundo: _avistamientos de ovnis durante el último siglo_, obtenidos de la base de datos de NUFORC.

Aprenderás:

- Cómo «serializar» un modelo entrenado con pickle
- Cómo usar ese modelo en una aplicación Flask

Seguiremos usando notebooks para limpiar los datos y entrenar nuestro modelo, pero puedes ir un paso más allá y explorar cómo usar un modelo «en el mundo real», por así decirlo: en una aplicación web.

Para ello, necesitas crear una aplicación web con Flask.

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Crear una aplicación

Hay varias maneras de crear aplicaciones web que utilicen modelos de aprendizaje automático. La arquitectura web puede influir en cómo se entrena el modelo. Imagina que trabajas en una empresa donde el equipo de ciencia de datos ha entrenado un modelo que quieren que uses en una aplicación.

### Consideraciones

Hay varias preguntas que debes hacerte:

- **¿Es una aplicación web o móvil?** Si estás creando una aplicación móvil o necesitas usar el modelo en un contexto de IoT, podrías usar [TensorFlow Lite](https://www.tensorflow.org/lite/) y usar el modelo en una aplicación para Android o iOS.
- **¿Dónde estará el modelo?** ¿En la nube o localmente?
- **Compatibilidad sin conexión.** ¿La aplicación debe funcionar sin conexión?
- **¿Qué tecnología se usó para entrenar el modelo?** La tecnología elegida puede influir en las herramientas que necesitarás usar.
    - **Uso de TensorFlow.** Por ejemplo, si entrenas un modelo con TensorFlow, ese ecosistema permite convertir un modelo de TensorFlow para usarlo en una aplicación web mediante [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Uso de PyTorch.** Si estás creando un modelo con una biblioteca como [PyTorch](https://pytorch.org/), tienes la opción de exportarlo en formato [ONNX](https://onnx.ai/) (Open Neural Network Exchange) para usarlo en aplicaciones web de JavaScript que puedan utilizar [Onnx Runtime](https://www.onnxruntime.ai/). Esta opción se explorará en una futura lección para un modelo entrenado con Scikit-learn.
    - **Uso de Lobe.ai o Azure Custom Vision.** Si usas un sistema de ML SaaS (Software como servicio) como [Lobe.ai](https://lobe.ai/) o [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) para entrenar un modelo, este tipo de software ofrece formas de exportarlo para muchas plataformas, incluida la creación de una API personalizada a la que tu aplicación en línea puede enviar consultas en la nube.

También puedes crear una aplicación web Flask completa que sea capaz de entrenar el modelo directamente en un navegador web. Esto también se puede hacer con TensorFlow.js en un entorno de JavaScript.

Para nuestros fines, dado que hemos estado trabajando con notebooks basados en Python, exploremos los pasos necesarios para exportar un modelo entrenado desde uno de esos notebooks a un formato legible por una aplicación web creada con Python.

## Herramientas

Para esta tarea, necesitas dos herramientas: Flask y Pickle, ambas compatibles con Python.

✅ ¿Qué es [Flask](https://palletsprojects.com/p/flask/)? Definido por sus creadores como un «microframework», Flask ofrece las funciones básicas de los frameworks web con Python y un motor de plantillas para crear páginas web. Echa un vistazo a [este módulo de Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) para practicar la creación de aplicaciones con Flask.

✅ ¿Qué es [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 es un módulo de Python que serializa y deserializa estructuras de objetos de Python. Cuando «serializas» un modelo con pickle, serializas o aplanas su estructura para usarla en la web. Ten cuidado: pickle no es intrínsecamente seguro, así que ten cuidado si se te pide «deserializar» un archivo. Un archivo serializado con pickle tiene la extensión `.pkl`.

## Ejercicio: limpia tus datos

En esta lección usarás datos de 80 000 avistamientos de ovnis recopilados por [NUFORC](https://nuforc.org) (The National UFO Reporting Center). Estos datos incluyen descripciones interesantes de avistamientos de ovnis, por ejemplo:

- **Descripción de ejemplo larga.** «Un hombre emerge de un haz de luz que ilumina un campo cubierto de hierba por la noche y corre hacia el estacionamiento de Texas Instruments».
- **Descripción de ejemplo corta.** «las luces nos persiguieron».

La hoja de cálculo [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) incluye columnas sobre la `city`, `state` y `country` y la `shape` y `latitude` y `longitude`.

En el [notebook](notebook.ipynb) vacío que se incluye en esta lección:

1. importa `pandas`, `matplotlib`, y `numpy` como hiciste en lecciones anteriores, e importa la hoja de cálculo de ovnis. Puedes echar un vistazo a un conjunto de datos de muestra:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Convierte los datos de ovnis en un pequeño DataFrame con títulos nuevos. Comprueba los valores únicos del campo `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Ahora puedes reducir la cantidad de datos que debemos procesar eliminando los valores nulos e importando solo los avistamientos que duraron entre 1 y 60 segundos:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importa la biblioteca de Scikit-learn `LabelEncoder` para convertir los valores de texto de los países en números:

    ✅ LabelEncoder codifica los datos alfabéticamente

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Tus datos deberían verse así:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Ejercicio: crea tu modelo

Ahora puedes prepararte para entrenar un modelo dividiendo los datos en grupos de entrenamiento y prueba.

1. Selecciona las tres características con las que quieres entrenar como vector X, y el vector y será el `Country`. Debes poder introducir `Seconds`, `Latitude` y `Longitude` y obtener como resultado un ID de país.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Entrena tu modelo mediante regresión logística:

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

La precisión no está nada mal **(alrededor del 95 %)**, como era de esperar, ya que `Country` y `Latitude/Longitude` están correlacionados.

El modelo que creaste no es muy revolucionario, pues deberías poder inferir un `Country` a partir de su `Latitude` y `Longitude`, pero es un buen ejercicio entrenar un modelo a partir de datos sin procesar que limpiaste y exportaste, y luego usarlo en una aplicación web.

## Ejercicio: «serializa» tu modelo con pickle

Ahora es el momento de _serializar con pickle_ tu modelo! Puedes hacerlo con unas pocas líneas de código. Una vez que esté _serializado con pickle_, carga el modelo serializado con pickle y pruébalo con una matriz de datos de muestra que contenga valores de segundos, latitud y longitud,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

El modelo devuelve **'3'**, que es el código de país del Reino Unido. ¡Qué curioso!! 👽

Carga únicamente un archivo pickle que hayas creado tú o que hayas obtenido de una fuente confiable: cargar un archivo pickle puede ejecutar código Python. Entrena y guarda el modelo en el mismo entorno de Python que usas para Flask, para que coincidan las versiones de las bibliotecas.

> **Mantén esto como una demostración local para aprender.** La aplicación establece `debug=False`, pero el servidor de desarrollo integrado de Flask está pensado para practicar localmente, no para producción. No lo expongas como servicio público; para implementarlo, sigue las [directrices de Flask para producción](https://flask.palletsprojects.com/en/stable/deploying/).

## Ejercicio: crea una aplicación Flask

Ahora puedes crear una aplicación Flask que invoque tu modelo y devuelva resultados similares, pero de una forma más atractiva visualmente.

1. Empieza por crear una carpeta llamada **web-app** junto al archivo _notebook.ipynb_ donde se encuentra el archivo _ufo-model.pkl_ .

1. En esa carpeta, crea otras tres carpetas: **static**, con una carpeta **css** dentro, y **templates**. Ahora deberías tener los siguientes archivos y directorios:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Consulta la carpeta de la solución para ver cómo queda la aplicación terminada

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. El primer archivo que debes crear en la carpeta _web-app_ es **requirements.txt** . Al igual que _package.json_ en una aplicación de JavaScript, este archivo enumera las dependencias que necesita la aplicación. En **requirements.txt** añade estas líneas:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Ahora, ejecuta este archivo desde _web-app_:

    ```bash
    cd web-app
    ```

1. Escribe en la terminal `pip install`, para instalar las bibliotecas enumeradas en _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Ahora puedes crear otros tres archivos para terminar la aplicación:

    1. Crea **app.py** en la raíz.
    2. Crea **index.html** en el directorio _templates_ .
    3. Crea **styles.css** en el directorio _static/css_ .

1. Completa el archivo _styles.css_ con algunos estilos:

    ```css
    body {
    	width: 100%;
    	height: 100%;
    	font-family: 'Helvetica';
    	background: black;
    	color: #fff;
    	text-align: center;
    	letter-spacing: 1.4px;
    	font-size: 30px;
    }
    
    input {
    	min-width: 150px;
    }
    
    .grid {
    	width: 300px;
    	border: 1px solid #2d2d2d;
    	display: grid;
    	justify-content: center;
    	margin: 20px auto;
    }
    
    .box {
    	color: #fff;
    	background: #2d2d2d;
    	padding: 12px;
    	display: inline-block;
    }
    ```

1. A continuación, completa el archivo _index.html_ :

    ```html
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="UTF-8">
        <title>🛸 UFO Appearance Prediction! 👽</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='css/styles.css') }}">
      </head>
    
      <body>
        <div class="grid">
    
          <div class="box">
    
            <p>According to the number of seconds, latitude and longitude, which country is likely to have reported seeing a UFO?</p>
    
            <form action="{{ url_for('predict')}}" method="post">
              <input type="number" name="seconds" placeholder="Seconds" required="required" min="1" max="60" step="any" />
              <input type="number" name="latitude" placeholder="Latitude" required="required" min="-90" max="90" step="any" />
              <input type="number" name="longitude" placeholder="Longitude" required="required" min="-180" max="180" step="any" />
              <button type="submit" class="btn">Predict country where the UFO is seen</button>
            </form>
    
            <p>{{ prediction_text }}</p>
    
          </div>
    
        </div>
    
      </body>
    </html>
    ```

    Echa un vistazo al uso de plantillas en este archivo. Observa la sintaxis «mustache» alrededor de las variables que proporcionará la aplicación, como el texto de la predicción: `{{}}`. También hay un formulario que envía una predicción a la ruta `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. En `app.py` añade:

    ```python
    import math
    import pickle
    from pathlib import Path
    
    import pandas as pd
    from flask import Flask, request, render_template

    app = Flask(__name__)
    
    model_path = Path(__file__).resolve().parent.parent / "ufo-model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run notebook.ipynb in the directory "
            "above web-app to train and save your own model before starting the app."
        )
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    
    
    @app.route("/")
    def home():
        return render_template("index.html")
    
    
    @app.route("/predict", methods=["POST"])
    def predict():
        fields = {"seconds": (1, 60), "latitude": (-90, 90), "longitude": (-180, 180)}
        error = (
            "Invalid input: provide exactly one numeric value for seconds (1 to 60), "
            "latitude (-90 to 90), and longitude (-180 to 180)."
        )
        if set(request.form) != set(fields) or any(
            len(request.form.getlist(field)) != 1 for field in fields
        ):
            return render_template("index.html", prediction_text=error), 400

        features = []
        for field, (minimum, maximum) in fields.items():
            try:
                value = float(request.form[field])
            except ValueError:
                return render_template("index.html", prediction_text=error), 400
            if not math.isfinite(value) or not minimum <= value <= maximum:
                return render_template("index.html", prediction_text=error), 400
            features.append(value)

        final_features = pd.DataFrame(
            [features], columns=["Seconds", "Latitude", "Longitude"]
        )
        prediction = model.predict(final_features)
    
        output = prediction[0]
    
        countries = ["Australia", "Canada", "Germany", "UK", "US"]
    
        return render_template(
            "index.html", prediction_text="Likely country: {}".format(countries[output])
        )
    
    
    if __name__ == "__main__":
        app.run(debug=False)
    ```

    > 💡 Consejo: desactiva el modo de depuración para este ejemplo. El servidor integrado de Flask es para aprender localmente, no para alojar aplicaciones en producción.

Si ejecutas `python app.py` o `python3 app.py` —el servidor web se iniciará localmente y podrás completar un breve formulario para obtener una respuesta a tu apremiante pregunta sobre los lugares donde se han avistado ovnis!

Antes de hacerlo, echa un vistazo a las partes de `app.py`:

1. Primero se cargan las dependencias y se inicia la aplicación.
1. Después, se importa el modelo.
1. Luego, se muestra index.html en la ruta de inicio.

En la ruta `/predict` , ocurren varias cosas cuando se envía el formulario:

1. La aplicación comprueba que el formulario contenga exactamente un valor para cada campo con nombre. Los segundos deben estar entre 1 y 60, de acuerdo con los datos de entrenamiento; la latitud debe estar entre -90 y 90 grados, y la longitud, entre -180 y 180 grados. Se aceptan valores decimales. Si faltan valores, hay valores adicionales o repetidos, no numéricos, no finitos o fuera del intervalo permitido, se devuelve el formulario con una explicación y el estado HTTP `400` (solicitud incorrecta).
1. Los valores válidos se colocan en un DataFrame de una fila con los mismos nombres y el mismo orden de columnas que los datos de entrenamiento: `Seconds`, `Latitude`, `Longitude`. El orden de los campos enviados en el formulario no cambia el significado de las características.
2. Los países que queremos mostrar se vuelven a representar como texto legible a partir del código de país predicho, y ese valor se envía de vuelta a index.html para mostrarse en la plantilla.

Usar un modelo de esta manera, con Flask y un modelo serializado con pickle, es relativamente sencillo. Lo más difícil es entender qué forma deben tener los datos que se envían al modelo para obtener una predicción. Todo depende de cómo se haya entrenado el modelo. En este caso, hay que introducir tres puntos de datos para obtener una predicción.

Para comprobar el ejemplo terminado, ejecuta `python -m unittest discover -s solution/web-app -p test_app.py -v` desde el directorio de esta lección. Las pruebas ejecutan las celdas de Python del notebook de la solución en una copia temporal, generan su propio modelo y verifican las predicciones válidas, el orden de los campos, las entradas no válidas, la ubicación del modelo y la configuración de depuración. No sobrescriben tu modelo ni el notebook.

En un entorno profesional, puedes ver lo importante que es la buena comunicación entre quienes entrenan el modelo y quienes lo usan en una aplicación web o móvil. En nuestro caso, es una sola persona: tú!

---

## 🚀 Desafío

En lugar de trabajar en un cuaderno e importar el modelo a la aplicación Flask, podrías entrenar el modelo directamente en la aplicación Flask! Prueba a convertir tu código de Python del cuaderno, quizá después de limpiar los datos, para entrenar el modelo desde la aplicación en una ruta llamada `train`. ¿Cuáles son las ventajas y desventajas de seguir este método?

## [Cuestionario posterior a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Repaso y estudio autónomo

Hay muchas formas de crear una aplicación web que utilice modelos de aprendizaje automático. Haz una lista de las formas en que podrías usar JavaScript o Python para crear una aplicación web que aproveche el aprendizaje automático. Considera la arquitectura: ¿debería el modelo permanecer en la aplicación o estar en la nube? Si está en la nube, ¿cómo accederías a él? Dibuja un modelo arquitectónico para una solución web de aprendizaje automático aplicado.

## Tarea

[Prueba un modelo diferente](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->