# Crear una aplicación web de recomendación de cocina

En esta lección, crearás un modelo de clasificación usando algunas de las técnicas que aprendiste en lecciones anteriores y el delicioso conjunto de datos de cocinas que se ha utilizado a lo largo de esta serie. Además, crearás una pequeña aplicación web que utilizará un modelo guardado mediante el entorno de ejecución web de Onnx.

Uno de los usos prácticos más útiles del aprendizaje automático es crear sistemas de recomendación, y hoy puedes dar el primer paso en esa dirección!

[![Presentamos esta aplicación web](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Haz clic en la imagen de arriba para ver un video: Jen Looper crea una aplicación web usando datos de cocina clasificados

## [Cuestionario previo a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/25)

En esta lección aprenderás:

- Cómo crear un modelo y guardarlo como modelo Onnx
- Cómo usar Netron para inspeccionar el modelo
- Cómo usar tu modelo en una aplicación web para realizar inferencias

## Crear tu modelo

Crear sistemas de aprendizaje automático aplicado es una parte importante del aprovechamiento de estas tecnologías en los sistemas empresariales. Puedes usar modelos en tus aplicaciones web (y así utilizarlos en un contexto sin conexión si es necesario) mediante Onnx.

En una [lección anterior](../../3-Web-App/1-Web-App/README.md), creaste un modelo de regresión sobre avistamientos de ovnis, lo serializaste con "pickle" y lo usaste en una aplicación Flask. Aunque es muy útil conocer esta arquitectura, se trata de una aplicación Python de pila completa, y es posible que tus requisitos incluyan el uso de una aplicación JavaScript. 

En esta lección, puedes crear un sistema básico de inferencia basado en JavaScript. Sin embargo, primero debes entrenar un modelo y convertirlo para usarlo con Onnx.

## Ejercicio: entrenar un modelo de clasificación

Primero, entrena un modelo de clasificación usando el conjunto de datos de cocinas depurado que utilizamos. 

1. Comienza importando las bibliotecas útiles:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Necesitas '[skl2onnx](https://onnx.ai/sklearn-onnx/)' para ayudar a convertir tu modelo de Scikit-learn al formato Onnx.

1. Luego, trabaja con tus datos de la misma manera que en lecciones anteriores, leyendo un archivo CSV usando `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Elimina las dos primeras columnas innecesarias y guarda los datos restantes como 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Guarda las etiquetas como 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Comienza la rutina de entrenamiento

Usaremos la biblioteca 'SVC', que tiene una buena precisión.

1. Importa las bibliotecas correspondientes de Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Separa los conjuntos de entrenamiento y de prueba, conservando las proporciones de las clases; luego, balancea solo el conjunto de entrenamiento:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Aplicar SMOTE antes de dividir los datos puede provocar filtraciones de información e inflar las puntuaciones de evaluación. Deja intacto el conjunto de prueba: debe contener solo recetas originales con su distribución natural de clases.

1. Crea un modelo de clasificación SVC como hiciste en la lección anterior:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Ahora, prueba tu modelo llamando a `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Imprime un informe de clasificación para comprobar la calidad del modelo:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Aquí tienes un informe de ejemplo sobre los resultados de las recetas originales de prueba (los resultados pueden variar según las versiones de las bibliotecas):

    ```output
                    precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

### Convierte tu modelo a Onnx

Asegúrate de realizar la conversión con el número de tensor adecuado. Este conjunto de datos contiene 380 ingredientes, así que debes indicar ese número en `FloatTensorType`:

1. Convierte usando un número de tensor de 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Crea el onx y guárdalo como un archivo **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Ten en cuenta que puedes pasar [options](https://onnx.ai/sklearn-onnx/parameterized.html) en tu script de conversión. En este caso, pasamos 'nocl' a True y 'zipmap' a False. Como se trata de un modelo de clasificación, tienes la opción de eliminar ZipMap, que genera una lista de diccionarios (no es necesario). `nocl` se refiere a que la información de clase se incluya en el modelo. Reduce el tamaño de tu modelo configurando `nocl` como 'True'. 

Al ejecutar todo el cuaderno, se creará un modelo Onnx y se guardará en esta carpeta.

## Ver tu modelo

Los modelos Onnx no son muy fáciles de visualizar en Visual Studio Code, pero hay un programa gratuito muy bueno que utilizan muchos investigadores para visualizar el modelo y asegurarse de que esté bien construido. Descarga [Netron](https://github.com/lutzroeder/Netron) y abre el archivo model.onnx. Podrás ver una visualización de tu modelo sencillo, con sus 380 entradas y el clasificador:

![Visualización de Netron](../../../../translated_images/es/netron.a05f39410211915e.webp)

Netron es una herramienta útil para ver tus modelos.

Ahora ya puedes usar este excelente modelo en una aplicación web. Vamos a crear una aplicación que te será útil cuando mires en el refrigerador e intentes averiguar qué combinación de ingredientes que te sobraron puedes usar para cocinar un tipo de cocina determinado, según lo que indique tu modelo.

## Crear una aplicación web de recomendación

Puedes usar tu modelo directamente en una aplicación web. Esta arquitectura también te permite ejecutarlo localmente e incluso sin conexión si es necesario. Comienza creando un `index.html` archivo en la misma carpeta donde guardaste tu `model.onnx` archivo.

1. En este archivo _index.html_, agrega el siguiente marcado:

    ```html
    <!DOCTYPE html>
    <html>
        <header>
            <title>Cuisine Matcher</title>
        </header>
        <body>
            ...
        </body>
    </html>
    ```

1. Ahora, dentro de las `body` etiquetas, agrega un poco de marcado para mostrar una lista de casillas de verificación que representen algunos ingredientes:

    ```html
    <h1>Check your refrigerator. What can you create?</h1>
            <div id="wrapper">
                <div class="boxCont">
                    <input type="checkbox" value="4" class="checkbox">
                    <label>apple</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="247" class="checkbox">
                    <label>pear</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="77" class="checkbox">
                    <label>cherry</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="126" class="checkbox">
                    <label>fenugreek</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="302" class="checkbox">
                    <label>sake</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="327" class="checkbox">
                    <label>soy sauce</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="112" class="checkbox">
                    <label>cumin</label>
                </div>
            </div>
            <div style="padding-top:10px">
                <button onClick="startInference()">What kind of cuisine can you make?</button>
            </div> 
    ```

    Observa que cada casilla de verificación tiene un valor. Este corresponde al índice donde se encuentra el ingrediente en el conjunto de datos. Por ejemplo, en esta lista alfabética, Apple ocupa la quinta columna, así que su valor es '4', ya que empezamos a contar desde 0. Puedes consultar la [hoja de cálculo de ingredientes](../../../../4-Classification/data/ingredient_indexes.csv) para averiguar el índice de un ingrediente determinado.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Primero, importa [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime permite ejecutar tus modelos Onnx en una amplia variedad de plataformas de hardware, con optimizaciones y una API para usarlos.

1. Una vez que esté listo el entorno de ejecución, puedes llamarlo:

    ```html
    <script>
        const ingredients = Array(380).fill(0);
        
        const checks = [...document.querySelectorAll('.checkbox')];
        
        checks.forEach(check => {
            check.addEventListener('change', function() {
                // toggle the state of the ingredient
                // based on the checkbox's value (1 or 0)
                ingredients[check.value] = check.checked ? 1 : 0;
            });
        });

        function testCheckboxes() {
            // validate if at least one checkbox is checked
            return checks.some(check => check.checked);
        }

        async function startInference() {

            let atLeastOneChecked = testCheckboxes()

            if (!atLeastOneChecked) {
                alert('Please select at least one ingredient.');
                return;
            }
            try {
                // create a new session and load the model.
                
                const session = await ort.InferenceSession.create('./model.onnx');

                const input = new ort.Tensor(new Float32Array(ingredients), [1, 380]);
                const feeds = { float_input: input };

                // feed inputs and run
                const results = await session.run(feeds);

                // read from results
                alert('You can enjoy ' + results.label.data[0] + ' cuisine today!')

            } catch (e) {
                console.log(`failed to inference ONNX model`);
                console.error(e);
            }
        }
               
    </script>
    ```

En este código suceden varias cosas:

1. Creaste un array de 380 valores posibles (1 o 0) que se establecerán y enviarán al modelo para realizar inferencias, según si está marcada o no la casilla de verificación de un ingrediente.
2. Creaste un array de casillas de verificación y una forma de determinar si estaban marcadas en una `init` función que se llama cuando se inicia la aplicación. Cuando se marca una casilla de verificación, el `ingredients` array se modifica para reflejar el ingrediente elegido.
3. Creaste una `testCheckboxes` función que comprueba si se marcó alguna casilla de verificación.
4. Usas la `startInference` función al presionar el botón y, si hay alguna casilla marcada, inicias la inferencia.
5. La rutina de inferencia incluye:
   1. Configurar la carga asíncrona del modelo
   2. Crear una estructura Tensor para enviar al modelo
   3. Crear «feeds» que reflejen la `float_input` entrada que creaste al entrenar el modelo (puedes usar Netron para verificar ese nombre)
   4. Enviar estos «feeds» al modelo y esperar una respuesta

## Probar tu aplicación

Abre una sesión de terminal en Visual Studio Code, en la carpeta donde se encuentra el archivo index.html. Asegúrate de tener [http-server](https://www.npmjs.com/package/http-server) instalado globalmente y escribe `http-server` en el indicador. Debería abrirse un localhost y podrás ver tu aplicación web. Comprueba qué tipo de cocina se recomienda según distintos ingredientes:

![aplicación web de ingredientes](../../../../translated_images/es/web-app.4c76450cabe20036.webp)

¡Enhorabuena! Has creado una aplicación web de «recomendación» con unos pocos campos. Tómate un tiempo para ampliar este sistema!
## 🚀Desafío

Tu aplicación web es muy básica, así que sigue ampliándola con ingredientes y sus índices del [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) conjunto de datos. ¿Qué combinaciones de sabores funcionan para crear un plato nacional determinado?

## [Cuestionario posterior a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Repaso y estudio autónomo

Aunque esta lección solo trató brevemente la utilidad de crear un sistema de recomendación de ingredientes para alimentos, esta área de las aplicaciones de aprendizaje automático ofrece muchos ejemplos. Lee más sobre cómo se crean estos sistemas:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Tarea 

[Crea un nuevo sistema de recomendación](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->