# Crear una aplicación web de recomendaciones culinarias

En esta lección, crearás un modelo de clasificación usando algunas de las técnicas que aprendiste en lecciones anteriores y el delicioso conjunto de datos de platos que se ha utilizado a lo largo de esta serie. Además, crearás una pequeña aplicación web que usará un modelo guardado, aprovechando el entorno de ejecución web de Onnx.

Uno de los usos prácticos más útiles del aprendizaje automático es crear sistemas de recomendación, y hoy puedes dar el primer paso en esa dirección!

[![Presentación de esta aplicación web](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Haz clic en la imagen de arriba para ver un video: Jen Looper crea una aplicación web usando datos de platos clasificados

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/25)

En esta lección aprenderás:

- Cómo crear un modelo y guardarlo como modelo Onnx
- Cómo usar Netron para inspeccionar el modelo
- Cómo usar tu modelo en una aplicación web para hacer inferencias

## Crea tu modelo

Crear sistemas de ML aplicado es una parte importante de aprovechar estas tecnologías para los sistemas de tu empresa. Puedes usar modelos en tus aplicaciones web (y así usarlos sin conexión, si es necesario) con Onnx.

En una [lección anterior](../../3-Web-App/1-Web-App/README.md), creaste un modelo de regresión sobre avistamientos de ovnis, lo serializaste con «pickle» y lo usaste en una aplicación de Flask. Aunque es muy útil conocer esta arquitectura, se trata de una aplicación Python de pila completa, y tus requisitos podrían incluir el uso de una aplicación JavaScript. 

En esta lección, puedes crear un sistema básico basado en JavaScript para hacer inferencias. Sin embargo, primero debes entrenar un modelo y convertirlo para usarlo con Onnx.

## Ejercicio: entrenar un modelo de clasificación

Primero, entrena un modelo de clasificación usando el conjunto de datos limpio de cocinas que utilizamos. 

1. Empieza importando bibliotecas útiles:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Necesitas '[skl2onnx](https://onnx.ai/sklearn-onnx/)' para convertir tu modelo de Scikit-learn al formato Onnx.

1. Luego, trabaja con tus datos de la misma manera que en las lecciones anteriores, leyendo un archivo CSV con `read_csv()`:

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

### Comienza el proceso de entrenamiento

Usaremos la biblioteca 'SVC', que ofrece una buena precisión.

1. Importa las bibliotecas adecuadas de Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Separa los conjuntos de entrenamiento y de prueba:

    ```python
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3)
    ```

1. Crea un modelo de clasificación SVC, como hiciste en la lección anterior:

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

    Como vimos antes, la precisión es buena:

    ```output
                    precision    recall  f1-score   support
    
         chinese       0.72      0.69      0.70       257
          indian       0.91      0.87      0.89       243
        japanese       0.79      0.77      0.78       239
          korean       0.83      0.79      0.81       236
            thai       0.72      0.84      0.78       224
    
        accuracy                           0.79      1199
       macro avg       0.79      0.79      0.79      1199
    weighted avg       0.79      0.79      0.79      1199
    ```

### Convierte tu modelo a Onnx

Asegúrate de hacer la conversión con el número de tensor correcto. Este conjunto de datos contiene 380 ingredientes, así que debes indicar ese número en `FloatTensorType`:

1. Convierte usando un número de tensor de 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Crea el archivo onx y guárdalo como **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Ten en cuenta que puedes pasar [opciones](https://onnx.ai/sklearn-onnx/parameterized.html) en tu script de conversión. En este caso, pasamos 'nocl' como True y 'zipmap' como False. Como se trata de un modelo de clasificación, puedes quitar ZipMap, que genera una lista de diccionarios (no es necesario). `nocl` se refiere a que la información de clase se incluya en el modelo. Reduce el tamaño de tu modelo estableciendo `nocl` en 'True'. 

Al ejecutar todo el cuaderno, se creará un modelo Onnx y se guardará en esta carpeta.

## Visualiza tu modelo

Los modelos Onnx no son muy visibles en Visual Studio Code, pero existe un excelente programa gratuito que muchos investigadores usan para visualizar el modelo y asegurarse de que esté bien construido. Descarga [Netron](https://github.com/lutzroeder/Netron) y abre tu archivo model.onnx. Podrás ver una representación visual de tu modelo sencillo, con sus 380 entradas y el clasificador:

![Visualización de Netron](../../../../translated_images/es/netron.a05f39410211915e.webp)

Netron es una herramienta útil para ver tus modelos.

Ahora ya puedes usar este práctico modelo en una aplicación web. Creemos una aplicación que te resulte útil cuando mires dentro del refrigerador e intentes averiguar qué combinación de ingredientes sobrantes puedes usar para cocinar un plato de una cocina determinada, según lo que determine tu modelo.

## Crea una aplicación web de recomendaciones

Puedes usar tu modelo directamente en una aplicación web. Esta arquitectura también te permite ejecutarla localmente e incluso sin conexión, si es necesario. Empieza por crear un `index.html` archivo en la misma carpeta donde guardaste el `model.onnx` archivo.

1. En este archivo _index.html_, añade el siguiente marcado:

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

1. Ahora, dentro de las `body` etiquetas, añade un poco de marcado para mostrar una lista de casillas de verificación con algunos ingredientes:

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

    Observa que cada casilla de verificación tiene asignado un valor. Esto representa el índice en el que aparece el ingrediente según el conjunto de datos. Por ejemplo, en esta lista alfabética, Apple ocupa la quinta columna, por lo que su valor es '4', ya que empezamos a contar desde 0. Puedes consultar la [hoja de cálculo de ingredientes](../../../../4-Classification/data/ingredient_indexes.csv) para encontrar el índice de un ingrediente determinado.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Primero, importa [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime permite ejecutar tus modelos Onnx en una amplia gama de plataformas de hardware, con optimizaciones y una API para usarlos.

1. Una vez que esté disponible Runtime, puedes llamarlo:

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

En este código ocurren varias cosas:

1. Creaste una matriz de 380 valores posibles (1 o 0) que se establecerán y enviarán al modelo para hacer inferencias, según si está marcada la casilla de verificación de un ingrediente.
2. Creaste una matriz de casillas de verificación y una forma de determinar si estaban marcadas en una `init` función que se llama cuando se inicia la aplicación. Cuando se marca una casilla de verificación, la `ingredients` matriz se modifica para reflejar el ingrediente seleccionado.
3. Creaste una `testCheckboxes` función que comprueba si se marcó alguna casilla de verificación.
4. Usas la `startInference` función al pulsar el botón y, si hay alguna casilla de verificación marcada, inicias la inferencia.
5. El proceso de inferencia incluye:
   1. Configurar una carga asíncrona del modelo
   2. Crear una estructura Tensor para enviar al modelo
   3. Crear «feeds» que reflejen la `float_input` entrada que creaste al entrenar tu modelo (puedes usar Netron para verificar ese nombre)
   4. Enviar estos «feeds» al modelo y esperar una respuesta

## Prueba tu aplicación

Abre una sesión de terminal en Visual Studio Code, en la carpeta donde se encuentra tu archivo index.html. Asegúrate de tener [http-server](https://www.npmjs.com/package/http-server) instalado globalmente y escribe `http-server` en el indicador. Se abrirá un localhost y podrás ver tu aplicación web. Comprueba qué cocina se recomienda según distintos ingredientes:

![Aplicación web de ingredientes](../../../../translated_images/es/web-app.4c76450cabe20036.webp)

¡Enhorabuena! Has creado una aplicación web de «recomendaciones» con unos pocos campos. Dedica algo de tiempo a ampliar este sistema!
## 🚀Desafío

Tu aplicación web es muy básica, así que sigue ampliándola con ingredientes y sus índices de los [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) datos. ¿Qué combinaciones de sabores sirven para crear un plato de una determinada cocina nacional?

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Repaso y estudio autodidacta

Aunque en esta lección apenas vimos la utilidad de crear un sistema de recomendación de ingredientes para platos, esta área de aplicaciones de ML ofrece muchos ejemplos. Lee más sobre cómo se crean estos sistemas:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Tarea 

[Crea un nuevo sistema de recomendaciones](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->