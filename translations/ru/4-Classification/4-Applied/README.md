# Создайте веб-приложение для рекомендаций блюд

В этом уроке вы создадите модель классификации, используя некоторые методы, изученные в предыдущих уроках, и набор данных о блюдах разных кухонь, который использовался на протяжении всей этой серии. Кроме того, вы создадите небольшое веб-приложение, использующее сохранённую модель через веб-среду выполнения Onnx.

Одно из самых полезных практических применений машинного обучения — создание рекомендательных систем, и сегодня вы можете сделать первый шаг в этом направлении!

[![Представляем это веб-приложение](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Нажмите на изображение выше, чтобы посмотреть видео: Джен Лупер создаёт веб-приложение, используя классифицированные данные о блюдах

## [Тест перед лекцией](https://ff-quizzes.netlify.app/en/ml/quiz/25)

В этом уроке вы узнаете:

- Как создать модель и сохранить её в формате Onnx
- Как использовать Netron для просмотра модели
- Как использовать модель для вывода результатов в веб-приложении

## Создайте модель

Создание систем прикладного машинного обучения — важная часть использования этих технологий в бизнес-системах. Вы можете использовать модели в веб-приложениях (и, таким образом, при необходимости использовать их в автономном режиме) с помощью Onnx.

В [предыдущем уроке](../../3-Web-App/1-Web-App/README.md), вы создали модель регрессии для наблюдений за НЛО, «запечатали» её и использовали во Flask-приложении. Хотя с этой архитектурой полезно ознакомиться, это полноценное приложение на Python с полным стеком технологий, а ваши требования могут предполагать использование JavaScript-приложения. 

В этом уроке вы можете создать базовую систему для вывода результатов на JavaScript. Но сначала необходимо обучить модель и преобразовать её для использования с Onnx.

## Упражнение — обучение модели классификации

Сначала обучите модель классификации, используя очищенный набор данных о блюдах разных кухонь, с которым мы работали. 

1. Начните с импорта нужных библиотек:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Вам понадобится «[skl2onnx](https://onnx.ai/sklearn-onnx/)», чтобы преобразовать модель Scikit-learn в формат Onnx.

1. Затем обработайте данные так же, как в предыдущих уроках: прочитайте CSV-файл с помощью `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Удалите первые два ненужных столбца и сохраните оставшиеся данные как «X»:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Сохраните метки как «y»:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Начните процедуру обучения

Мы будем использовать библиотеку «SVC», которая обеспечивает хорошую точность.

1. Импортируйте соответствующие библиотеки из Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Разделите данные на обучающую и тестовую выборки, сохранив пропорции классов, а затем сбалансируйте только обучающую выборку:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Применение SMOTE до разделения данных может привести к утечке информации и завышению оценок качества. Оставьте тестовую выборку без изменений: она должна содержать только исходные рецепты с естественным распределением классов.

1. Создайте модель классификации SVC, как в предыдущем уроке:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Теперь протестируйте модель, вызвав `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Выведите отчёт о классификации, чтобы проверить качество модели:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Вот пример отчёта для исходных тестовых рецептов (результаты могут различаться в зависимости от версии библиотеки):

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

### Преобразуйте модель в формат Onnx

Выполните преобразование, указав правильное число тензора. В этом наборе данных перечислено 380 ингредиентов, поэтому необходимо указать это число в `FloatTensorType`:

1. Выполните преобразование, указав число тензора 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Создайте файл onx и сохраните его как **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Обратите внимание: в скрипте преобразования можно передать [параметры](https://onnx.ai/sklearn-onnx/parameterized.html) В данном случае мы передали значение True для «nocl» и значение False для «zipmap». Поскольку это модель классификации, можно отключить ZipMap, который создаёт список словарей (не требуется). `nocl` обозначает включение информации о классах в модель. Уменьшите размер модели, задав для `nocl` значение «True». 

Теперь запуск всей записной книжки создаст модель Onnx и сохранит её в эту папку.

## Просмотрите модель

Модели Onnx не очень удобно просматривать в Visual Studio Code, но существует отличное бесплатное программное обеспечение, которым пользуются многие исследователи для визуализации модели и проверки правильности её создания. Скачайте [Netron](https://github.com/lutzroeder/Netron) и откройте файл model.onnx. Вы увидите визуализацию простой модели со списком из 380 входных данных и классификатором:

![Визуализация в Netron](../../../../translated_images/ru/netron.a05f39410211915e.webp)

Netron — полезный инструмент для просмотра моделей.

Теперь вы готовы использовать эту удобную модель в веб-приложении. Давайте создадим приложение, которое пригодится, когда вы заглянете в холодильник и попытаетесь определить, какое сочетание оставшихся ингредиентов подойдёт для приготовления блюда определённой кухни согласно вашей модели.

## Создайте веб-приложение для рекомендаций

Вы можете использовать модель прямо в веб-приложении. Такая архитектура также позволяет запускать её локально и при необходимости даже автономно. Для начала создайте `index.html` файл в той же папке, где сохранён ваш `model.onnx` файл.

1. В этом файле _index.html_, добавьте следующую разметку:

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

1. Теперь внутри тегов `body` добавьте немного разметки для отображения списка флажков с ингредиентами:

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

    Обратите внимание: каждому флажку присвоено значение. Оно соответствует индексу ингредиента в наборе данных. Например, в этом алфавитном списке яблоко занимает пятый столбец, поэтому его значение равно «4», так как отсчёт начинается с 0. Чтобы узнать индекс конкретного ингредиента, обратитесь к [таблице ингредиентов](../../../../4-Classification/data/ingredient_indexes.csv) .

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Сначала импортируйте [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime позволяет запускать модели Onnx на широком спектре аппаратных платформ, используя оптимизации и предоставляя API.

1. После подключения Runtime можно вызвать его:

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

В этом коде выполняется несколько действий:

1. Вы создали массив из 380 возможных значений (1 или 0) которые задаются и передаются модели для вывода результата в зависимости от того, установлен ли флажок ингредиента.
2. Вы создали массив флажков и способ определить, установлены ли они, с помощью `init` функции, которая вызывается при запуске приложения. Когда установлен флажок, `ingredients` массив изменяется, отражая выбранный ингредиент.
3. Вы создали `testCheckboxes` функцию, которая проверяет, установлен ли хотя бы один флажок.
4. Вы используете функцию `startInference` при нажатии кнопки; если установлен хотя бы один флажок, запускается вывод результата.
5. Процедура вывода результата включает:
   1. Асинхронную загрузку модели
   2. Создание структуры Tensor для передачи модели
   3. Создание «feeds», отражающих `float_input` входные данные, созданные при обучении модели (имя можно проверить с помощью Netron)
   4. Передачу этих «feeds» модели и ожидание ответа

## Проверьте приложение

Откройте терминал в Visual Studio Code в папке, где находится файл index.html. Убедитесь, что [http-server](https://www.npmjs.com/package/http-server) установлен глобально, и введите `http-server` в командной строке. Откроется localhost, и вы сможете просмотреть веб-приложение. Проверьте, какие блюда рекомендуются для разных сочетаний ингредиентов:

![веб-приложение с ингредиентами](../../../../translated_images/ru/web-app.4c76450cabe20036.webp)

Поздравляем! Вы создали веб-приложение для рекомендаций с несколькими полями. Уделите время дальнейшему развитию этой системы!
## 🚀Задание

Ваше веб-приложение очень простое, поэтому продолжайте его развивать, добавляя ингредиенты и их индексы из [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) данных. Какие сочетания вкусов подходят для приготовления определённого национального блюда?

## [Тест после лекции](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Повторение и самостоятельное изучение

В этом уроке мы лишь кратко рассмотрели пользу создания системы рекомендаций ингредиентов для блюд, однако эта область применения машинного обучения богата примерами. Узнайте больше о том, как создаются такие системы:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Задание 

[Создайте новую рекомендательную систему](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от ответственности**:
Этот документ был переведен с использованием сервиса машинного перевода [Co-op Translator](https://github.com/Azure/co-op-translator). Несмотря на наши усилия по обеспечению точности, имейте в виду, что автоматический перевод может содержать ошибки или неточности. Оригинальный документ на его исходном языке следует считать авторитетным источником. Для получения критически важной информации рекомендуется обратиться к профессиональному человеческому переводу. Мы не несем ответственности за любые недоразумения или неправильные толкования, возникшие в результате использования этого перевода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->