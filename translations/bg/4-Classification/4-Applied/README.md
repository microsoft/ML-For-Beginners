# Създайте уеб приложение за препоръчване на кухни

В този урок ще създадете модел за класификация, като използвате някои от техниките, които сте научили в предишните уроци, и вкусния набор от данни за кухни, използван през цялата тази поредица. Освен това ще създадете малко уеб приложение, което използва запазен модел чрез уеб средата за изпълнение на Onnx.

Едно от най-полезните практически приложения на машинното обучение е изграждането на системи за препоръки и днес можете да направите първата стъпка в тази посока!

[![Представяне на това уеб приложение](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Щракнете върху изображението по-горе за видеоклип: Jen Looper създава уеб приложение, използвайки класифицирани данни за кухни

## [Тест преди урока](https://ff-quizzes.netlify.app/en/ml/quiz/25)

В този урок ще научите:

- Как да създадете модел и да го запазите като Onnx модел
- Как да използвате Netron, за да разгледате модела
- Как да използвате модела си в уеб приложение за извеждане на резултати

## Създайте модела си

Изграждането на системи за приложно машинно обучение е важна част от използването на тези технологии във вашите бизнес системи. Можете да използвате модели в уеб приложенията си (и така да ги използвате офлайн, ако е необходимо) чрез Onnx.

В [предишен урок](../../3-Web-App/1-Web-App/README.md), създадохте регресионен модел за наблюдения на НЛО, сериализирахте го с „pickle“ и го използвахте в приложение на Flask. Макар че е много полезно да познавате тази архитектура, тя представлява цялостно Python приложение, а изискванията ви може да включват използването на JavaScript приложение. 

В този урок можете да създадете базова система за изводи, базирана на JavaScript. Най-напред обаче трябва да обучите модел и да го преобразувате за използване с Onnx.

## Упражнение — обучаване на модел за класификация

Първо обучете модел за класификация, като използвате изчистения набор от данни за кухни, с който работихме. 

1. Започнете, като импортирате полезните библиотеки:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Необходим ви е '[skl2onnx](https://onnx.ai/sklearn-onnx/)' , за да преобразувате модела си от Scikit-learn във формат Onnx.

1. След това обработете данните си по същия начин, както в предишните уроци, като прочетете CSV файл с помощта на `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Премахнете първите две ненужни колони и запазете останалите данни като „X“:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Запазете етикетите като „y“:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Започнете обучението

Ще използваме библиотеката „SVC“, която осигурява добра точност.

1. Импортирайте подходящите библиотеки от Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Разделете данните на обучаващ и тестов набор, като запазите пропорциите на класовете, а след това балансирайте само обучаващия набор:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Прилагането на SMOTE преди разделянето може да доведе до изтичане на информация и завишаване на оценките при проверката. Оставете тестовия набор непроменен: той трябва да съдържа само оригинални рецепти с естественото им разпределение по класове.

1. Създайте модел за класификация SVC, както направихте в предишния урок:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Сега тествайте модела си, като извикате `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Отпечатайте отчет за класификацията, за да проверите качеството на модела:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Ето примерен отчет за оригиналните рецепти от тестовия набор (резултатите може да се различават според версиите на библиотеките):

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

### Преобразувайте модела си в Onnx

Уверете се, че преобразуването е с правилния номер на Tensor. В този набор от данни са посочени 380 съставки, така че трябва да зададете този брой в `FloatTensorType`:

1. Преобразувайте, като използвате номер на Tensor, равен на 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Създайте onx и запазете го във файл **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Забележка: можете да предадете [опции](https://onnx.ai/sklearn-onnx/parameterized.html) в скрипта си за преобразуване. В този случай предадохме стойност True за „nocl“ и False за „zipmap“. Тъй като това е модел за класификация, можете да премахнете ZipMap, който създава списък от речници (не е необходимо). `nocl` се отнася до включването на информация за класовете в модела. Намалете размера на модела, като зададете `nocl` стойност „True“. 

Изпълнението на целия бележник вече ще създаде Onnx модел и ще го запази в тази папка.

## Разгледайте модела си

Onnx моделите не се виждат много добре във Visual Studio Code, но има отличен безплатен софтуер, който много изследователи използват, за да визуализират модела и да се уверят, че е създаден правилно. Изтеглете [Netron](https://github.com/lutzroeder/Netron) и отворете файла model.onnx. Ще видите визуализация на простия си модел, с посочени 380 входа и класификатор:

![Визуализация в Netron](../../../../translated_images/bg/netron.a05f39410211915e.webp)

Netron е полезен инструмент за разглеждане на моделите ви.

Сега сте готови да използвате този чудесен модел в уеб приложение. Нека създадем приложение, което ще ви бъде от полза, когато погледнете в хладилника и се опитате да разберете каква комбинация от останалите ви съставки можете да използвате, за да приготвите дадена кухня според модела.

## Създайте уеб приложение за препоръки

Можете да използвате модела си директно в уеб приложение. Тази архитектура ви позволява също да го изпълнявате локално и дори офлайн, ако е необходимо. Започнете, като създадете `index.html` файл в същата папка, в която сте запазили `model.onnx` файла.

1. В този файл _index.html_, добавете следната разметка:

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

1. Сега, докато работите в рамките на елементите `body` добавете малко разметка, за да покажете списък с квадратчета за отметка, съответстващи на някои съставки:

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

    Обърнете внимание, че на всяко квадратче за отметка е зададена стойност. Тя отразява индекса, на който се намира съставката в набора от данни. Например ябълката е в петата колона на този азбучен списък, затова стойността ѝ е „4“, тъй като започваме да броим от 0. Можете да прегледате [електронната таблица със съставките](../../../../4-Classification/data/ingredient_indexes.csv) за да откриете индекса на дадена съставка.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Първо импортирайте [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime позволява изпълнението на Onnx моделите ви на широка гама хардуерни платформи, включително чрез оптимизации и API за използване.

1. След като настроите Runtime, можете да го извикате:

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

В този код се случват няколко неща:

1. Създадохте масив от 380 възможни стойности (1 или 0) които се задават и изпращат към модела за извеждане на резултат, в зависимост от това дали е отметнато квадратчето на дадена съставка.
2. Създадохте масив от квадратчета за отметка и начин да определите дали са отметнати в `init` функция, която се извиква при стартиране на приложението. Когато квадратчето е отметнато, `ingredients` масивът се променя, за да отрази избраната съставка.
3. Създадохте `testCheckboxes` функция, която проверява дали е отметнато някое квадратче.
4. Използвате `startInference` функция при натискане на бутона и, ако е отметнато някое квадратче, започвате извеждането на резултат.
5. Процедурата за извеждане на резултат включва:
   1. Настройване на асинхронното зареждане на модела
   2. Създаване на структура Tensor, която да бъде изпратена към модела
   3. Създаване на „feeds“, които отразяват `float_input` вход, създаден при обучаването на модела (можете да използвате Netron, за да проверите това име)
   4. Изпращане на тези „feeds“ към модела и изчакване на отговор

## Тествайте приложението си

Отворете терминална сесия във Visual Studio Code в папката, където се намира файлът index.html. Уверете се, че сте инсталирали глобално [http-server](https://www.npmjs.com/package/http-server) и въведете `http-server` в командния ред. Трябва да се отвори localhost и да можете да видите уеб приложението си. Проверете коя кухня се препоръчва въз основа на различни съставки:

![Уеб приложение за съставки](../../../../translated_images/bg/web-app.4c76450cabe20036.webp)

Поздравления, създадохте уеб приложение за „препоръки“ с няколко полета. Отделете време да доразвиете системата!
## 🚀Предизвикателство

Уеб приложението ви е много минималистично, затова продължете да го доразвивате, като използвате съставките и индексите им от набора от данни [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) . Какви вкусови комбинации са подходящи за приготвянето на дадено национално ястие?

## [Тест след урока](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Преговор и самостоятелно обучение

В този урок беше направен само кратък преглед на полезността на създаването на система за препоръчване на хранителни съставки, но тази област на приложенията на машинното обучение е изключително богата на примери. Прочетете още за изграждането на такива системи:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Задание 

[Създайте нова система за препоръки](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от отговорност**:
Този документ е преведен с помощта на AI преводачески услуга [Co-op Translator](https://github.com/Azure/co-op-translator). Въпреки че се стремим към точност, моля имайте предвид, че автоматизираните преводи могат да съдържат грешки или неточности. Оригиналният документ на неговия роден език трябва да се счита за авторитетен източник. За критична информация се препоръчва професионален човешки превод. Ние не носим отговорност за каквито и да е недоразумения или неправилни тълкувания, произтичащи от използването на този превод.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->