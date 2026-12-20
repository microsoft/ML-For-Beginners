# Створіть вебзастосунок для рекомендацій кухонь

У цьому уроці ви створите модель класифікації, використовуючи деякі методи, які вивчили на попередніх уроках, і набір даних про смачні страви, що використовувався впродовж цієї серії. Крім того, ви створите невеликий вебзастосунок, який використовуватиме збережену модель за допомогою вебсередовища виконання Onnx.

Одне з найкорисніших практичних застосувань машинного навчання — створення систем рекомендацій, і сьогодні ви можете зробити перший крок у цьому напрямку!

[![Ось цей вебзастосунок](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Натисніть зображення вище, щоб переглянути відео: Джен Лупер створює вебзастосунок на основі класифікованих даних про кухні

## [Тест перед уроком](https://ff-quizzes.netlify.app/en/ml/quiz/25)

У цьому уроці ви дізнаєтеся:

- Як створити модель і зберегти її у форматі Onnx
- Як використовувати Netron для перегляду моделі
- Як використовувати модель у вебзастосунку для виконання інференсу

## Створіть модель

Створення систем машинного навчання для практичного застосування — важлива частина впровадження цих технологій у бізнес-системи. Ви можете використовувати моделі у своїх вебзастосунках (і за потреби використовувати їх офлайн) за допомогою Onnx.

У [попередньому уроці](../../3-Web-App/1-Web-App/README.md)ви створили модель регресії для спостережень за НЛО, «запакували» її та використали у застосунку Flask. Цю архітектуру корисно знати, але це повноцінний застосунок на Python із фронтендом і бекендом, тоді як ваші вимоги можуть передбачати використання застосунку на JavaScript. 

У цьому уроці ви створите просту систему для інференсу на JavaScript. Але спочатку потрібно навчити модель і перетворити її для використання з Onnx.

## Вправа — навчання моделі класифікації

Спершу навчіть модель класифікації, використовуючи очищений набір даних про кухні, який ми використовували раніше. 

1. Почніть з імпорту потрібних бібліотек:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Вам знадобиться «[skl2onnx](https://onnx.ai/sklearn-onnx/)», щоб перетворити модель Scikit-learn у формат Onnx.

1. Далі опрацюйте дані так само, як на попередніх уроках: прочитайте CSV-файл за допомогою `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Видаліть перші два непотрібні стовпці, а решту даних збережіть у «X»:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Збережіть мітки в «y»:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Почніть процедуру навчання

Ми використаємо бібліотеку «SVC», яка забезпечує високу точність.

1. Імпортуйте потрібні бібліотеки з Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Розділіть дані на навчальну й тестову вибірки, зберігши пропорції класів, а потім збалансуйте лише навчальну вибірку:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Застосування SMOTE до розділення даних може призвести до витоку інформації та завищити оцінки якості. Не змінюйте тестову вибірку: вона має містити лише початкові рецепти з природним розподілом класів.

1. Створіть модель класифікації SVC, як і на попередньому уроці:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Тепер перевірте модель, викликавши `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Виведіть звіт про класифікацію, щоб оцінити якість моделі:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Ось приклад звіту для початкових тестових рецептів (результати можуть відрізнятися залежно від версій бібліотек):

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

### Перетворіть модель у формат Onnx

Переконайтеся, що для перетворення вказано правильну кількість тензорів. У цьому наборі даних наведено 380 інгредієнтів, тому вкажіть це число в `FloatTensorType`:

1. Виконайте перетворення, указавши кількість тензорів 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Створіть onx і збережіть його у файлі **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Зверніть увагу: у сценарії перетворення можна передати [параметри](https://onnx.ai/sklearn-onnx/parameterized.html) . У цьому випадку ми передали значення True для «nocl» і False для «zipmap». Оскільки це модель класифікації, можна вимкнути ZipMap, який створює список словників (це не потрібно). `nocl` означає, що до моделі включено інформацію про класи. Зменште розмір моделі, встановивши значення `nocl` «True». 

Після запуску всього блокнота модель Onnx буде створено й збережено в цій папці.

## Перегляньте модель

Моделі Onnx не дуже зручно переглядати у Visual Studio Code, але є чудова безкоштовна програма, якою користуються багато дослідників, щоб візуалізувати модель і переконатися, що її створено правильно. Завантажте [Netron](https://github.com/lutzroeder/Netron) і відкрийте файл model.onnx. Ви побачите візуалізацію простої моделі з 380 входами та класифікатором:

![Візуалізація в Netron](../../../../translated_images/uk/netron.a05f39410211915e.webp)

Netron — зручний інструмент для перегляду моделей.

Тепер ви готові використати цю чудову модель у вебзастосунку. Створімо застосунок, який стане в пригоді, коли ви зазирнете до холодильника й захочете з’ясувати, яку страву певної кухні можна приготувати з наявних залишків інгредієнтів, за рекомендацією моделі.

## Створіть вебзастосунок для рекомендацій

Ви можете використовувати модель безпосередньо у вебзастосунку. Така архітектура також дає змогу запускати його локально, а за потреби — навіть офлайн. Спочатку створіть `index.html` у тій самій папці, де зберегли `model.onnx` файл.

1. У файлі _index.html_, додайте таку розмітку:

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

1. Тепер у межах `body` тегів додайте трохи розмітки, щоб відобразити список прапорців із кількома інгредієнтами:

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

    Зверніть увагу: кожному прапорцю задано значення. Воно відповідає індексу інгредієнта в наборі даних. Наприклад, у цьому алфавітному списку яблуко розташоване у п’ятому стовпці, тому його значення — «4», адже відлік починається з 0. Знайти індекс певного інгредієнта можна в [таблиці інгредієнтів](../../../../4-Classification/data/ingredient_indexes.csv) .

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Спочатку імпортуйте [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime дає змогу запускати моделі Onnx на широкому спектрі апаратних платформ, надаючи оптимізації та API для їх використання.

1. Після підключення Runtime його можна викликати:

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

У цьому коді відбувається кілька речей:

1. Ви створили масив із 380 можливих значень (1 або 0) які передаються моделі для інференсу залежно від того, чи встановлено прапорець певного інгредієнта.
2. Ви створили масив прапорців і спосіб перевірити, чи встановлено їх, у `init` функції, яку викликають під час запуску застосунку. Коли встановлюють прапорець, `ingredients` масив змінюється відповідно до вибраного інгредієнта.
3. Ви створили `testCheckboxes` функцію, яка перевіряє, чи встановлено хоча б один прапорець.
4. Ви використовуєте `startInference` функцію після натискання кнопки, і якщо встановлено хоча б один прапорець, починається інференс.
5. Процедура інференсу включає:
   1. Асинхронне завантаження моделі
   2. Створення структури Tensor для передавання моделі
   3. Створення «feeds», що відповідають `float_input` вхідним даним, які ви створили під час навчання моделі (цю назву можна перевірити за допомогою Netron)
   4. Передавання цих «feeds» моделі та очікування відповіді

## Перевірте свій застосунок

Відкрийте термінал у Visual Studio Code в папці, де міститься файл index.html. Переконайтеся, що у вас є [http-server](https://www.npmjs.com/package/http-server) глобально встановлений, і введіть `http-server` у командному рядку. Має відкритися localhost, де можна переглянути вебзастосунок. Перевірте, яку кухню рекомендовано для різних інгредієнтів:

![Вебзастосунок для роботи з інгредієнтами](../../../../translated_images/uk/web-app.4c76450cabe20036.webp)

Вітаємо! Ви створили вебзастосунок для «рекомендацій» із кількома полями. Приділіть час, щоб розширити його можливості!
## 🚀Виклик

Ваш вебзастосунок дуже простий, тож доповніть його, використовуючи інгредієнти та їхні індекси з даних [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) . Які поєднання смаків допоможуть приготувати певну національну страву?

## [Тест після уроку](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Огляд і самостійне навчання

У цьому уроці ми лише коротко торкнулися користі створення системи рекомендацій харчових інгредієнтів, але ця сфера застосування машинного навчання надзвичайно багата на приклади. Дізнайтеся більше про те, як створюють такі системи:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Завдання 

[Створіть нову систему рекомендацій](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Відмова від відповідальності**:
Цей документ було перекладено за допомогою сервісу штучного інтелекту для перекладу [Co-op Translator](https://github.com/Azure/co-op-translator). Хоча ми прагнемо до точності, будь ласка, майте на увазі, що автоматичні переклади можуть містити помилки або неточності. Оригінальний документ рідною мовою слід вважати авторитетним джерелом. Для критично важливої інформації рекомендується професійний людський переклад. Ми не несемо відповідальності за будь-які непорозуміння або неправильні тлумачення, що виникли внаслідок використання цього перекладу.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->