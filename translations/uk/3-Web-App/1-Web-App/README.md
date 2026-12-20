# Створення вебзастосунку для використання моделі машинного навчання

У цьому уроці ви навчите модель машинного навчання на наборі даних, який справді не з цього світу: _спостереженнях за НЛО протягом минулого століття_, з бази даних NUFORC.

Ви дізнаєтеся:

- Як «запакувати» навчену модель
- Як використовувати цю модель у застосунку Flask

Ми й надалі використовуватимемо ноутбуки для очищення даних і навчання моделі, але можна піти далі й дослідити, як використовувати модель «у реальному світі», так би мовити: у вебзастосунку.

Для цього потрібно створити вебзастосунок за допомогою Flask.

## [Тест перед лекцією](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Створення застосунку

Існує кілька способів створювати вебзастосунки, які використовують моделі машинного навчання. Архітектура вебзастосунку може впливати на спосіб навчання моделі. Уявіть, що ви працюєте в компанії, де команда фахівців із даних навчила модель, яку вам потрібно використовувати в застосунку.

### Що потрібно врахувати

Потрібно поставити собі чимало запитань:

- **Це вебзастосунок чи мобільний застосунок?** Якщо ви створюєте мобільний застосунок або вам потрібно використовувати модель в IoT-середовищі, можна скористатися [TensorFlow Lite](https://www.tensorflow.org/lite/) і використовувати модель у застосунку для Android або iOS.
- **Де буде розміщена модель?** У хмарі чи локально?
- **Підтримка роботи офлайн.** Чи має застосунок працювати офлайн?
- **Яку технологію використовували для навчання моделі?** Вибрана технологія може вплинути на інструменти, якими вам доведеться користуватися.
    - **Використання TensorFlow.** Наприклад, якщо ви навчаєте модель за допомогою TensorFlow, ця екосистема дає змогу перетворити модель TensorFlow для використання у вебзастосунку за допомогою [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Використання PyTorch.** Якщо ви створюєте модель за допомогою бібліотеки, наприклад [PyTorch](https://pytorch.org/), її можна експортувати у форматі [ONNX](https://onnx.ai/) (Open Neural Network Exchange) для використання у вебзастосунках на JavaScript, які можуть використовувати [Onnx Runtime](https://www.onnxruntime.ai/). Цей варіант буде розглянуто в майбутньому уроці для моделі, навченої за допомогою Scikit-learn.
    - **Використання Lobe.ai або Azure Custom Vision.** Якщо ви використовуєте ML SaaS (програмне забезпечення як послугу) систему, наприклад [Lobe.ai](https://lobe.ai/) або [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) для навчання моделі, цей тип програмного забезпечення дає змогу експортувати модель для багатьох платформ, зокрема створити спеціальний API, до якого ваша вебпрограма зможе звертатися в хмарі.

Також можна створити повноцінний вебзастосунок Flask, який навчатиме модель безпосередньо у веббраузері. Це також можна зробити за допомогою TensorFlow.js у середовищі JavaScript.

Оскільки в цьому курсі ми працювали з ноутбуками на Python, розгляньмо, що потрібно зробити, щоб експортувати навчену модель із такого ноутбука у формат, який зможе прочитати вебзастосунок на Python.

## Інструменти

Для цього завдання потрібні два інструменти: Flask і Pickle. Обидва працюють із Python.

✅ Що таке [Flask](https://palletsprojects.com/p/flask/)? Автори називають Flask «мікрофреймворком». Він надає базові можливості вебфреймворків для Python і рушій шаблонів для створення вебсторінок. Перегляньте [цей навчальний модуль](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) і потренуйтеся створювати застосунки за допомогою Flask.

✅ Що таке [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 — це модуль Python, який серіалізує та десеріалізує структуру об’єктів Python. Коли ви «запаковуєте» модель, ви серіалізуєте її структуру або перетворюєте її на плаский вигляд для використання у вебсередовищі. Будьте обережні: pickle сам по собі не є безпечним, тому не погоджуйтеся «розпаковувати» файл, якщо з’явиться відповідний запит. Запакований файл має розширення `.pkl`.

## Вправа — очистьте дані

У цьому уроці ви працюватимете з даними про 80 000 спостережень за НЛО, зібраними [NUFORC](https://nuforc.org) (Національним центром звітів про НЛО). У цих даних є цікаві описи спостережень за НЛО, наприклад:

- **Довгий приклад опису.** «Чоловік з’являється з променя світла, що осяює трав’янисте поле вночі, і біжить до стоянки Texas Instruments».
- **Короткий приклад опису.** «вогні переслідували нас».

Таблиця [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) містить стовпці з даними про `city`, `state` і `country` місце спостереження, `shape` об’єкта `latitude` та `longitude`.

У порожньому файлі [ноутбука](notebook.ipynb) з цього уроку:

1. імпортуйте `pandas`, `matplotlib`, а також `numpy` як у попередніх уроках, і імпортуйте таблицю ufos. Ось приклад набору даних:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Перетворіть дані ufos на невеликий фрейм даних із новими назвами стовпців. Перевірте унікальні значення в полі `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Тепер можна зменшити обсяг даних, із якими потрібно працювати: вилучити всі порожні значення й імпортувати лише спостереження тривалістю від 1 до 60 секунд:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Імпортуйте з бібліотеки Scikit-learn `LabelEncoder` для перетворення текстових значень країн на числа:

    ✅ LabelEncoder кодує дані в алфавітному порядку

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Ваші дані мають виглядати так:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Вправа — створіть модель

Тепер можна підготуватися до навчання моделі, розділивши дані на навчальну й тестову групи.

1. Виберіть три ознаки для навчання й задайте їх як вектор X, а вектором y буде `Country`. Ви маєте мати змогу ввести `Seconds`, `Latitude` і `Longitude` та отримати у відповідь ідентифікатор країни.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Навчіть модель за допомогою логістичної регресії:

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

Точність непогана **(близько 95%)**, що й не дивно, адже `Country` і `Latitude/Longitude` корелюють.

Створена вами модель не надто революційна, адже ви маєте змогу визначити `Country` за його `Latitude` і `Longitude`, але це хороша вправа для навчання на необроблених даних, які ви очистили й експортували, а потім використання цієї моделі у вебзастосунку.

## Вправа — «запакуйте» модель

Тепер час _запакувати_ вашу модель! Це можна зробити кількома рядками коду. Коли її буде _запаковано_, завантажте запаковану модель і перевірте її на прикладі масиву даних, що містить значення тривалості в секундах, широти й довготи,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Модель повертає **'3'**, — код країни Великої Британії. Дивовижно! 👽

Завантажуйте лише файли pickle, які ви створили самі або отримали з надійного джерела: завантаження pickle-файлу може виконати код Python. Навчайте й зберігайте модель у тому самому середовищі Python, яке використовуєте для Flask, щоб версії бібліотек збігалися.

> **Використовуйте це лише як локальний навчальний приклад.** У застосунку встановлено `debug=False`, але вбудований сервер розробки Flask призначений лише для локального навчання, а не для виробничого середовища. Не відкривайте до нього публічний доступ; для розгортання дотримуйтеся [рекомендацій Flask щодо виробничого середовища](https://flask.palletsprojects.com/en/stable/deploying/).

## Вправа — створіть застосунок Flask

Тепер можна створити застосунок Flask, який викликатиме вашу модель і повертатиме схожі результати, але в привабливішому вигляді.

1. Спочатку створіть папку з назвою **web-app** поруч із файлом _notebook.ipynb_ у якому міститься файл _ufo-model.pkl_ .

1. У цій папці створіть ще три папки: **static**, із папкою **css** усередині, а також **templates**. Тепер у вас мають бути такі файли й каталоги:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Перегляньте папку solution, щоб побачити готовий застосунок

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Перший файл, який потрібно створити в папці _web-app_ — це файл **requirements.txt** . Як і _package.json_ у застосунку JavaScript, цей файл містить перелік залежностей, потрібних застосунку. У файлі **requirements.txt** додайте такі рядки:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Тепер запустіть цей файл, перейшовши до папки _web-app_:

    ```bash
    cd web-app
    ```

1. У терміналі введіть `pip install`, щоб установити бібліотеки, перелічені у файлі _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Тепер можна створити ще три файли, щоб завершити застосунок:

    1. Створіть файл **app.py** у кореневій папці.
    2. Створіть файл **index.html** у каталозі _templates_ .
    3. Створіть файл **styles.css** у каталозі _static/css_ .

1. Додайте кілька стилів до файлу _styles.css_ :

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

1. Далі заповніть файл _index.html_ :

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

    Перегляньте шаблони в цьому файлі. Зверніть увагу на синтаксис «mustache» навколо змінних, які передаватиме застосунок, наприклад тексту прогнозу: `{{}}`. Також є форма, яка надсилає прогноз до маршруту `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. У файлі `app.py` додайте:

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

    > 💡 Порада: у цьому прикладі не вмикайте режим налагодження. Вбудований сервер Flask призначений для локального навчання, а не для виробничого хостингу.

Якщо запустити `python app.py` або `python3 app.py` — вебсервер запуститься локально, і ви зможете заповнити коротку форму, щоб отримати відповідь на важливе для вас запитання про місця спостереження за НЛО!

Перш ніж це зробити, погляньмо на частини `app.py`:

1. Спочатку завантажуються залежності й запускається застосунок.
1. Потім імпортується модель.
1. Далі на головному маршруті відображається index.html.

На маршруті `/predict` після надсилання форми відбувається кілька дій:

1. Застосунок перевіряє, що форма містить рівно одне значення для кожного поля з назвою. Значення секунд має бути від 1 до 60, як і в навчальних даних; широта — від -90 до 90 градусів, а довгота — від -180 до 180 градусів. Дозволені десяткові значення. Якщо значення відсутні, зайві, повторюються, не є числовими, не є скінченними або виходять за межі допустимого діапазону, форма повертається з поясненням і статусом HTTP `400` («помилковий запит»).
1. Коректні значення поміщаються в один рядок DataFrame із тими самими назвами й порядком стовпців, що й у навчальних даних: `Seconds`, `Latitude`, `Longitude`. Порядок полів у надісланій формі не змінює значення ознак.
2. Назви країн, які потрібно відобразити, перетворюються на читабельний текст на основі прогнозованого коду країни, і це значення передається назад до index.html для відображення в шаблоні.

Використовувати модель у такий спосіб, за допомогою Flask і запакованої моделі, відносно просто. Найскладніше — зрозуміти, якої форми мають бути дані, що надсилаються моделі для отримання прогнозу. Це повністю залежить від способу навчання моделі. Для цієї моделі потрібно ввести три точки даних, щоб отримати прогноз.

Щоб перевірити готовий приклад, запустіть `python -m unittest discover -s solution/web-app -p test_app.py -v` з каталогу цього уроку. Тести виконують комірки Python із ноутбука solution у тимчасовій копії, самостійно створюють модель і перевіряють коректні прогнози, порядок полів, некоректні вхідні дані, розташування моделі та параметр налагодження. Вони не перезаписують вашу модель або ноутбук.

У професійному середовищі легко побачити, наскільки важливою є комунікація між тими, хто навчає модель, і тими, хто використовує її у веб- чи мобільному застосунку. У нашому випадку це одна й та сама людина — ви!

---

## 🚀 Завдання

Замість того, щоб працювати в ноутбуці й імпортувати модель у застосунок Flask, можна навчати модель безпосередньо в застосунку Flask! Спробуйте перетворити свій код Python у ноутбуці, можливо, після очищення даних, щоб навчати модель безпосередньо в застосунку на маршруті з назвою `train`. Які переваги й недоліки такого підходу?

## [Тест після лекції](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Повторення та самостійне навчання

Існує багато способів створити вебзастосунок для використання моделей машинного навчання. Складіть список способів використання JavaScript або Python для створення вебзастосунку, що використовує машинне навчання. Продумайте архітектуру: чи має модель залишатися в застосунку, чи розміщуватися в хмарі? Якщо в хмарі, як ви отримуватимете до неї доступ? Зобразіть архітектурну модель вебрішення для прикладного машинного навчання.

## Завдання

[Спробуйте іншу модель](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Відмова від відповідальності**:
Цей документ було перекладено за допомогою сервісу штучного інтелекту для перекладу [Co-op Translator](https://github.com/Azure/co-op-translator). Хоча ми прагнемо до точності, будь ласка, майте на увазі, що автоматичні переклади можуть містити помилки або неточності. Оригінальний документ рідною мовою слід вважати авторитетним джерелом. Для критично важливої інформації рекомендується професійний людський переклад. Ми не несемо відповідальності за будь-які непорозуміння або неправильні тлумачення, що виникли внаслідок використання цього перекладу.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->