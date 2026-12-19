# Создание веб-приложения для работы с моделью машинного обучения

В этом уроке вы обучите модель машинного обучения на данных не от мира сего: _наблюдениях НЛО за последнее столетие_, взятых из базы данных NUFORC.

Вы узнаете:

- как «запикливать» обученную модель
- как использовать эту модель в приложении Flask

Мы продолжим работать с блокнотами: очищать данные и обучать модель. Но можно пойти дальше и попробовать использовать модель «в реальных условиях», так сказать, — в веб-приложении.

Для этого нужно создать веб-приложение с помощью Flask.

## [Тест перед лекцией](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Создание приложения

Существует несколько способов создавать веб-приложения, использующие модели машинного обучения. Архитектура веб-приложения может повлиять на способ обучения модели. Представьте, что вы работаете в компании, где группа специалистов по анализу данных обучила модель, которую вам нужно использовать в приложении.

### Что следует учесть

Нужно задать себе много вопросов:

- **Это веб-приложение или мобильное приложение?** Если вы создаёте мобильное приложение или вам нужно использовать модель в контексте Интернета вещей, можно воспользоваться [TensorFlow Lite](https://www.tensorflow.org/lite/) и использовать модель в приложении для Android или iOS.
- **Где будет находиться модель?** В облаке или локально?
- **Работа без подключения к сети.** Должно ли приложение работать без подключения к сети?
- **Какая технология использовалась для обучения модели?** Выбранная технология может повлиять на инструменты, которые вам понадобятся.
    - **Использование TensorFlow.** Например, если вы обучаете модель с помощью TensorFlow, эта экосистема позволяет преобразовать модель TensorFlow для использования в веб-приложении с помощью [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Использование PyTorch.** Если вы создаёте модель с помощью такой библиотеки, как [PyTorch](https://pytorch.org/), можно экспортировать её в формате [ONNX](https://onnx.ai/) (Open Neural Network Exchange) для использования в веб-приложениях на JavaScript, которые могут работать с [Onnx Runtime](https://www.onnxruntime.ai/). В одном из следующих уроков мы рассмотрим этот вариант на примере модели, обученной с помощью Scikit-learn.
    - **Использование Lobe.ai или Azure Custom Vision.** Если вы используете систему машинного обучения типа SaaS («программное обеспечение как услуга») , например [Lobe.ai](https://lobe.ai/) или [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) для обучения модели, такое программное обеспечение позволяет экспортировать модель для многих платформ, в том числе создать специальный API, к которому ваше веб-приложение сможет обращаться через облако.

Вы также можете создать целое веб-приложение на Flask, которое будет обучать модель прямо в веб-браузере. Это также можно сделать с помощью TensorFlow.js в среде JavaScript.

В нашем случае, поскольку мы работали с блокнотами на Python, рассмотрим, как экспортировать обученную модель из такого блокнота в формат, который сможет прочитать веб-приложение на Python.

## Инструменты

Для этого задания вам понадобятся два инструмента: Flask и Pickle. Оба работают с Python.

✅ Что такое [Flask](https://palletsprojects.com/p/flask/)? Flask — это, по определению его создателей, «микрофреймворк», который предоставляет базовые возможности веб-фреймворков для Python и шаблонизатор для создания веб-страниц. Попробуйте пройти [этот модуль Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) и потренироваться создавать приложения с Flask.

✅ Что такое [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 — это модуль Python, который сериализует и десериализует структуры объектов Python. Когда вы «запикливаете» модель, вы сериализуете или уплощаете её структуру, чтобы использовать её в вебе. Будьте осторожны: pickle не является безопасным по своей сути, поэтому не распаковывайте файл pickle, если вас об этом попросят. Файл pickle имеет расширение `.pkl`.

## Упражнение — очистка данных

В этом уроке вы будете работать с данными о 80 000 наблюдений НЛО, собранными [NUFORC](https://nuforc.org) (Национальным центром сообщений об НЛО). В данных есть несколько интересных описаний наблюдений НЛО, например:

- **Длинное описание.** «Ночью из луча света, падающего на травянистое поле, появляется мужчина и бежит к парковке Texas Instruments».
- **Короткое описание.** «огни преследовали нас».

В таблице [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) есть столбцы с данными о `city`, `state` и `country` месте наблюдения, `shape` объекте `latitude` и `longitude`.

В пустом [блокноте](notebook.ipynb) из этого урока:

1. импортируйте `pandas`, `matplotlib`, а также `numpy` и импортируйте таблицу ufos, как вы делали в предыдущих уроках. Вот пример набора данных:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Преобразуйте данные ufos в небольшой фрейм данных с новыми заголовками. Проверьте уникальные значения в поле `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Теперь можно сократить объём данных, с которыми нам предстоит работать: удалите все пустые значения и импортируйте только наблюдения длительностью от 1 до 60 секунд:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Импортируйте библиотеку `LabelEncoder` Scikit-learn, чтобы преобразовать текстовые значения стран в числа:

    ✅ LabelEncoder кодирует данные в алфавитном порядке

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Данные должны выглядеть так:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Упражнение — создание модели

Теперь можно подготовиться к обучению модели, разделив данные на обучающую и тестовую выборки.

1. Выберите три признака для обучения в качестве вектора X, а вектором y будет `Country`. Нужно иметь возможность вводить `Seconds`, `Latitude` и `Longitude` и получать в ответ идентификатор страны.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Обучите модель с помощью логистической регрессии:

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

Точность неплохая **(около 95%)**, что неудивительно, поскольку `Country` и `Latitude/Longitude` коррелируют.

Созданная модель не совершает прорыва: ведь вы должны суметь определить `Country` по его `Latitude` и `Longitude`, но это хорошее упражнение: вы обучите модель на исходных данных, которые очистили и экспортировали, а затем используете эту модель в веб-приложении.

## Упражнение — «запикливание» модели

Теперь пора _запикливать_ вашу модель! Это можно сделать несколькими строками кода. После того как модель будет _запиклирована,_, загрузите её и проверьте на примере массива данных со значениями длительности в секундах, широты и долготы.

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Модель возвращает **'3'**, , то есть код страны для Великобритании. Вот это да! 👽! 👽

Загружайте только созданные вами файлы pickle или файлы из доверенного источника: загрузка файла pickle может выполнить код Python. Обучайте и сохраняйте модель в той же среде Python, в которой используете Flask, чтобы версии библиотек совпадали.

> **Используйте это только как локальный учебный пример.** В приложении задано значение `debug=False`, но встроенный сервер разработки Flask всё равно предназначен для локальной практики, а не для промышленной эксплуатации. Не открывайте к нему публичный доступ; при развёртывании следуйте [рекомендациям Flask для промышленной эксплуатации](https://flask.palletsprojects.com/en/stable/deploying/).

## Упражнение — создание приложения Flask

Теперь можно создать приложение Flask, которое будет обращаться к модели и возвращать похожие результаты, но в более наглядном виде.

1. Сначала создайте папку с названием **web-app** рядом с файлом _notebook.ipynb_ , в котором находится файл _ufo-model.pkl_ .

1. В этой папке создайте ещё три папки: **static**, с папкой **css** внутри неё, а также папку **templates**. Теперь у вас должны быть следующие файлы и каталоги:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Посмотрите папку с решением, чтобы увидеть готовое приложение

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Первый файл, который нужно создать в папке _web-app_ , — это файл **requirements.txt** . Как и _package.json_ в приложении JavaScript, этот файл содержит список зависимостей, необходимых приложению. В файл **requirements.txt** добавьте следующие строки:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Теперь запустите этот файл, перейдя в каталог _web-app_:

    ```bash
    cd web-app
    ```

1. В терминале введите `pip install`, чтобы установить библиотеки, перечисленные в файле _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Теперь можно создать ещё три файла, чтобы завершить приложение:

    1. Создайте файл **app.py** в корневой папке.
    2. Создайте файл **index.html** в каталоге _templates_ .
    3. Создайте файл **styles.css** в каталоге _static/css_ .

1. Добавьте несколько стилей в файл _styles.css_ :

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

1. Затем заполните файл _index.html_ :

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

    Обратите внимание на шаблонизацию в этом файле. Например, вокруг переменных, которые передаются из приложения, таких как текст предсказания, используются двойные фигурные скобки: `{{}}`. Здесь также есть форма, которая отправляет предсказание на маршрут `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. В файл `app.py` добавьте:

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

    > 💡 Совет: для этого примера оставьте режим отладки выключенным. Встроенный сервер Flask предназначен для локального обучения, а не для промышленного размещения.

Если запустить `python app.py` или `python3 app.py` — веб-сервер запустится локально, и вы сможете заполнить короткую форму, чтобы получить ответ на животрепещущий вопрос о том, где наблюдали НЛО!

Прежде чем это сделать, посмотрите на части `app.py`:

1. Сначала загружаются зависимости и запускается приложение.
1. Затем импортируется модель.
1. После этого index.html отображается на главном маршруте.

На маршруте `/predict` при отправке формы происходит несколько действий:

1. Приложение проверяет, что форма содержит ровно одно значение для каждого именованного поля. Длительность должна составлять от 1 до 60 секунд, как и в обучающих данных; широта должна быть в диапазоне от -90 до 90 градусов, а долгота — от -180 до 180 градусов. Допускаются десятичные значения. Если данные отсутствуют, содержат лишние или повторяющиеся значения, не являются числовыми или конечными либо выходят за допустимый диапазон, форма возвращается с пояснением и статусом HTTP `400` («неверный запрос»).
1. Допустимые значения помещаются в однострочный DataFrame с теми же именами и порядком столбцов, что и в обучающих данных: `Seconds`, `Latitude`, `Longitude`. Порядок полей в отправленной форме не меняет значения признаков.
2. Страны, которые мы хотим отобразить, преобразуются из предсказанного кода страны в удобочитаемый текст, после чего это значение передаётся обратно в index.html для отображения в шаблоне.

Использовать модель таким способом, с Flask и моделью в формате pickle, довольно просто. Сложнее всего понять, какие данные и в каком виде нужно передать модели, чтобы получить предсказание. Это зависит от того, как модель была обучена. Для этой модели нужно ввести три значения, чтобы получить предсказание.

Чтобы проверить готовый пример, запустите `python -m unittest discover -s solution/web-app -p test_app.py -v` из каталога этого урока. Тесты выполняют ячейки Python из блокнота с решением во временной копии, создают собственную модель и проверяют корректные предсказания, порядок полей, недопустимые входные данные, расположение модели и настройку отладки. Исходные модель и блокнот не перезаписываются.

В профессиональной среде становится ясно, насколько важно взаимодействие между теми, кто обучает модель, и теми, кто использует её в веб- или мобильном приложении. В нашем случае это один человек — вы!

---

## 🚀 Задание

Вместо того чтобы работать в ноутбуке и импортировать модель во Flask-приложение, можно обучить модель прямо во Flask-приложении! Попробуйте преобразовать код Python из ноутбука, например после очистки данных, чтобы обучить модель непосредственно в приложении на маршруте с именем `train`. Каковы преимущества и недостатки такого подхода?

## [Тест после лекции](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Повторение и самостоятельная работа

Существует множество способов создавать веб-приложения, использующие модели машинного обучения. Составьте список способов, которыми можно использовать JavaScript или Python для создания веб-приложения с применением машинного обучения. Продумайте архитектуру: должна ли модель оставаться в приложении или работать в облаке? Если в облаке, как вы будете к ней обращаться? Нарисуйте архитектурную схему веб-решения для прикладного машинного обучения.

## Задание

[Попробуйте другую модель](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от ответственности**:
Этот документ был переведен с использованием сервиса машинного перевода [Co-op Translator](https://github.com/Azure/co-op-translator). Несмотря на наши усилия по обеспечению точности, имейте в виду, что автоматический перевод может содержать ошибки или неточности. Оригинальный документ на его исходном языке следует считать авторитетным источником. Для получения критически важной информации рекомендуется обратиться к профессиональному человеческому переводу. Мы не несем ответственности за любые недоразумения или неправильные толкования, возникшие в результате использования этого перевода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->