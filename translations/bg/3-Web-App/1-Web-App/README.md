# Създаване на уеб приложение за използване на ML модел

В този урок ще обучите ML модел с набор от данни, който е наистина от друг свят: _наблюдения на НЛО през последния век_, от базата данни на NUFORC.

Ще научите:

- Как да „пикирате“ обучен модел
- Как да използвате този модел в приложение на Flask

Ще продължим да използваме тетрадки за почистване на данните и обучение на модела, но можете да направите още една крачка, като проучите използването му „в реалния свят“, така да се каже: в уеб приложение.

За целта трябва да създадете уеб приложение с Flask.

## [Тест преди лекцията](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Създаване на приложение

Има няколко начина за създаване на уеб приложения, които използват модели за машинно обучение. Уеб архитектурата ви може да повлияе на начина, по който се обучава моделът. Представете си, че работите в компания, където екипът по наука за данните е обучил модел, който искат да използвате в приложение.

### Съображения

Трябва да си зададете много въпроси:

- **Уеб приложение ли е или мобилно приложение?** Ако създавате мобилно приложение или трябва да използвате модела в контекст на IoT, можете да използвате [TensorFlow Lite](https://www.tensorflow.org/lite/) и да използвате модела в приложение за Android или iOS.
- **Къде ще се намира моделът?** В облака или локално?
- **Поддръжка офлайн.** Трябва ли приложението да работи офлайн?
- **Каква технология е използвана за обучение на модела?** Избраната технология може да повлияе на инструментите, които трябва да използвате.
    - **Използване на TensorFlow.** Ако например обучавате модел с TensorFlow, тази екосистема позволява да конвертирате TensorFlow модел за използване в уеб приложение чрез [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Използване на PyTorch.** Ако създавате модел с библиотека като [PyTorch](https://pytorch.org/), можете да го експортирате във формат [ONNX](https://onnx.ai/) (Open Neural Network Exchange) за използване в уеб приложения на JavaScript, които поддържат [Onnx Runtime](https://www.onnxruntime.ai/). Тази възможност ще бъде разгледана в бъдещ урок за модел, обучен със Scikit-learn.
    - **Използване на Lobe.ai или Azure Custom Vision.** Ако използвате ML SaaS (софтуер като услуга) система като [Lobe.ai](https://lobe.ai/) или [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) за обучение на модел, този тип софтуер предлага начини за експортиране на модела за много платформи, включително създаване на специализиран API, към който вашето онлайн приложение да изпраща заявки в облака.

Можете също така да създадете цялостно уеб приложение на Flask, което да обучава модела директно в уеб браузър. Това може да стане и с TensorFlow.js в контекст на JavaScript.

За нашите цели, след като досега сме работили с тетрадки на Python, нека разгледаме стъпките за експортиране на обучен модел от такава тетрадка във формат, който може да бъде прочетен от уеб приложение, създадено с Python.

## Инструменти

За тази задача са ви нужни два инструмента: Flask и Pickle, които работят с Python.

✅ Какво е [Flask](https://palletsprojects.com/p/flask/)? Създателите му го определят като „микрорамка“. Flask предоставя основните възможности на уеб рамките чрез Python и шаблонен механизъм за създаване на уеб страници. Разгледайте [този модул на Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) за да се упражните в създаването на приложения с Flask.

✅ Какво е [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 е модул на Python, който сериализира и десериализира структурата на Python обекти. Когато „пикирате“ модел, сериализирате или опростявате структурата му, за да го използвате в уеб среда. Бъдете внимателни: pickle не е защитен по своята същност, затова внимавайте, ако получите подкана да „депикирате“ файл. Пикираният файл има разширение `.pkl`.

## Упражнение — почистете данните си

В този урок ще използвате данни от 80 000 наблюдения на НЛО, събрани от [NUFORC](https://nuforc.org) (Националния център за докладване на НЛО). Тези данни съдържат интересни описания на наблюдения на НЛО, например:

- **Дълго примерно описание.** „Мъж излиза от лъч светлина, който огрява тревисто поле през нощта, и хуква към паркинга на Texas Instruments.“
- **Кратко примерно описание.** „светлините ни преследваха“.

Електронната таблица [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) съдържа колони с информация за `city`, `state` и `country` мястото на наблюдението, `shape` на обекта `latitude` и `longitude`.

В празната [тетрадка](notebook.ipynb) включена в този урок:

1. импортирайте `pandas`, `matplotlib`, както направихте в предишните уроци, и импортирайте електронната таблица ufos. Можете да разгледате примерен набор от данни: `numpy` като в предишните уроци, и импортирайте електронната таблица ufos. Можете да разгледате примерен набор от данни:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Преобразувайте данните за НЛО в малък датафрейм с нови заглавия. Проверете уникалните стойности в полето `Country` полето.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Сега можете да намалите обема на данните, с които трябва да работите, като премахнете всички нулеви стойности и импортирате само наблюдения с продължителност между 1 и 60 секунди:

    ```python
    ufos.dropna(inplace=True)
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Импортирайте библиотеката `LabelEncoder` на Scikit-learn, за да преобразувате текстовите стойности за държавите в числа:

    ✅ LabelEncoder кодира данните по азбучен ред

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Данните ви трябва да изглеждат така:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Упражнение — създайте модела си

Сега можете да се подготвите за обучението на модел, като разделите данните на обучаваща и тестова група.

1. Изберете трите признака, на които искате да обучите модела, за вектора X, а векторът y ще бъде `Country`. Трябва да можете да подадете `Seconds`, `Latitude` и `Longitude` и да получите като резултат идентификатор на държава.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Обучете модела си с логистична регресия:

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

Точността не е лоша **(около 95%)**, което не е изненадващо, тъй като `Country` и `Latitude/Longitude` корелират.

Създаденият от вас модел не е кой знае колко революционен — би трябвало да можете да изведете `Country` от неговите `Latitude` и `Longitude`, но това е добро упражнение за обучение върху необработени данни, които сте почистили и експортирали, а след това за използване на модела в уеб приложение.

## Упражнение — „пикирайте“ модела си

Сега е време да _пикирате_ модела си! Това може да стане с няколко реда код. След като го _пикирате_, заредете пикирания модел и го тествайте с примерен масив от данни, съдържащ стойности за секунди, географска ширина и географска дължина,

```python
import pickle
model_filename = 'ufo-model.pkl'
pickle.dump(model, open(model_filename,'wb'))

model = pickle.load(open('ufo-model.pkl','rb'))
print(model.predict([[50,44,-12]]))
```

Моделът връща **'3'**, което е кодът на държавата за Обединеното кралство. Доста диво! 👽

Зареждайте само pickle файл, който сте създали сами или сте получили от надежден източник: зареждането на такъв файл може да изпълни код на Python. Обучете и запазете модела в същата среда на Python, която използвате за Flask, за да съвпадат версиите на библиотеките.

## Упражнение — създайте приложение на Flask

Сега можете да създадете приложение на Flask, което извиква модела ви и връща подобни резултати, но по-привлекателно визуално.

1. Започнете със създаването на папка с име **web-app** до файла _notebook.ipynb_ където се намира файлът ви _ufo-model.pkl_ .

1. В тази папка създайте още три папки: **static**, с папка **css** в нея и папка **templates**. Сега трябва да имате следните файлове и директории:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Погледнете папката с решението, за да видите готовото приложение

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Първият файл, който трябва да създадете в папката _web-app_ е файлът **requirements.txt** . Подобно на _package.json_ в приложение на JavaScript, този файл съдържа списък със зависимостите, необходими на приложението. Във файла **requirements.txt** добавете следните редове:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Сега изпълнете този файл, като отидете в папката _web-app_:

    ```bash
    cd web-app
    ```

1. В терминала въведете `pip install`, за да инсталирате библиотеките, изброени във файла _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Сега сте готови да създадете още три файла, за да завършите приложението:

    1. Създайте файла **app.py** в основната папка.
    2. Създайте файла **index.html** в папката _templates_ .
    3. Създайте файла **styles.css** в папката _static/css_ .

1. Добавете няколко стила във файла _styles.css_ :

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

1. След това попълнете файла _index.html_ :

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

    Разгледайте шаблоните в този файл. Обърнете внимание на синтаксиса с „мустачки“ около променливите, които ще бъдат предоставени от приложението, например текста с предсказанието `{{}}`. Има и формуляр, който изпраща предсказание към маршрута `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Във файла `app.py` добавете:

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

    > 💡 Съвет: за този пример оставете режима за отстраняване на грешки изключен. Вграденият сървър на Flask е предназначен за локално обучение, а не за производствен хостинг.

Ако изпълните `python app.py` или `python3 app.py` — вашият уеб сървър ще се стартира локално и ще можете да попълните кратък формуляр, за да получите отговор на въпроса, който ви вълнува: къде са били забелязани НЛО!

Преди да го направите, разгледайте частите на `app.py`:

1. Първо се зареждат зависимостите и се стартира приложението.
1. След това се импортира моделът.
1. После index.html се изобразява на началния маршрут.

При `/predict` маршрута се случват няколко неща, когато формулярът бъде изпратен:

1. Приложението проверява дали формулярът съдържа точно по една стойност за всяко поле с име. Продължителността в секунди трябва да е между 1 и 60, както в обучаващите данни; географската ширина трябва да е между -90 и 90 градуса, а географската дължина — между -180 и 180 градуса. Допускат се десетични стойности. При липсващи, излишни, повтарящи се, нечислови, нефинитни или извън допустимия диапазон стойности формулярът се връща с обяснение и HTTP статус `400` (невалидна заявка).
1. Валидните стойности се поставят в едноредов DataFrame със същите имена и ред на колоните като в обучаващите данни: `Seconds`, `Latitude`, `Longitude`. Редът на полетата във изпратения формуляр не променя значението на признаците.
2. Държавите, които искаме да покажем, се преобразуват от предсказания им код в текст, който може да се чете, и тази стойност се изпраща обратно към index.html, за да се изобрази в шаблона.

Използването на модел по този начин, с Flask и пикиран модел, е сравнително лесно. Най-трудно е да разберете каква форма трябва да имат данните, изпращани към модела, за да получите предсказание. Това зависи изцяло от начина, по който е бил обучен моделът. За да получите предсказание от този модел, трябва да въведете три точки с данни.

За да проверите готовия пример, изпълнете `python -m unittest discover -s solution/web-app -p test_app.py -v` от директорията на този урок. Тестовете изпълняват клетките с Python код от тетрадката с решението в нейно временно копие, генерират собствен модел и проверяват валидните предсказания, реда на полетата, невалидните входни данни, местоположението на модела и настройката за отстраняване на грешки. Те не презаписват модела ви или тетрадката.

В професионална среда става ясно колко важна е добрата комуникация между хората, които обучават модела, и тези, които го използват в уеб или мобилно приложение. В нашия случай това е само един човек — вие!

---

## 🚀 Предизвикателство

Вместо да работите в тетрадка и да импортирате модела в приложението на Flask, можете да обучите модела направо в приложението на Flask! Опитайте да преобразувате кода си на Python от тетрадката, например след почистването на данните, така че моделът да се обучава в приложението по маршрут с име `train`. Какви са предимствата и недостатъците на този подход?

## [Тест след лекцията](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Преговор и самостоятелно учене

Има много начини да създадете уеб приложение, което използва модели за машинно обучение. Направете списък с начините, по които бихте могли да използвате JavaScript или Python, за да създадете уеб приложение, използващо машинно обучение. Обмислете архитектурата: моделът трябва ли да остане в приложението или да се намира в облака? Ако е второто, как бихте осъществили достъп до него? Начертайте архитектура за уеб решение, прилагащо машинно обучение.

## Задание

[Опитайте различен модел](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от отговорност**:
Този документ е преведен с помощта на AI преводачески услуга [Co-op Translator](https://github.com/Azure/co-op-translator). Въпреки че се стремим към точност, моля имайте предвид, че автоматизираните преводи могат да съдържат грешки или неточности. Оригиналният документ на неговия роден език трябва да се счита за авторитетен източник. За критична информация се препоръчва професионален човешки превод. Ние не носим отговорност за каквито и да е недоразумения или неправилни тълкувания, произтичащи от използването на този превод.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->