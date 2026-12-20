# Създайте уеб приложение, което използва ML модел

В този урок ще обучите ML модел с набор от данни от друг свят: _наблюдения на НЛО през последния век_, извлечени от базата данни на NUFORC.

Ще научите:

- Как да „пикълнете“ обучен модел
- Как да използвате този модел във Flask приложение

Ще продължим да използваме бележници за почистване на данните и обучение на модела, но можете да направите още една крачка, като проучите как да използвате модел „в реални условия“, така да се каже: в уеб приложение.

За целта трябва да създадете уеб приложение с Flask.

## [Тест преди урока](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Създаване на приложение

Има няколко начина за създаване на уеб приложения, които използват модели за машинно обучение. Уеб архитектурата ви може да повлияе на начина, по който обучавате модела. Представете си, че работите в компания, където екипът по наука за данните е обучил модел, който искат да използвате в приложение.

### Съображения

Има много въпроси, които трябва да си зададете:

- **Уеб приложение ли е или мобилно приложение?** Ако създавате мобилно приложение или трябва да използвате модела в контекст на IoT, можете да използвате [TensorFlow Lite](https://www.tensorflow.org/lite/) и да използвате модела в приложение за Android или iOS.
- **Къде ще се намира моделът?** В облака или локално?
- **Поддръжка офлайн.** Трябва ли приложението да работи офлайн?
- **С каква технология е обучен моделът?** Избраната технология може да повлияе на инструментите, които трябва да използвате.
    - **Използване на TensorFlow.** Ако например обучавате модел с TensorFlow, тази екосистема предоставя възможност за преобразуване на TensorFlow модел за използване в уеб приложение чрез [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Използване на PyTorch.** Ако създавате модел с библиотека като [PyTorch](https://pytorch.org/), можете да го експортирате във формат [ONNX](https://onnx.ai/) (Обмен на невронни мрежи с отворен код) за използване в уеб приложения на JavaScript, които могат да използват [Onnx Runtime](https://www.onnxruntime.ai/). Тази възможност ще бъде разгледана в бъдещ урок за модел, обучен с Scikit-learn.
    - **Използване на Lobe.ai или Azure Custom Vision.** Ако използвате ML SaaS (софтуер като услуга) система като [Lobe.ai](https://lobe.ai/) или [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) за обучение на модел, този тип софтуер предоставя начини за експортиране на модела за много платформи, включително създаване на специализиран API, към който вашето онлайн приложение може да изпраща заявки в облака.

Можете също така да създадете цялостно Flask уеб приложение, което да обучава самия модел в уеб браузър. Това може да се направи и с TensorFlow.js в среда на JavaScript.

За нашите цели, тъй като досега работихме с бележници на Python, нека разгледаме стъпките за експортиране на обучен модел от такъв бележник във формат, който може да бъде прочетен от уеб приложение, създадено с Python.

## Инструменти

За тази задача са ви нужни два инструмента: Flask и Pickle, и двата работят с Python.

✅ Какво е [Flask](https://palletsprojects.com/p/flask/)? Определен като „микрорамка“ от създателите си, Flask предоставя основните функции на уеб рамките чрез Python и шаблонна машина за създаване на уеб страници. Разгледайте [този обучителен модул на Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) за да упражните създаването на приложения с Flask.

✅ Какво е [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 е модул на Python, който сериализира и десериализира структурата на обект в Python. Когато „пикълнете“ модел, сериализирате или сплесквате структурата му, за да го използвате в уеб среда. Внимавайте: pickle поначало не е защитен, затова бъдете внимателни, ако получите подкана да „разпикълнете“ файл. Файлът с пикълнат модел има разширение `.pkl`.

## Упражнение — почистете данните си

В този урок ще използвате данни от 80 000 наблюдения на НЛО, събрани от [NUFORC](https://nuforc.org) (Националния център за докладване на НЛО). Тези данни съдържат интересни описания на наблюдения на НЛО, например:

- **Дълго примерно описание.** „Мъж излиза от лъч светлина, който огрява тревисто поле през нощта, и се затичва към паркинга на Texas Instruments“.
- **Кратко примерно описание.** „светлините ни преследваха“.

Файлът [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) съдържа колони за `city`, `state` и `country` мястото, където е станало наблюдението, обекта `shape` и неговото `latitude` и `longitude`.

В празния [бележник](notebook.ipynb) от този урок:

1. import `pandas`, `matplotlib`, и `numpy` както направихте в предишните уроци, и импортирайте електронната таблица с данните за НЛО. Можете да разгледате примерен набор от данни:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Преобразувайте данните за НЛО в малък dataframe с нови заглавия. Проверете уникалните стойности в полето `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Сега можете да намалите обема на данните, с които трябва да работим, като премахнете всички нулеви стойности и импортирате само наблюдения с продължителност между 1 и 60 секунди:

    ```python
    ufos = ufos.dropna()
    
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

Сега можете да се подготвите за обучение на модел, като разделите данните на набори за обучение и тестване.

1. Изберете трите характеристики, с които искате да обучите модела, като вектора X, а векторът y ще бъде `Country`. Искате да можете да въведете `Seconds`, `Latitude` и `Longitude` и да получите идентификатор на държава.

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
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

Точността не е лоша **(около 95%)**, което не е изненадващо, тъй като `Country` и `Latitude/Longitude` са корелирани.

Създаденият модел не е особено революционен, тъй като би трябвало да можете да изведете `Country` от неговите `Latitude` и `Longitude`, но това е добро упражнение за обучение с необработени данни, които сте почистили и експортирали, и за използване на този модел в уеб приложение.

## Упражнение — „пикълнете“ модела си

Сега е време да _пикълнете_ модела си! Това може да стане с няколко реда код. След като бъде _пикълнат_, заредете пикълнатия модел и го тествайте с примерен масив от данни, съдържащ стойности за секундите, географската ширина и географската дължина,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Моделът връща **'3'**, което е кодът на държавата за Обединеното кралство. Страхотно! 👽

Зареждайте само pickle файл, който сте създали сами или сте получили от надежден източник: зареждането на pickle файл може да изпълни Python код. Обучете и запазете модела в същата среда на Python, която използвате за Flask, за да съвпадат версиите на библиотеките.

> **Използвайте това само като локална учебна демонстрация.** Приложението задава `debug=False`, но вграденият сървър за разработка на Flask все пак е предназначен за локална практика, а не за продукционна среда. Не го излагайте като публична услуга; за внедряване следвайте [насоките на Flask за продукционна среда](https://flask.palletsprojects.com/en/stable/deploying/).

## Упражнение — създайте Flask приложение

Сега можете да създадете Flask приложение, което извиква модела ви и връща подобни резултати, но по-визуално приятен начин.

1. Започнете, като създадете папка с име **web-app** до файла _notebook.ipynb_ , където се намира вашият файл _ufo-model.pkl_ .

1. В тази папка създайте още три папки: **static**, с папка **css** в нея, и **templates**. Сега трябва да имате следните файлове и директории:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Разгледайте папката с решението, за да видите завършеното приложение

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Първият файл, който трябва да създадете в папката _web-app_ е файлът **requirements.txt** . Както _package.json_ в приложение на JavaScript, този файл съдържа списък със зависимостите, необходими на приложението. Във файла **requirements.txt** добавете редовете:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Сега стартирайте този файл, като отидете в папката _web-app_:

    ```bash
    cd web-app
    ```

1. В терминала въведете `pip install`, за да инсталирате библиотеките, изброени във файла _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Сега сте готови да създадете още три файла, за да завършите приложението:

    1. Създайте **app.py** в основната папка.
    2. Създайте **index.html** в папката _templates_ .
    3. Създайте **styles.css** в папката _static/css_ .

1. Допълнете файла _styles.css_ с няколко стила:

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

1. След това допълнете файла _index.html_ :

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

    Разгледайте шаблоните в този файл. Обърнете внимание на синтаксиса с „мустачки“ около променливите, които ще бъдат предоставени от приложението, например текста с прогнозата: `{{}}`. Има и формуляр, който изпраща заявка за прогноза към маршрута `/predict` .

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

    > 💡 Съвет: оставете режима за отстраняване на грешки изключен за този пример. Вграденият сървър на Flask е за локално обучение, а не за хостване в продукционна среда.

Ако изпълните `python app.py` или `python3 app.py` — уеб сървърът ви ще се стартира локално и ще можете да попълните кратък формуляр, за да получите отговор на наболелия си въпрос за местата, където са били забелязани НЛО!

Преди това разгледайте частите на `app.py`:

1. Първо се зареждат зависимостите и се стартира приложението.
1. След това се импортира моделът.
1. После index.html се визуализира на началния маршрут.

На маршрута `/predict` при изпращане на формуляра се случват няколко неща:

1. Приложението проверява дали формулярът съдържа точно по една стойност за всяко именувано поле. Стойността за секундите трябва да е между 1 и 60, както в данните за обучение; географската ширина трябва да е между -90 и 90 градуса, а географската дължина — между -180 и 180 градуса. Приемат се десетични стойности. Липсващи, допълнителни, повтарящи се, нечислови, непредставими като крайни числа или извън допустимия диапазон стойности връщат формуляра с обяснение и HTTP статус `400` (невалидна заявка).
1. Валидните стойности се поставят в едноредов DataFrame със същите имена и ред на колоните като в данните за обучение: `Seconds`, `Latitude`, `Longitude`. Редът на полетата във формуляра не променя значението на характеристиките.
2. Държавите, които искаме да покажем, се визуализират отново като разбираем текст въз основа на прогнозирания им код, а тази стойност се изпраща обратно към index.html, за да бъде визуализирана в шаблона.

Използването на модел по този начин — с Flask и пикълнат модел — е сравнително лесно. Най-трудно е да разберете каква форма трябва да имат данните, изпращани към модела, за да получите прогноза. Това зависи изцяло от начина, по който е обучен моделът. За да се получи прогноза от този модел, трябва да се въведат три данни.

За да проверите завършения пример, изпълнете `python -m unittest discover -s solution/web-app -p test_app.py -v` от директорията на този урок. Тестовете изпълняват клетките с Python код в бележника с решението във временно копие, генерират собствен модел и проверяват валидните прогнози, реда на полетата, невалидните входни данни, местоположението на модела и настройката за отстраняване на грешки. Те не презаписват модела ви или бележника.

В професионална среда ще видите колко важна е добрата комуникация между хората, които обучават модела, и тези, които го използват в уеб или мобилно приложение. В нашия случай това е само един човек — вие!

---

## 🚀 Предизвикателство

Вместо да работите в тетрадка и да импортирате модела в приложението Flask, можете да обучите модела направо в приложението Flask! Опитайте да преобразувате Python кода си в тетрадката, например след почистването на данните, така че да обучите модела в самото приложение чрез маршрут с име `train`. Какви са предимствата и недостатъците на този подход?

## [Тест след лекцията](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Преговор и самостоятелна подготовка

Има много начини за създаване на уеб приложение, което използва модели за машинно обучение. Направете списък с начините, по които бихте могли да използвате JavaScript или Python за създаване на уеб приложение, използващо машинно обучение. Обмислете архитектурата: трябва ли моделът да остане в приложението, или да се намира в облака? Ако е в облака, как бихте осъществили достъп до него? Начертайте архитектурен модел на уеб решение за приложно машинно обучение.

## Задание

[Опитайте друг модел](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от отговорност**:
Този документ е преведен с помощта на AI преводачески услуга [Co-op Translator](https://github.com/Azure/co-op-translator). Въпреки че се стремим към точност, моля имайте предвид, че автоматизираните преводи могат да съдържат грешки или неточности. Оригиналният документ на неговия роден език трябва да се счита за авторитетен източник. За критична информация се препоръчва професионален човешки превод. Ние не носим отговорност за каквито и да е недоразумения или неправилни тълкувания, произтичащи от използването на този превод.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->