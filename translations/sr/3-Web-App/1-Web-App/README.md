# Направите веб-апликацију за коришћење ML модела

У овој лекцији обучићете ML модел на скупу података који је ван овог света: _виђења НЛО-а током протеклог века_, преузетом из базе података NUFORC-а.

Научићете:

- Како да „сериализујете“ обучени модел помоћу Pickle-а
- Како да користите тај модел у апликацији Flask

Наставићемо да користимо бележнице за чишћење података и обучавање модела, али можете отићи корак даље и истражити коришћење модела „у пракси“, да тако кажемо: у веб-апликацији.

Да бисте то урадили, потребно је да направите веб-апликацију помоћу Flask-а.

## [Квиз пре предавања](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Израда апликације

Постоји неколико начина за израду веб-апликација које користе моделе машинског учења. Архитектура ваше веб-апликације може утицати на начин обучавања модела. Замислите да радите у предузећу у којем је група за науку о подацима обучила модел који желе да користите у апликацији.

### Шта треба узети у обзир

Треба да поставите многа питања:

- **Да ли је у питању веб-апликација или мобилна апликација?** Ако правите мобилну апликацију или треба да користите модел у контексту IoT-а, можете да користите [TensorFlow Lite](https://www.tensorflow.org/lite/) и да користите модел у апликацији за Android или iOS.
- **Где ће се налазити модел?** У облаку или локално?
- **Подршка за рад ван мреже.** Да ли апликација мора да ради ван мреже?
- **Која технологија је коришћена за обучавање модела?** Избор технологије може утицати на алате које треба да користите.
    - **Коришћење TensorFlow-а.** На пример, ако обучавате модел помоћу TensorFlow-а, тај екосистем омогућава конвертовање TensorFlow модела за коришћење у веб-апликацији помоћу [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Коришћење PyTorch-а.** Ако правите модел помоћу библиотеке као што је [PyTorch](https://pytorch.org/), можете да га извезете у формату [ONNX](https://onnx.ai/) (Open Neural Network Exchange) за коришћење у веб-апликацијама заснованим на JavaScript-у које могу да користе [Onnx Runtime](https://www.onnxruntime.ai/). Ова могућност биће обрађена у будућој лекцији за модел обучен помоћу Scikit-learn-а.
    - **Коришћење Lobe.ai или Azure Custom Vision-а.** Ако користите ML SaaS (софтвер као услугу) систем као што је [Lobe.ai](https://lobe.ai/) или [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) за обучавање модела, ова врста софтвера нуди могућност извоза модела за многе платформе, укључујући израду наменског API-ја који ваша онлајн апликација може да позива у облаку.

Можете и да направите целу веб-апликацију Flask која би могла да обучи сам модел у веб-прегледачу. То се може урадити и помоћу TensorFlow.js у окружењу JavaScript-а.

За потребе ове лекције, пошто смо радили са бележницама заснованим на Python-у, истражићемо кораке за извоз обученог модела из такве бележнице у формат који може да чита веб-апликација направљена у Python-у.

## Алат

За овај задатак потребна су вам два алата: Flask и Pickle, који раде у Python-у.

✅ Шта је [Flask](https://palletsprojects.com/p/flask/)? Његови творци га описују као „микро-оквир“; Flask пружа основне функције веб-оквира помоћу Python-а и механизма за шаблоне за израду веб-страница. Погледајте [овај Learn модул](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) да бисте вежбали израду апликација помоћу Flask-а.

✅ Шта је [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 је Python модул који сериализује и десериализује структуру Python објеката. Када „сериализујете“ модел помоћу Pickle-а, сериализујете или спљоштавате његову структуру за коришћење на вебу. Будите опрезни: Pickle није сам по себи безбедан, зато будите пажљиви ако се од вас затражи да „десериализујете“ датотеку. Датотека сериализована помоћу Pickle-а има наставак `.pkl`.

## Вежба — очистите податке

У овој лекцији користићете податке о 80.000 виђења НЛО-а које је прикупио [NUFORC](https://nuforc.org) (Национални центар за пријављивање НЛО-а). Ови подаци садрже неке занимљиве описе виђења НЛО-а, на пример:

- **Дужи пример описа.** „Човек излази из снопа светлости који обасјава травнату површину ноћу и трчи ка паркингу компаније Texas Instruments.“
- **Кратак пример описа.** „Светла су нас пратила.“

Табела [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) садржи колоне о `city`, `state` и `country` месту виђења, објекту и његовом `shape` и `latitude` и `longitude`.

У празној [бележници](notebook.ipynb) која је укључена у ову лекцију:

1. увезите `pandas`, `matplotlib`, а затим `numpy` као у претходним лекцијама и увезите табелу ufos. Можете да погледате пример скупа података:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Претворите податке ufos у мали оквир података са новим називима. Проверите јединствене вредности у пољу `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Сада можете да смањите количину података којом треба да се бавимо тако што ћете уклонити све недостајуће вредности и увезти само виђења у трајању од 1 до 60 секунди:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Увезите библиотеку `LabelEncoder` из Scikit-learn-а да бисте вредности назива држава претворили у бројеве:

    ✅ LabelEncoder кодира податке по абецедном реду

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Подаци би требало да изгледају овако:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Вежба — направите модел

Сада можете да се припремите за обучавање модела тако што ћете поделити податке на скупове за обучавање и тестирање.

1. Изаберите три карактеристике за обучавање као вектор X, а вектор y ће бити `Country`. Треба да можете да унесете `Seconds`, `Latitude` и `Longitude` и добијете идентификатор државе као резултат.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Обучите модел помоћу логистичке регресије:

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

Тачност није лоша **(око 95%)**, што није изненађујуће, јер `Country` и `Latitude/Longitude` корелирају.

Модел који сте направили није баш револуционаран, јер би требало да можете да закључите `Country` из његовог `Latitude` и `Longitude`, али је добар покушај обучавања на сировим подацима које сте очистили и извезли, а затим коришћења овог модела у веб-апликацији.

## Вежба — „сериализујте“ модел помоћу Pickle-а

Сада је време да _сериализујете помоћу Pickle-а_ свој модел! То можете да урадите у свега неколико редова кода. Када га _сериализујете помоћу Pickle-а_, учитајте сериализовани модел и тестирајте га на примерном низу података са вредностима за секунде, географску ширину и географску дужину,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Модел враћа **'3'**, што је шифра државе за УК. Невероватно! 👽

Учитавајте само датотеку Pickle коју сте сами направили или добили из поузданог извора: учитавање датотеке Pickle може да покрене Python код. Обучите и сачувајте модел у истом Python окружењу које користите за Flask како би се верзије библиотека подударале.

> **Ово користите само као локални пример за учење.** Апликација поставља `debug=False`, али уграђени развојни сервер Flask-а и даље је намењен локалном вежбању, а не продукционом окружењу. Немојте га излагати као јавну услугу; за примену пратите [Flask упутства за продукционо окружење](https://flask.palletsprojects.com/en/stable/deploying/).

## Вежба — направите апликацију Flask

Сада можете да направите апликацију Flask која позива ваш модел и враћа сличне резултате, али на визуелно привлачнији начин.

1. Почните тако што ћете направити фасциклу под називом **web-app** поред _notebook.ipynb_ датотеке у којој се налази ваша _ufo-model.pkl_ датотека.

1. У тој фасцикли направите још три фасцикле: **static**, са фасциклом **css** унутар ње и фасциклом **templates**. Сада би требало да имате следеће датотеке и директоријуме:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Погледајте фасциклу са решењем да бисте видели завршену апликацију

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Прва датотека коју треба да направите у фасцикли _web-app_ јесте **requirements.txt** датотека. Као и _package.json_ у апликацији JavaScript, ова датотека наводи зависности које су потребне апликацији. У датотеку **requirements.txt** додајте следеће редове:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Сада покрените ову датотеку тако што ћете прећи у директоријум _web-app_:

    ```bash
    cd web-app
    ```

1. У терминалу унесите `pip install`, да бисте инсталирали библиотеке наведене у датотеци _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Сада сте спремни да направите још три датотеке како бисте довршили апликацију:

    1. Направите **app.py** у основном директоријуму.
    2. Направите **index.html** у директоријуму _templates_ .
    3. Направите **styles.css** у директоријуму _static/css_ .

1. Уредите датотеку _styles.css_ и додајте неколико стилова:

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

1. Затим уредите датотеку _index.html_ :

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

    Погледајте шаблон у овој датотеци. Обратите пажњу на синтаксу са витичастим заградама око променљивих које ће обезбедити апликација, као што је текст предвиђања: `{{}}`. Ту је и образац који шаље предвиђање на руту `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. У датотеку `app.py` додајте:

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

    > 💡 Савет: за овај пример оставите режим отклањања грешака искључен. Уграђени сервер Flask-а служи за локално учење, а не за продукционо хостовање.

Ако покренете `python app.py` или `python3 app.py` — веб-сервер ће се покренути локално и моћи ћете да попуните кратак образац како бисте добили одговор на важно питање о томе где су виђени НЛО-и!

Пре него што то урадите, погледајте делове датотеке `app.py`:

1. Прво се учитавају зависности и покреће апликација.
1. Затим се увози модел.
1. Потом се index.html приказује на почетној рути.

На рути `/predict` дешава се неколико ствари када се образац пошаље:

1. Апликација проверава да образац садржи тачно једну вредност за свако именовано поље. Број секунди мора бити између 1 и 60, као у подацима за обучавање; географска ширина мора бити између -90 и 90 степени, а географска дужина између -180 и 180 степени. Децималне вредности су дозвољене. Ако вредности недостају, има их превише или се понављају, ако нису бројеви, нису коначне или су ван дозвољеног опсега, образац се враћа уз објашњење и HTTP статус `400` (лош захтев).
1. Важеће вредности се смештају у једноредни DataFrame са истим називима колона и истим редоследом као у подацима за обучавање: `Seconds`, `Latitude`, `Longitude`. Редослед поља у послатом обрасцу не мења значење карактеристика.
2. Предвиђене државе које желимо да прикажемо поново се претварају у читљив текст из предвиђене шифре државе, а та вредност се шаље назад у index.html да би била приказана у шаблону.

Коришћење модела на овај начин, уз Flask и модел сериализован помоћу Pickle-а, релативно је једноставно. Најтеже је разумети какав облик треба да имају подаци које шаљемо моделу да би се добило предвиђање. Све зависи од начина на који је модел обучен. За овај модел треба унети три тачке података да би се добило предвиђање.

Да бисте проверили завршени пример, покрените `python -m unittest discover -s solution/web-app -p test_app.py -v` из директоријума ове лекције. Тестови извршавају Python ћелије бележнице са решењем у привременој копији, сами генеришу модел и проверавају ваљана предвиђања, редослед поља, неважеће уносе, локацију модела и поставку за отклањање грешака. Не преписују ваш модел нити бележницу.

У професионалном окружењу можете видети колико је добра комуникација неопходна између људи који обучавају модел и оних који га користе у веб или мобилној апликацији. У нашем случају то је само једна особа — ви!

---

## 🚀 Изазов

Уместо да радите у бележници и увезете модел у Flask апликацију, могли бисте да обучите модел директно у Flask апликацији! Покушајте да преобразите свој Python код из бележнице, можда након што очистите податке, тако да обучавате модел унутар апликације на рути под називом `train`Које су предности и мане примене овог метода?

## [Квиз након предавања](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Понављање и самостално учење

Постоји много начина за прављење веб-апликације која користи ML моделе. Направите списак начина на које бисте могли да користите JavaScript или Python за прављење веб-апликације која користи машинско учење. Размотрите архитектуру: да ли модел треба да остане у апликацији или да буде у облаку? Ако је у облаку, како бисте му приступили? Нацртајте архитектонски модел веб-решења за примену машинског учења.

## Задатак

[Испробајте други модел](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Изјава о одрицању одговорности**:
Овај документ је преведен коришћењем услуге за аутоматски превод [Co-op Translator](https://github.com/Azure/co-op-translator). Иако тежимо тачности, имајте у виду да аутоматски преводи могу садржати грешке или нетачности. Оригинални документ на његовом изворном језику треба сматрати ауторитативним извором. За критичне информације препоручује се професионални људски превод. Нисмо одговорни за било каква неспоразума или погрешна тумачења која произилазе из коришћења овог превода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->