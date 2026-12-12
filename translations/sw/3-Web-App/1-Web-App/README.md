# Jenga Programu ya Wavuti ya Kutumia Muundo wa ML

Katika somo hili, utafunza muundo wa ML kwa kutumia seti ya data isiyo ya kawaida: _miandamo ya UFO katika karne iliyopita_, iliyopatikana kutoka kwenye hifadhidata ya NUFORC.

Utajifunza:

- Jinsi ya kuhifadhi muundo uliofunzwa kwa kutumia 'pickle'
- Jinsi ya kutumia muundo huo katika programu ya Flask

Tutaendelea kutumia notebook kusafisha data na kufunza muundo wetu, lakini unaweza kupiga hatua zaidi kwa kuchunguza jinsi ya kutumia muundo 'uwandani', kwa kusema: katika programu ya wavuti.

Ili kufanya hivyo, unahitaji kujenga programu ya wavuti kwa kutumia Flask.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Kujenga programu

Kuna njia kadhaa za kujenga programu za wavuti zinazotumia miundo ya ujifunzaji wa mashine. Muundo wa usanifu wa wavuti yako unaweza kuathiri namna muundo wako unavyofunzwa. Fikiria unafanya kazi katika biashara ambako kikundi cha sayansi ya data kimefunza muundo ambao wanataka uutumie katika programu.

### Mambo ya kuzingatia

Kuna maswali mengi unayohitaji kujiuliza:

- **Je, ni programu ya wavuti au programu ya simu?** Ikiwa unajenga programu ya simu au unahitaji kutumia muundo katika muktadha wa IoT, unaweza kutumia [TensorFlow Lite](https://www.tensorflow.org/lite/) na kutumia muundo huo katika programu ya Android au iOS.
- **Muundo utakaa wapi?** Kwenye wingu au kwenye kifaa chako?
- **Usaidizi wa kufanya kazi bila mtandao.** Je, programu inapaswa kufanya kazi bila mtandao?
- **Ni teknolojia gani iliyotumika kufunza muundo?** Teknolojia iliyochaguliwa inaweza kuathiri zana utakazohitaji kutumia.
    - **Kutumia TensorFlow.** Kwa mfano, ukifunza muundo kwa kutumia TensorFlow, mfumo huo unatoa uwezo wa kubadilisha muundo wa TensorFlow ili utumike katika programu ya wavuti kwa kutumia [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Kutumia PyTorch.** Ikiwa unajenga muundo kwa kutumia maktaba kama vile [PyTorch](https://pytorch.org/), unaweza kuuhamisha katika umbizo la [ONNX](https://onnx.ai/) (Open Neural Network Exchange) kwa matumizi katika programu za wavuti za JavaScript zinazoweza kutumia [Onnx Runtime](https://www.onnxruntime.ai/). Chaguo hili litachunguzwa katika somo lijalo kwa muundo uliofunzwa kwa Scikit-learn.
    - **Kutumia Lobe.ai au Azure Custom Vision.** Ikiwa unatumia mfumo wa ML SaaS (Programu kama Huduma) kama vile [Lobe.ai](https://lobe.ai/) au [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) kufunza muundo, programu ya aina hii hutoa njia za kuhamisha muundo kwa mifumo mingi, ikiwemo kujenga API maalum ambayo programu yako ya mtandaoni inaweza kuiuliza kwenye wingu.

Pia unaweza kujenga programu nzima ya wavuti ya Flask inayoweza kufunza muundo wenyewe katika kivinjari cha wavuti. Hili pia linaweza kufanywa kwa kutumia TensorFlow.js katika mazingira ya JavaScript.

Kwa madhumuni yetu, kwa kuwa tumekuwa tukifanya kazi na notebook zinazotumia Python, hebu tuchunguze hatua unazohitaji kuchukua ili kuhamisha muundo uliofunzwa kutoka kwenye notebook hiyo hadi umbizo linalosomeka na programu ya wavuti iliyojengwa kwa Python.

## Zana

Kwa kazi hii, unahitaji zana mbili: Flask na Pickle, ambazo zote zinaendeshwa kwenye Python.

✅ Ni nini [Flask](https://palletsprojects.com/p/flask/)? Waanzilishi wake huiita 'micro-framework'; Flask hutoa vipengele vya msingi vya mifumo ya wavuti kwa kutumia Python na injini ya violezo ya kujenga kurasa za wavuti. Tazama [moduli hii ya Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) ili ujizoeze kujenga kwa kutumia Flask.

✅ Ni nini [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 ni moduli ya Python inayosimba na kusimbua upya muundo wa kitu cha Python. Unapohifadhi muundo kwa kutumia 'pickle', unasimba au kubana muundo wake ili utumike kwenye wavuti. Kuwa mwangalifu: pickle si salama kiasili, kwa hiyo kuwa makini ukiombwa 'kuondoa pickle' kwenye faili. Faili iliyohifadhiwa kwa pickle huwa na kiambishi tamati `.pkl`.

## Zoezi - safisha data yako

Katika somo hili utatumia data ya miandamo 80,000 ya UFO, iliyokusanywa na [NUFORC](https://nuforc.org) (Kituo cha Kitaifa cha Kuripoti UFO). Data hii ina maelezo ya kuvutia kuhusu miandamo ya UFO, kwa mfano:

- **Maelezo marefu ya mfano.** "Mwanamume anatokea kwenye mwanga unaoangaza kwenye uwanja wenye nyasi usiku, kisha anakimbilia kwenye maegesho ya Texas Instruments".
- **Maelezo mafupi ya mfano.** "taa zilitufukuza".

Faili ya [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) lahajedwali ina safu wima kuhusu `city`, `state` na `country` mahali ambapo muandamo ulitokea, `shape` ya kitu hicho na `latitude` yake `longitude`.

Katika [notebook](notebook.ipynb) tupu iliyojumuishwa katika somo hili:

1. ingiza `pandas`, `matplotlib`, na `numpy` kama ulivyofanya katika masomo yaliyotangulia, kisha uingize lahajedwali la ufos. Unaweza kutazama sampuli ya seti ya data:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Badilisha data ya ufos kuwa dataframe ndogo yenye majina mapya ya safu wima. Angalia thamani za kipekee katika uga wa `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Sasa unaweza kupunguza kiasi cha data tunachohitaji kushughulikia kwa kuondoa thamani zote tupu na kuingiza miandamo iliyodumu kati ya sekunde 1 na 60 pekee:

    ```python
    ufos.dropna(inplace=True)
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Ingiza maktaba ya `LabelEncoder` Scikit-learn ili kubadilisha thamani za maandishi za nchi kuwa nambari:

    ✅ LabelEncoder husimba data kwa mpangilio wa alfabeti

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Data yako inapaswa kuonekana hivi:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Zoezi - jenga muundo wako

Sasa unaweza kujiandaa kufunza muundo kwa kugawa data katika vikundi vya mafunzo na majaribio.

1. Chagua vipengele vitatu unavyotaka kutumia kufunza kama vekta yako ya X, na vekta ya y itakuwa `Country`. Unataka uweze kuingiza `Seconds`, `Latitude` na `Longitude` kisha upate kitambulisho cha nchi kama matokeo.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Funza muundo wako kwa kutumia urejeshaji wa lojistiki:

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

Usahihi si mbaya **(takriban 95%)**, , jambo lisilotia mshangao kwa kuwa `Country` na `Latitude/Longitude` vinahusiana.

Muundo uliounda si wa kimapinduzi sana, kwa kuwa unapaswa kuweza kubashiri `Country` kutokana na `Latitude` yake na `Longitude`, lakini ni zoezi zuri kujaribu kufunza kwa kutumia data ghafi uliyoisafisha na kuihamisha, kisha kutumia muundo huu katika programu ya wavuti.

## Zoezi - hifadhi muundo wako kwa kutumia 'pickle'

Sasa ni wakati wa _kuhifadhi kwa pickle_ muundo wako! Unaweza kufanya hivyo kwa mistari michache ya msimbo. Baada ya _kuhifadhiwa kwa pickle_, pakia muundo wako ulihifadhiwa kwa pickle na uujaribu kwa kutumia safu ya sampuli ya data iliyo na thamani za sekunde, latitudo na longitudo,

```python
import pickle
model_filename = 'ufo-model.pkl'
pickle.dump(model, open(model_filename,'wb'))

model = pickle.load(open('ufo-model.pkl','rb'))
print(model.predict([[50,44,-12]]))
```

Muundo unarudisha **'3'**, ambayo ndiyo msimbo wa nchi ya Uingereza. Ajabu!! 👽

Pakia tu faili ya pickle uliyojiundia mwenyewe au uliyoipata kutoka kwenye chanzo unachokiamini: kupakia pickle kunaweza kutekeleza msimbo wa Python. Funza na uhifadhi muundo katika mazingira yale yale ya Python unayotumia kwa Flask ili matoleo ya maktaba yalingane.

## Zoezi - jenga programu ya Flask

Sasa unaweza kujenga programu ya Flask itakayoiita modeli yako na kurudisha matokeo yanayofanana, lakini kwa mwonekano unaovutia zaidi.

1. Anza kwa kuunda folda inayoitwa **web-app** kando ya faili ya _notebook.ipynb_ ambamo faili yako ya _ufo-model.pkl_ ipo.

1. Unda folda nyingine tatu ndani ya folda hiyo: **static**, yenye folda ya **css** ndani yake, na **templates**. Sasa unapaswa kuwa na faili na saraka zifuatazo:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Rejelea folda ya suluhisho ili kuona programu iliyokamilika

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Faili ya kwanza ya kuunda ndani ya folda ya _web-app_ ni **requirements.txt** Faili hii. Kama _package.json_ katika programu ya JavaScript, faili hii huorodhesha vitegemezi vinavyohitajika na programu. Katika **requirements.txt** ongeza mistari hii:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Sasa endesha faili hii kwa kwenda kwenye _web-app_:

    ```bash
    cd web-app
    ```

1. Kwenye terminal yako andika `pip install`, ili kusakinisha maktaba zilizoorodheshwa katika _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Sasa uko tayari kuunda faili nyingine tatu ili kukamilisha programu:

    1. Unda **app.py** kwenye saraka kuu.
    2. Unda **index.html** katika _templates_ saraka.
    3. Unda **styles.css** katika _static/css_ saraka.

1. Jaza faili ya _styles.css_ kwa mitindo michache:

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

1. Kisha, jaza faili ya _index.html_ :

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

    Tazama matumizi ya violezo katika faili hii. Angalia sintaksia ya 'mustache' inayozunguka vigeu vitakavyotolewa na programu, kama vile maandishi ya utabiri: `{{}}`. Pia kuna fomu inayotuma utabiri kwenye njia ya `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Katika `app.py` ongeza:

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

    > 💡 Kidokezo: kwa mfano huu, acha hali ya utatuzi ikiwa imezimwa. Seva iliyojengewa ndani ya Flask ni ya kujifunzia kwenye kifaa cha ndani, si ya kupangisha programu kwa matumizi halisi.

Ukiendesha `python app.py` au `python3 app.py` - seva yako ya wavuti huanza kufanya kazi kwenye kifaa chako, na unaweza kujaza fomu fupi ili kupata jibu la swali lako la kutaka kujua mahali ambapo UFO zimeonekana!

Kabla ya kufanya hivyo, tazama sehemu za `app.py`:

1. Kwanza, vitegemezi hupakiwa na programu huanza.
1. Kisha, muundo huingizwa.
1. Halafu, index.html huonyeshwa kwenye njia ya nyumbani.

Kwenye njia ya `/predict` , mambo kadhaa hutokea fomu inapotumwa:

1. Programu hukagua kama fomu ina thamani moja pekee kwa kila uga wenye jina. Sekunde lazima ziwe kati ya 1 na 60, kulingana na data ya mafunzo; latitudo lazima iwe kati ya -90 na 90 digrii, na longitudo kati ya -180 na 180 digrii. Thamani za desimali zinakubaliwa. Thamani zinazokosekana, za ziada, zilizorudiwa, zisizo nambari, zisizo na ukomo, au zilizo nje ya masafa husababisha fomu kurudishwa ikiwa na maelezo na hali ya HTTP ya `400` (ombi baya).
1. Thamani halali huwekwa kwenye DataFrame ya mstari mmoja yenye majina na mpangilio wa safu wima sawa na data ya mafunzo: `Seconds`, `Latitude`, `Longitude`. Mpangilio wa fomu iliyotumwa haubadilishi maana ya vipengele.
2. Majina ya nchi tunayotaka yaonyeshwe huonyeshwa tena kama maandishi yanayosomeka kutokana na msimbo wa nchi uliotabiriwa, na thamani hiyo hutumwa tena kwa index.html ili ionyeshwe kwenye kiolezo.

Kutumia muundo kwa njia hii, pamoja na Flask na muundo uliohifadhiwa kwa pickle, ni rahisi kiasi. Jambo gumu zaidi ni kuelewa umbo la data linalopaswa kutumwa kwa muundo ili kupata utabiri. Hilo hutegemea kabisa jinsi muundo ulivyofunzwa. Muundo huu unahitaji vipengele vitatu vya data viingizwe ili kupata utabiri.

Ili kukagua mfano uliokamilika, endesha `python -m unittest discover -s solution/web-app -p test_app.py -v` kutoka kwenye saraka ya somo hili. Majaribio huendesha seli za Python za notebook ya suluhisho katika nakala ya muda, hutengeneza muundo wake, na hukagua utabiri halali, mpangilio wa sehemu, ingizo batili, mahali pa muundo na mipangilio ya utatuzi. Hayafuti muundo wako wala notebook.

Katika mazingira ya kitaalamu, unaweza kuona umuhimu wa mawasiliano mazuri kati ya watu wanaofunza muundo na wale wanaoutumia katika programu ya wavuti au ya simu. Kwa upande wetu, ni mtu mmoja tu, wewe!

---

## 🚀 Changamoto

Badala ya kufanya kazi kwenye notebook na kuingiza muundo kwenye programu ya Flask, unaweza kuufunza muundo moja kwa moja ndani ya programu ya Flask! Jaribu kubadilisha msimbo wako wa Python kwenye notebook, labda baada ya kusafisha data yako, ili kufunza muundo kutoka ndani ya programu kwenye njia inayoitwa `train`. Kuna faida na hasara gani za kutumia mbinu hii?

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Mapitio na Kujisomea

Kuna njia nyingi za kuunda programu ya wavuti inayotumia modeli za ML. Orodhesha njia unazoweza kutumia JavaScript au Python kuunda programu ya wavuti inayotumia ujifunzaji wa mashine. Fikiria kuhusu usanifu: je, modeli inapaswa kubaki ndani ya programu au kuwa kwenye wingu? Ikiwa itakuwa kwenye wingu, ungeifikiaje? Chora modeli ya usanifu wa suluhisho la wavuti linalotumia ML.

## Kazi ya kufanya

[Jaribu modeli tofauti](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->