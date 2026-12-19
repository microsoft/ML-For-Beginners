# Tengeneza programu ya wavuti ya kutumia modeli ya ML

Katika somo hili, utafunza modeli ya ML kwa seti ya data iliyo nje ya dunia hii: _miuonano ya UFO katika karne iliyopita_, iliyopatikana kutoka kwenye hifadhidata ya NUFORC.

Utajifunza:

- Jinsi ya “kuchuna” modeli iliyofunzwa
- Jinsi ya kutumia modeli hiyo katika programu ya Flask

Tutaendelea kutumia madaftari kusafisha data na kufunza modeli yetu, lakini unaweza kwenda hatua moja zaidi kwa kuchunguza jinsi ya kutumia modeli “porini”, kwa kusema: katika programu ya wavuti.

Ili kufanya hivi, unahitaji kuunda programu ya wavuti ukitumia Flask.

## [Jaribio kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Kuunda programu

Kuna njia kadhaa za kuunda programu za wavuti zinazotumia modeli za kujifunza kwa mashine. Muundo wa wavuti yako unaweza kuathiri jinsi modeli yako inavyofunzwa. Fikiria kuwa unafanya kazi katika biashara ambako kikundi cha sayansi ya data kimefunza modeli wanayotaka uitumie katika programu.

### Mambo ya kuzingatia

Kuna maswali mengi unayohitaji kujiuliza:

- **Je, ni programu ya wavuti au programu ya simu?** Ikiwa unaunda programu ya simu au unahitaji kutumia modeli katika muktadha wa IoT, unaweza kutumia [TensorFlow Lite](https://www.tensorflow.org/lite/) na kutumia modeli hiyo katika programu ya Android au iOS.
- **Modeli itakaa wapi?** Kwenye wingu au kwenye kifaa chako?
- **Usaidizi wa nje ya mtandao.** Je, programu inapaswa kufanya kazi nje ya mtandao?
- **Ni teknolojia gani iliyotumika kufunza modeli?** Teknolojia iliyochaguliwa inaweza kuathiri zana utakazohitaji kutumia.
    - **Kutumia TensorFlow.** Kwa mfano, ukifunza modeli ukitumia TensorFlow, mfumo huo hutoa uwezo wa kubadilisha modeli ya TensorFlow ili itumike katika programu ya wavuti kwa kutumia [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Kutumia PyTorch.** Ikiwa unaunda modeli kwa kutumia maktaba kama vile [PyTorch](https://pytorch.org/), una chaguo la kuihamisha katika [ONNX](https://onnx.ai/) (Open Neural Network Exchange) ili itumike katika programu za wavuti za JavaScript zinazoweza kutumia [Onnx Runtime](https://www.onnxruntime.ai/). Chaguo hili litachunguzwa katika somo lijalo kwa modeli iliyofunzwa kwa Scikit-learn.
    - **Kutumia Lobe.ai au Azure Custom Vision.** Ikiwa unatumia mfumo wa ML SaaS (Programu kama Huduma) kama vile [Lobe.ai](https://lobe.ai/) au [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) kufunza modeli, aina hii ya programu hutoa njia za kuhamisha modeli kwa mifumo mingi, ikiwemo kuunda API maalum inayoweza kuulizwa maswali kwenye wingu na programu yako ya mtandaoni.

Unaweza pia kuunda programu nzima ya wavuti ya Flask inayoweza kufunza modeli yenyewe katika kivinjari. Hili pia linaweza kufanywa kwa kutumia TensorFlow.js katika mazingira ya JavaScript.

Kwa madhumuni yetu, kwa kuwa tumekuwa tukifanya kazi na madaftari yanayotumia Python, tuchunguze hatua unazohitaji kuchukua ili kuhamisha modeli iliyofunzwa kutoka kwenye daftari kama hilo hadi kwenye umbizo linaloweza kusomwa na programu ya wavuti iliyoundwa kwa Python.

## Zana

Kwa kazi hii, unahitaji zana mbili: Flask na Pickle, ambazo zote hutumia Python.

✅ Flask ni nini [Flask](https://palletsprojects.com/p/flask/)? Watengenezaji wake wanaieleza kuwa ni “mfumo mdogo”, Flask hutoa vipengele vya msingi vya mifumo ya wavuti kwa kutumia Python na injini ya violezo ili kuunda kurasa za wavuti. Tazama [moduli hii ya Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) ili ujizoeze kujenga kwa kutumia Flask.

✅ Pickle ni nini [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 ni moduli ya Python inayosimba na kufungua muundo wa kitu cha Python. Unapoichuna modeli, unasimba au kubana muundo wake ili uitumie kwenye wavuti. Kuwa mwangalifu: pickle haina usalama wa asili, kwa hiyo kuwa mwangalifu ukiombwa “kuondoa uchunaji” wa faili. Faili iliyochunwa ina kiambishi tamati `.pkl`.

## Zoezi - safisha data yako

Katika somo hili utatumia data ya miuonano 80,000 ya UFO, iliyokusanywa na [NUFORC](https://nuforc.org) (Kituo cha Kitaifa cha Kuripoti UFO). Data hii ina maelezo ya kuvutia kuhusu miuonano ya UFO, kwa mfano:

- **Maelezo marefu ya mfano.** “Mwanaume anatokea kwenye mwangaza unaoangazia uwanja wenye nyasi usiku, kisha anakimbilia kwenye eneo la maegesho la Texas Instruments”.
- **Maelezo mafupi ya mfano.** “taa zilitufuatilia”.

Jedwali la [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) lina safu wima kuhusu `city`, `state` na `country` mahali ambapo muonano ulitokea, `shape` ya kitu na `latitude` yake na `longitude`.

Katika daftari [notebook](notebook.ipynb) lisilojazwa lililojumuishwa katika somo hili:

1. ingiza `pandas`, `matplotlib`, na `numpy` kama ulivyofanya katika masomo yaliyotangulia, kisha ingiza jedwali la ufos. Unaweza kutazama sampuli ya seti ya data:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Badilisha data ya ufos iwe dataframe ndogo yenye majina mapya. Angalia thamani za kipekee katika sehemu ya `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Sasa unaweza kupunguza kiasi cha data tunachohitaji kushughulikia kwa kuondoa thamani zote zisizokuwepo na kuingiza miuonano iliyodumu kati ya sekunde 1–60 pekee:

    ```python
    ufos = ufos.dropna()
    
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

## Zoezi - jenga modeli yako

Sasa unaweza kujiandaa kufunza modeli kwa kugawanya data katika vikundi vya mafunzo na majaribio.

1. Chagua vipengele vitatu unavyotaka kufunzia kama vekta yako ya X, na vekta ya y itakuwa `Country`. Unataka uweze kuingiza `Seconds`, `Latitude` na `Longitude` na kupata kitambulisho cha nchi.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Funza modeli yako kwa kutumia urejeshaji wa lojistiki:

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

Usahihi si mbaya **(takriban 95%)**, jambo lisiloshangaza, kwa kuwa `Country` na `Latitude/Longitude` vinahusiana.

Modeli uliyounda si ya kimapinduzi sana, kwani unapaswa kuweza kukisia `Country` kutokana na `Latitude` yake na `Longitude`, lakini ni zoezi zuri kujaribu kufunza kwa kutumia data ghafi uliyoisafisha na kuihamisha, kisha kutumia modeli hiyo katika programu ya wavuti.

## Zoezi - “chuna” modeli yako

Sasa ni wakati wa _kuchuna_ modeli yako! Unaweza kufanya hivyo kwa mistari michache ya msimbo. Baada ya _kuichuna_, pakia modeli yako iliyochunwa na uijaribu kwa kutumia sampuli ya safu ya data yenye thamani za sekunde, latitudo na longitudo,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Modeli inarejesha **'3'**, ambayo ni msimbo wa nchi ya Uingereza. Ajabu sana! 👽

Pakia tu faili ya pickle uliyojitengenezea mwenyewe au uliyoipata kutoka chanzo unachokiamini: kupakia pickle kunaweza kutekeleza msimbo wa Python. Funza na hifadhi modeli katika mazingira yale yale ya Python unayotumia kwa Flask ili matoleo ya maktaba yalingane.

> **Itumie kama onyesho la kujifunzia la ndani pekee.** Programu inaweka `debug=False`, lakini seva ya maendeleo iliyojengewa ndani ya Flask bado imekusudiwa kwa mazoezi ya ndani, si kwa matumizi ya uzalishaji. Usiifanye ipatikane kama huduma ya umma; kwa ajili ya kuisambaza, fuata [mwongozo wa Flask wa matumizi ya uzalishaji](https://flask.palletsprojects.com/en/stable/deploying/).

## Zoezi - tengeneza programu ya Flask

Sasa unaweza kuunda programu ya Flask itakayoita modeli yako na kurejesha matokeo yanayofanana, lakini kwa mwonekano unaovutia zaidi.

1. Anza kwa kuunda folda inayoitwa **web-app** karibu na faili ya _notebook.ipynb_ ambapo faili yako ya _ufo-model.pkl_ ipo.

1. Katika folda hiyo, unda folda nyingine tatu: **static**, yenye folda ya **css** ndani yake, na **templates**. Sasa unapaswa kuwa na faili na folda zifuatazo:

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

1. Faili ya kwanza ya kuunda katika folda ya _web-app_ ni **requirements.txt** . Kama ilivyo kwa _package.json_ katika programu ya JavaScript, faili hii huorodhesha vitegemezi vinavyohitajika na programu. Katika **requirements.txt** ongeza mistari hii:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Sasa, endesha faili hii kwa kwenda kwenye _web-app_:

    ```bash
    cd web-app
    ```

1. Katika terminal yako, andika `pip install`, ili kusakinisha maktaba zilizoorodheshwa katika _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Sasa, uko tayari kuunda faili tatu zaidi ili kukamilisha programu:

    1. Unda **app.py** katika folda kuu.
    2. Unda **index.html** katika folda ya _templates_ .
    3. Unda **styles.css** katika _static/css_ .

1. Panua faili ya _styles.css_ kwa kuongeza mitindo michache:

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

1. Kisha, panua faili ya _index.html_ :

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

    Tazama violezo katika faili hii. Angalia sintaksia ya “mustache” inayozunguka vigeu vitakavyotolewa na programu, kama vile maandishi ya utabiri: `{{}}`. Pia kuna fomu inayotuma utabiri kwenye njia ya `/predict` .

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

    > 💡 Dokezo: acha hali ya utatuzi ikiwa imezimwa kwa mfano huu. Seva iliyojengewa ndani ya Flask ni ya kujifunzia ndani, si ya kupangisha programu za uzalishaji.

Ukiendesha `python app.py` au `python3 app.py` - seva yako ya wavuti itaanza kufanya kazi ndani ya kifaa chako, na unaweza kujaza fomu fupi ili kupata jibu la swali lako kuhusu mahali ambapo UFO zimeonekana!

Kabla ya kufanya hivyo, angalia sehemu za `app.py`:

1. Kwanza, vitegemezi hupakiwa na programu huanza.
1. Kisha, modeli huingizwa.
1. Halafu, index.html huonyeshwa kwenye njia ya nyumbani.

Kwenye njia ya `/predict` , mambo kadhaa hutokea fomu inapotumwa:

1. Programu hukagua kuwa fomu ina thamani moja tu kwa kila uga uliopewa jina. Sekunde lazima ziwe kati ya 1 na 60, kulingana na data ya mafunzo; latitudo lazima iwe kati ya nyuzi -90 na 90, na longitudo kati ya -180 na 180. Thamani za desimali zinakubalika. Thamani zinazokosekana, za ziada, zilizorudiwa, zisizo za nambari, zisizo na kikomo au zilizo nje ya masafa husababisha fomu kuonyeshwa tena pamoja na maelezo na hali ya HTTP ya `400` (ombi baya).
1. Thamani halali huwekwa katika DataFrame ya safu moja yenye majina na mpangilio uleule wa safu wima kama data ya mafunzo: `Seconds`, `Latitude`, `Longitude`. Mpangilio wa sehemu za fomu zilizotumwa hauibadilishi maana ya vipengele.
2. Nchi tunazotaka kuonyesha huonyeshwa tena kama maandishi yanayosomeka, yakitokana na msimbo wa nchi uliotabiriwa, na thamani hiyo hutumwa kwenye index.html ili ionyeshwe kwenye kiolezo.

Kutumia modeli kwa njia hii, pamoja na Flask na modeli iliyochunwa, ni rahisi kiasi. Jambo gumu zaidi ni kuelewa umbo la data inayopaswa kutumwa kwenye modeli ili kupata utabiri. Hilo hutegemea jinsi modeli ilivyofunzwa. Modeli hii inahitaji pointi tatu za data ziingizwe kwa mpangilio ili kutoa utabiri.

Ili kuangalia mfano uliokamilika, endesha `python -m unittest discover -s solution/web-app -p test_app.py -v` kutoka kwenye folda ya somo hili. Majaribio hutekeleza seli za Python za daftari la suluhisho katika nakala ya muda, huunda modeli yao wenyewe, na hukagua utabiri halali, mpangilio wa sehemu, ingizo zisizo halali, mahali pa modeli na mpangilio wa utatuzi. Hayafuti modeli yako wala daftari lako.

Katika mazingira ya kitaaluma, unaweza kuona jinsi mawasiliano mazuri yalivyo muhimu kati ya watu wanaofunza modeli na wale wanaoitumia katika programu ya wavuti au ya simu. Kwa upande wetu, ni mtu mmoja tu—wewe!

---

## 🚀 Changamoto

Badala ya kufanya kazi kwenye daftari na kuingiza modeli kwenye programu ya Flask, unaweza kufunza modeli moja kwa moja ndani ya programu ya Flask! Jaribu kubadilisha msimbo wako wa Python kwenye daftari, labda baada ya data yako kusafishwa, ili kufunza modeli ndani ya programu kupitia njia inayoitwa `train`. Kuna faida na hasara gani za kutumia mbinu hii?

## [Jaribio baada ya mhadhara](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Mapitio na Kujisomea

Kuna njia nyingi za kuunda programu ya wavuti inayotumia modeli za ML. Orodhesha njia unazoweza kutumia JavaScript au Python kuunda programu ya wavuti inayotumia ujifunzaji wa mashine. Fikiria kuhusu usanifu: je, modeli inapaswa kubaki ndani ya programu au kuwekwa kwenye wingu? Ikiwa itakuwa kwenye wingu, ungeifikiaje? Chora mchoro wa usanifu wa suluhisho la wavuti linalotumia ML.

## Zoezi

[Jaribu modeli tofauti](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->