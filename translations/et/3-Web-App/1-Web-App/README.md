# ML-mudeli kasutamiseks veebirakenduse loomine

Selles õppetunnis treenid ML-mudeli andmestikul, mis on tõeliselt teispoolne: _viimase sajandi jooksul tehtud UFO-vaatlused_, pärinevad NUFORC-i andmebaasist.

Sa õpid:

- kuidas treenitud mudel pickle-failina salvestada
- kuidas seda mudelit Flaski rakenduses kasutada

Jätkame märkmike kasutamist andmete puhastamiseks ja mudeli treenimiseks, kuid võid minna protsessiga sammu võrra edasi ja uurida, kuidas kasutada mudelit „päris maailmas” ehk veebirakenduses.

Selleks pead looma Flaski abil veebirakenduse.

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Rakenduse loomine

Masinõppemudelite kasutamiseks veebirakendustes on mitu võimalust. Veebirakenduse arhitektuur võib mõjutada seda, kuidas mudel treenitakse. Kujuta ette, et töötad ettevõttes, kus andmeteaduse rühm on treeninud mudeli, mida soovitakse rakenduses kasutada.

### Kaalutlused

Peaksid endalt küsima mitu küsimust:

- **Kas see on veebi- või mobiilirakendus?** Kui lood mobiilirakendust või pead kasutama mudelit asjade interneti kontekstis, võid kasutada [TensorFlow Lite'i](https://www.tensorflow.org/lite/) ja kasutada mudelit Androidi või iOS-i rakenduses.
- **Kus mudel asub?** Kas pilves või kohapeal?
- **Võrguühenduseta kasutamine.** Kas rakendus peab töötama võrguühenduseta?
- **Millist tehnoloogiat kasutati mudeli treenimiseks?** Valitud tehnoloogia võib mõjutada vajalikke tööriistu.
    - **TensorFlow kasutamine.** Kui treenid mudelit näiteks TensorFlow abil, võimaldab see ökosüsteem teisendada TensorFlow mudeli veebirakenduses kasutamiseks, kasutades [TensorFlow.js-i](https://www.tensorflow.org/js/).
    - **PyTorchi kasutamine.** Kui lood mudelit teegi abil, näiteks [PyTorch](https://pytorch.org/), saad selle eksportida [ONNX](https://onnx.ai/) (Open Neural Network Exchange'i) vormingus, et kasutada seda JavaScripti veebirakendustes, mis saavad kasutada [Onnx Runtime'i](https://www.onnxruntime.ai/). Seda võimalust käsitletakse tulevases õppetunnis Scikit-learniga treenitud mudeli näitel.
    - **Lobe.ai või Azure Custom Visioni kasutamine.** Kui kasutad masinõppe tarkvara teenusena (ML SaaS) (tarkvara teenusena) süsteemi, näiteks [Lobe.ai-d](https://lobe.ai/) või [Azure Custom Visioni](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) mudeli treenimiseks, pakub selline tarkvara võimalusi mudeli eksportimiseks mitmele platvormile, sealhulgas kohandatud API loomiseks, mida sinu veebirakendus saab pilves pärida.

Samuti saad luua terve Flaski veebirakenduse, mis suudab mudelit veebibrauseris ise treenida. Seda saab teha ka JavaScripti kontekstis, kasutades TensorFlow.js-i.

Kuna oleme töötanud Pythonil põhinevate märkmikega, uurime siin, mida tuleb teha treenitud mudeli eksportimiseks märkmikust vormingusse, mida saab lugeda Pythoniga loodud veebirakendus.

## Tööriistad

Selle ülesande jaoks vajad kahte Pythonis töötavat tööriista: Flaski ja Pickle'it.

✅ Mis on [Flask](https://palletsprojects.com/p/flask/)? Selle loojad nimetavad Flaski „mikroraamistikuks”. See pakub Pythoni ja mallimootori abil veebiraamistike põhifunktsioone ning võimaldab veebilehti luua. Vaata [seda Learn moodulit](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) ja harjuta Flaskiga rakenduste loomist.

✅ Mis on [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 on Pythoni moodul Pythoni objektistruktuuri serialiseerimiseks ja deserialiseerimiseks. Mudeli pickle-failina salvestamisel serialiseerid ehk tasandad selle struktuuri veebis kasutamiseks. Ole ettevaatlik: Pickle pole olemuslikult turvaline, seega ole ettevaatlik, kui sul palutakse fail pickle-failist taastada. Pickle-faili laiend on `.pkl`.

## Harjutus – puhasta oma andmed

Selles õppetunnis kasutad 80 000 UFO-vaatluse andmeid, mille kogus [NUFORC](https://nuforc.org) (National UFO Reporting Center). Nendes andmetes on UFO-vaatluste kohta huvitavaid kirjeldusi, näiteks:

- **Pikk näidiskirjeldus.** „Mees väljub valguskiirest, mis valgustab öösel rohtunud välja, ning jookseb Texas Instrumentsi parkla poole.”
- **Lühike näidiskirjeldus.** „Tuled ajasid meid taga.”

Tabel [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) sisaldab UFO-vaatlust kirjeldavaid veerge, näiteks `city`, `state` ja `country` vaatluskohta, objekti `shape` ning selle `latitude` ja `longitude`.

Selles õppetunnis oleva tühja [märkmiku](notebook.ipynb) abil:

1. impordi `pandas`, `matplotlib`ja `numpy` nagu tegid eelmistes õppetundides, ning impordi ufos-arvutustabel. Võid tutvuda näidisandmestikuga:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Teisenda ufos-andmed väikeseks uute veerunimedega andmeraamiks. Kontrolli välja kordumatuid väärtusi `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Nüüd saad vähendada töödeldavate andmete hulka, jättes välja kõik puuduvate väärtustega read ja importides ainult 1–60 sekundi pikkused vaatlused:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Impordi Scikit-learni `LabelEncoder` teek, et teisendada riikide tekstväärtused arvudeks:

    ✅ LabelEncoder kodeerib andmed tähestikulises järjekorras

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Sinu andmed peaksid välja nägema sellised:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Harjutus – loo oma mudel

Nüüd saad mudeli treenimiseks valmistuda, jagades andmed treening- ja testimisrühmaks.

1. Vali kolm tunnust, mille põhjal soovid treenida, ja määra need X-vektoriks; y-vektoriks saab `Country`. Sisendina peaks saama anda `Seconds`, `Latitude` ja `Longitude` ning vastuseks saada riigi ID.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Treeni mudelit logistilise regressiooni abil:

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

Täpsus pole halb **(umbes 95%)**, mis pole üllatav, sest `Country` ja `Latitude/Longitude` on omavahel korrelatsioonis.

Loodud mudel pole kuigi uudne, sest peaksid suutma `Country` järeldada `Latitude` põhjal `Longitude`, kuid see on hea harjutus puhastatud ja eksporditud algandmete põhjal mudeli treenimiseks ning seejärel mudeli kasutamiseks veebirakenduses.

## Harjutus – salvesta oma mudel pickle-failina

Nüüd on aeg _pickle-failina salvestada_ oma mudel.! Selleks piisab mõnest koodireast. Kui see on _pickle-failina salvestatud_, , laadi pickle-failist mudel ja testi seda näidisandmemassiiviga, mis sisaldab sekundite, laiuskraadi ja pikkuskraadi väärtusi,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Mudel tagastab **'3'**, mis on Ühendkuningriigi riigikood. Päris metsik!! 👽

Laadi ainult enda loodud või usaldusväärsest allikast saadud pickle-faili: selle laadimine võib käivitada Pythoni koodi. Treeni ja salvesta mudel samas Pythoni keskkonnas, mida kasutad Flaski jaoks, et teekide versioonid ühtiksid.

> **Kasuta seda ainult kohaliku õppe-eesmärgilise näidisena.** Rakendus määrab `debug=False`, kuid Flaski sisseehitatud arendusserver on mõeldud siiski kohalikuks harjutamiseks, mitte tootmiskeskkonda. Ära tee seda avalikult kättesaadavaks; juurutamisel järgi [Flaski tootmiskeskkonna juhiseid](https://flask.palletsprojects.com/en/stable/deploying/).

## Harjutus – loo Flaski rakendus

Nüüd saad luua Flaski rakenduse, mis kutsub sinu mudelit ja tagastab sarnaseid tulemusi, kuid visuaalselt meeldivamal kujul.

1. Alusta kausta loomisega nimega **web-app** faili _notebook.ipynb_ kõrvale, kus asub sinu _ufo-model.pkl_ fail.

1. Loo sellesse kausta veel kolm kausta: **static**, koos kaustaga **css** selle sees ja **templates**. Nüüd peaksid sul olema järgmised failid ja kataloogid:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Vaata valminud rakenduse nägemiseks lahenduse kausta

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Esimene fail, mis tuleb luua _web-app_ kausta, on fail **requirements.txt** . Nagu _package.json_ JavaScripti rakenduses, loetleb see fail rakenduse sõltuvused. Lisa faili **requirements.txt** järgmised read:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Nüüd käivita see fail, liikudes kataloogi _web-app_:

    ```bash
    cd web-app
    ```

1. Sisesta terminalis käsk `pip install`, et installida failis _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. loetletud teegid.

    1. Loo **app.py** juurkausta.
    2. Loo **index.html** kausta _templates_ .
    3. Loo **styles.css** kausta _static/css_ .

1. Lisa _styles.css_ faili mõni laadireegel:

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

1. Järgmisena koosta _index.html_ fail:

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

    Vaata selle faili mallide kasutamist. Pane tähele muutujate ümber olevat „vuntsidega” süntaksit, näiteks ennustusteksti puhul, mille rakendus lisab: `{{}}`. Lisaks on seal vorm, mis saadab ennustuse `/predict` marsruudile.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Faili `app.py` lisa:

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

    > 💡 Nõuanne: jäta selle näite puhul silumisrežiim välja. Flaski sisseehitatud server on mõeldud kohalikuks õppimiseks, mitte tootmiskeskkonnas majutamiseks.

Kui käivitad `python app.py` või `python3 app.py` — käivitub sinu veebiserver kohapeal ning saad täita lühikese vormi, et saada vastus põletavale küsimusele, kus UFO-sid on nähtud!

Enne seda vaatame, millest koosneb `app.py`:

1. Esmalt laaditakse sõltuvused ja käivitatakse rakendus.
1. Seejärel imporditakse mudel.
1. Seejärel renderdatakse avalehe marsruudil index.html.

Marsruudil `/predict` juhtub vormi saatmisel mitu asja:

1. Rakendus kontrollib, et vorm sisaldaks täpselt üht väärtust iga nimetatud välja kohta. Sekundite väärtus peab olema vahemikus 1–60, nagu treeningandmetes; laiuskraad peab olema vahemikus –90 kuni 90 kraadi ning pikkuskraad vahemikus –180 kuni 180 kraadi. Kümnendväärtused on lubatud. Puuduvate, lisanduvate, korduvate, mittenumbriliste, lõpmatute või lubatud vahemikust välja jäävate väärtuste korral kuvatakse vorm koos selgitusega uuesti ja tagastatakse HTTP-olek `400` (vigane päring).
1. Kehtivad väärtused paigutatakse ühe reaga DataFrame'i, mille veerunimed ja järjestus vastavad treeningandmetele: `Seconds`, `Latitude`, `Longitude`. Vormi väljade esitamise järjekord ei muuda tunnuste tähendust.
2. Soovitud riikide nimetused kuvatakse uuesti loetava tekstina ennustatud riigikoodi põhjal ning see väärtus saadetakse tagasi faili index.html, et see mallis kuvada.

Sellisel viisil mudeli kasutamine Flaski ja pickle-failina salvestatud mudeli abil on suhteliselt lihtne. Kõige keerulisem on mõista, millise kujuga andmed tuleb mudelile ennustuse saamiseks saata. See sõltub täielikult sellest, kuidas mudel treeniti. Selle mudeli ennustuse saamiseks tuleb sisestada kolm andmepunkti.

Valminud näite kontrollimiseks käivita `python -m unittest discover -s solution/web-app -p test_app.py -v` selles õppetunnikaustas. Testid käivitavad lahenduse märkmiku Pythoni koodilahtrid ajutises koopias, loovad ise mudeli ning kontrollivad kehtivaid ennustusi, väljade järjestust, vigaseid sisendeid, mudeli asukohta ja silumisseadet. Need ei kirjuta sinu mudelit ega märkmikku üle.

Töökeskkonnas näed, kui oluline on hea suhtlus mudelit treenivate inimeste ja nende vahel, kes kasutavad seda veebi- või mobiilirakenduses. Meie puhul on see üks ja sama inimene – sina!

---

## 🚀 Väljakutse

Selle asemel, et töötada märkmikus ja importida mudel Flaski rakendusse, võiksite mudeli treenida otse Flaski rakenduses! Proovige teisendada märkmikus olev Pythoni kood, näiteks pärast andmete puhastamist, nii et mudelit treenitaks rakenduses marsruudil nimega `train`. Millised on selle meetodi eelised ja puudused?

## [Loengujärgne test](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Kordamine ja iseseisev õppimine

Masinõppemudelite kasutamiseks veebirakenduses on palju võimalusi. Loetlege, kuidas saaksite veebirakenduse loomiseks kasutada JavaScripti või Pythonit, et rakendada masinõpet. Mõelge arhitektuurile: kas mudel peaks jääma rakendusse või asuma pilves? Kui see asub pilves, kuidas sellele ligi pääseksite? Joonistage rakendusliku masinõppe veebilahenduse arhitektuurimudel.

## Ülesanne

[Proovige teistsugust mudelit](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->