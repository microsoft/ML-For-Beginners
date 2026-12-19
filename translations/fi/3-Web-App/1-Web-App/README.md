# Rakenna verkkosovellus ML-mallin käyttämiseen

Tässä oppitunnissa koulutat ML-mallin aineistolla, joka on peräisin aivan toisesta maailmasta: _viime vuosisadan UFO-havainnot_, NUFORCin tietokannasta.

Opit:

- miten koulutettu malli ”pickle”-sarjoitetaan
- miten mallia käytetään Flask-sovelluksessa

Jatkamme muistikirjojen käyttöä tietojen siivoamiseen ja mallin kouluttamiseen, mutta voit viedä prosessia askeleen pidemmälle kokeilemalla mallin käyttöä ”luonnossa” eli verkkosovelluksessa.

Tätä varten sinun on rakennettava verkkosovellus Flaskilla.

## [Ennakkovisa](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Sovelluksen rakentaminen

Koneoppimismalleja käyttäviä verkkosovelluksia voi rakentaa monella tavalla. Verkkosovelluksen arkkitehtuuri voi vaikuttaa siihen, miten malli koulutetaan. Kuvittele työskenteleväsi yrityksessä, jossa datatieteen ryhmä on kouluttanut mallin, jota halutaan käyttää sovelluksessa.

### Huomioitavia asioita

Sinun on kysyttävä monia kysymyksiä:

- **Onko kyseessä verkko- vai mobiilisovellus?** Jos rakennat mobiilisovellusta tai sinun on käytettävä mallia IoT-ympäristössä, voit käyttää [TensorFlow Litea](https://www.tensorflow.org/lite/) ja käyttää mallia Android- tai iOS-sovelluksessa.
- **Missä malli sijaitsee?** Pilvessä vai paikallisesti?
- **Offline-tuki.** Pitääkö sovelluksen toimia offline-tilassa?
- **Mitä teknologiaa mallin kouluttamiseen käytettiin?** Valittu teknologia voi vaikuttaa tarvittaviin työkaluihin.
    - **TensorFlow’n käyttö.** Jos esimerkiksi koulutat mallin TensorFlow’ta käyttäen, ekosysteemissä on mahdollisuus muuntaa TensorFlow-malli verkkosovelluksessa käytettävään muotoon seuraavan avulla: [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorchin käyttö.** Jos rakennat mallin esimerkiksi kirjastolla [PyTorch](https://pytorch.org/), voit viedä sen [ONNX](https://onnx.ai/) (Open Neural Network Exchange) -muodossa käytettäväksi JavaScript-verkkosovelluksissa, jotka voivat käyttää [Onnx Runtimea](https://www.onnxruntime.ai/). Tätä vaihtoehtoa käsitellään myöhemmässä oppitunnissa Scikit-learnilla koulutetun mallin yhteydessä.
    - **Lobe.ai:n tai Azure Custom Visionin käyttö.** Jos käytät ML SaaS - (Software as a Service) -järjestelmää, kuten [Lobe.ai:ta](https://lobe.ai/) tai [Azure Custom Visionia](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) mallin kouluttamiseen, tällaisilla ohjelmistoilla voi viedä malleja monille alustoille. Niillä voi esimerkiksi rakentaa mukautetun API:n, jota verkkosovellus voi kutsua pilvessä.

Voit myös rakentaa kokonaisen Flask-verkkosovelluksen, joka kouluttaa mallin suoraan verkkoselaimessa. Tämä onnistuu myös JavaScript-ympäristössä TensorFlow.js:n avulla.

Tässä tehtävässä olemme työskennelleet Python-pohjaisten muistikirjojen kanssa, joten tutustutaan vaiheisiin, joiden avulla koulutettu malli viedään muistikirjasta muotoon, jota Pythonilla rakennettu verkkosovellus voi lukea.

## Työkalut

Tätä tehtävää varten tarvitset kaksi Pythonissa toimivaa työkalua: Flaskin ja Picklen.

✅ Mikä on [Flask](https://palletsprojects.com/p/flask/)? Sen luojat määrittelevät sen ”mikrokehykseksi”. Flask tarjoaa verkkokehysten perusominaisuudet Pythonin ja mallinnusmoottorin avulla verkkosivujen rakentamiseen. Tutustu [tähän Learn-moduuliin](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) ja harjoittele Flaskilla rakentamista.

✅ Mikä on [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 on Python-moduuli, joka sarjoittaa ja purkaa Python-oliota. Kun ”pickle-sarjoitat” mallin, sarjoitat eli litistät sen rakenteen verkkokäyttöä varten. Ole varovainen: pickle ei ole lähtökohtaisesti turvallinen, joten älä pura tiedostoa pickle-muodosta, jos et luota siihen. Pickle-sarjoitetun tiedoston pääte on `.pkl`.

## Harjoitus – siivoa tietosi

Tässä oppitunnissa käytät 80 000 UFO-havaintoa sisältävää aineistoa, jonka on koonnut [NUFORC](https://nuforc.org) (The National UFO Reporting Center). Aineistossa on joitakin kiinnostavia UFO-havaintojen kuvauksia, esimerkiksi:

- **Pitkä esimerkkikuvaus.** ”Mies astuu esiin valonsäteestä, joka valaisee yöllä nurmikkoa, ja juoksee kohti Texas Instrumentsin pysäköintialuetta.”
- **Lyhyt esimerkkikuvaus.** ”valot ajoivat meitä takaa.”

Tiedosto [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) sisältää sarakkeita, jotka koskevat havaintoa `city`, `state` ja `country` havaintopaikkaa, kohteen `shape` ja sen `latitude` sekä `longitude`.

Tyhjässä [muistikirjassa](notebook.ipynb) joka sisältyy tähän oppituntiin:

1. import `pandas`, `matplotlib`, ja `numpy` kuten teit aiemmissa oppitunneissa, tuo ufos-laskentataulukko. Voit tarkastella esimerkkiaineistoa:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Muunna ufos-tiedot pieneksi DataFrame-taulukoksi, jolla on uudet otsikot. Tarkista kentän `Country` arvot.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Nyt voit vähentää käsiteltävän datan määrää poistamalla puuttuvat arvot ja tuomalla mukaan vain 1–60 sekuntia kestäneet havainnot:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Tuo Scikit-learnin `LabelEncoder` kirjasto, jolla muutat maiden tekstiarvot numeroiksi:

    ✅ LabelEncoder koodaa tiedot aakkosjärjestyksessä

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Tietojesi pitäisi näyttää tältä:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Harjoitus – rakenna mallisi

Nyt voit valmistautua mallin kouluttamiseen jakamalla tiedot koulutus- ja testiryhmiin.

1. Valitse kolme koulutuksessa käytettävää ominaisuutta X-vektoriksi. y-vektoriksi tulee `Country`. Haluat voida syöttää `Seconds`, `Latitude` ja `Longitude` sekä saada vastaukseksi maan tunnisteen.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Kouluta mallisi logistisella regressiolla:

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

Tarkkuus ei ole huono **(noin 95 %)**, mikä ei ole yllättävää, sillä `Country` ja `Latitude/Longitude` korreloivat.

Luomasi malli ei ole kovin mullistava, sillä pystyt päättelemään `Country` arvon sen `Latitude` ja `Longitude`perusteella. Tämä on kuitenkin hyvä harjoitus: koulutat mallin itse siivoamistasi ja viemistäsi raakadatasta ja käytät sitä sitten verkkosovelluksessa.

## Harjoitus – pickle-sarjoita mallisi

Nyt on aika _pickle-sarjoittaa_ mallisi! Voit tehdä sen muutamalla koodirivillä. Kun se on _pickle-sarjoitettu_, lataa pickle-sarjoitettu mallisi ja testaa sitä esimerkkitaulukolla, joka sisältää sekunteja, leveysasteen ja pituusasteen,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Malli palauttaa arvon **'3'**, joka on Yhdistyneen kuningaskunnan maakoodi. Aika hurjaa! 👽

Lataa vain itse luomiasi tai luotettavasta lähteestä saamiasi pickle-tiedostoja: pickle-tiedoston lataaminen voi suorittaa Python-koodia. Kouluta ja tallenna malli samassa Python-ympäristössä, jossa käytät Flaskia, jotta kirjastoversiot täsmäävät.

> **Pidä tämä paikallisena oppimisdemonstraationa.** Sovellus asettaa arvoksi `debug=False`, mutta Flaskin sisäänrakennettu kehityspalvelin on tarkoitettu paikalliseen harjoitteluun, ei tuotantokäyttöön. Älä altista sitä julkisena palveluna; noudata käyttöönotossa [Flaskin tuotantokäyttöä koskevia ohjeita](https://flask.palletsprojects.com/en/stable/deploying/).

## Harjoitus – rakenna Flask-sovellus

Nyt voit rakentaa Flask-sovelluksen, joka kutsuu malliasi ja palauttaa samankaltaisia tuloksia mutta visuaalisesti miellyttävämmässä muodossa.

1. Luo ensin kansio nimeltä **web-app** tiedoston viereen. Tiedosto on _notebook.ipynb_ ja siinä sijaitsee _ufo-model.pkl_ .

1. Luo tähän kansioon vielä kolme kansiota: **static**, jonka sisään tulee kansio **css** sekä kansio **templates**. Nyt tiedostojen ja kansioiden pitäisi olla seuraavanlaiset:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Katso valmiin sovelluksen näkymä ratkaisu-kansiosta

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Ensimmäinen luotava tiedosto _web-app_ kansioon on **requirements.txt** -tiedosto. Kuten _package.json_ JavaScript-sovelluksessa, tässä tiedostossa luetellaan sovelluksen tarvitsemat riippuvuudet. Lisää tiedostoon **requirements.txt** seuraavat rivit:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Suorita nyt tämä tiedosto siirtymällä kansioon _web-app_:

    ```bash
    cd web-app
    ```

1. Kirjoita päätteeseen `pip install`, jotta asennat tiedostossa _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. luetellut kirjastot.

    1. Luo **app.py** juurikansioon.
    2. Luo **index.html** kansioon _templates_ .
    3. Luo **styles.css** kansioon _static/css_ .

1. Lisää muutamia tyylejä tiedostoon _styles.css_ :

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

1. Rakenna seuraavaksi tiedosto _index.html_ :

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

    Tutustu tämän tiedoston mallinnukseen. Huomaa ”viiksisyntaksi” muuttujien ympärillä. Sovellus antaa tällaisia muuttujia, esimerkiksi ennustetekstin: `{{}}`. Tiedostossa on myös lomake, joka lähettää ennusteen `/predict` reitille.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Lisää tiedostoon `app.py` :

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

    > 💡 Vinkki: pidä virheenkorjaustila poissa käytöstä tässä esimerkissä. Flaskin sisäänrakennettu palvelin on paikallista opiskelua, ei tuotantokäyttöä varten.

Jos suoritat komennon `python app.py` tai `python3 app.py` – verkkopalvelimesi käynnistyy paikallisesti, ja voit täyttää lyhyen lomakkeen saadaksesi vastauksen mieltäsi askarruttavaan kysymykseen siitä, missä UFOja on havaittu!

Ennen sitä tutustu tiedoston osiin `app.py`:

1. Ensin ladataan riippuvuudet ja käynnistetään sovellus.
1. Sitten tuodaan malli.
1. Sen jälkeen index.html renderöidään etusivun reitillä.

Reitillä `/predict` tapahtuu lomaketta lähetettäessä useita asioita:

1. Sovellus tarkistaa, että lomakkeessa on täsmälleen yksi arvo kutakin nimettyä kenttää kohti. Sekuntien on oltava välillä 1–60 koulutusdatan mukaisesti; leveysasteen on oltava välillä −90–90 astetta ja pituusasteen välillä −180–180 astetta. Desimaaliarvot hyväksytään. Puuttuvat, ylimääräiset, toistetut, ei-numeeriset, äärelliset tai sallitun alueen ulkopuoliset arvot palauttavat lomakkeen selityksen ja HTTP-tilakoodin kanssa `400` (bad request).
1. Kelvolliset arvot sijoitetaan yhden rivin DataFrame-taulukkoon, jossa on samat sarakenimet ja -järjestys kuin koulutusdatassa: `Seconds`, `Latitude`, `Longitude`. Lähetetyn lomakkeen kenttien järjestys ei muuta ominaisuuksien merkitystä.
2. Näytettävien maiden nimet muunnetaan ennustetusta maakoodista takaisin luettavaan muotoon, ja arvo välitetään index.html-tiedostolle mallissa renderöitäväksi.

Mallin käyttäminen tällä tavalla Flaskin ja pickle-sarjoitetun mallin avulla on melko suoraviivaista. Vaikeinta on ymmärtää, minkämuotoista dataa mallille on lähetettävä ennusteen saamiseksi. Se riippuu kokonaan siitä, miten malli koulutettiin. Tälle mallille on syötettävä kolme datapistettä ennusteen saamiseksi.

Tarkista valmis esimerkki suorittamalla `python -m unittest discover -s solution/web-app -p test_app.py -v` tästä oppitunnin kansiosta. Testit suorittavat ratkaisu-muistikirjan Python-solut väliaikaisessa kopiossa, luovat oman mallinsa ja tarkistavat kelvolliset ennusteet, kenttien järjestyksen, virheelliset syötteet, mallin sijainnin ja virheenkorjausasetuksen. Ne eivät korvaa malliasi tai muistikirjaasi.

Ammatillisessa ympäristössä huomaat, miten tärkeää hyvä viestintä on mallin kouluttajien ja sitä verkko- tai mobiilisovelluksessa käyttävien ihmisten välillä. Meidän tapauksessamme kyseessä on vain yksi henkilö: sinä!

---

## 🚀 Haaste

Sen sijaan, että työskentelisit muistikirjassa ja toisitsit mallin Flask-sovellukseen, voisit kouluttaa mallin suoraan Flask-sovelluksessa! Kokeile muuntaa muistikirjassa oleva Python-koodisi, ehkä sen jälkeen kun datasi on puhdistettu, niin että malli koulutetaan sovelluksessa reitillä nimeltä `train`. Mitkä ovat tämän menetelmän hyvät ja huonot puolet?

## [Luennon jälkeinen tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Kertaus ja itseopiskelu

Verkkosovelluksen rakentamiseen ML-mallien käyttämistä varten on monia tapoja. Listaa tapoja, joilla voisit käyttää JavaScriptiä tai Pythonia verkkosovelluksen rakentamiseen koneoppimisen hyödyntämiseksi. Pohdi arkkitehtuuria: pitäisikö mallin pysyä sovelluksessa vai sijaita pilvessä? Jos jälkimmäinen, miten käyttäisit sitä? Piirrä arkkitehtuurimalli soveltavalle ML-verkkoratkaisulle.

## Tehtävä

[Kokeile toista mallia](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->