# Rakenna ruoan suositteluun tarkoitettu verkkosovellus

Tässä oppitunnissa rakennat luokittelumallin käyttämällä aiemmilla oppitunneilla oppimiasi tekniikoita sekä herkullisten ruokien aineistoa, jota on käytetty tämän oppituntisarjan aikana. Lisäksi rakennat pienen verkkosovelluksen, joka käyttää tallennettua mallia hyödyntäen Onnxin verkkokäyttöympäristöä.

Yksi koneoppimisen hyödyllisimmistä käytännön sovelluksista on suosittelujärjestelmien rakentaminen, ja voit ottaa tänään ensimmäisen askeleen siihen suuntaan!

[![Esittelyssä tämä verkkosovellus](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Katso yllä olevaa kuvaa klikkaamalla video: Jen Looper rakentaa verkkosovelluksen luokiteltujen ruokien tiedoilla

## [Ennakkokysely](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Tässä oppitunnissa opit:

- Miten malli rakennetaan ja tallennetaan Onnx-mallina
- Miten Netronilla tarkastellaan mallia
- Miten mallia käytetään päättelyyn verkkosovelluksessa

## Rakenna mallisi

Soveltavan koneoppimisen järjestelmien rakentaminen on tärkeä osa näiden teknologioiden hyödyntämistä yritysjärjestelmissä. Voit käyttää malleja verkkosovelluksissasi (ja siten käyttää niitä tarvittaessa myös offline-tilassa) Onnxin avulla.

Eräällä [aiemmalla oppitunnilla](../../3-Web-App/1-Web-App/README.md), rakensit regressiomallin ufohavainnoista, "suolasit" sen ja käytit sitä Flask-sovelluksessa. Tämä arkkitehtuuri on erittäin hyödyllinen tuntea, mutta kyseessä on täysimittainen Python-sovellus, ja tarpeisiisi voi kuulua JavaScript-sovelluksen käyttö. 

Tässä oppitunnissa voit rakentaa yksinkertaisen JavaScript-pohjaisen päättelyjärjestelmän. Ensin sinun on kuitenkin koulutettava malli ja muunnettava se Onnx-käyttöön.

## Harjoitus – kouluta luokittelumalli

Kouluta ensin luokittelumalli käyttämällä siivottua ruokalajien aineistoa, jota käytimme aiemmin. 

1. Aloita tuomalla tarvittavat kirjastot:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Tarvitset '[skl2onnx](https://onnx.ai/sklearn-onnx/)' Scikit-learn-mallisi muuntamiseen Onnx-muotoon.

1. Käsittele seuraavaksi dataasi samalla tavalla kuin aiemmilla oppitunneilla lukemalla CSV-tiedosto käyttämällä `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Poista kaksi ensimmäistä tarpeetonta saraketta ja tallenna jäljelle jäävät tiedot nimellä 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Tallenna luokat nimellä 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Aloita koulutusrutiini

Käytämme SVC-kirjastoa, jonka tarkkuus on hyvä.

1. Tuo tarvittavat kirjastot Scikit-learnistä:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Jaa tiedot koulutus- ja testijoukkoihin säilyttäen luokkien osuudet ja tasapainota sitten vain koulutusjoukko:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    SMOTEn käyttäminen ennen jakoa voi aiheuttaa tietovuotoa ja kasvattaa arviointituloksia keinotekoisesti. Jätä testijoukko ennalleen: sen tulee sisältää vain alkuperäisiä reseptejä niiden luonnollisessa luokkajakaumassa.

1. Rakenna SVC-luokittelumalli kuten edellisellä oppitunnilla:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Testaa nyt mallisi kutsumalla `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Tulosta luokitteluraportti mallin laadun tarkistamiseksi:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Tässä on esimerkki alkuperäisten testireseptien raportista (tulokset voivat vaihdella kirjastoversioiden mukaan):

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

### Muunna mallisi Onnx-muotoon

Varmista, että muunnoksessa käytetään oikeaa Tensorin numeroa. Tässä aineistossa on lueteltu 380 ainesosaa, joten tämä luku on määritettävä parametrille `FloatTensorType`:

1. Muunna käyttämällä Tensorin numeroa 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Luo onx ja tallenna se tiedostoksi **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Huomaa, että voit välittää [options](https://onnx.ai/sklearn-onnx/parameterized.html) muunnosskriptissäsi. Tässä tapauksessa välitimme arvon 'nocl' arvoksi True ja 'zipmap' arvoksi False. Koska kyseessä on luokittelumalli, voit poistaa ZipMapin, joka tuottaa sanakirjojen luettelon (se ei ole tarpeen). `nocl` viittaa siihen, että luokkatiedot sisällytetään malliin. Pienennä malliasi asettamalla `nocl` arvoksi 'True'. 

Kun suoritat koko muistikirjan, se rakentaa Onnx-mallin ja tallentaa sen tähän kansioon.

## Tarkastele malliasi

Onnx-mallit eivät näy kovin hyvin Visual Studio Codessa, mutta tarjolla on erittäin hyvä ilmainen ohjelmisto, jota monet tutkijat käyttävät mallien visualisointiin ja oikean rakenteen varmistamiseen. Lataa [Netron](https://github.com/lutzroeder/Netron) ja avaa model.onnx-tiedostosi. Näet yksinkertaisen mallisi visualisoituna siten, että sen 380 syötettä ja luokitin ovat näkyvissä:

![Netronin näkymä](../../../../translated_images/fi/netron.a05f39410211915e.webp)

Netron on kätevä työkalu mallien tarkasteluun.

Nyt olet valmis käyttämään tätä näppärää mallia verkkosovelluksessa. Rakennetaan sovellus, josta on hyötyä, kun tutkit jääkaappiasi ja yrität selvittää, millä tähteeksi jääneiden ainesosien yhdistelmällä voit valmistaa tietyn ruokakulttuurin ruokalajin mallisi suosituksen perusteella.

## Rakenna suositteluun tarkoitettu verkkosovellus

Voit käyttää malliasi suoraan verkkosovelluksessa. Tämän arkkitehtuurin ansiosta voit käyttää sitä paikallisesti ja tarvittaessa jopa offline-tilassa. Aloita luomalla `index.html` tiedosto samaan kansioon, johon tallensit `model.onnx` tiedoston.

1. Lisää tähän tiedostoon _index.html_, seuraava merkintäkieli:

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

1. Lisää nyt `body` tunnisteiden sisään hieman merkintäkieltä, jolla näytetään luettelo ainesosia vastaavista valintaruuduista:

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

    Huomaa, että jokaisella valintaruudulla on arvo. Se vastaa aineiston kohtaa, josta ainesosa löytyy. Esimerkiksi tässä aakkosellisessa luettelossa omena on viidennessä sarakkeessa, joten sen arvo on '4', koska laskenta alkaa nollasta. Voit tarkistaa [ainesosataulukosta](../../../../4-Classification/data/ingredient_indexes.csv) minkä tahansa ainesosan indeksin.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Tuo ensin [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime mahdollistaa Onnx-mallien suorittamisen monenlaisilla laitteistoalustoilla sekä optimoinnit ja niiden käyttöön tarkoitetun ohjelmointirajapinnan.

1. Kun ajonaikainen ympäristö on paikallaan, voit kutsua sitä:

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

Tässä koodissa tapahtuu useita asioita:

1. Loit taulukon, jossa on 380 mahdollista arvoa (1 tai 0) jotka asetetaan ja lähetetään mallille päättelyä varten sen mukaan, onko ainesosan valintaruutu valittuna.
2. Loit valintaruutujen taulukon ja tavan selvittää, onko valintaruutu valittu, `init` funktiossa, jota kutsutaan sovelluksen käynnistyessä. Kun valintaruutu valitaan, `ingredients` taulukko muuttuu vastaamaan valittua ainesosaa.
3. Loit `testCheckboxes` funktion, joka tarkistaa, onko jokin valintaruutu valittu.
4. Käytät `startInference` funktiota, kun painiketta painetaan. Jos jokin valintaruutu on valittuna, käynnistät päättelyn.
5. Päättelyrutiini sisältää seuraavat vaiheet:
   1. Mallin asynkronisen latauksen määrittäminen
   2. Tensor-rakenteen luominen mallille lähetettäväksi
   3. 'feeds'-syötteiden luominen, jotka vastaavat `float_input` syötettä, jonka loit mallia kouluttaessasi (voit tarkistaa nimen Netronilla)
   4. Näiden 'feeds'-syötteiden lähettäminen mallille ja vastauksen odottaminen

## Testaa sovelluksesi

Avaa Visual Studio Codessa terminaali siinä kansiossa, jossa index.html-tiedostosi sijaitsee. Varmista, että olet [http-server](https://www.npmjs.com/package/http-server) asentanut sen maailmanlaajuisesti, ja kirjoita komentokehotteeseen `http-server` . Paikallinen palvelin käynnistyy, ja voit tarkastella verkkosovellustasi. Tarkista, mitä ruokaa suositellaan eri ainesosien perusteella:

![ainesosien verkkosovellus](../../../../translated_images/fi/web-app.4c76450cabe20036.webp)

Onnittelut, olet luonut pienillä kentillä varustetun "suositteluverkkosovelluksen". Käytä hieman aikaa järjestelmän laajentamiseen!
## 🚀Haaste

Verkkosovelluksesi on hyvin pelkistetty, joten jatka sen kehittämistä käyttämällä ainesosia ja niiden indeksejä [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) datasta. Millaisilla makuyhdistelmillä voidaan valmistaa tietyn maan kansallisruoka?

## [Loppukysely](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Kertaus ja itseopiskelu

Tässä oppitunnissa käsiteltiin vain lyhyesti ruoka-ainesosien suosittelujärjestelmän hyödyllisyyttä, mutta tämä koneoppimisen sovellusten ala tarjoaa runsaasti esimerkkejä. Lue lisää siitä, miten tällaisia järjestelmiä rakennetaan:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Tehtävä 

[Rakenna uusi suosittelujärjestelmä](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->