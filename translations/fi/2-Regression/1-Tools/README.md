# Aloita Pythonin ja Scikit-learnin käytöllä regressiomalleissa

![Yhteenveto regressioista sketchnotessa](../../../../translated_images/fi/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnoten tekijä [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Ennen oppituntia -visa](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Tämä oppitunti on saatavilla R-kielellä!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Johdanto

Näissä neljässä oppitunnissa opit rakentamaan regressiomalleja. Kerromme pian, mihin niitä käytetään. Varmista kuitenkin ennen mitään muuta, että käytössäsi ovat oikeat työkalut prosessin aloittamiseen!

Tässä oppitunnissa opit:

- Määrittämään tietokoneesi paikallisia koneoppimistehtäviä varten.
- Käyttämään Jupyter Notebooksia.
- Käyttämään Scikit-learniä ja asentamaan sen.
- Tutustumaan lineaariseen regressioon käytännön harjoituksessa.

## Asennukset ja määritykset

[![ML for beginners - Määritä työkalusi valmiiksi koneoppimismallien rakentamista varten](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Katso yllä olevasta kuvasta lyhyt video, jossa käydään läpi tietokoneen määrittäminen ML:ää varten.

1. **Asenna Python**. Varmista, että [Python](https://www.python.org/downloads/) on asennettu tietokoneellesi. Käytät Pythonia monissa datatieteen ja koneoppimisen tehtävissä. Useimmissa tietokoneissa on jo Python-asennus. Saat vaiheittaiset asennusohjeet seuraamalla [Visual Studio Coden Python-opasta](https://code.visualstudio.com/docs/python/python-tutorial).

   Jotkin Pythonin käyttötavat vaativat kuitenkin tietyn ohjelmistoversion, kun taas toiset edellyttävät eri versiota. Siksi kannattaa työskennellä [virtuaaliympäristössä](https://docs.python.org/3/library/venv.html).

2. **Asenna Visual Studio Code**. Varmista, että Visual Studio Code on asennettu tietokoneellesi. Noudata näitä ohjeita [Visual Studio Coden asentamiseen](https://code.visualstudio.com/) perusasennusta varten. Käytät tällä kurssilla Pythonia Visual Studio Codessa, joten saatat haluta oppia [käyttämään Pythonia Visual Studio Codessa](https://code.visualstudio.com/docs/python/python-tutorial).

   > Tutustu Pythoniin tämän kokoelman avulla [oppimismoduulit](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Pythonin määrittäminen Visual Studio Codessa](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Katso yllä olevasta kuvasta video Pythonin käyttämisestä VS Codessa.

3. **Asenna Scikit-learn**, noudattamalla [näitä ohjeita](https://scikit-learn.org/stable/install.html). Koska sinun on varmistettava, että käytät Python 3:a, suosittelemme virtuaaliympäristön käyttöä. Huomaa, että jos asennat tämän kirjaston M1 Maciin, yllä linkitetyllä sivulla on erilliset ohjeet.

1. **Asenna Jupyter Notebook**. Sinun on [asennettava Jupyter-paketti](https://pypi.org/project/jupyter/).

## ML-kehitysympäristösi

Aiot käyttää **muistikirjoja** Python-koodisi kehittämiseen ja koneoppimismallien luomiseen. Tämä tiedostotyyppi on datatieteilijöiden yleisesti käyttämä työkalu, ja sen tunnistaa tiedostopäätteestä `.ipynb`.

Muistikirjat ovat vuorovaikutteinen ympäristö, jossa kehittäjä voi sekä kirjoittaa koodia että lisätä siihen muistiinpanoja ja dokumentaatiota. Tämä on hyödyllistä kokeellisissa tai tutkimuspainotteisissa projekteissa.

[![ML for beginners - Jupyter Notebooksin määrittäminen regressiomallien rakentamisen aloittamista varten](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Katso yllä olevasta kuvasta lyhyt video, jossa käydään läpi tämä harjoitus.

### Harjoitus – työskentele muistikirjan kanssa

Tästä kansiosta löydät tiedoston _notebook.ipynb_.

1. Avaa _notebook.ipynb_ Visual Studio Codessa.

   Jupyter-palvelin käynnistyy Python 3+:lla. Muistikirjassa on alueita, joita voit `run`, koodinpätkiä. Voit suorittaa koodilohkon valitsemalla kuvakkeen, joka näyttää toistopainikkeelta.

1. Valitse `md` kuvake, lisää hieman Markdownia ja kirjoita seuraava teksti **# Tervetuloa muistikirjaasi**.

   Lisää seuraavaksi Python-koodia.

1. Kirjoita **print('hello notebook')** koodilohkoon.
1. Suorita koodi valitsemalla nuoli.

   Näet tulostetun lausekkeen:

    ```output
    hello notebook
    ```

![VS Code, jossa muistikirja on avoinna](../../../../translated_images/fi/notebook.4a3ee31f396b8832.webp)

Voit lomittaa koodiin kommentteja, jotta muistikirja dokumentoi itse itsensä.

✅ Pohdi hetki, miten verkkokehittäjän työympäristö eroaa datatieteilijän työympäristöstä.

## Scikit-learnin käytön aloittaminen

Nyt kun Python on määritetty paikallisessa ympäristössäsi ja Jupyter Notebooks on tullut tutuksi, tutustutaan yhtä perusteellisesti Scikit-learniin (lausutaan `sci` kuten `science`). Scikit-learn tarjoaa [kattavan API:n](https://scikit-learn.org/stable/modules/classes.html#api-ref) ML-tehtävien suorittamiseen.

Sen [verkkosivuston](https://scikit-learn.org/stable/getting_started.html)mukaan: ”Scikit-learn on avoimen lähdekoodin koneoppimiskirjasto, joka tukee ohjattua ja ohjaamatonta oppimista. Se tarjoaa myös monenlaisia työkaluja mallien sovittamiseen, datan esikäsittelyyn, mallien valintaan ja arviointiin sekä monia muita apuvälineitä.”

Tällä kurssilla käytät Scikit-learniä ja muita työkaluja koneoppimismallien rakentamiseen niin sanottuja perinteisen koneoppimisen tehtäviä varten. Olemme jättäneet neuroverkot ja syväoppimisen tarkoituksella käsittelemättä, sillä niihin perehdytään paremmin tulevalla AI for Beginners -opintokokonaisuudellamme.

Scikit-learnin avulla mallien rakentaminen ja niiden arviointi käyttöä varten on helppoa. Se keskittyy ensisijaisesti numeerisen datan käyttöön ja sisältää useita valmiita tietojoukkoja oppimisen tueksi. Mukana on myös valmiita malleja opiskelijoiden kokeiltaviksi. Tutustutaan valmiiksi paketoidun datan lataamiseen ja sisäänrakennetun estimaattorin käyttöön ensimmäisen ML-mallisi luomiseksi Scikit-learnillä yksinkertaisen datan avulla.

## Harjoitus – ensimmäinen Scikit-learn-muistikirjasi

> Tämä opas sai innoituksensa [lineaarisen regression esimerkistä](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) Scikit-learnin verkkosivustolla.


[![ML for beginners - Ensimmäinen lineaarisen regression projektisi Pythonilla](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Katso yllä olevasta kuvasta lyhyt video, jossa käydään läpi tämä harjoitus.

Tähän oppituntiin liittyvässä _notebook.ipynb_ -tiedostossa tyhjennä kaikki solut napsauttamalla roskakorikuvaketta.

Tässä osiossa käytät pientä diabetesta käsittelevää tietojoukkoa, joka sisältyy Scikit-learniin oppimistarkoituksiin. Kuvittele, että haluaisit testata hoitoa diabetesta sairastaville potilaille. Koneoppimismallit voisivat auttaa sinua selvittämään muuttujien yhdistelmien perusteella, ketkä potilaat todennäköisesti hyötyisivät hoidosta eniten. Jopa hyvin yksinkertainen regressiomalli saattaisi visualisoituna paljastaa muuttujista tietoa, jonka avulla voisit suunnitella teoreettisia kliinisiä kokeita.

✅ Regressiomenetelmiä on monenlaisia, ja menetelmän valinta riippuu siitä, mitä haluat selvittää. Jos haluat ennustaa tietynikäisen ihmisen todennäköisen pituuden, käyttäisit lineaarista regressiota, koska etsit **numeerista arvoa**. Jos taas haluat selvittää, pitäisikö jokin ruokalaji luokitella vegaaniseksi vai ei, etsit **luokan määrittämistä** ja käyttäisit siis logistista regressiota. Opit logistisesta regressiosta lisää myöhemmin. Pohdi hieman, millaisia kysymyksiä voisit esittää datasta ja mikä näistä menetelmistä sopisi niihin parhaiten.

Aloitetaan tehtävä.

### Kirjastojen tuominen

Tässä tehtävässä tuomme käyttöön joitakin kirjastoja:

- **matplotlib**. Se on hyödyllinen [kuvaajatyökalu](https://matplotlib.org/) ja käytämme sitä viivakuvaajan luomiseen.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) on hyödyllinen kirjasto numeerisen datan käsittelyyn Pythonissa.
- **sklearn**. Tämä on [Scikit-learn-](https://scikit-learn.org/stable/user_guide.html) kirjasto.

Tuo tehtäviäsi varten tarvittavat kirjastot.

1. Lisää tuontilausekkeet kirjoittamalla seuraava koodi:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Yllä tuot käyttöön `matplotlib`, `numpy` ja tuot käyttöön `datasets`, `linear_model` sekä `model_selection` kirjastosta `sklearn`. `model_selection` käytetään datan jakamiseen opetus- ja testijoukkoihin.

### Diabetes-tietojoukko

Sisäänrakennettu [diabetes-tietojoukko](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) sisältää 442 diabetekseen liittyvää datanäytettä ja 10 piirremuuttujaa, joista osa on:

- age: ikä vuosina
- bmi: painoindeksi
- bp: keskimääräinen verenpaine
- s1 tc: T-solut (eräs valkosolutyyppi)

✅ Tämä tietojoukko sisältää sukupuolen piirreominaisuutena, joka on tärkeä diabetestutkimuksessa. Monet lääketieteelliset tietojoukot sisältävät tällaisen kaksiluokkaisen muuttujan. Pohdi, miten tämänkaltaiset luokittelut saattavat sulkea tiettyjä väestöryhmiä hoitojen ulkopuolelle.

Lataa nyt X- ja y-data.

> 🎓 Muista, että kyseessä on ohjattu oppiminen, joten tarvitsemme nimetyn y-kohteen.

Lataa diabetes-tietojoukko uuteen koodisoluun kutsumalla `load_diabetes()`. Syöte `return_X_y=True` ilmaisee, että `X` on datamatriisi ja `y` on regression kohde.

1. Lisää muutama tulostuskomento, joilla näytät datamatriisin muodon ja sen ensimmäisen alkion:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Vastauksena saat tuplen. Määrität tuplen kaksi ensimmäistä arvoa muuttujille `X` ja `y` tässä järjestyksessä. Lue lisää [tupleista](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Pohdi datan ja regression kohteen välistä suhdetta. Lineaarinen regressio ennustaa piirremuuttujan X ja kohdemuuttujan y välisiä suhteita. Löydätkö [kohteen](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) diabetes-tietojoukolle dokumentaatiosta? Mitä tämä tietojoukko havainnollistaa kyseisen kohteen perusteella?

2. Valitse seuraavaksi tästä tietojoukosta osa piirrettäväksi valitsemalla tietojoukon kolmas sarake. Voit tehdä tämän käyttämällä `:` operaattoria kaikkien rivien valitsemiseen ja valitsemalla sitten kolmannen sarakkeen indeksillä (2). Voit myös muotoilla datan uudelleen kaksiulotteiseksi taulukoksi, kuten piirtämistä varten tarvitaan, käyttämällä `reshape(n_rows, n_columns)`. Jos jokin parametreista on -1, vastaava ulottuvuus lasketaan automaattisesti.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Tulosta data milloin tahansa tarkistaaksesi sen muodon.

3. Nyt kun data on valmiina piirrettäväksi, voit selvittää, pystyykö kone löytämään tämän tietojoukon lukujen välille järkevän jaon. Tätä varten sinun on jaettava sekä data (X) että kohde (y) testi- ja opetusjoukkoihin. Scikit-learn tarjoaa tähän helpon tavan: voit jakaa testidatan tietystä kohdasta.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Nyt olet valmis opettamaan mallisi! Lataa lineaarisen regression malli ja opeta se X- ja y-opetusjoukoilla käyttämällä funktiota `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` on funktio, jonka löydät monista ML-kirjastoista, kuten TensorFlow’sta

5. Luo sitten ennuste testidatan avulla käyttämällä funktiota `predict()`. Tätä käytetään viivan piirtämiseen dataryhmien väliin

    ```python
    y_pred = model.predict(X_test)
    ```

6. Nyt on aika esittää data kuvaajassa. Matplotlib on erittäin hyödyllinen työkalu tähän tehtävään. Luo hajontakaavio kaikesta X- ja y-testidatasta ja piirrä ennusteen avulla viiva sopivimpaan kohtaan mallin dataryhmien väliin.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![hajontakaavio, jossa on diabetekseen liittyviä datapisteitä](../../../../translated_images/fi/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Pohdi hieman, mitä tässä tapahtuu. Monien pienten datapisteiden läpi kulkee suora viiva, mutta mitä se tarkalleen ottaen tekee? Näetkö, miten viivan avulla voi ennustaa, mihin uusi, ennennäkemätön datapiste sijoittuisi kuvaajan y-akseliin nähden? Yritä pukea sanoiksi, mihin tätä mallia voisi käytännössä käyttää.

Onnittelut! Rakensit ensimmäisen lineaarisen regressiomallisi, loit sen avulla ennusteen ja esitit sen kuvaajassa!

---
## 🚀Haaste

Piirrä tästä tietojoukosta jokin toinen muuttuja. Vihje: muokkaa tätä riviä: `X = X[:,2]`. Mitä voit tämän tietojoukon kohteen perusteella selvittää diabeteksen etenemisestä sairautena?
## [Oppitunnin jälkeinen visa](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Kertaus ja itsenäinen opiskelu

Tässä oppaassa käytit yksinkertaista lineaarista regressiota etkä yksi- tai monimuuttujaista lineaarista regressiota. Lue hieman näiden menetelmien eroista tai katso [tämä video](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Lue lisää regressiosta ja pohdi, millaisiin kysymyksiin tällä menetelmällä voidaan vastata. Tutustu tähän [oppaaseen](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) syventääksesi ymmärrystäsi.

## Tehtävä

[Erilainen tietojoukko](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->