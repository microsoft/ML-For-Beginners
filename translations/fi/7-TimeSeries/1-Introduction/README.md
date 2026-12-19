# Johdatus aikasarjojen ennustamiseen

![Yhteenveto aikasarjoista muistiinpanokuvana](../../../../translated_images/fi/ml-timeseries.fb98d25f1013fc0c.webp)

> Muistiinpanokuvan teki [Tomomi Imura](https://www.twitter.com/girlie_mac)

Tässä oppitunnissa ja seuraavassa opit hieman aikasarjojen ennustamisesta. Se on mielenkiintoinen ja hyödyllinen osa koneoppimisen asiantuntijan työkalupakkia, mutta hieman vähemmän tunnettu kuin muut aiheet. Aikasarjojen ennustaminen on eräänlainen ”kristallipallo”: muuttujan, kuten hinnan, aiemman kehityksen perusteella voit ennustaa sen tulevaa mahdollista arvoa.

[![Johdatus aikasarjojen ennustamiseen](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Katso video aikasarjojen ennustamisesta napsauttamalla yllä olevaa kuvaa

## [Ennakkotietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Ala on hyödyllinen ja mielenkiintoinen, ja sillä on todellista liiketoiminnallista arvoa, koska sitä voidaan soveltaa suoraan hinnoitteluun, varastonhallintaan ja toimitusketjuun liittyviin ongelmiin. Vaikka syväoppimistekniikoita on alettu käyttää tulevan kehityksen parempaan ennustamiseen, aikasarjojen ennustaminen perustuu edelleen vahvasti klassisiin koneoppimistekniikoihin.

> Penn Staten hyödyllinen aikasarjaopintokokonaisuus löytyy [täältä](https://online.stat.psu.edu/stat510/Lesson01)

## Johdanto

Oletetaan, että ylläpidät älykkäiden pysäköintimittareiden joukkoa, joka antaa tietoja siitä, kuinka usein ja kuinka pitkään niitä käytetään.

> Entä jos voisit mittarin aiemman toiminnan perusteella ennustaa sen tulevan arvon kysynnän ja tarjonnan lakien mukaisesti?

Sen ennustaminen tarkasti, milloin pitäisi toimia tavoitteesi saavuttamiseksi, on haaste, johon aikasarjojen ennustaminen voi auttaa. Ihmiset eivät ilahtuisi siitä, että heiltä veloitetaan enemmän silloin, kun pysäköintipaikkaa etsiessään liikenne on vilkasta, mutta se olisi varma tapa kerätä tuloja katujen puhdistamiseen!

Tutustutaan joihinkin aikasarja-algoritmeihin ja aloitetaan muistikirja, jossa siistitään ja valmistellaan dataa. Analysoitava data on peräisin GEFCom2014-ennustuskilpailusta. Se sisältää tuntikohtaiset sähkönkuormituksen ja lämpötilan arvot kolmelta vuodelta, vuosilta 2012–2014. Sähkönkuormituksen ja lämpötilan aiempien mallien perusteella voit ennustaa tulevia sähkönkuormituksen arvoja.

Tässä oppitunnissa kuvaat aiempaa kuormitusta ennustamisen sijaan. Yksinkertaisessa yhden tunnin päähän ulottuvassa ennusteessa voit käyttää tämän tunnin kuormitusta seuraavan tunnin ennusteena. Näin saat **vertailutason**: eli yksinkertaisen ennusteen, johon mallia voi verrata.

## Muutamia määritelmiä

Kun kohtaat termin ”aikasarja”, sinun on ymmärrettävä, miten sitä käytetään useissa eri yhteyksissä.

🎓 **Aikasarja**

Matematiikassa aikasarja on aikasijainnin mukaan indeksoitu (tai lueteltu tai kuvaajaksi piirretty) aikajärjestykseen. Yleisimmin aikasarja on havaintojen sarja, joka on kerätty peräkkäisinä, tasavälein toistuvina ajankohtina.” Esimerkki aikasarjasta on [Dow Jones Industrial Average -indeksin](https://wikipedia.org/wiki/Time_series)päivittäinen päätösarvo. Aikasarjakuvaajia ja tilastollista mallinnusta käytetään usein signaalinkäsittelyssä, sääennusteissa, maanjäristysten ennustamisessa ja muilla aloilla, joilla tapahtumia esiintyy ja havaintoja voidaan esittää ajan kuluessa kuvaajina.

🎓 **Aikasarja-analyysi**

Aikasarja-analyysi tarkoittaa edellä mainittujen aikasarjatietojen analysointia. Aikasarjadata voi olla monenlaista, kuten ”katkonainen aikasarja”, jolla havaitaan aikasarjan kehityksen malleja keskeyttävän tapahtuman edeltävältä ja sitä seuraavalta ajalta. Aikasarjan analysointiin tarvittava menetelmä riippuu datan luonteesta. Aikasarjadata voi itsessään koostua numeroista tai merkeistä.

Analyysissä voidaan käyttää erilaisia menetelmiä, kuten taajuusalue- ja aika-alueanalyysiä sekä lineaarisia ja epälineaarisia menetelmiä. [Lue lisää](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) monista tavoista analysoida tällaisia tietoja.

🎓 **Aikasarjojen ennustaminen**

Aikasarjojen ennustamisessa mallin avulla ennustetaan tulevia arvoja aiemmin kerätystä datasta havaittujen mallien perusteella. Aikasarjadataa voidaan tutkia regressiomalleilla, joissa kuvaajan x-muuttujina käytetään aikaindeksejä, mutta tällainen data kannattaa analysoida erityisillä malleilla.

Aikasarjadata on järjestettyjen havaintojen luettelo, toisin kuin lineaarisella regressiolla analysoitava data. Yleisin menetelmä on ARIMA, lyhenne sanoista ”Autoregressive Integrated Moving Average” eli autoregressiivinen integroitu liukuva keskiarvo.

[ARIMA-mallit](https://online.stat.psu.edu/stat510/Lesson01) ”yhdistävät aikasarjan nykyarvon sen aiempiin arvoihin ja aiempiin ennustevirheisiin.” Ne sopivat parhaiten aika-alueen datan analysointiin, sillä data on järjestetty ajan mukaan.

> ARIMA-malleja on useita tyyppejä. Voit lukea niistä [täältä](https://people.duke.edu/~rnau/411arim.htm) ja perehdyt niihin seuraavassa oppitunnissa.

Seuraavassa oppitunnissa rakennat ARIMA-mallin käyttäen [Yksiulotteisia aikasarjoja](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), joissa keskitytään yhteen muuttujaan, jonka arvo muuttuu ajan myötä. Esimerkki tällaisesta datasta on [tämä tietojoukko](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) , johon on tallennettu Mauna Loan observatorion kuukausittaiset CO2-pitoisuudet:

|  CO2   | VuosiKuukausi | Vuosi  | Kuukausi |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Tunnista tässä tietojoukossa muuttuja, joka muuttuu ajan kuluessa

## Huomioitavia aikasarjadatan ominaisuuksia

Aikasarjadataa tarkastellessasi saatat huomata, että siinä on [tiettyjä ominaisuuksia](https://online.stat.psu.edu/stat510/Lesson01) jotka on otettava huomioon ja joiden vaikutusta on lievennettävä, jotta sen malleja voi ymmärtää paremmin. Jos ajattelet aikasarjadataa mahdollisena analysoitavana ”signaalina”, näitä ominaisuuksia voi pitää ”kohinana”. Tätä ”kohinaa” on usein vähennettävä kompensoimalla joitakin näistä ominaisuuksista tilastollisin menetelmin.

Tässä on käsitteitä, jotka sinun tulisi tuntea voidaksesi käsitellä aikasarjoja:

🎓 **Trendit**

Trendeillä tarkoitetaan mitattavissa olevia nousuja ja laskuja ajan kuluessa. [Lue lisää](https://machinelearningmastery.com/time-series-trends-in-python). Aikasarjojen yhteydessä kyse on siitä, miten trendejä voi hyödyntää ja tarvittaessa poistaa aikasarjasta.

🎓 **[Kausivaihtelu](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Kausivaihtelulla tarkoitetaan säännöllisin väliajoin tapahtuvia vaihteluita, kuten juhlapyhien aiheuttamaa myyntipiikkiä. [Katso](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) miten erilaiset kuvaajat esittävät datan kausivaihtelua.

🎓 **Poikkeavat havainnot**

Poikkeavat havainnot ovat kaukana datan tavanomaisesta vaihtelusta.

🎓 **Pitkän aikavälin suhdannevaihtelu**

Datassa voi kausivaihtelusta riippumatta näkyä pitkän aikavälin suhdannevaihtelua, kuten yli vuoden kestävän taloudellisen taantuman kaltaisia ilmiöitä.

🎓 **Vakioinen varianssi**

Joissakin tiedoissa vaihtelu pysyy ajan myötä vakiona, kuten energian käytössä päivällä ja yöllä.

🎓 **Äkilliset muutokset**

Datassa voi näkyä äkillinen muutos, joka saattaa vaatia lisäanalyysia. Esimerkiksi yritysten äkillinen sulkeminen COVID-19:n vuoksi aiheutti muutoksia datassa.

✅ Tässä on [esimerkki aikasarjakuvaajasta](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) joka näyttää pelissä käytetyn virtuaalivaluutan päivittäisen määrän usean vuoden ajalta. Tunnistatko tästä datasta yllä lueteltuja ominaisuuksia?

![Pelissä käytetyn virtuaalivaluutan määrä](../../../../translated_images/fi/currency.e7429812bfc8c608.webp)

## Harjoitus – aloittaminen sähkönkäyttödatalla

Etsitään aiemman sähkönkäytön malleja, jotka voisivat auttaa ennustamaan tulevaa käyttöä.

> Tämän esimerkin data on peräisin GEFCom2014-ennustuskilpailusta. Se sisältää tuntikohtaiset sähkönkuormituksen ja lämpötilan arvot kolmelta vuodelta, vuosilta 2012–2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli ja Rob J. Hyndman, ”Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond”, International Journal of Forecasting, vol. 32, nro 3, s. 896–913, heinäkuu–syyskuu 2016.

1. Siirry `working` -kansioon ja avaa tiedosto _notebook.ipynb_ . Aloita lisäämällä kirjastoja, joiden avulla voit ladata ja visualisoida dataa

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Huomaa, että käytät mukana toimitetun `common` kansion tiedostoja. Ne määrittävät ympäristösi ja huolehtivat datan lataamisesta.

2. Tarkastele seuraavaksi dataa DataFrame-taulukkona kutsumalla `load_data()` ja `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Näet, että taulukossa on kaksi saraketta, jotka kuvaavat päivämäärää ja kuormitusta:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Piirrä sitten data kuvaajaksi kutsumalla `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![energiakuvaaja](../../../../translated_images/fi/energy-plot.5fdac3f397a910bc.webp)

4. Piirrä seuraavaksi heinäkuun 2014 ensimmäinen viikko antamalla se syötteeksi `energy` -muodossa `[from date]: [to date]` :

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![heinäkuu](../../../../translated_images/fi/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

Seuraavassa oppitunnissa luot ARIMA-mallin, jolla tehdään ennusteita.

---

## 🚀 Haaste

Laadi luettelo kaikista toimialoista ja tutkimusaloista, joille aikasarjojen ennustamisesta voisi olla hyötyä. Keksitkö tekniikoille sovelluksen taiteessa? Ekonometrisessä tutkimuksessa? Ekologiassa? Vähittäiskaupassa? Teollisuudessa? Rahoitusalalla? Missä muualla?

## [Oppitunnin jälkeinen tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Kertaus ja itsenäinen opiskelu

Vaikka emme käsittele niitä tässä, neuroverkkoja käytetään toisinaan aikasarjojen ennustamisen klassisten menetelmien tehostamiseen. Lue niistä lisää [tästä artikkelista](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Tehtävä

[Visualisoi lisää aikasarjoja](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->