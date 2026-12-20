# Rた regression-malli Scikit-learnilla: valmistele ja visualisoi data

![Datan visualisoinnin infografiikka](../../../../translated_images/fi/data-visualization.54e56dded7c1a804.webp)

Infografiikan teki [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Ennakkokysely](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Tämä oppitunti on saatavilla R-versiona!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Johdanto

Nyt kun olet saanut käyttöösi työkalut, joita tarvitset koneoppimismallien rakentamiseen Scikit-learnilla, voit alkaa esittää kysymyksiä datallesi. Kun työskentelet datan parissa ja sovellat koneoppimisratkaisuja, on erittäin tärkeää osata esittää oikeita kysymyksiä, jotta saat aineistosi kaikki mahdollisuudet käyttöösi.

Tällä oppitunnilla opit:

- Miten data valmistellaan mallin rakentamista varten.
- Miten Matplotlibia käytetään datan visualisointiin.
- Miten Seabornia käytetään ilmeikkäämpään datan visualisointiin.

## Oikeiden kysymysten esittäminen datalle

Se, mihin kysymykseen haluat vastauksen, ratkaisee, millaisia koneoppimisalgoritmeja hyödynnät. Saamasi vastauksen laatu riippuu pitkälti datasi luonteesta.

Tutustu tämän oppitunnin [aineistoon](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) . Voit avata tämän .csv-tiedoston VS Codessa. Nopealla silmäyksellä huomaa heti, että mukana on tyhjiä kohtia sekä merkkijonoja ja numeerista dataa. Mukana on myös outo sarake nimeltä 'Package', jossa data koostuu sekaisin arvoista 'sacks', 'bins' ja muista arvoista. Data on todellakin hieman sotkuista.

[![Koneoppimista aloittelijoille – tietoaineiston analysointi ja puhdistaminen](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Katso yllä olevaa kuvaa napsauttamalla lyhyt video, jossa käydään läpi tämän oppitunnin datan valmistelu.

On itse asiassa melko harvinaista saada käyttövalmis tietoaineisto, josta voi suoraan rakentaa koneoppimismallin. Tällä oppitunnilla opit valmistelemaan raakaa tietoaineistoa Pythonin vakiokirjastoilla. Opit myös erilaisia datan visualisointitekniikoita.

## Tapaustutkimus: ”kurpitsamarkkinat”

Tästä kansiosta löydät juurikansiosta .csv-tiedoston `data` nimeltä [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) , joka sisältää 1 757 riviä kurpitsamarkkinoita koskevaa dataa kaupungeittain ryhmiteltynä. Raakadata on poimittu julkaisusta [Specialty Crops Terminal Markets Standard Reports](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) , jonka julkaisee Yhdysvaltain maatalousministeriö.

### Datan valmistelu

Tämä data on julkista. Sen voi ladata kaupungeittain erillisinä tiedostoina USDA:n verkkosivustolta. Erillisten tiedostojen määrän vähentämiseksi kokosimme kaikkien kaupunkien datan yhteen taulukkoon, joten olemme jo hieman _valmistelleet_ dataa. Tarkastellaan seuraavaksi dataa lähemmin.

### Kurpitsadata – alustavia päätelmiä

Mitä huomaat tästä datasta? Huomasit jo, että mukana on merkkijonoja, lukuja, tyhjiä kohtia ja outoja arvoja, joiden merkitys täytyy selvittää.

Minkä kysymyksen voisit esittää tästä datasta regressiomenetelmää käyttäen? Entäpä ”Ennusta myytävän kurpitsan hinta tiettynä kuukautena”? Kun tarkastelet dataa uudelleen, huomaat, että siihen täytyy tehdä joitakin muutoksia tehtävässä tarvittavan tietorakenteen luomiseksi.
## Harjoitus – analysoi kurpitsadataa

Käytetään [Pandas-kirjastoa](https://pandas.pydata.org/), (jonka nimi tarkoittaa `Python Data Analysis`) työkalua, joka on erittäin hyödyllinen datan muokkaamiseen sekä tämän kurpitsadatan analysointiin ja valmisteluun.

### Tarkista ensin puuttuvat päivämäärät

Tarkista ensin, puuttuuko päivämääriä:

1. Muunna päivämäärät kuukausimuotoon (nämä ovat yhdysvaltalaisia päivämääriä, joten muoto on `MM/DD/YYYY`).
2. Poimi kuukausi uuteen sarakkeeseen.

Avaa _notebook.ipynb_ -tiedosto Visual Studio Codessa ja tuo taulukko uuteen Pandas-dataframeen.

1. Käytä `head()` funktiota viiden ensimmäisen rivin tarkastelemiseen.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Mitä funktiota käyttäisit viiden viimeisen rivin tarkastelemiseen?

1. Tarkista, puuttuuko nykyisestä dataframe-kehyksestä dataa:

    ```python
    pumpkins.isnull().sum()
    ```

    Dataa puuttuu, mutta sillä ei ehkä ole merkitystä tämän tehtävän kannalta.

1. Jotta dataframea olisi helpompi käsitellä, valitse vain tarvitsemasi sarakkeet käyttämällä `loc` funktiota, joka poimii alkuperäisestä dataframe-kehyksestä riviryhmän (ensimmäisenä parametrina) ja sarakkeet (toisena parametrina). Lauseke `:` tarkoittaa alla olevassa tapauksessa ”kaikkia rivejä”.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Määritä seuraavaksi kurpitsojen keskihinta

Mieti, miten määrittäisit kurpitsan keskihinnan tiettynä kuukautena. Mitkä sarakkeet valitsisit tätä tehtävää varten? Vihje: tarvitset kolme saraketta.

Ratkaisu: laske sarakkeiden `Low Price` ja `High Price` keskiarvo uuden Price-sarakkeen täyttämiseksi ja muunna Date-sarake näyttämään vain kuukausi. Onneksi yllä tehdyn tarkistuksen mukaan päivämääristä tai hinnoista ei puutu tietoja.

1. Laske keskiarvo lisäämällä seuraava koodi:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Voit tulostaa haluamiasi tietoja tarkistamista varten käyttämällä `print(month)`.

2. Kopioi nyt muunnetut tiedot uuteen Pandas-dataframeen:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Kun tulostat dataframe-kehyksen, näet siistin ja selkeän tietoaineiston, jonka pohjalta voit rakentaa uuden regressiomallisi.

### Mutta hetkinen! Tässä on jotakin outoa

Jos katsot `Package` saraketta, huomaat, että kurpitsoja myydään monenlaisissa pakkauksissa. Osa myydään mittoina '1 1/9 bushel' ja osa mittoina '1/2 bushel'; osa myydään kappaleittain, osa paunoittain ja osa suurissa, erilevyisissä laatikoissa.

> Kurpitsojen punnitseminen yhdenmukaisesti vaikuttaa hyvin vaikealta

Alkuperäiseen dataan perehtyessä on kiinnostavaa, että kaikissa arvoissa, joissa `Unit of Sale` on arvo 'EACH' tai 'PER BIN', on myös yksikkönä per inch, per bin tai 'each'. Kurpitsojen punnitseminen yhdenmukaisesti vaikuttaa hyvin vaikealta, joten rajataan dataa valitsemalla mukaan vain kurpitsat, joiden `Package` sarakkeessa on merkkijono 'bushel'. `Package` -sarakkeessa.

1. Lisää tiedoston alkuun suodatin alkuperäisen .csv-tuonnin alle:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Jos tulostat datan nyt, näet, että mukana on vain noin 415 riviä, jotka sisältävät busheleittain myytäviä kurpitsoja.

### Mutta hetkinen! Vielä yksi asia on tehtävä

Huomasitko, että bushel-määrä vaihtelee riveittäin? Hinnat on normalisoitava niin, että ne esitetään bushelia kohden. Yhtenäistä siis hinnat laskutoimituksella.

1. Lisää nämä rivit sen lohkon jälkeen, jossa luodaan new_pumpkins dataframe:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308)-sivuston mukaan bushelin paino riippuu tuotetyypistä, sillä bushel mittaa tilavuutta. ”Esimerkiksi bushelin tomaatteja pitäisi painaa 56 paunaa... Lehdet ja vihannekset vievät enemmän tilaa ja painavat vähemmän, joten bushel pinaattia painaa vain 20 paunaa.” Asia on melko monimutkainen! Meidän ei tarvitse muuntaa busheleita paunoiksi, vaan voimme hinnoitella tuotteet bushelia kohden. Tämä kurpitsojen bushel-määrien tutkiminen kuitenkin osoittaa, kuinka tärkeää on ymmärtää datan luonne!

Nyt voit analysoida yksikköhintoja bushel-määrän perusteella. Jos tulostat datan vielä kerran, huomaat, miten hinnat on yhdenmukaistettu.

✅ Huomasitko, että puolibusheleittain myytävät kurpitsat ovat todella kalliita? Arvaatko miksi? Vihje: pienet kurpitsat ovat paljon kalliimpia kuin suuret, luultavasti siksi, että niitä mahtuu busheliin paljon enemmän, kun taas yksi suuri, ontto piirakkakurpitsa jättää tilaa käyttämättä.

## Visualisointistrategiat

Osa datatieteilijän työtä on esitellä käsittelemänsä datan laatua ja luonnetta. Tätä varten he luovat usein kiinnostavia visualisointeja eli kuvaajia, graafeja ja kaavioita, jotka tuovat esiin datan eri puolia. Näin he voivat havainnollistaa visuaalisesti suhteita ja aukkoja, joita muuten olisi vaikea havaita.

[![Koneoppimista aloittelijoille – datan visualisointi Matplotlibilla](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Katso yllä olevaa kuvaa napsauttamalla lyhyt video, jossa käydään läpi tämän oppitunnin datan visualisointi.

Visualisointien avulla voi myös selvittää, mikä koneoppimismenetelmä soveltuu dataan parhaiten. Esimerkiksi viivaa mukaileva hajontakaavio kertoo, että data soveltuu hyvin lineaariseen regressioon.

Yksi Jupyter-muistikirjoissa hyvin toimiva datan visualisointikirjasto on [Matplotlib](https://matplotlib.org/) (, jonka näit myös edellisessä oppitunnissa).

> Harjoittele datan visualisointia lisää näiden avulla: [oppaat](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Harjoitus – kokeile Matplotlibia

Kokeile piirtää joitakin yksinkertaisia kuvaajia juuri luomastasi uudesta dataframe-kehyksestä. Mitä yksinkertainen viivakuvaaja näyttäisi?

1. Tuo Matplotlib käyttöön tiedoston alussa Pandas-tuonnin jälkeen:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Suorita koko muistikirja uudelleen päivittääksesi sen.
1. Lisää muistikirjan loppuun solu, joka piirtää datan laatikkokaaviona:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Hajontakaavio, joka näyttää hinnan ja kuukauden välisen suhteen](../../../../translated_images/fi/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Tee siitä hyödyllinen

Jotta kaaviot näyttäisivät hyödyllistä dataa, data täytyy yleensä ryhmitellä jollakin tavalla. Kokeillaan kuvaajaa, jossa y-akselilla näkyvät kuukaudet ja data havainnollistaa jakaumaa.

1. Lisää solu ryhmitellyn pylväskaavion luomista varten:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Pylväskaavio, joka näyttää hinnan ja kuukauden välisen suhteen](../../../../translated_images/fi/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Harjoitus – kokeile Seabornia

Matplotlib on tehokas, mutta viimeistellyn kaavion luomiseen voi kulua paljon koodia. [Seaborn](https://seaborn.pydata.org/) on kirjasto, joka on rakennettu _Matplotlibin päälle_ tilastollisen datan visualisointiin. Se toimii suoraan Pandas-dataframe-kehysten kanssa, käyttää valmiiksi tyylikkäitä oletusasetuksia ja auttaa luomaan informatiivisia kuvaajia huomattavasti vähemmällä koodilla. Koska Seaborn palauttaa Matplotlib-objekteja, voit yhä hyödyntää kaikkea Matplotlibista oppimaasi tuloksen hienosäätöön.

> Jos Seabornia ei ole vielä asennettu, asenna se komennolla `pip install seaborn`.

1. Tuo Seaborn käyttöön muistikirjan alussa muiden tuontien jälkeen. Se tuodaan tavallisesti nimellä `sns`:

    ```python
    import seaborn as sns
    ```

### Hajontakuviot suhteiden havainnollistamiseen

Suuri osa datan tutkimisesta ennen mallin rakentamista on _suhteiden_ etsimistä muuttujien väliltä. Yksi parhaista työkaluista tähän on [hajontakaavio](https://en.wikipedia.org/wiki/Scatter_plot) : jos pisteet näyttävät asettuvan viivan mukaisesti, muuttujat saattavat korreloida keskenään, mikä on hyvä merkki siitä, että lineaarinen regressiomalli voisi toimia.

1. Luo aiempi hinta-kuukausi-hajontakaavio uudelleen, mutta käytä tällä kertaa Seabornin [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relaatiokuvaajaa), joka toimii suoraan dataframe-kehyksesi sarakkeiden kanssa:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Seaborn-hajontakaavio, joka näyttää hinnan ja kuukauden välisen suhteen](../../../../translated_images/fi/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Voit vaihtaa viivakuvaajaan antamalla parametriksi `kind="line"`. Seaborn piirtää jopa varjostetun alueen, joka näyttää viivan luottamusvälin:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Seaborn-viivakuvaaja, joka näyttää hinnan ja kuukauden välisen suhteen](../../../../translated_images/fi/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Pylväskaaviot jakaumien esittämiseen

Aiemmin ryhmittelit tiedot käsin luodaksesi pylväskaavion Matplotlibilla. Seabornin [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorinen kuvaaja) voi ryhmitellä ja aggregoida tiedot puolestasi. Oletusarvoisesti `kind="bar"` näyttää kunkin kategorian keskiarvon sekä mustan viivan, joka ilmaisee luottamusvälin.

1. Luo pylväskaavio kuukausittaisista keskihinnoista:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Seaborn-pylväskaavio, joka näyttää hintojen jakauman kuukausittain](../../../../translated_images/fi/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Lämpökartat korrelaatioiden esittämiseen

Pistekaavioissa vertaillaan kahta muuttujaa kerrallaan. Kun numeerisia sarakkeita on useita, [lämpökartta](https://en.wikipedia.org/wiki/Heat_map) auttaa tarkastelemaan seuraavien välisen suhteen voimakkuutta _jokaisen_ sarakkeen muodostaman parin osalta samanaikaisesti. Tämä on yleinen tapa havaita, mitkä piirteet korreloivat eniten, ennen kuin päätät, mitä syötät mallille (ja samantyyppistä kaaviota käytetään myöhemmin sekaannusmatriisien esittämiseen luokittelussa).

1. Muodosta korrelaatiomatriisi Pandasilla ja piirrä se sitten Seabornin [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). `annot=True` valitsin tulostaa korrelaatioarvot kunkin solun kohdalle:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Seaborn-lämpökartta, joka näyttää numeeristen sarakkeiden väliset korrelaatiot](../../../../translated_images/fi/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib vai Seaborn?

Molemmat kirjastot ovat tutustumisen arvoisia:

- **Matplotlib** tarjoaa tarkan hallinnan kaavion jokaiseen osaan ja on perusta, jonka varaan lähes kaikki muut Pythonin piirtokirjastot rakentuvat.
- **Seaborn** tarjoaa korkeamman tason funktioita ja näyttävät oletusasetukset tilastollisiin kaavioihin, toimii suoraan tietokehysten kanssa ja nopeuttaa usein tutkivaa data-analyysia.

Yleinen toimintatapa on käyttää Seabornia tietojen nopeaan tutkimiseen ja siirtyä sitten Matplotlibiin, kun haluat mukauttaa yksityiskohtia.

---

## 🚀Haaste

Tutustu Matplotlibin ja Seabornin tarjoamiin erilaisiin visualisointityyppeihin. Mitkä tyypit sopivat parhaiten regressio-ongelmiin?

## [Luennon jälkeinen tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Kertaus ja itseopiskelu

Tutustu moniin eri tapoihin visualisoida tietoja. Laadi luettelo saatavilla olevista kirjastoista ja merkitse, mitkä niistä soveltuvat parhaiten erilaisiin tehtäviin, kuten 2D- ja 3D-visualisointiin. Mitä saat selville?

## Tehtävä

[Visualisointiin tutustuminen](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->