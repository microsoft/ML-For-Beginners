# Luo regressiomalli Scikit-learnin avulla: neljä tapaa regressioon

## Huomio aloittelijoille

Lineaarista regressiota käytetään, kun haluamme ennustaa **numeerisen arvon** (esimerkiksi talon hinnan, lämpötilan tai myynnin).
Se etsii suoran, joka kuvaa parhaiten syöteominaisuuksien ja tuloksen välistä yhteyttä.

Tässä oppitunnissa keskitymme käsitteen ymmärtämiseen ennen edistyneempiin regressiotekniikoihin tutustumista.
![Lineaarisen ja polynomisen regression infografiikka](../../../../translated_images/fi/linear-polynomial.5523c7cb6576ccab.webp)
> Infografiikan tekijä [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Oppituntia edeltävä tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Tämä oppitunti on saatavilla R:llä!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Johdanto 

Tähän mennessä olet tutustunut regressioon kurpitsan hintatietoaineistosta poimittujen esimerkkitietojen avulla. Käytämme kyseistä aineistoa koko tämän oppitunnin ajan. Olet myös visualisoinut tiedot Matplotlibin avulla.

Nyt olet valmis perehtymään tarkemmin koneoppimisen regressioon. Visualisointi auttaa hahmottamaan dataa, mutta koneoppimisen todellinen voima perustuu _mallien kouluttamiseen_. Mallit koulutetaan aiempien tietojen avulla, jotta ne oppivat automaattisesti datan riippuvuudet. Niiden avulla voit ennustaa tuloksia uudelle datalle, jota malli ei ole aiemmin nähnyt.

Tässä oppitunnissa opit lisää kahdesta regression tyypistä: _yksinkertaisesta lineaarisesta regressiosta_ ja _polynomisesta regressiosta_, sekä näiden menetelmien taustalla olevasta matematiikasta. Näiden mallien avulla voimme ennustaa kurpitsojen hintoja erilaisten syötetietojen perusteella. 

[![Koneoppimista aloittelijoille – lineaarisen regression ymmärtäminen](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Katso lyhyt yleiskatsaus lineaariseen regressioon napsauttamalla yllä olevaa kuvaa.

> Tässä oppimateriaalissa oletamme, että matematiikan tuntemuksesi on vähäistä, ja pyrimme tekemään sisällöstä helposti lähestyttävää myös muilta aloilta tuleville opiskelijoille. Pidä siis silmällä huomautuksia, 🧮-laatikoita, kaavioita ja muita oppimista helpottavia välineitä.

### Esitiedot

Sinun pitäisi jo tuntea tutkimamme kurpitsadatan rakenne. Se on valmiiksi ladattu ja puhdistettu tämän oppitunnin _notebook.ipynb_ -tiedostoon. Tiedostossa kurpitsan hinta esitetään bushelia kohti uudessa datakehyksessä. Varmista, että voit suorittaa nämä muistikirjat Visual Studio Coden ytimissä.

### Valmistautuminen

Muistutuksena: lataat nämä tiedot, jotta voit esittää niille kysymyksiä. 

- Milloin kurpitsoja kannattaa ostaa? 
- Mitä voin odottaa maksavani laatikollisesta minikurpitsoja?
- Pitäisikö minun ostaa niitä puolen bushelin koreissa vai/1 1/9 bushelin laatikossa?
Jatketaan tämän datan tutkimista.

Edellisessä oppitunnissa loit Pandas-datakehyksen ja täytit sen osalla alkuperäisestä aineistosta sekä yhdenmukaistit hinnat bushelia kohti. Näin sait kuitenkin kerättyä vain noin 400 datapistettä, ja nekin koskivat vain syksyn kuukausia. 

Tutustu tämän oppitunnin oheiseen muistikirjaan valmiiksi ladattuihin tietoihin. Data on ladattu valmiiksi, ja alustava hajontakaavio näyttää kuukausitiedot. Ehkä saamme datasta hieman tarkemman kuvan puhdistamalla sitä lisää.

## Lineaarinen regressiosuora

Kuten opit oppitunnilla 1, lineaarisen regression tavoitteena on piirtää suora, jonka avulla voidaan:

- **Havainnollistaa muuttujien välisiä suhteita**. Havainnollistaa muuttujien välinen suhde
- **Tehdä ennusteita**. Ennustaa tarkasti, mihin uusi datapiste sijoittuisi suhteessa kyseiseen suoraan. 
 
Tämän tyyppinen suora piirretään tyypillisesti **pienimmän neliösumman regressiolla** . Termi ”pienimmän neliösumman” viittaa siihen, että mallin kokonaisvirhettä pyritään minimoimaan. Mittaamme jokaisen datapisteen kohdalla pystysuuntaisen etäisyyden (jota kutsutaan residuaaliksi) todellisen pisteen ja regressiosuoran välillä.  

Neliöimme nämä etäisyydet kahdesta pääsyystä:  

1. **Suuruus suunnan sijaan:** Haluamme käsitellä virheitä −5 ja +5 samalla tavalla. Neliöiminen tekee kaikista arvoista positiivisia.  

2. **Poikkeavien havaintojen rankaiseminen:** Neliöiminen antaa suuremmille virheille enemmän painoarvoa ja saa suoran pysymään lähempänä kaukana olevia pisteitä.  

Laskemme sitten kaikki nämä neliöidyt arvot yhteen. Tavoitteena on löytää juuri se suora, jolla summa on pienimmillään (eli mahdollisimman pieni arvo)— siitä tulee nimi ”pienimmän neliösumman menetelmä”.  

> **🧮 Näytä matematiikka** 
> 
> Tämä suora, jota kutsutaan _parhaiten sopivaksi suoraksi_ voidaan esittää seuraavalla [yhtälöllä](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` on ”selittävä muuttuja”. `Y` on ”selitettävä muuttuja”. Suoran kulmakerroin on `b` ja `a` on y-akselin leikkauspiste, joka tarkoittaa muuttujan `Y` arvoa silloin, kun `X = 0`. 
>
>![laske kulmakerroin](../../../../translated_images/fi/slope.f3c9d5910ddbfcf9.webp)
>
> Laske ensin kulmakerroin `b`. Infografiikan tekijä [Jen Looper](https://twitter.com/jenlooper)
>
> Toisin sanoen, kun palaamme kurpitsadataan ja alkuperäiseen kysymykseemme ”ennusta kurpitsan hinta bushelia kohti kuukauden perusteella”, `X` tarkoittaisi hintaa ja `Y` tarkoittaisi myyntikuukautta. 
>
>![ratkaise yhtälö](../../../../translated_images/fi/calculation.a209813050a1ddb1.webp)
>
> Laske Y:n arvo. Jos hinta on noin $4, kyseessä täytyy olla huhtikuu! Infografiikan tekijä [Jen Looper](https://twitter.com/jenlooper)
>
> Suoran laskemisessa käytettävän matematiikan on huomioitava suoran kulmakerroin, joka riippuu myös vakiotermistä eli siitä, missä `Y` sijaitsee, kun `X = 0`.
>
> Voit tutustua näiden arvojen laskentatapaan sivustolla [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Tutustu myös sivustoon [tämä pienimmän neliösumman laskin](https://www.mathsisfun.com/data/least-squares-calculator.html) ja katso, miten lukuarvot vaikuttavat suoraan.

## Korrelaatio

Seuraavaksi on hyvä ymmärtää termi **korrelaatiokerroin** annettujen X- ja Y-muuttujien välillä. Voit hahmottaa tämän kertoimen nopeasti hajontakaaviosta. Siistiksi suoraksi asettuvat datapisteet osoittavat vahvaa korrelaatiota, kun taas X- ja Y-muuttujien välillä kaikkialle hajautuneet pisteet osoittavat heikkoa korrelaatiota.

Hyvässä lineaarisessa regressiomallissa on korkea (lähempänä arvoa 1 kuin 0) korrelaatiokerroin, kun käytetään pienimmän neliösumman regressiomenetelmää ja regressiosuoraa.

✅ Suorita tämän oppitunnin oheinen muistikirja ja tarkastele Kuukauden ja hinnan hajontakaaviota. Näyttääkö kurpitsojen myyntihinnan ja kuukauden välinen yhteys hajontakaavion perusteella vahvalta vai heikolta? Muuttuuko tilanne, jos käytät tarkempaa mittaa kuin `Month`, esimerkiksi *vuodenpäivä* (eli vuoden alusta kuluneiden päivien määrä)?

Alla olevassa koodissa oletamme, että olemme puhdistaneet datan ja saaneet datakehyksen nimeltä `new_pumpkins`, joka näyttää esimerkiksi tältä:

Tunniste | Kuukausi | Vuodenpäivä | Lajike | Kaupunki | Pakkaus | Alin hinta | Ylin hinta | Hinta
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIIRAKKATYYPPI | BALTIMORE | 1 1/9 bushelin pahvilaatikot | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIIRAKKATYYPPI | BALTIMORE | 1 1/9 bushelin pahvilaatikot | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIIRAKKATYYPPI | BALTIMORE | 1 1/9 bushelin pahvilaatikot | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIIRAKKATYYPPI | BALTIMORE | 1 1/9 bushelin pahvilaatikot | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIIRAKKATYYPPI | BALTIMORE | 1 1/9 bushelin pahvilaatikot | 15.0 | 15.0 | 13.636364

> Datan puhdistamiseen käytettävä koodi on saatavilla tiedostossa [`notebook.ipynb`](notebook.ipynb). Puhdistimme datan samoin kuin edellisessä oppitunnissa ja laskimme `DayOfYear` -sarakkeen seuraavalla lausekkeella: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Nyt kun ymmärrät lineaarisen regression taustalla olevan matematiikan, luodaan regressiomalli ja selvitetään, voimmeko ennustaa, minkä kurpitsapakkauksen kurpitsoilla on paras hinta. Joku, joka ostaa kurpitsoja pyhäpäivän kurpitsaviljelmää varten, saattaa haluta näitä tietoja voidakseen optimoida viljelmälle ostettavat kurpitsapakkaukset.

## Korrelaation etsiminen

[![Koneoppimista aloittelijoille – korrelaation etsiminen: lineaarisen regression avain](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Katso lyhyt yleiskatsaus korrelaatioon napsauttamalla yllä olevaa kuvaa.

Olet luultavasti huomannut edellisen oppitunnin perusteella, että eri kuukausien keskihinnat näyttävät tältä:

<img alt="Average price by month" src="../../../../translated_images/fi/barchart.a833ea9194346d76.webp" width="50%"/>

Tämä viittaa siihen, että muuttujien välillä saattaa olla jonkin verran korrelaatiota. Voimme kokeilla lineaarisen regressiomallin kouluttamista ennustamaan muuttujien `Month` ja `Price`välistä yhteyttä tai muuttujien `DayOfYear` ja `Price`välistä yhteyttä. Tässä hajontakaaviossa näkyy jälkimmäinen yhteys:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/fi/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Katsotaan, onko muuttujien välillä korrelaatiota käyttämällä `corr` funktiota:

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Korrelaatio näyttää olevan melko heikko: `Month` -0,15 ja `DayOfYear`-0,17. Hinnat saattavat kuitenkin liittyä johonkin muuhun tärkeään tekijään. Näyttää siltä, että eri kurpitsalajikkeita vastaavat erilaiset hintaryhmät. Vahvistetaan tämä hypoteesi piirtämällä kunkin kurpitsaluokan pisteet eri värillä. Kun välitämme `ax` parametrin `scatter` piirtämisfunktiolle, voimme esittää kaikki pisteet samassa kaaviossa:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/fi/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Tutkimuksemme viittaa siihen, että lajike vaikuttaa kokonaishintaan enemmän kuin varsinainen myyntipäivä. Tämä näkyy pylväskaaviosta:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/fi/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Tarkastellaan nyt vain yhtä kurpitsalajiketta, piirakkakurpitsaa, ja katsotaan, miten päivämäärä vaikuttaa hintaan:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/fi/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Jos nyt laskemme korrelaation muuttujien `Price` ja `DayOfYear` välillä käyttäen `corr` funktiota, saamme suunnilleen tulokseksi `-0.27` — mikä tarkoittaa, että ennustemallin kouluttaminen on järkevää.

> Ennen lineaarisen regressiomallin kouluttamista on tärkeää varmistaa, että data on puhdasta. Lineaarinen regressio ei toimi hyvin puuttuvien arvojen kanssa, joten tyhjät solut kannattaa poistaa:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Vaihtoehtoisesti tyhjät arvot voisi täyttää vastaavan sarakkeen keskiarvolla.

## Yksinkertainen lineaarinen regressio

[![Koneoppimista aloittelijoille – lineaarinen ja polynominen regressio Scikit-learnin avulla](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Katso lyhyt yleiskatsaus lineaariseen ja polynomiseen regressioon napsauttamalla yllä olevaa kuvaa.

Lineaarisen regressiomallin kouluttamiseen käytämme **Scikit-learn** -kirjastoa.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Aloitamme erottamalla syötearvot eli (ominaisuudet) ja odotetun tuloksen eli (tunnisteen) omiksi numpy-taulukoikseen:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Huomaa, että meidän piti muuntaa syötedata `reshape` -muotoon, jotta lineaarisen regression paketti osaisi käsitellä sen oikein. Lineaarinen regressio odottaa syötteeksi 2D-taulukkoa, jossa jokainen rivi vastaa syöteominaisuuksien vektoria. Koska meillä on vain yksi syöte, tarvitsemme taulukon, jonka muoto on N&times;× 1, missä N on aineiston koko.

Seuraavaksi data on jaettava opetus- ja testiaineistoihin, jotta voimme validoida mallimme koulutuksen jälkeen:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Lopuksi varsinaisen lineaarisen regressiomallin kouluttamiseen tarvitaan vain kaksi koodiriviä. Määritämme `LinearRegression` -olion ja sovitamme sen dataamme käyttämällä `fit` menetelmää:

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Mallin `LinearRegression` objekti sovituksen `fit`jälkeen sisältää kaikki regression kertoimet, joita voi käyttää `.coef_` -ominaisuuden avulla. Tässä tapauksessa kerroin on vain yksi, ja sen pitäisi olla noin `-0.017`. Tämä tarkoittaa, että hinnat näyttävät laskevan ajan myötä hieman, mutta eivät kovin paljon: noin 2 senttiä päivässä. Voimme myös hakea regression ja Y-akselin leikkauspisteen käyttämällä `lin_reg.intercept_` -ominaisuutta. Arvo on noin `21` tässä tapauksessa, mikä kertoo hinnan vuoden alussa.

Mallin tarkkuutta voi arvioida ennustamalla hinnat testiaineistolle ja mittaamalla, kuinka lähellä ennusteet ovat odotettuja arvoja. Tämän voi tehdä neliövirheen keskiarvon neliöjuurella (RMSE) -mittarilla, joka on kaikkien odotettujen ja ennustettujen arvojen erotusten neliöiden keskiarvon neliöjuuri.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Virhe näyttää olevan noin 2 pistettä eli ~17 %. Ei kovin hyvä tulos. Toinen mallin laadun mittari on **selitysaste**, , jonka voi laskea näin:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Jos arvo on 0, malli ei ota syötedataa huomioon, vaan toimii *huonoimpana lineaarisena ennustimena*, , joka on yksinkertaisesti tuloksen keskiarvo. Arvo 1 tarkoittaa, että voimme ennustaa kaikki odotetut tulokset täydellisesti. Tässä tapauksessa kerroin on noin 0,06, mikä on melko vähän.

Voimme myös piirtää testidatan ja regressiosuoran yhdessä, jotta regressio toimii tässä tapauksessa havainnollisemmin:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/fi/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polynomiregressio

Toinen lineaarisen regression tyyppi on polynomiregressio. Muuttujien välillä on toisinaan lineaarinen yhteys – mitä suurempi kurpitsa on tilavuudeltaan, sitä korkeampi on sen hinta – mutta toisinaan tällaista yhteyttä ei voi esittää tasona tai suorana. 

✅ Tässä on [lisää esimerkkejä](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) datasta, johon voisi käyttää polynomiregressiota

Tarkastele uudelleen päivämäärän ja hinnan välistä yhteyttä. Näyttääkö hajontakaavio siltä, että sitä pitäisi välttämättä analysoida suoralla? Eivätkö hinnat voi vaihdella? Tässä tapauksessa voit kokeilla polynomiregressiota.

✅ Polynomit ovat matemaattisia lausekkeita, jotka voivat sisältää yhden tai useamman muuttujan ja kertoimen

Polynomiregressio muodostaa kaarevan viivan, joka sovittuu paremmin epälineaariseen dataan. Tässä tapauksessa, jos lisäämme syötedataan muuttujan neliön `DayOfYear` muuttujan, voimme sovittaa dataan paraabelin, jonka minimi on jossakin vuoden vaiheessa.

Scikit-learn sisältää kätevän [pipeline-rajapinnan](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) datan käsittelyn eri vaiheiden yhdistämiseen. A **pipeline** on ketju **estimaattoreita**. . Tässä tapauksessa luomme pipelinen, joka lisää ensin malliin polynomipiirteet ja kouluttaa sitten regression:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Käyttämällä `PolynomialFeatures(2)` voimme sisällyttää kaikki syötedatan toisen asteen polynomit. Tässä tapauksessa se tarkoittaa vain `DayOfYear`<sup>2</sup>, mutta jos syötemuuttujia on kaksi, X ja Y, mukaan tulee myös X<sup>2</sup>, XY ja Y<sup>2</sup>. Voimme halutessamme käyttää myös korkeamman asteen polynomeja.

Pipelineja voi käyttää samalla tavalla kuin alkuperäistä `LinearRegression` objektia, eli voimme `fit` pipelinella ja käyttää sitten `predict` ennustetulosten saamiseen:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Tasaisen approksimaatiokäyrän piirtämiseen käytämme `np.linspace` luodaksemme tasavälisen joukon syötearvoja sen sijaan, että piirtäisimme käyrän suoraan järjestämättömän testidatan perusteella (— se tuottaisi siksak-viivan):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Tässä on kuvaaja, jossa näkyvät testidata ja approksimaatiokäyrä:

<img alt="Polynomial regression" src="../../../../translated_images/fi/poly-results.ee587348f0f1f60b.webp" width="50%" />

Polynomiregressiolla saamme hieman pienemmän RMSE-arvon ja suuremman selitysasteen, mutta ero ei ole merkittävä. Meidän on otettava huomioon muitakin piirteitä!

> Voit nähdä, että kurpitsojen hinnat ovat alimmillaan suunnilleen halloweenin aikaan. Miten selität tämän? 

🎃 Onnittelut! Loit juuri mallin, joka auttaa ennustamaan piirakkakurpitsojen hintaa. Voit luultavasti toistaa saman menettelyn kaikille kurpitsatyypeille, mutta se olisi työlästä. Opetellaan nyt ottamaan kurpitsan lajike huomioon mallissamme!

## Kategoriset piirteet

Ihannetapauksessa haluamme ennustaa eri kurpitsalajikkeiden hintoja samalla mallilla. Kuitenkin `Variety` sarake poikkeaa hieman esimerkiksi sarakkeista `Month`, koska se sisältää muita kuin numeerisia arvoja. Tällaisia sarakkeita kutsutaan **kategorisiksi**.

[![Koneoppimista aloittelijoille – kategoristen piirteiden ennustaminen lineaarisella regressiolla](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Katso yllä olevasta kuvasta lyhyt videoesittely kategoristen piirteiden käytöstä.

Tässä näet, miten keskihinta riippuu lajikkeesta:

<img alt="Average price by variety" src="../../../../translated_images/fi/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Jotta lajike voidaan ottaa huomioon, meidän on ensin muunnettava se numeeriseen muotoon eli **koodattava** se. Tähän on useita tapoja:

* Yksinkertaisessa **numeerisessa koodauksessa** muodostetaan taulukko eri lajikkeista ja korvataan sitten lajikkeen nimi sen indeksillä taulukossa. Tämä ei ole paras ratkaisu lineaariseen regressioon, sillä lineaarinen regressio käyttää indeksin varsinaista numeerista arvoa ja lisää sen tulokseen jonkin kertoimen kanssa kerrottuna. Tässä tapauksessa indeksinumeron ja hinnan välinen yhteys on selvästi epälineaarinen, vaikka varmistaisimme, että indeksit on järjestetty tietyllä tavalla.
* **Yksi-kuumakoodauksessa** sarake korvataan neljällä eri sarakkeella, yksi kutakin lajiketta kohti. Kukin sarake sisältää arvon `Variety` , jos kyseinen rivi kuuluu tiettyyn lajikkeeseen, ja arvon `1` muussa tapauksessa. Lineaarisessa regressiossa on siis neljä kerrointa, yksi kutakin kurpitsalajiketta kohti. Ne määrittävät kyseisen lajikkeen "aloitushinnan" `0` tai oikeammin "lisähinnan" (kyseiselle lajikkeelle.) Alla oleva koodi näyttää, miten lajikkeen voi koodata yksi-kuumakoodauksella:

TUNNUS

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE | Jotta voimme kouluttaa lineaarisen regression käyttämällä syötteenä yksi-kuumakoodattua lajiketta, meidän tarvitsee vain alustaa
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

ja `X` data oikein: `y` Loppuosa koodista on sama kuin edellä käyttämämme lineaarisen regression koulutuksessa. Jos kokeilet sitä, huomaat, että neliövirheen keskiarvo on suunnilleen sama, mutta selitysaste on paljon suurempi

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

. Ennusteiden tarkkuutta voi parantaa entisestään ottamalla huomioon lisää kategorisia piirteitä sekä numeerisia piirteitä, kuten (~77%)tai `Month` . Yhden laajan piirretaulukon muodostamiseen voimme käyttää `DayOfYear`Tässä otamme huomioon myös `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

ja `City` -tyypin, jolloin RMSE on 2,84 `Package` ja selitysaste 0,94 (10.5%)Kootaan kaikki yhteen!

## Parhaan mallin luomiseksi voimme käyttää yhdistettyä

edellä olevan esimerkin yksi-kuumakoodattua kategorista ja numeerista (dataa yhdessä polynomiregression kanssa. Tässä on koko koodi käyttöösi:) Tällä pitäisi saada paras mahdollinen selitysaste, lähes 97 %, ja RMSE = 2,23

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

8 %:n ennustevirhe (~Malli).

| RMSE | Selitysaste | Lineaarinen |
|-------|-----|---------------|
| `DayOfYear` Polynominen | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Lineaarinen | 2.73 (17.0%) | 0.08 |
| `Variety` Kaikki piirteet, lineaarinen | 5.24 (19.7%) | 0.77 |
| Kaikki piirteet, polynominen | 2.84 (10.5%) | 0.94 |
| 🏆 Hienoa työtä | 2.23 (8.25%) | 0.97 |

Loit yhden oppitunnin aikana neljä regressiomallia ja paransit mallin laatua 97 prosenttiin. Regression viimeisessä osiossa opit logistista regressiota, jonka avulla luokitellaan kategorioita.! 🚀 Haaste 

---
## Kokeile muistikirjassa useita eri muuttujia ja tarkastele, miten korrelaatio liittyy mallin tarkkuuteen.

Oppitunnin jälkeinen tietovisa

## [Kertaus ja itseopiskelu](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Tässä oppitunnissa opimme lineaarista regressiota. On olemassa myös muita tärkeitä regressiotyyppejä. Lue vaiheittaisista menetelmistä sekä Ridge-, Lasso- ja Elasticnet-menetelmistä. Hyvä kurssi aiheeseen perehtymiseen on

Stanfordin tilastollisen oppimisen kurssi [Tehtävä](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Rakenna malli 

[Rakenna malli](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->