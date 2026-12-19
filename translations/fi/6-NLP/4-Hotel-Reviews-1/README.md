# Mielipideanalyysi hotelliarvosteluista – tietojen käsittely

Tässä osiossa käytät aiempien oppituntien tekniikoita suuren tietojoukon tutkivaan analysointiin. Kun olet saanut hyvän käsityksen eri sarakkeiden hyödyllisyydestä, opit: 

- poistamaan tarpeettomat sarakkeet
- laskemaan uusia tietoja olemassa olevien sarakkeiden perusteella
- tallentamaan tuloksena olevan tietojoukon käytettäväksi lopullisessa haasteessa

## [Ennakkotietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Johdanto

Olet tähän mennessä oppinut, miten tekstidata eroaa huomattavasti numeerisista tietotyypeistä. Ihmisen kirjoittamaa tai puhumaa tekstiä voidaan analysoida kuvioiden, esiintymistiheyksien, mielipiteiden ja merkitysten löytämiseksi. Tällä oppitunnilla tutustut todelliseen tietojoukkoon ja todelliseen haasteeseen: **[515 000 hotelliarvostelua Euroopassa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** ja sen lisenssi on [CC0: Public Domain](https://creativecommons.org/publicdomain/zero/1.0/). Tiedot on kerätty Booking.comista julkisista lähteistä. Tietojoukon luoja on Jiashen Liu.

### Valmistautuminen

Tarvitset:

* mahdollisuuden suorittaa .ipynb-muistikirjoja Python 3:lla
* pandasin
* NLTK:n, [joka sinun tulee asentaa paikallisesti](https://www.nltk.org/install.html)
* Kagglesta saatavan tietojoukon [515 000 hotelliarvostelua Euroopassa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Pakkaamattomana sen koko on noin 230 Mt. Lataa se tämän NLP-oppituntisarjan juureen `/data` kuuluvaan kansioon.

## Tutkiva data-analyysi

Tässä haasteessa oletetaan, että rakennat hotellisuositusbotin mielipideanalyysin ja asiakkaiden arvostelupisteiden avulla. Käyttämäsi tietojoukko sisältää arvosteluja 1 493 eri hotellista kuudessa kaupungissa. 

Pythonin, hotelliarvostelut sisältävän tietojoukon ja NLTK:n mielipideanalyysin avulla voit selvittää seuraavaa:

* Mitkä sanat ja ilmaukset esiintyvät arvosteluissa useimmin?
* Vastaavatko viralliset *tunnisteet* hotellin kuvauksessa arvostelupisteitä (esimerkiksi saako jokin hotelli enemmän kielteisiä arvosteluja asiakkailta, jotka ovat  *pienten lasten kanssa matkustavia perheitä,* kuin *yksin matkustavia*, mikä saattaa viitata siihen, että se sopii paremmin *yksin matkustaville*?)
* Ovatko NLTK:n mielipidepisteet samaa mieltä hotelliarvostelijoiden antamien numeeristen pisteiden kanssa?

#### Tietojoukko

Tutustutaan lataamaasi ja paikallisesti tallentamaasi tietojoukkoon. Avaa tiedosto editorissa, kuten VS Codessa tai vaikka Excelissä.

Tietojoukon otsikot ovat seuraavat:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Tässä ne on ryhmitelty tavalla, joka saattaa helpottaa niiden tarkastelua: 
##### Hotellia koskevat sarakkeet

* `Hotel_Name`, `Hotel_Address`, `lat` (leveysaste), `lng` (pituusaste)
  * Käyttämällä *lat* ja *lng* voit piirtää Pythonilla kartan, jossa hotellien sijainnit näkyvät (ehkä väritettyinä kielteisten ja myönteisten arvostelujen mukaan)
  * Hotel_Address ei vaikuta meille kovin hyödylliseltä, ja korvaamme sen luultavasti maalla, jotta tietoja olisi helpompi lajitella ja hakea

**Hotellin metaarvostelusarakkeet**

* `Average_Score`
  * Tietojoukon luojan mukaan tämä sarake sisältää hotellin *keskimääräisen pistemäärän, joka on laskettu viimeisimmän vuoden aikana annetun kommentin perusteella*. Pistemäärän laskeminen tällä tavalla vaikuttaa epätavalliselta, mutta tiedot on kerätty näin, joten voimme toistaiseksi hyväksyä ne sellaisinaan. 
  
  ✅ Pystytkö päättelemään tämän tietojoukon muiden sarakkeiden perusteella jonkin toisen tavan laskea keskimääräinen pistemäärä?

* `Total_Number_of_Reviews`
  * Hotellin saamien arvostelujen kokonaismäärä – ei ole selvää, (ilman koodin kirjoittamista) viitataanko tässä tietojoukon arvosteluihin.
* `Additional_Number_of_Scoring`
  * Tämä tarkoittaa, että arvostelupisteet on annettu, mutta arvostelija ei ole kirjoittanut myönteistä eikä kielteistä arvostelua

**Arvostelusarakkeet**

- `Reviewer_Score`
  - Numeerinen arvo, jossa on enintään yksi desimaali ja joka sijoittuu pienimmän ja suurimman arvon 2,5 ja 10 välille
  - Ei selitetä, miksi pienin mahdollinen pistemäärä on 2,5
- `Negative_Review`
  - Jos arvostelija ei ole kirjoittanut mitään, tässä kentässä lukee "**Ei kielteistä**"
  - Huomaa, että arvostelija saattaa kirjoittaa myönteisen arvostelun kielteisen arvostelun sarakkeeseen (esimerkiksi ”tässä hotellissa ei ole mitään huonoa”)
- `Review_Total_Negative_Word_Counts`
  - Suurempi kielteisten sanojen määrä merkitsee pienempää pistemäärää (tarkistamatta, kuinka kielteinen sävy on)
- `Positive_Review`
  - Jos arvostelija ei ole kirjoittanut mitään, tässä kentässä lukee "**Ei myönteistä**"
  - Huomaa, että arvostelija saattaa kirjoittaa kielteisen arvostelun myönteisen arvostelun sarakkeeseen (esimerkiksi ”tässä hotellissa ei ole mitään hyvää”)
- `Review_Total_Positive_Word_Counts`
  - Suurempi myönteisten sanojen määrä merkitsee suurempaa pistemäärää (tarkistamatta, kuinka myönteinen sävy on)
- `Review_Date` ja `days_since_review`
  - Arvosteluun voidaan soveltaa tuoreus- tai vanhenemismittaria (vanhemmat arvostelut eivät ehkä ole yhtä paikkansapitäviä kuin uudemmat, koska hotellin johto on saattanut vaihtua, tiloja on ehkä remontoitu tai sinne on lisätty uima-allas jne.)
- `Tags`
  - Nämä ovat lyhyitä kuvauksia, joilla arvostelija voi kertoa, millainen vieras hän oli (esimerkiksi yksin matkustava tai perheenjäsen), minkätyyppisessä huoneessa hän yöpyi, kuinka kauan hän viipyi ja miten arvostelu lähetettiin. 
  - Valitettavasti näiden tunnisteiden käyttö on ongelmallista. Katso alta osio, jossa käsitellään niiden hyödyllisyyttä.

**Arvostelijaa koskevat sarakkeet**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Tämä saattaa olla suositusmallissa huomioon otettava tekijä. Voisit esimerkiksi selvittää, antavatko satoja arvosteluja kirjoittaneet aktiivisemmat arvostelijat todennäköisemmin kielteisiä kuin myönteisiä arvosteluja. Yksittäisen arvostelun kirjoittajaa ei kuitenkaan tunnisteta yksilöllisellä koodilla, joten häntä ei voi yhdistää arvostelujoukkoon. Vähintään 100 arvostelua kirjoittaneita arvostelijoita on 30, mutta on vaikea nähdä, miten tästä olisi hyötyä suositusmallissa.
- `Reviewer_Nationality`
  - Jotkut saattavat ajatella, että tiettyjen kansallisuuksien edustajat antavat kansallisen taipumuksensa vuoksi todennäköisemmin myönteisiä tai kielteisiä arvosteluja. Ole varovainen, ettet rakenna tällaisia anekdootteihin perustuvia oletuksia malleihisi. Nämä ovat kansallisia (ja joskus myös rodullisia) stereotypioita, ja jokainen arvostelija oli yksilö, joka kirjoitti arvostelun oman kokemuksensa perusteella. Kokemukseen ovat saattaneet vaikuttaa monet tekijät, kuten aiemmat hotelliyöpymiset, matkan pituus ja henkilökohtainen temperamentti. On vaikea perustella ajatusta, että arvostelupisteet johtuivat arvostelijan kansallisuudesta.

##### Esimerkkejä

| Keskimääräinen pistemäärä | Arvostelujen kokonaismäärä | Arvostelijan pistemäärä | Kielteinen <br />arvostelu                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Myönteinen arvostelu                 | Tunnisteet                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Tämä ei tällä hetkellä ole hotelli vaan rakennustyömaa. Minua piinasi aamusta alkaen ja koko päivän ajan sietämätön rakennusmelu, kun yritin levätä pitkän matkan jälkeen ja työskennellä huoneessa. Ihmiset työskentelivät koko päivän, esimerkiksi käyttivät iskuvasaroita viereisissä huoneissa. Pyysin huoneenvaihtoa, mutta hiljaista huonetta ei ollut saatavilla. Tilannetta pahensi se, että minulta veloitettiin liikaa. Kirjauduin ulos illalla, koska minun piti lähteä hyvin aikaisella lennolla, ja sain asianmukaisen laskun. Päivää myöhemmin hotelli veloitti kortiltani uudelleen ilman suostumustani, ja summa ylitti varatun hinnan. Kamala paikka. Älä rankaise itseäsi varaamalla täältä. | Ei mitään. Kamala paikka. Pysy poissa. | Työmatka                                Pariskunta, standard-kahden hengen huone, yöpyi 2 yötä |

Kuten näet, tämä vieras ei viihtynyt hotellissa. Hotellin keskimääräinen pistemäärä on hyvä 7,8 ja arvosteluja on 1 945, mutta tämä arvostelija antoi sille 2,5 pistettä ja kirjoitti 115 sanaa siitä, miten kielteinen hänen kokemuksensa oli. Jos hän ei olisi kirjoittanut mitään Positive_Review -sarakkeeseen, voisit päätellä, ettei kokemuksessa ollut mitään myönteistä. Hän kirjoitti kuitenkin seitsemän sanaa varoitukseksi. Jos laskisimme vain sanat niiden merkityksen tai sävyn sijaan, voisimme saada vääristyneen kuvan arvostelijan tarkoituksesta. Outoa kyllä, pistemäärä 2,5 hämmentää: jos hotellissa yöpyminen oli niin kamalaa, miksi antaa sille lainkaan pisteitä? Kun tutkit tietojoukkoa tarkasti, huomaat, että pienin mahdollinen pistemäärä on 2,5 eikä 0. Suurin mahdollinen pistemäärä on 10.

##### Tunnisteet

Kuten yllä mainittiin, ensisilmäyksellä vaikuttaa järkevältä käyttää `Tags` tietojen luokitteluun. Valitettavasti tunnisteita ei ole standardoitu, joten tietyssä hotellissa vaihtoehtoina voivat olla *Yhden hengen huone*, *Kahden erillisen vuoteen huone*, ja *Kahden hengen huone*, mutta seuraavassa hotellissa vaihtoehdot ovat *Deluxe-yhden hengen huone*, *Classic Queen -huone*, ja *Executive King -huone*. Nämä saattavat tarkoittaa samoja asioita, mutta erilaisia vaihtoehtoja on niin paljon, että valittavana on joko:

1. yrittää muuttaa kaikki ilmaukset yhdeksi standardiksi, mikä on hyvin vaikeaa, koska kussakin tapauksessa ei ole selvää, miten muunnos pitäisi tehdä (esim. *Classic-yhden hengen huone* vastaa *yhden hengen huonetta* mutta *Superior Queen -huonetta, josta on näkymä sisäpihan puutarhaan tai kaupunkiin,* on paljon vaikeampi muuntaa)

1. Voimme käyttää NLP-lähestymistapaa ja mitata tiettyjen ilmausten, kuten *Yksin*, *Liikematkustaja*, tai *Perhe, jolla on pieniä lapsia,* esiintymistiheyttä kunkin hotellin kohdalla ja ottaa sen huomioon suosituksessa  

Tunnisteet muodostavat yleensä (mutta eivät aina) yhden kentän, joka sisältää pilkuilla erotellun 5–6 arvon luettelon. Arvot vastaavat seuraavia tietoja: *Matkan tyyppi*, *Vieraiden tyyppi*, *Huoneen tyyppi*, *Öiden määrä*, ja *Arvostelun lähettämiseen käytetyn laitteen tyyppi*. Koska jotkut arvostelijat eivät täytä kaikkia kenttiä (vaan saattavat jättää jonkin kentän tyhjäksi), arvot eivät aina ole samassa järjestyksessä.

Otetaan esimerkiksi *Seurueen tyyppi*. Tällä kentällä on 1 025 yksilöllistä arvoa `Tags` sarakkeessa, ja valitettavasti vain osa niistä viittaa seurueeseen (jotkin viittaavat esimerkiksi huonetyyppiin). Jos suodatat vain perheeseen viittaavat arvot, tuloksissa on paljon *Perhehuone* -tyyppisiä tuloksia. Jos sisällytät ilmauksen *kanssa*, eli lasket *Perhe, jolla on* sisältävät arvot, tulokset ovat parempia: yli 80 000:ssa 515 000 tuloksesta esiintyy ilmaus ”Perhe, jolla on pieniä lapsia” tai ”Perhe, jolla on vanhempia lapsia”.

Tämä tarkoittaa, ettei tunnistesarake ole meille täysin hyödytön, mutta sen hyödylliseksi tekeminen vaatii työtä.

##### Hotellin keskimääräinen pistemäärä

Tietojoukossa on useita erikoisuuksia tai ristiriitaisuuksia, joita en osaa selittää. Esittelen ne tässä, jotta tiedät niistä malleja rakentaessasi. Jos saat selville, mistä on kyse, kerro siitä keskusteluosiossa!!

Tietojoukossa on seuraavat keskimääräiseen pistemäärään ja arvostelujen määrään liittyvät sarakkeet: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Tämän tietojoukon eniten arvosteluja saanut yksittäinen hotelli on *Britannia International Hotel Canary Wharf* ja sillä on 4 789 arvostelua 515 000 arvostelusta. Jos kuitenkin tarkastelemme tämän hotellin `Total_Number_of_Reviews` arvoa, se on 9 086. Voit päätellä, että pisteitä on annettu huomattavasti enemmän kuin arvosteluja, joten ehkä meidän pitäisi lisätä mukaan `Additional_Number_of_Scoring` sarakkeen arvo. Se on 2 682, ja kun se lisätään lukuun 4 789, saadaan 7 471, joka jää silti 1 615:llä pienemmäksi kuin `Total_Number_of_Reviews`. 

Jos tarkastelet `Average_Score` sarakkeita, voit päätellä, että kyseessä on tietojoukon arvostelujen keskiarvo. Kagglessa annettu kuvaus on kuitenkin seuraava: "*Hotellin keskimääräinen pistemäärä, joka on laskettu viimeisimmän vuoden aikana annetun kommentin perusteella*". Tämä ei vaikuta kovin hyödylliseltä, mutta voimme laskea oman keskiarvon tietojoukon arvostelupisteiden perusteella. Kun käytämme esimerkkinä samaa hotellia, hotellin keskimääräiseksi pistemääräksi ilmoitetaan 7,1, mutta laskettu pistemäärä (arvostelijoiden antamien pisteiden keskiarvo *tässä* tietojoukossa) on 6,8. Se on lähellä ilmoitettua arvoa, mutta ei sama, ja voimme vain arvailla, että `Additional_Number_of_Scoring` arvostelut nostivat keskiarvon arvoon 7,1. Valitettavasti väitettä ei voi testata tai todistaa, joten sen käyttäminen tai siihen luottaminen on vaikeaa `Average_Score`, `Additional_Number_of_Scoring` ja `Total_Number_of_Reviews` kun ne perustuvat tietoihin, joita meillä ei ole, tai viittaavat tällaisiin tietoihin.

Tilannetta mutkistaa entisestään se, että toiseksi eniten arvosteluja saaneen hotellin laskettu keskiarvo on 8,12 ja tietojoukon `Average_Score` arvo on 8,1. Onko tämä oikea pistemäärä sattumaa vai poikkeaako ensimmäisen hotellin arvo muista? 

Voisi ajatella, että nämä hotellit ovat poikkeuksia ja että useimpien arvojen pitäisi täsmätä, (vaikka jotkin eivät jostain syystä täsmää) Seuraavaksi kirjoitamme lyhyen ohjelman, jolla tutkimme tietojoukon arvoja ja selvitämme, miten niitä tulisi käyttää (tai olla käyttämättä) näitä arvoja.

> 🚨 Varoituksen sana
>
> Kun työskentelet tämän tietojoukon parissa, kirjoitat koodia, joka laskee tekstistä jotakin ilman, että sinun tarvitsee itse lukea tai analysoida tekstiä. Tämä on NLP:n ydin: merkityksen tai tunnesävyn tulkitseminen ilman, että ihmisen tarvitsee tehdä sitä. On kuitenkin mahdollista, että luet joitakin kielteisiä arvosteluja. Kehotan sinua olemaan lukematta niitä, sillä sinun ei tarvitse. Osa niistä on hölmöjä tai aiheettomia kielteisiä hotelli arvosteluja, kuten ”Sää ei ollut kovin hyvä” – asia, johon hotelli tai oikeastaan kukaan ei voi vaikuttaa. Joissakin arvosteluissa on kuitenkin myös synkempi puolensa. Kielteiset arvostelut voivat toisinaan olla rasistisia, seksistisiä tai ikäsyrjiviä. Tämä on valitettavaa, mutta odotettavissa julkiselta verkkosivustolta kerätystä tietojoukosta. Jotkut arvostelijat kirjoittavat asioita, joita voisit pitää mauttomina, epämukavina tai järkyttävinä. On parempi antaa koodin mitata tunnesävy kuin lukea arvostelut itse ja pahoittaa mielesi. Tällaisia asioita kirjoittavia arvostelijoita on kuitenkin vähemmistö, vaikka heitä onkin olemassa. 

## Harjoitus – tietojen tutkiminen
### Lataa tiedot

Tietojen tarkastelu visuaalisesti riittää; kirjoitat nyt koodia ja saat vastauksia! Tässä osiossa käytetään pandas-kirjastoa. Ensimmäinen tehtäväsi on varmistaa, että pystyt lataamaan ja lukemaan CSV-tiedot. pandas-kirjastossa on nopea CSV-lataaja, ja tulos sijoitetaan DataFrameen, kuten aiemmilla oppitunneilla. Ladattavassa CSV-tiedostossa on yli puoli miljoonaa riviä mutta vain 17 saraketta. Pandas tarjoaa monia tehokkaita tapoja käsitellä DataFramea, kuten mahdollisuuden suorittaa toimintoja jokaiselle riville. 

Tästä eteenpäin oppitunnilla on koodiesimerkkejä, joitakin selityksiä koodista sekä keskustelua siitä, mitä tulokset tarkoittavat. Käytä mukana toimitettua tiedostoa _notebook.ipynb_ koodiasi varten.

Aloitetaan lataamalla käyttämäsi datatiedosto:

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

Kun tiedot on ladattu, voimme suorittaa niille toimintoja. Pidä tämä koodi ohjelmasi alussa seuraavaa osaa varten.

## Tutki tietoja

Tässä tapauksessa tiedot ovat jo *puhdistettuja*, eli ne ovat valmiita käsiteltäviksi, eikä niissä ole muunkielisiä merkkejä, jotka voisivat aiheuttaa ongelmia algoritmeille, jotka odottavat vain englanninkielisiä merkkejä. 

✅ Saatat joutua käsittelemään tietoja, jotka vaativat esikäsittelyä muotoilun vuoksi ennen NLP-tekniikoiden soveltamista, mutta tällä kertaa näin ei ole. Jos niin pitäisi tehdä, miten käsittelisit muita kuin englanninkielisiä merkkejä?

Varmista hetki, että voit tutkia tietoja koodilla niiden lataamisen jälkeen. On hyvin helppoa keskittyä `Negative_Review` ja `Positive_Review` sarakkeisiin. Ne sisältävät luonnollista tekstiä NLP-algoritmiesi käsiteltäväksi. Mutta odota! Ennen kuin siirryt NLP:hen ja tunnesävyyn, tarkista alla olevalla koodilla, vastaavatko tietojoukon arvot pandasilla laskemiasi arvoja.

## DataFramen toiminnot

Tämän oppitunnin ensimmäisenä tehtävänä on tarkistaa, pitävätkö seuraavat väittämät paikkansa. Kirjoita sitä varten koodia, joka tutkii DataFramea (muuttamatta sitä).

> Kuten monissa ohjelmointitehtävissä, tämänkin voi tehdä monella tavalla. Hyvä neuvo on valita yksinkertaisin ja helpoin tapa, etenkin jos koodi on silloin helpompi ymmärtää, kun palaat siihen myöhemmin. DataFrameille on kattava API, josta löytyy usein tehokas tapa tehdä haluamasi.

Käsittele seuraavia kysymyksiä koodaustehtävinä ja yritä vastata niihin katsomatta ratkaisua. 

1. Tulosta *muoto* juuri lataamastasi DataFramesta (muoto tarkoittaa rivien ja sarakkeiden määrää)
2. Laske arvostelijoiden kansallisuuksien esiintymistiheydet:
   1. Kuinka monta erillistä arvoa sarakkeessa on `Reviewer_Nationality` ja mitä ne ovat?
   2. Mikä arvostelijan kansallisuus on tietojoukossa yleisin (tulosta maa ja arvostelujen määrä)?
   3. Mitkä ovat seuraavaksi 10 yleisintä kansallisuutta ja niiden esiintymistiheydet?
3. Mikä hotelli sai eniten arvosteluja kunkin 10 yleisimmän arvostelijakansallisuuden joukossa?
4. Kuinka monta arvostelua kullakin hotellilla on (hotellin esiintymistiheys) tietojoukossa?
5. Vaikka tietojoukossa on `Average_Score` sarake kutakin hotellia varten, voit myös laskea keskimääräisen pistemäärän (laskemalla kunkin hotellin kaikkien arvostelijoiden antamien pisteiden keskiarvon tietojoukossa). Lisää DataFrameen uusi sarake, jonka otsikko on `Calc_Average_Score` ja joka sisältää lasketun keskiarvon. 
6. Onko joillakin hotelleilla sama (yhden desimaalin tarkkuudella pyöristettynä) `Average_Score` ja `Calc_Average_Score`?
   1. Kokeile kirjoittaa Python-funktio, joka ottaa Series-olion (rivin) argumentikseen ja vertaa arvoja sekä tulostaa viestin, jos arvot eivät ole samat. Käytä sitten `.apply()` metodia funktion suorittamiseen jokaisella rivillä.
7. Laske ja tulosta, kuinka monella rivillä sarakkeen `Negative_Review` arvot ovat ”No Negative” 
8. Laske ja tulosta, kuinka monella rivillä sarakkeen `Positive_Review` arvot ovat ”No Positive”
9. Laske ja tulosta, kuinka monella rivillä sarakkeen `Positive_Review` arvot ovat ”No Positive” **ja** `Negative_Review` arvot ovat ”No Negative”
### Koodivastaukset

1. Tulosta *muoto* juuri lataamastasi DataFramesta (muoto tarkoittaa rivien ja sarakkeiden määrää)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Laske arvostelijoiden kansallisuuksien esiintymistiheydet:

   1. Kuinka monta erillistä arvoa sarakkeessa on `Reviewer_Nationality` ja mitä ne ovat?
   2. Mikä arvostelijan kansallisuus on tietojoukossa yleisin (tulosta maa ja arvostelujen määrä)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. Mitkä ovat seuraavaksi 10 yleisintä kansallisuutta ja niiden esiintymistiheydet?

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. Mikä hotelli sai eniten arvosteluja kunkin 10 yleisimmän arvostelijakansallisuuden joukossa?

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. Kuinka monta arvostelua kullakin hotellilla on (hotellin esiintymistiheys) tietojoukossa?

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |           135           |         10          |
   |            Hotel Gallitzinberg             |           173           |          8          |
   
   Saatat huomata, että *tietojoukossa laskettu* tulos ei vastaa arvoa `Total_Number_of_Reviews`. Ei ole selvää, tarkoittiko tämä tietojoukon arvo hotellin arvostelujen kokonaismäärää, vaikka kaikkia niitä ei kerätty, vai perustuiko se johonkin muuhun laskentaan. `Total_Number_of_Reviews` ei käytetä mallissa tämän epäselvyyden vuoksi.

5. Vaikka tietojoukossa on `Average_Score` sarake kutakin hotellia varten, voit myös laskea keskimääräisen pistemäärän (laskemalla kunkin hotellin kaikkien arvostelijoiden antamien pisteiden keskiarvon tietojoukossa). Lisää DataFrameen uusi sarake, jonka otsikko on `Calc_Average_Score` ja joka sisältää lasketun keskiarvon. Tulosta sarakkeet `Hotel_Name`, `Average_Score`ja `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   Saatat myös pohtia `Average_Score` arvoa ja sitä, miksi se poikkeaa toisinaan lasketusta keskiarvosta. Koska emme tiedä, miksi jotkin arvot täsmäävät mutta toiset poikkeavat toisistaan, tässä tapauksessa on turvallisinta laskea keskiarvo itse käytettävissä olevien arvostelupisteiden perusteella. Erot ovat yleensä hyvin pieniä. Tässä ovat hotellit, joiden tietojoukon keskiarvon ja lasketun keskiarvon välinen poikkeama on suurin:

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   Koska vain yhdellä hotellilla pisteiden ero on yli 1, voimme luultavasti sivuuttaa eron ja käyttää laskettua keskiarvoa.

6. Laske ja tulosta, kuinka monella rivillä sarakkeen `Negative_Review` arvot ovat ”No Negative” 

7. Laske ja tulosta, kuinka monella rivillä sarakkeen `Positive_Review` arvot ovat ”No Positive”

8. Laske ja tulosta, kuinka monella rivillä sarakkeen `Positive_Review` arvot ovat ”No Positive” **ja** `Negative_Review` arvot ovat ”No Negative”

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## Toinen tapa

Voit laskea kohteet myös toisella tavalla ilman lambda-funktioita ja laskea rivit sum-funktiolla:

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   Olet ehkä huomannut, että 127 rivillä sarakkeissa on sekä ”No Negative” että ”No Positive” `Negative_Review` ja `Positive_Review` arvot. Tämä tarkoittaa, että arvostelija antoi hotellille numeerisen arvosanan mutta jätti kirjoittamatta sekä myönteisen että kielteisen arvostelun. Onneksi rivejä on vähän (127 yhteensä 515738 rivistä eli 0,02 %), joten tämä ei luultavasti vääristä malliamme tai tuloksiamme mihinkään suuntaan. Et ehkä kuitenkaan olisi odottanut arvostelutietojoukon sisältävän rivejä, joilla ei ole arvosteluja lainkaan, joten tällaiset rivit kannattaa etsiä tietoja tutkimalla.

Nyt kun olet tutkinut tietojoukon, suodatat seuraavalla oppitunnilla tiedot ja lisäät niihin tunnesävyn analysointia.

---
## 🚀 Haaste

Tämä oppitunti osoittaa, kuten aiemmilla oppitunneilla näimme, kuinka tärkeää on ymmärtää tietoja ja niiden erityispiirteitä ennen niiden käsittelyä. Erityisesti tekstipohjaisia tietoja on tarkasteltava huolellisesti. Tutki erilaisia paljon tekstiä sisältäviä tietojoukkoja ja selvitä, löydätkö niistä tekijöitä, jotka voivat aiheuttaa vinoumaa tai vääristää mallin tunnesävyä. 

## [Luentoa seuraava tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Kertaus ja itseopiskelu

Suorita [tämä NLP-oppimispolku](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) ja tutustu työkaluihin, joita voit kokeilla puhetta ja tekstiä runsaasti sisältäviä malleja rakentaessasi.

## Tehtävä 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->