# Konekäännös ja sentimenttianalyysi koneoppimisen avulla

Edellisillä oppitunneilla opit rakentamaan perusbotin käyttäen `TextBlob`, kirjastoa, joka hyödyntää taustalla koneoppimista NLP:n perustehtävien, kuten substantiivilausekkeiden poiminnan, suorittamiseen. Toinen tärkeä laskennallisen kielitieteen haaste on tarkka _kääntäminen_ lauseesta yhdestä puhutusta tai kirjoitetusta kielestä toiseen.

## [Ennakkokysely](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Kääntäminen on hyvin vaikea ongelma, ja sitä mutkistaa se, että kieliä on tuhansia ja niiden kielioppisäännöt voivat olla hyvin erilaisia. Yksi lähestymistapa on muuntaa yhden kielen, kuten englannin, muodolliset kielioppisäännöt kielestä riippumattomaksi rakenteeksi ja kääntää teksti sitten toiselle kielelle muuntamalla se takaisin. Tällöin toimitaan seuraavasti:

1. **Tunnistaminen**. Tunnista tai merkitse lähdekielen sanat substantiiveiksi, verbeiksi jne.
2. **Luo käännös**. Tuota kullekin sanalle suora käännös kohdekielen muodossa.

### Esimerkkilause: englannista iiriksi

Englanniksi lause _Olen onnellinen_ koostuu kolmesta sanasta tässä järjestyksessä:

- **subjekti** (minä)
- **verbi** (tunnen)
- **adjektiivi** (onnelliseksi)

Iirin kielessä saman lauseen kieliopillinen rakenne on kuitenkin hyvin erilainen – tunteet, kuten "*onnellinen*" tai "*surullinen*" ilmaistaan ikään kuin ne olisivat *päällä* sinulla.

Englanninkielinen ilmaus `I feel happy` on iiriksi `Tá athas orm`. Kirjaimellinen *kirjaimellinen* käännös olisi `Happy is upon me`.

Iirinkielinen puhuja sanoisi englanniksi `I feel happy`, ei `Happy is upon me`, koska hän ymmärtää lauseen merkityksen, vaikka sanat ja lauserakenne ovat erilaiset.

Iirinkielisen lauseen muodollinen sanajärjestys on:

- **verbi** (Tá eli on)
- **adjektiivi** (áthas eli onnellinen)
- **subjekti** (orm eli minulla)

## Kääntäminen

Yksinkertainen käännösohjelma voisi kääntää vain sanat ja sivuuttaa lauserakenteen.

✅ Jos olet oppinut aikuisena toisen (tai kolmannen tai useamman) kielen, olet ehkä aloittanut ajattelemalla äidinkielelläsi, kääntämällä ajatuksen päässäsi sana sanalta toiselle kielelle ja puhumalla sitten käännöksesi. Yksinkertaiset käännösohjelmat toimivat samalla tavalla. Tästä vaiheesta on tärkeää päästä eteenpäin, jotta saavuttaa sujuvan kielitaidon!

Yksinkertainen kääntäminen johtaa huonoihin (ja joskus hulvattomiin) virheellisiin käännöksiin: `I feel happy` kääntyy kirjaimellisesti muotoon `Mise bhraitheann athas` iiriksi. Se tarkoittaa (kirjaimellisesti) `me feel happy` eikä ole kelvollinen iirinkielinen lause. Vaikka englantia ja iiriä puhutaan kahdella lähekkäisellä saarella, ne ovat hyvin erilaisia kieliä, joiden kielioppirakenteet poikkeavat toisistaan.

> Voit katsoa videoita iirin kielellisistä perinteistä, esimerkiksi [tämän videon](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Koneoppimiseen perustuvat lähestymistavat

Tähän mennessä olet tutustunut luonnollisen kielen käsittelyn muodollisiin sääntöihin perustuvaan lähestymistapaan. Toisessa lähestymistavassa sanojen merkitys sivuutetaan ja _sen sijaan koneoppimisen avulla tunnistetaan malleja_. Tämä voi toimia kääntämisessä, jos käytettävissäsi on paljon tekstiä (eli *korpus*) tai tekstejä (*korpuksia*) sekä lähde- että kohdekielellä.

Tarkastellaan esimerkiksi *Ylpeyttä ja ennakkoluuloa*, Jane Austenin vuonna 1813 kirjoittamaa tunnettua englantilaista romaania. Jos tutkit kirjaa englanniksi ja sen ihmisen tekemää käännöstä *ranskaksi*, voit havaita, että toisen kielen ilmaukset on _idiomaattisesti_ käännetty toiseen kieleen. Kokeilet tätä kohta.

Jos esimerkiksi englanninkielinen ilmaus `I have no money` käännetään kirjaimellisesti ranskaksi, tuloksena voi olla `Je n'ai pas de monnaie`. ”Monnaie” on hankala ranskan kielen näennäisvastine, sillä ”money” ja ”monnaie” eivät tarkoita samaa. Ihmisen tekemä parempi käännös voisi olla `Je n'ai pas d'argent`, koska se välittää paremmin sen merkityksen, ettei sinulla ole rahaa (eikä vain ”pientä vaihtorahaa”, jota ”monnaie” tarkoittaa).

![monnaie](../../../../translated_images/fi/monnaie.606c5fa8369d5c3b.webp)

> Kuvan tekijä [Jen Looper](https://twitter.com/jenlooper)

Jos ML-mallin kouluttamiseen on käytettävissä riittävästi ihmisten tekemiä käännöksiä, se voi parantaa käännösten tarkkuutta tunnistamalla asiantuntevien kaksikielisten puhujien aiemmin kääntämistä teksteistä yleisiä malleja.

### Valinnainen harjoitus – konekääntäminen

`TextBlob.translate()` poistettiin TextBlobista versiossa 0.18.0. Alla olevissa paikallisissa sentimenttiharjoituksissa käytetään `TextBlob` eikä niissä tarvita käännöspalvelua. Jos haluat tutustua konekääntämiseen, voit halutessasi käyttää `GoogleTranslator` -kirjastosta `deep-translator` -kirjastosta.

Reaaliaikainen kääntäminen on valinnaista. Jos sinulla on internetyhteys ja Google Kääntäjä on käytettävissä, asenna kirjastot aktiiviseen Python-ympäristöösi:

```bash
python -m pip install deep-translator textblob
```

Kokeile teoksen kuuluisaa ensimmäistä lausetta **Ylpeydestä ja ennakkoluulosta**. Tämän esimerkin suorittaminen lähettää lauseen Googlen ulkoiseen käännöspalveluun, joten käytä vain tätä julkaistua Jane Austenin tekstiä – älä koskaan henkilökohtaisia, yksityisiä tai arkaluonteisia tekstejä:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Kääntäjä voi tuottaa esimerkiksi tällaisen käännöksen: ”C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!”. Tämä on havainnollistava esimerkki, ei nykyisen suorituksesi tulos; tarkka tulos voi muuttua palvelun päivittyessä.

Vertaa sitä V. Leconten ja Ch. Pressoirin vuonna 1932 tekemään ranskannokseen:

”C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.”

Vuoden 1932 versio sisältää alkuperäistä lausetta enemmän yksityiskohtia. Pohdi esimerkkien avulla, miten käännösvalinnat voivat vaikuttaa merkitykseen ja asiayhteyteen. Kone- tai ihmiskäännös ei ole aina parempi.

> Mistä tässä on kyse? Taustalla `GoogleTranslator` käyttää Google Kääntäjää, kehittynyttä tekoälyä, joka pystyy jäsentämään miljoonia ilmauksia ja ennustamaan kuhunkin tehtävään parhaiten sopivat merkkijonot. Tämä esimerkki vaatii internetyhteyden mutta ei API-avainta. Teksti lähetetään ulkoiseen palveluun, joten älä käytä arkaluonteisia tai yksityisiä tekstejä. Palvelun saatavuus ja käyttörajoitukset voivat vaikuttaa harjoituksen suorittamiseen.

Jos et pääse käyttämään Google Kääntäjää tai se ei ole käytettävissä tai sen käyttöä on rajoitettu, ohita reaaliaikainen esimerkki ja käytä kahta yllä olevaa esimerkkiä. Sinun ei tarvitse osata ranskaa tai asentaa kirjastoa: englanninkielisen lauseen mukaan varakkaan, naimattoman miehen odotetaan haluavan vaimon. Vuoden 1932 tekstissä kuvaillaan lisäksi naapureita, jotka pitävät häntä mahdollisena aviomiehenä tyttärilleen. Tämä asiayhteys auttaa pohtimaan merkitystä, mutta pelkkä pituus ei kerro tarkkuudesta tai sävystä. Pohdi sitten seuraavia kysymyksiä:

- Mitkä englanninkielisen lauseen ajatukset esiintyvät kummassakin esimerkissä? Mikä lisäajatus on vuoden 1932 tekstissä?
- Miten tämä lisätty asiayhteys vaikuttaa merkitykseen ja tarkkuuteen?
- Mitä huomaat tekstin pituudesta ja sanamuodoista? Mitkä arviot tarkasta merkityksestä tai sävystä edellyttäisivät ranskan osaamista?
- Tekeekö yksityiskohtien lisääminen käännöksestä automaattisesti paremman? Miksi tai miksi ei?

✅ Jos reaaliaikainen kääntäminen on käytettävissä, kokeile vielä muutamaa lausetta. Vertaa tuloksia annettuihin esimerkkeihin ja keskustele siitä, milloin erilaiset käännösvalinnat voisivat olla hyödyllisiä.

## Sentimenttianalyysi

Toinen alue, jolla koneoppiminen voi toimia erittäin hyvin, on sentimenttianalyysi. Sentimentin koneoppimiseen perustumattomassa analyysissä tunnistetaan ”positiivisia” ja ”negatiivisia” sanoja ja ilmauksia. Kun saadaan uusi teksti, lasketaan positiivisten, negatiivisten ja neutraalien sanojen kokonaisarvo, jotta voidaan määrittää tekstin yleinen sentimentti. 

Tämä lähestymistapa on helppo huijata, kuten olet ehkä nähnyt Marvin-tehtävässä – lause `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` ilmaisee sarkastista ja negatiivista sentimenttiä, mutta yksinkertainen algoritmi tunnistaa sanat ”hienoa”, ”ihanaa” ja ”iloinen” positiivisiksi ja sanat ”tuhlausta”, ”kadotin” ja ”pimeää” negatiivisiksi. Nämä ristiriitaiset sanat vaikuttavat kokonaisarvioon sentimentistä.

✅ Pysähdy hetkeksi miettimään, miten ihmiset ilmaisevat sarkasmia. Äänenpainolla on suuri merkitys. Kokeile sanoa eri tavoin ilmaus ”No, olipa se elokuva mahtava” ja huomaa, miten äänesi välittää merkityksen.

### Koneoppimiseen perustuvat lähestymistavat

Koneoppimiseen perustuvassa lähestymistavassa kerättäisiin käsin negatiivisia ja positiivisia tekstikokonaisuuksia – twiittejä, elokuva-arvosteluja tai mitä tahansa tekstejä, joille ihminen on antanut arvosanan *ja* kirjoitetun mielipiteen. Mielipiteisiin ja arvosanoihin voidaan sitten soveltaa NLP-tekniikoita, jolloin esiin nousee malleja (esimerkiksi: positiivisissa elokuva-arvosteluissa esiintyy ilmaus ”Oscar-ehdokkuuden arvoinen” useammin kuin negatiivisissa, ja positiivisissa ravintola-arvosteluissa käytetään sanaa ”gourmet” paljon useammin kuin sanaa ”ällöttävä”).

> ⚖️ **Esimerkki**: Jos työskentelisit poliitikon toimistossa ja käsiteltävänä olisi uusi laki, ihmiset saattaisivat lähettää toimistoon sähköposteja, joissa he joko kannattavat lakia tai vastustavat sitä. Oletetaan, että tehtäväksesi annetaan sähköpostien lukeminen ja jakaminen kahteen pinoon: *puolesta* ja *vastaan*. Jos sähköposteja olisi paljon, niiden kaikkien lukeminen voisi tuntua ylivoimaiselta. Eikö olisikin kätevää, jos botti voisi lukea ne kaikki puolestasi, ymmärtää ne ja kertoa, kumpaan pinoon kukin sähköposti kuuluisi? 
> 
> Yksi tapa tehdä tämä on käyttää koneoppimista. Malli koulutettaisiin osalla *vastaan* olevista sähköposteista ja osalla *puolesta* olevista sähköposteista. Malli oppisi yhdistämään ilmauksia ja sanoja vastustamiseen ja kannattamiseen, *mutta se ei ymmärtäisi sisältöä*, vaan ainoastaan sen, että tietyt sanat ja mallit esiintyvät todennäköisemmin *vastustavassa* tai *kannattavassa* sähköpostissa. Voisit testata sitä sähköposteilla, joita et käyttänyt mallin kouluttamiseen, ja katsoa, päätyykö se samaan johtopäätökseen kuin sinä. Kun olisit tyytyväinen mallin tarkkuuteen, voisit käsitellä tulevia sähköposteja lukematta niitä kaikkia itse.

✅ Kuulostaako tämä prosessi samankaltaiselta kuin aiemmilla oppitunneilla käyttämäsi prosessit?

## Harjoitus – sentimenttilauseet

Sentimentti mitataan *polaarisuudella* välillä -1–1. Arvo -1 tarkoittaa erittäin negatiivista sentimenttiä ja arvo 1 erittäin positiivista sentimenttiä. Objektiivisuutta mitataan myös välillä 0–1 (0) ja subjektiivisuutta (1).

Tutki uudelleen Jane Austenin teosta *Ylpeys ja ennakkoluulo*. Teksti on saatavilla täällä: [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Alla oleva esimerkkiohjelma analysoi kirjan ensimmäisen ja viimeisen lauseen sentimentin ja näyttää niiden sentimentin polaarisuuden ja subjektiivisuuden/sekä objektiivisuusarvon.

Tämä harjoitus suoritetaan paikallisesti TextBlobilla, joka sisältyy [kurssin vaatimuksiin](../../../../requirements.txt). Jos teet vain tämän harjoituksen, asenna se `python -m pip install textblob` aktiiviseen ympäristöösi. Sinun ei tarvitse ladata kirjaa eikä `deep-translator` arvioida näitä kahta lausetta.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Lue `polarity` - ja `subjectivity` arvot, jotka tulostetaan kunkin lauseen viereen. Kumman lauseen TextBlob arvioi positiivisemmaksi? Vertaa sen arviota omaan tulkintaasi sanoista *hyvä onni* ja *lämpimin kiitollisuus*.

## Haaste – tarkista sentimentin polaarisuus

Tehtäväsi on selvittää sentimentin polaarisuuden avulla, onko teoksessa *Ylpeys ja ennakkoluulo* enemmän täysin positiivisia lauseita kuin täysin negatiivisia. Tässä tehtävässä voit olettaa, että polaarisuusarvo 1 tai -1 tarkoittaa vastaavasti täysin positiivista tai negatiivista sentimenttiä.

**Vaiheet:**

1. Valitse **Plain Text UTF-8** -muoto [Project Gutenbergin kirjasivulta](https://www.gutenberg.org/ebooks/1342). Tallenna tiedosto nimellä `pride.txt` sen muistikirjan viereen, jossa suoritat koodin. Poista alun ja lopun metatiedot niin, että jäljelle jää vain kirjan teksti. Tätä koko kirjaa käsittelevää harjoitusta varten TextBlob tarvitsee myös NLTK:n englanninkielisen lausejäsentimen: suorita `python -m nltk.downloader punkt_tab` kerran aktiivisessa ympäristössäsi.
2. Avaa tiedosto Pythonissa ja poimi sen sisältö merkkijonoksi
3. Luo TextBlob-olio kirjan merkkijonosta
4. Analysoi kirjan jokainen lause silmukassa
   1. Jos polaarisuus on 1 tai -1, tallenna lause positiivisten tai negatiivisten viestien taulukkoon tai luetteloon
5. Tulosta lopuksi kaikki positiiviset ja negatiiviset lauseet (erikseen) sekä kummankin ryhmän lukumäärä.

Tässä on esimerkki [ratkaisusta](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Osaamisen tarkistus

1. Sentimentti perustuu lauseessa käytettyihin sanoihin, mutta *ymmärtääkö* koodi sanat?
2. Onko sentimentin polaarisuus mielestäsi tarkka? Toisin sanoen, *oletko samaa mieltä* arvioista?
   1. Oletko erityisesti samaa vai eri mieltä näiden lauseiden täysin **positiivisen** polaarisuuden kanssa?
      * ”Onpa teillä erinomainen isä, tytöt!”, hän sanoi, kun ovi oli suljettu.
      * ”Olette siis saanut päätökseen arvionne herra Darcysta, oletan”, sanoi neiti Bingley. ”Ja kertokaahan, mikä on tulos?” ”Olen täysin vakuuttunut siitä, ettei herra Darcyssa ole mitään vikaa.
      * Kuinka ihmeellisesti tällaisia asioita tapahtuukaan!
      * Inhoan maailmassa eniten juuri tuollaisia asioita.
      * Charlotte on nähdäkseni erinomainen taloudenhoitaja.
      * ”Tämä on todella ihastuttavaa.!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Seuraaville kolmelle lauseelle annettiin ehdottoman myönteinen sentimenttiarvio, mutta tarkemmin luettuina ne eivät ole myönteisiä lauseita. Miksi sentimenttianalyysi luokitteli ne myönteisiksi?
      * Olisin onnellinen, kunhan hänen vierailunsa Netherfieldissä päättyisi!” “Kunpa voisin sanoa jotakin lohduttaakseni sinua”, vastasi Elizabeth; “mutta se ei ole lainkaan vallassani.
      * Kunpa vain näkisin sinut onnellisena!
      * Rakas Lizzy, ahdinkomme on hyvin suuri.
   3. Oletko samaa vai eri mieltä seuraavien lauseiden ehdottoman **negatiivisesta** polariteetista?
      - Kaikki pitävät hänen ylpeyttään vastenmielisenä.
      - “Haluaisin tietää, miten hän käyttäytyy tuntemattomien seurassa.” “Saat kuulla sen sitten – mutta valmistaudu johonkin todella kauheaan.
      - Elizabethista tauko tuntui kauhealta.
      - Se olisi kauheaa!

✅ Jokainen Jane Austenin ihailija tietää, että hän käyttää usein kirjojaan kritisoidakseen Englannin regenssiajan yhteiskunnan naurettavampia piirteitä. Elizabeth Bennett, teoksen päähenkilö *Ylpeys ja ennakkoluulo*, on tarkkanäköinen yhteiskunnan havainnoija (kirjailijan tavoin) ja hänen kielensä on usein hyvin vivahteikasta. Jopa herra Darcy (tarinan rakkauden kohde) huomaa Elizabethin leikkisän ja kiusoittelevan kielenkäytön: ”Olen tuntenut sinut riittävän kauan tietääkseni, että nautit suuresti siitä, että toisinaan esität mielipiteitä, jotka eivät todellisuudessa ole omiasi.”

---

## 🚀Haaste

Pystytkö tekemään Marvinista vielä paremman poimimalla käyttäjän syötteestä muita piirteitä?

## [Luennon jälkeinen tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Kertaus ja itseopiskelu

Tekstistä voi arvioida sentimenttiä monin tavoin. Mieti, millaisissa yrityssovelluksissa tätä tekniikkaa voitaisiin käyttää ja miten ne voisivat mennä pieleen. Palaa teoksen *Ylpeys ja ennakkoluulo* yllä oleviin esimerkkeihin: mitä kontekstia tai vivahteita sanapohjainen pistemäärä ei tavoita?

## Tehtävä 

[Runollinen vapaus](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->