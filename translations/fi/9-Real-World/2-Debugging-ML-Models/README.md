# Jälkikirjoitus: mallien virheiden selvittäminen koneoppimisessa vastuullisen tekoälyn hallintapaneelin komponenttien avulla
 

## [Ennakkotietovisa](https://ff-quizzes.netlify.app/en/ml/)
 
## Johdanto

Koneoppiminen vaikuttaa jokapäiväiseen elämäämme. Tekoälyä hyödynnetään yhä useammin joissakin tärkeimmistä järjestelmistä, jotka vaikuttavat meihin yksilöinä ja yhteiskuntaan kokonaisuutena terveydenhuollosta ja rahoituksesta koulutukseen ja työllisyyteen. Järjestelmät ja mallit osallistuvat esimerkiksi päivittäiseen päätöksentekoon, kuten terveydenhuollon diagnooseihin tai petosten havaitsemiseen. Tekoälyn kehitys ja sen nopeutunut käyttöönotto kohtaavat tämän seurauksena muuttuvia yhteiskunnallisia odotuksia ja kasvavaa sääntelyä. Näemme jatkuvasti tilanteita, joissa tekoälyjärjestelmät eivät vastaa odotuksia, aiheuttavat uusia haasteita ja saavat hallitukset ryhtymään sääntelemään tekoälyratkaisuja. Siksi on tärkeää analysoida näitä malleja, jotta niiden tulokset ovat kaikille oikeudenmukaisia, luotettavia, osallistavia, läpinäkyviä ja vastuullisia.

Tällä kurssilla tutustumme käytännön työkaluihin, joiden avulla voidaan arvioida, liittyykö malliin vastuullisen tekoälyn ongelmia. Perinteiset koneoppimismallien virheiden selvittämisen menetelmät perustuvat usein määrällisiin laskelmiin, kuten kokonais­tarkkuuteen tai keskimääräiseen häviöön. Mieti, mitä voi tapahtua, jos mallien rakentamiseen käytetyistä tiedoista puuttuu tiettyjä väestöryhmiä, kuten rotuun, sukupuoleen, poliittisiin näkemyksiin tai uskontoon liittyviä ryhmiä, tai jos jotkin ryhmät ovat niissä suhteettoman suuressa osuudessa. Entä jos mallin tulkitaan suosivan jotakin väestöryhmää? Tämä voi johtaa näiden arkaluonteisten ominaisuusryhmien ali- tai yliedustukseen ja siten mallin oikeudenmukaisuuteen, osallistavuuteen tai luotettavuuteen liittyviin ongelmiin. Lisäksi koneoppimismalleja pidetään mustina laatikoina, minkä vuoksi on vaikea ymmärtää ja selittää, mikä vaikuttaa mallin ennusteeseen. Nämä kaikki ovat haasteita, joita datatieteilijät ja tekoälyn kehittäjät kohtaavat, kun heillä ei ole käytössään riittäviä työkaluja mallin oikeudenmukaisuuden tai luotettavuuden virheiden selvittämiseen ja arviointiin.

Tällä oppitunnilla opit selvittämään mallien virheitä seuraavien avulla:

-	**Virheanalyysi**: tunnistaa, missä kohtaa datan jakaumaa mallin virheprosentti on suuri.
-	**Mallin yleiskatsaus**: tehdä vertailevaa analyysia eri dataosajoukkojen välillä, jotta mallin suorituskykymittareissa ilmenevät erot voidaan havaita.
-	**Data-analyysi**: selvittää, missä data saattaa olla yli- tai aliedustettua niin, että malli suosii jotakin väestöryhmää toisen kustannuksella.
-	**Ominaisuuksien tärkeys**: ymmärtää, mitkä ominaisuudet vaikuttavat mallin ennusteisiin yleisellä tai paikallisella tasolla.

## Edellytykset

Suorita ensin kertauksena [Vastuullisen tekoälyn työkalut kehittäjille](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF-kuva vastuullisen tekoälyn työkaluista](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Virheanalyysi

Tarkkuuden mittaamiseen käytettävät perinteiset mallin suorituskykymittarit ovat enimmäkseen oikeiden ja virheellisten ennusteiden määrään perustuvia laskelmia. Mallin 89 prosentin tarkkuutta ja 0,001:n häviötä voidaan esimerkiksi pitää hyvänä suorituskykynä. Virheet eivät useinkaan jakaudu tasaisesti taustalla olevaan aineistoon. Mallin tarkkuus voi olla 89 prosenttia, mutta aineistosta saattaa löytyä eri alueita, joilla malli epäonnistuu 42 prosentissa tapauksista. Tällaisten virhekuvioiden seuraukset tietyissä dataryhmissä voivat aiheuttaa oikeudenmukaisuuteen tai luotettavuuteen liittyviä ongelmia. On tärkeää ymmärtää, missä malli toimii hyvin ja missä ei. Mallin runsaasti epätarkkuuksia sisältävät data-alueet voivat osoittautua tärkeäksi väestöryhmäksi.  

![Analysoi mallin virheitä ja selvitä niiden syitä](../../../../translated_images/fi/ea-error-distribution.117452e1177c1dd8.webp)

RAI-hallintapaneelin Virheanalyysi-komponentti havainnollistaa puunäkymässä, miten mallin virheet jakautuvat eri osajoukkoihin. Tämä auttaa tunnistamaan aineiston ominaisuuksia tai alueita, joilla virheprosentti on suuri. Kun näet, mistä suurin osa mallin epätarkkuuksista johtuu, voit alkaa selvittää niiden perimmäistä syytä. Voit myös muodostaa dataosajoukkoja analysoitavaksi. Nämä dataosajoukot auttavat virheiden selvittämisessä ja sen tutkimisessa, miksi malli toimii hyvin yhdessä osajoukossa mutta tekee virheitä toisessa.   

![Virheanalyysi](../../../../translated_images/fi/ea-error-cohort.6886209ea5d438c4.webp)

Puunäkymän visuaaliset merkit auttavat paikantamaan ongelmakohdat nopeammin. Esimerkiksi mitä tummemman punainen puusolmu on, sitä suurempi sen virheprosentti on.  

Lämpökartta on toinen visualisointitoiminto, jonka avulla käyttäjät voivat tutkia virheprosenttia yhden tai kahden ominaisuuden perusteella ja löytää mallin virheitä selittäviä tekijöitä koko aineistosta tai sen osajoukoista.

![Virheanalyysin lämpökartta](../../../../translated_images/fi/ea-heatmap.8d27185e28cee383.webp)

Käytä virheanalyysia, kun haluat:

* ymmärtää perusteellisesti, miten mallin virheet jakautuvat aineistossa sekä useiden syöte- ja ominaisuusulottuvuuksien mukaan.
* eritellä koontitason suorituskykymittareita, jotta virheellisiä dataosajoukkoja voidaan havaita automaattisesti ja kohdistaa korjaustoimet niihin.

## Mallin yleiskatsaus

Koneoppimismallin suorituskyvyn arvioiminen edellyttää kokonaisvaltaista käsitystä sen toiminnasta. Tämä onnistuu tarkastelemalla useita mittareita, kuten virheprosenttia, tarkkuutta, herkkyyttä, täsmällisyyttä tai MAE-arvoa (keskimääräinen absoluuttinen virhe) suorituskykymittareiden välisten erojen löytämiseksi. Yksi mittari voi näyttää erinomaiselta, mutta epätarkkuudet saattavat paljastua toisesta mittarista. Lisäksi koko aineiston tai sen osajoukkojen mittareiden vertailu auttaa selvittämään, missä malli toimii hyvin ja missä ei. Tämä on erityisen tärkeää tarkasteltaessa mallin suorituskykyä arkaluonteisten ja ei-arkaluonteisten ominaisuuksien suhteen (esim. potilaan rotu, sukupuoli tai ikä) mahdollisen epäoikeudenmukaisuuden havaitsemiseksi. Jos esimerkiksi huomataan, että malli tekee enemmän virheitä osajoukossa, johon liittyy arkaluonteisia ominaisuuksia, se voi paljastaa mallin mahdollisen epäoikeudenmukaisuuden.

RAI-hallintapaneelin Mallin yleiskatsaus -komponentti auttaa analysoimaan osajoukon dataesityksen suorituskykymittareita ja antaa käyttäjille mahdollisuuden vertailla mallin toimintaa eri osajoukoissa.

![Aineiston osajoukot – mallin yleiskatsaus RAI-hallintapaneelissa](../../../../translated_images/fi/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Komponentin ominaisuuspohjaisen analyysin avulla käyttäjät voivat rajata tietyn ominaisuuden data-alaryhmiä ja tunnistaa poikkeamia tarkasti. Hallintapaneelin sisäänrakennettu älykkyys esimerkiksi muodostaa automaattisesti osajoukkoja käyttäjän valitseman ominaisuuden perusteella (esim. *"time_in_hospital < 3"* tai *"time_in_hospital >= 7"*). Näin käyttäjä voi erottaa tietyn ominaisuuden suuremmasta dataryhmästä ja tarkistaa, vaikuttaako se merkittävästi mallin virheellisiin tuloksiin.

![Ominaisuuksien osajoukot – mallin yleiskatsaus RAI-hallintapaneelissa](../../../../translated_images/fi/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Mallin yleiskatsaus -komponentti tukee kahdenlaisia eromittareita:

**Mallin suorituskyvyn erot**: Näillä mittareilla lasketaan ero (erotus) valitun suorituskykymittarin arvoissa dataosajoukkojen välillä. Tässä on muutamia esimerkkejä:

* Tarkkuuden ero
* Virheprosentin ero
* Täsmällisyyden ero
* Herkkyyden ero
* Keskimääräisen absoluuttisen virheen ero (MAE)

**Valintaosuuden ero**: Tämä mittari ilmaisee valintaosuuden eron (myönteisen ennusteen) osalta osajoukkojen välillä. Esimerkki tästä on lainan hyväksymisasteiden välinen ero. Valintaosuus tarkoittaa osuutta kunkin luokan datapisteistä, jotka luokitellaan arvoon 1 (binääriluokittelussa) tai ennustearvojen jakaumaa (regressiossa).

## Data-analyysi

> ”Jos dataa kidutetaan tarpeeksi kauan, se tunnustaa mitä tahansa” – Ronald Coase

Väite kuulostaa äärimmäiseltä, mutta dataa voidaan todella manipuloida tukemaan mitä tahansa johtopäätöstä. Tällaista manipulointia voi toisinaan tapahtua tahattomasti. Meillä kaikilla on ennakkoluuloja, ja usein on vaikea huomata tietoisesti, milloin tuomme niitä dataan. Oikeudenmukaisuuden takaaminen tekoälyssä ja koneoppimisessa on edelleen monimutkainen haaste. 

Data on perinteisten mallin suorituskykymittareiden suuri katvealue. Tarkkuus voi olla suuri, mutta se ei aina kuvasta aineistossa mahdollisesti olevaa taustalla vaikuttavaa vinoumaa. Jos esimerkiksi yrityksen työntekijäaineistossa 27 prosenttia johtotehtävissä olevista on naisia ja 73 prosenttia miehiä, tämän datan pohjalta koulutettu työpaikkailmoituksia kohdentava tekoälymalli saattaa suunnata ylimmän tason työpaikkailmoitukset pääasiassa miesyleisölle. Tämä datan epätasapaino vinoutti mallin ennusteita suosimaan yhtä sukupuolta. Kyseessä on oikeudenmukaisuusongelma: tekoälymallissa on sukupuolivinouma.  

RAI-hallintapaneelin Data-analyysi-komponentti auttaa tunnistamaan aineiston yli- ja aliedustusta. Se auttaa käyttäjiä selvittämään dataepätasapainon tai jonkin dataryhmän puuttuvan edustuksen aiheuttamien virheiden ja oikeudenmukaisuusongelmien perimmäisiä syitä. Käyttäjät voivat visualisoida aineistoja ennustettujen ja todellisten tulosten, virheryhmien ja tiettyjen ominaisuuksien perusteella. Aliedustetun dataryhmän havaitseminen voi joskus myös paljastaa, ettei malli opi kunnolla, mikä selittää suurta epätarkkuuksien määrää. Datavinoumaa sisältävä malli ei ole pelkästään oikeudenmukaisuusongelma, vaan se osoittaa myös, ettei malli ole osallistava tai luotettava.

![Data-analyysin komponentti RAI-hallintapaneelissa](../../../../translated_images/fi/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Käytä data-analyysia, kun haluat:

* tutkia aineiston tilastoja valitsemalla erilaisia suodattimia, joilla voit jakaa dataa eri ulottuvuuksiin (eli osajoukkoihin).
* ymmärtää aineiston jakauman eri osajoukkojen ja ominaisuusryhmien välillä.
* selvittää, johtuvatko oikeudenmukaisuuteen, virheanalyysiin ja kausaliteettiin liittyvät havaintosi (hallintapaneelin muista komponenteista saaduista) aineiston jakaumasta.
* päättää, miltä alueilta kannattaa kerätä lisää dataa sellaisten virheiden vähentämiseksi, joiden syynä ovat edustavuusongelmat, luokkamerkintöjen kohina, ominaisuuskohina, luokkamerkintöjen vinouma ja vastaavat tekijät.

## Mallin tulkittavuus

Koneoppimismallit ovat usein mustia laatikoita. Sen ymmärtäminen, mitkä keskeiset dataominaisuudet vaikuttavat mallin ennusteeseen, voi olla haastavaa. On tärkeää kertoa läpinäkyvästi, miksi malli tekee tietyn ennusteen. Jos tekoälyjärjestelmä esimerkiksi ennustaa, että diabetesta sairastava potilas on vaarassa joutua uudelleen sairaalaan alle 30 päivän kuluessa, sen pitäisi pystyä esittämään ennustetta tukevat tiedot. Näitä tietoja osoittavat mittarit tuovat läpinäkyvyyttä ja auttavat kliinikoita tai sairaaloita tekemään perusteltuja päätöksiä. Lisäksi kyky selittää, miksi malli teki ennusteen yksittäisestä potilaasta, lisää vastuullisuutta terveydenhuollon sääntelyvaatimusten noudattamisessa. Kun käytät koneoppimismalleja ihmisten elämään vaikuttavilla tavoilla, on olennaista ymmärtää ja selittää, mikä vaikuttaa mallin toimintaan. Mallien selitettävyys ja tulkittavuus auttavat vastaamaan esimerkiksi seuraaviin kysymyksiin:

* Mallin virheiden selvittäminen: Miksi mallini teki tämän virheen? Miten voin parantaa malliani?
* Ihmisen ja tekoälyn yhteistyö: Miten voin ymmärtää mallin päätöksiä ja luottaa niihin?
* Sääntelyn noudattaminen: Täyttääkö mallini lakisääteiset vaatimukset?

RAI-hallintapaneelin Ominaisuuksien tärkeys -komponentti auttaa selvittämään mallin virheitä ja ymmärtämään kattavasti, miten malli tekee ennusteita. Se on myös hyödyllinen työkalu koneoppimisen ammattilaisille ja päätöksentekijöille, jotka haluavat selittää ja osoittaa, mitkä ominaisuudet vaikuttavat mallin toimintaan sääntelyvaatimusten noudattamisen kannalta. Käyttäjät voivat seuraavaksi tarkastella sekä yleisiä että paikallisia selityksiä ja varmistaa, mitkä ominaisuudet vaikuttavat mallin ennusteeseen. Yleiset selitykset luettelevat tärkeimmät ominaisuudet, jotka vaikuttivat mallin ennusteisiin kokonaisuutena. Paikalliset selitykset näyttävät, mitkä ominaisuudet johtivat mallin ennusteeseen yksittäisessä tapauksessa. Paikallisten selitysten arvioinnista on hyötyä myös yksittäisen tapauksen virheiden selvittämisessä tai auditoinnissa, sillä se auttaa ymmärtämään ja tulkitsemaan paremmin, miksi malli teki oikean tai virheellisen ennusteen. 

![Ominaisuuksien tärkeys -komponentti RAI-hallintapaneelissa](../../../../translated_images/fi/9-feature-importance.cd3193b4bba3fd4b.webp)

* Yleiset selitykset: Mitkä ominaisuudet esimerkiksi vaikuttavat diabetesta sairastavien sairaalaan takaisin joutumista ennustavan mallin yleiseen toimintaan?
* Paikalliset selitykset: Miksi esimerkiksi yli 60-vuotiaan, aiemmin sairaalassa olleen diabetesta sairastavan potilaan ennustettiin joutuvan tai olevan joutumatta takaisin sairaalaan 30 päivän kuluessa?

Mallin suorituskykyä eri osajoukoissa tutkittaessa Ominaisuuksien tärkeys näyttää, kuinka paljon ominaisuus vaikuttaa kussakin osajoukossa. Se auttaa havaitsemaan poikkeamia, kun vertaillaan ominaisuuden vaikutusta mallin virheellisiin ennusteisiin. Ominaisuuksien tärkeys -komponentti voi näyttää, mitkä ominaisuuden arvot vaikuttivat mallin tulokseen myönteisesti tai kielteisesti. Jos malli esimerkiksi teki virheellisen ennusteen, komponentin avulla voit porautua tarkemmin ja selvittää, mitkä ominaisuudet tai niiden arvot johtivat ennusteeseen. Tällainen yksityiskohtaisuus auttaa virheiden selvittämisessä ja lisää myös läpinäkyvyyttä ja vastuullisuutta auditoinneissa. Komponentti voi lopuksi auttaa tunnistamaan oikeudenmukaisuusongelmia. Jos arkaluonteinen ominaisuus, kuten etninen tausta tai sukupuoli, vaikuttaa huomattavasti mallin ennusteeseen, kyseessä voi olla merkki mallin rotuun tai sukupuoleen liittyvästä vinoumasta.

![Ominaisuuksien tärkeys](../../../../translated_images/fi/9-features-influence.3ead3d3f68a84029.webp)

Käytä tulkittavuutta, kun haluat:

* arvioida, kuinka luotettavia tekoälyjärjestelmäsi ennusteet ovat, ymmärtämällä, mitkä ominaisuudet ovat ennusteiden kannalta tärkeimpiä.
* lähestyä mallin virheiden selvittämistä tutustumalla ensin malliin ja tunnistamalla, käyttääkö se järkeviä ominaisuuksia vai ainoastaan virheellisiä korrelaatioita.
* havaita mahdollisia epäoikeudenmukaisuuden lähteitä selvittämällä, perustaako malli ennusteensa arkaluonteisiin ominaisuuksiin tai ominaisuuksiin, jotka korreloivat vahvasti niiden kanssa.
* rakentaa käyttäjien luottamusta mallin päätöksiin luomalla paikallisia selityksiä, jotka havainnollistavat niiden tuloksia.
* suorittaa tekoälyjärjestelmän sääntelyauditoinnin mallien kelpoisuuden tarkistamiseksi ja mallin päätösten vaikutusten seuraamiseksi ihmisiin.

## Yhteenveto

Kaikki RAI-hallintapaneelin komponentit ovat käytännön työkaluja, joiden avulla voit rakentaa koneopp malleja, jotka aiheuttavat yhteiskunnalle vähemmän haittaa ja joihin voi luottaa enemmän. Ne tehostavat ihmisoikeuksiin kohdistuvien uhkien ehkäisemistä, estävät tiettyjen ryhmien syrjimistä tai sulkemista elämän mahdollisuuksien ulkopuolelle ja pienentävät fyysisen tai psyykkisen vahingon riskiä. Ne auttavat myös rakentamaan luottamusta mallin päätöksiin luomalla paikallisia selityksiä, jotka havainnollistavat niiden tuloksia. Mahdolliset haitat voidaan luokitella esimerkiksi seuraavasti:

- **Resurssien jakaminen**, jos esimerkiksi yhtä sukupuolta tai etnistä ryhmää suositaan toisen kustannuksella.
- **Palvelun laatu**. Jos koulutat dataa varten mallin yhteen tiettyyn tilanteeseen, vaikka todellisuus on paljon monimutkaisempi, palvelun suorituskyky jää heikoksi.
- **Stereotypioiden muodostaminen**. Tietyn ryhmän yhdistäminen ennalta määrättyihin ominaisuuksiin.
- **Halventaminen**. Jonkin asian tai henkilön epäoikeudenmukainen arvostelu ja leimaaminen.
- **Ali- tai yliedustus**. Ajatuksena on, että jokin ryhmä ei näy tietyssä ammatissa ja että kaikki palvelut tai toiminnot, jotka edistävät tätä, aiheuttavat haittaa.

### Azure RAI -koontinäyttö
 
[Azure RAI -koontinäyttö](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) perustuu johtavien akateemisten laitosten ja organisaatioiden kehittämiin avoimen lähdekoodin työkaluihin. Näiden työkalujen, myös Microsoftin kehittämien, avulla datatieteilijät ja tekoälykehittäjät voivat ymmärtää paremmin mallien toimintaa sekä havaita ja lieventää tekoälymallien epätoivottuja ongelmia.

- Opi käyttämään eri osia tutustumalla RAI-koontinäytön [dokumentaatioon.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Tutustu joihinkin RAI-koontinäytön [esimerkkimuistikirjoihin](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) vastuullisemman tekoälyn skenaarioiden virheenkorjaukseen Azure Machine Learningissa. 
  
---
## 🚀 Haaste 
 
Jotta tilastollisia tai aineistoihin liittyviä vinoumia ei syntyisi alun perinkään, meidän tulisi: 

- varmistaa, että järjestelmien parissa työskentelevillä on monipuolinen tausta ja erilaisia näkökulmia 
- panostaa aineistoihin, jotka heijastavat yhteiskuntamme monimuotoisuutta 
- kehittää parempia menetelmiä vinoumien havaitsemiseen ja korjaamiseen niiden ilmetessä 

Pohdi tosielämän tilanteita, joissa epäoikeudenmukaisuus näkyy mallien kehittämisessä ja käytössä. Mitä muuta meidän tulisi ottaa huomioon? 

## [Luennon jälkeinen tietovisa](https://ff-quizzes.netlify.app/en/ml/)
## Kertaus ja itsenäinen opiskelu 
 
Tässä oppitunnissa olet oppinut käytännön työkaluista, joilla vastuullinen tekoäly otetaan osaksi koneoppimista.  

Katso tämä työpaja ja syvenny aiheisiin: 

- Vastuullisen tekoälyn koontinäyttö: keskitetty palvelupiste vastuullisen tekoälyn käytännön toteutukseen – Besmira Nushi ja Mehrnoosh Sameki

[![Vastuullisen tekoälyn koontinäyttö: keskitetty palvelupiste vastuullisen tekoälyn käytännön toteutukseen](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Napsauta yllä olevaa kuvaa katsoaksesi videon: Vastuullisen tekoälyn koontinäyttö: keskitetty palvelupiste vastuullisen tekoälyn käytännön toteutukseen – Besmira Nushi ja Mehrnoosh Sameki
 
Tutustu seuraaviin materiaaleihin saadaksesi lisätietoja vastuullisesta tekoälystä ja luotettavampien mallien rakentamisesta: 

- Microsoftin RAI-koontinäytön työkalut ML-mallien virheenkorjaukseen: [Vastuullisen tekoälyn työkalujen resurssit](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Tutustu vastuullisen tekoälyn työkalupakettiin: [Github](https://github.com/microsoft/responsible-ai-toolbox)

- Microsoftin vastuullisen tekoälyn resurssikeskus: [Vastuullisen tekoälyn resurssit – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsoftin FATE-tutkimusryhmä: [FATE: oikeudenmukaisuus, vastuuvelvollisuus, läpinäkyvyys ja etiikka tekoälyssä – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Tehtävä

[Tutustu RAI-koontinäyttöön](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->