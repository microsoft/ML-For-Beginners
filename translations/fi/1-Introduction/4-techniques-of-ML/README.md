# Koneoppimisen tekniikat

Koneoppimismallien ja niiden käyttämän datan rakentamisen, käytön ja ylläpidon prosessi eroaa huomattavasti monista muista kehitystyönkuluista. Tässä oppitunnissa selvitämme prosessin ja esittelemme tärkeimmät tunnettavat tekniikat. Opit:

- Ymmärtämään yleisellä tasolla koneoppimisen taustalla olevat prosessit.
- Tutustumaan peruskäsitteisiin, kuten ”malleihin”, ”ennusteisiin” ja ”opetusdataan”.

## [Ennakkokysely](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Koneoppiminen aloittelijoille – koneoppimisen tekniikat](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Katso lyhyt, tämän oppitunnin aiheet läpikäyvä video napsauttamalla yllä olevaa kuvaa.

## Johdanto

Yleisellä tasolla koneoppimisen (ML) mallien luomisen prosessi koostuu useista vaiheista:

1. **Päätä, mihin kysymykseen haluat vastauksen**. Useimmat ML-prosessit alkavat kysymyksellä, johon ei voi vastata yksinkertaisella ehtoja sisältävällä ohjelmalla tai sääntöpohjaisella järjestelmällä. Nämä kysymykset liittyvät usein ennusteisiin, jotka perustuvat datajoukkoon.
2. **Kerää ja valmistele data**. Tarvitset dataa, jotta voit vastata kysymykseesi. Datan laatu ja joskus myös määrä määrittävät, miten hyvin pystyt vastaamaan alkuperäiseen kysymykseesi. Datan visualisointi on tärkeä osa tätä vaihetta. Vaiheeseen kuuluu myös datan jakaminen opetus- ja testausjoukkoon mallin rakentamista varten.
3. **Valitse opetusmenetelmä**. Kysymyksesi ja datasi luonteen perusteella sinun on valittava, miten haluat opettaa mallin, jotta se kuvaa dataasi mahdollisimman hyvin ja tekee sen perusteella tarkkoja ennusteita. Tämä ML-prosessin vaihe edellyttää erityisosaamista ja usein huomattavan paljon kokeilua.
4. **Opeta malli**. Opetusdatan avulla opetat mallin tunnistamaan datan kuvioita erilaisilla algoritmeilla. Malli voi hyödyntää sisäisiä painokertoimia, joita voidaan säätää niin, että jotkin datan osat painottuvat enemmän kuin toiset ja mallista tulee parempi.
5. **Arvioi malli**. Käytä dataa, jota malli ei ole aiemmin nähnyt ((testausdataasi)) keräämästäsi aineistosta nähdäksesi, miten malli suoriutuu.
6. **Parametrien säätö**. Mallin suorituskyvyn perusteella voit toistaa prosessin eri parametreilla eli muuttujilla, jotka ohjaavat mallin opettamiseen käytettyjen algoritmien toimintaa.
7. **Tee ennuste**. Testaa mallisi tarkkuutta uusilla syötteillä.

## Minkä kysymyksen esität

Tietokoneet ovat erityisen hyviä löytämään datasta piileviä kuvioita. Tämä on erittäin hyödyllistä tutkijoille, joilla on tiettyä aihealuetta koskevia kysymyksiä, joihin ei voi helposti vastata ehtopohjaista sääntöjärjestelmää rakentamalla. Esimerkiksi vakuutusmatemaattisessa tehtävässä datatieteilijä saattaisi laatia käsin sääntöjä, jotka kuvaavat tupakoivien ja tupakoimattomien kuolleisuutta.

Kun yhtälöön lisätään kuitenkin monia muita muuttujia, ML-malli voi ennustaa tulevia kuolleisuuslukuja tehokkaammin aiempien terveystietojen perusteella. Myönteisempi esimerkki voisi olla huhtikuun sään ennustaminen tietyssä paikassa datan perusteella. Dataan voisi sisältyä leveys- ja pituusaste, ilmastonmuutos, etäisyys merestä, suihkuvirtauksen kuviot ja paljon muuta.

✅ Tämä [diaesitys](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) säämalleista tarjoaa historiallisen näkökulman ML:n käyttöön sääanalyysissä.  

## Ennakkovalmistelut

Ennen mallin rakentamisen aloittamista sinun on suoritettava useita tehtäviä. Jotta voit testata kysymystäsi ja muodostaa hypoteesin mallin ennusteiden perusteella, sinun on tunnistettava ja määritettävä useita asioita.

### Data

Jotta voit vastata kysymykseesi varmasti, tarvitset riittävästi oikeantyyppistä dataa. Tässä vaiheessa sinun on tehtävä kaksi asiaa:

- **Kerää dataa**. Muista aiemmalla oppitunnilla käsitelty oikeudenmukaisuus data-analyysissä ja kerää data huolellisesti. Selvitä, mistä data on peräisin ja liittyykö siihen luontaisia vinoumia, ja dokumentoi sen alkuperä.
- **Valmistele data**. Datan valmisteluun kuuluu useita vaiheita. Sinun on ehkä koottava data ja normalisoitava se, jos se on peräisin eri lähteistä. Voit parantaa datan laatua ja määrää eri menetelmillä, kuten muuntamalla merkkijonot luvuiksi (kuten teemme [klusteroinnissa](../../5-Clustering/1-Visualize/README.md)). Voit myös luoda uutta dataa alkuperäisen datan perusteella (kuten teemme [luokittelussa](../../4-Classification/1-Introduction/README.md)). Voit siistiä ja muokata dataa (kuten teemme ennen [verkkosovellus](../../3-Web-App/README.md) -oppituntia). Lopuksi dataa voi olla tarpeen satunnaistaa ja sekoittaa opetusmenetelmästäsi riippuen.

✅ Kun olet kerännyt ja käsitellyt datasi, tarkista, mahdollistaako sen rakenne aiotun kysymyksesi käsittelyn. Saattaa olla, ettei data sovellu hyvin tehtävääsi, kuten huomaamme [klusterointi](../../5-Clustering/1-Visualize/README.md) oppitunneilla!

### Ominaisuudet ja kohdemuuttuja

Yksi [ominaisuus](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) on datasi mitattavissa oleva ominaisuus. Monissa datajoukoissa se esitetään sarakeotsikkona, kuten ”päivämäärä”, ”koko” tai ”väri”. Ominaisuusmuuttujaa, jota yleensä merkitään `X` koodissa, käytetään syötemuuttujana mallin opettamiseen.

Kohdemuuttuja on asia, jota yrität ennustaa. Kohdemuuttujaa, jota yleensä merkitään `y` koodissa, käytetään kuvaamaan vastausta datallesi esittämääsi kysymykseen: joulukuussa, minkä **väriset** kurpitsat ovat halvimpia? San Franciscossa, missä kaupunginosissa on parhaat kiinteistöjen **hinnat**? Kohdemuuttujaa kutsutaan joskus myös luokkatunnisteeksi.

### Ominaisuusmuuttujan valinta

🎓 **Ominaisuuksien valinta ja ominaisuuksien erottelu** Mistä tiedät, mikä muuttuja kannattaa valita mallia rakentaessa? Valitset todennäköisesti sopivat muuttujat suorituskyvyltään parhaaseen malliin joko valitsemalla ominaisuuksia tai erottelemalla niitä. Nämä eivät kuitenkaan ole sama asia: ”Ominaisuuksien erottelu luo uusia ominaisuuksia alkuperäisten ominaisuuksien funktioista, kun taas ominaisuuksien valinta palauttaa ominaisuuksien osajoukon.” ([lähde](https://wikipedia.org/wiki/Feature_selection))

### Visualisoi data

Datatieteilijän työkalupakin tärkeä ominaisuus on kyky visualisoida dataa useilla erinomaisilla kirjastoilla, kuten Seabornilla tai MatPlotLibillä. Datan visuaalinen esittäminen voi auttaa löytämään piileviä korrelaatioita, joita voit hyödyntää. Visualisoinnit voivat myös auttaa havaitsemaan vinoumia tai epätasapainoista dataa (kuten huomaamme [luokittelussa](../../4-Classification/2-Classifiers-1/README.md)).

### Jaa datajoukkosi

Ennen opettamista datajoukko on jaettava kahteen tai useampaan erikokoiseen osaan, jotka kuitenkin kuvaavat dataa hyvin.

- **Opetusdata**. Tätä datajoukon osaa käytetään mallin sovittamiseen ja opettamiseen. Se muodostaa suurimman osan alkuperäisestä datajoukosta.
- **Testausdata**. Testausdatajoukko on riippumaton datajoukko, joka on usein kerätty alkuperäisestä datasta ja jota käytetään rakennetun mallin suorituskyvyn varmistamiseen.
- **Validointidata**. Validointijoukko on pienempi, riippumaton esimerkkijoukko, jonka avulla säädetään mallin hyperparametreja tai rakennetta mallin parantamiseksi. Datan koosta ja esittämästäsi kysymyksestä riippuen sinun ei välttämättä tarvitse rakentaa tätä kolmatta joukkoa (kuten huomautamme [aikasarjojen ennustamista käsittelevällä oppitunnilla](../../7-TimeSeries/1-Introduction/README.md)).

## Mallin rakentaminen

Opetusdatan avulla tavoitteenasi on rakentaa malli eli datasi tilastollinen esitys käyttämällä erilaisia algoritmeja, jotta voit **opettaa** sen. Mallin opettaminen tarkoittaa, että se altistetaan datalle, jolloin se voi tehdä oletuksia havaitsemistaan kuvioista sekä validoida, hyväksyä tai hylätä niitä.

### Valitse opetusmenetelmä

Kysymyksesi ja datasi luonteen perusteella valitset mallin opetusmenetelmän. Kun selaat läpi [Scikit-learnin dokumentaatiota](https://scikit-learn.org/stable/user_guide.html) – jota käytämme tällä kurssilla – voit tutustua moniin tapoihin opettaa malli. Kokemuksestasi riippuen joudut ehkä kokeilemaan useita eri menetelmiä parhaan mallin rakentamiseksi. Todennäköisesti etenet vaiheittain: datatieteilijät arvioivat mallin suorituskykyä syöttämällä sille dataa, jota se ei ole aiemmin nähnyt, tarkistamalla tarkkuuden, vinoumat ja muut laatua heikentävät ongelmat sekä valitsemalla tehtävään sopivimman opetusmenetelmän.

### Opeta malli

Kun opetusdata on valmiina, voit sovittaa sen mallin luomiseksi. Huomaat, että monissa ML-kirjastoissa on koodi ”model.fit” – tässä vaiheessa syötät ominaisuusmuuttujasi arvojoukkona (yleensä ”X”) ja kohdemuuttujan (yleensä ”y”).

### Arvioi malli

Kun opetusprosessi on valmis (suuren mallin opettaminen voi vaatia useita iteraatioita eli ”epookkeja”), voit arvioida mallin laatua testaamalla sen suorituskykyä testausdatalla. Tämä data on alkuperäisen datan osajoukko, jota malli ei ole aiemmin analysoinut. Voit tulostaa taulukon mallin laatua kuvaavista mittareista.

🎓 **Mallin sovittaminen**

Koneoppimisessa mallin sovittaminen tarkoittaa mallin taustalla olevan funktion tarkkuutta, kun se yrittää analysoida dataa, joka ei ole sille tuttua.

🎓 **Alisovittaminen** ja **ylisovittaminen** ovat yleisiä mallin laatua heikentäviä ongelmia. Niissä malli sovittuu dataan joko liian huonosti tai liian hyvin. Tällöin mallin ennusteet vastaavat opetusdataa joko liian tarkasti tai liian löyhästi. Ylisovittanut malli ennustaa opetusdataa liian hyvin, koska se on oppinut datan yksityiskohdat ja kohinan liian tarkasti. Alisovittanut malli ei ole tarkka, sillä se ei pysty analysoimaan tarkasti sen enempää opetusdataansa kuin dataa, jota se ei ole vielä ”nähnyt”.

![ylisovittava malli](../../../../translated_images/fi/overfitting.1c132d92bfd93cb6.webp)
> Infografiikan laatija: [Jen Looper](https://twitter.com/jenlooper)

## Parametrien säätö

Kun ensimmäinen opetusvaihe on valmis, tarkkaile mallin laatua ja harkitse sen parantamista säätämällä sen hyperparametreja. Lue lisää prosessista [dokumentaatiosta](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Ennustaminen

Tässä vaiheessa voit testata mallisi tarkkuutta täysin uudella datalla. Tuotantokäyttöön tulevia verkkosovelluksia rakennettaessa eli ”sovelletussa” ML-ympäristössä prosessiin voi kuulua käyttäjän syötteen kerääminen (esimerkiksi painikkeen napsautus) muuttujan asettamiseksi ja lähettämiseksi mallille päättelyä tai arviointia varten.

Näillä oppitunneilla opit käyttämään näitä vaiheita datan valmisteluun, mallin rakentamiseen, testaamiseen ja arviointiin sekä ennusteiden tekemiseen – opit datatieteilijän kaikki työvaiheet ja paljon muuta matkallasi kohti ”full stack” -ML-insinöörin ammattia.

---

## 🚀 Haaste

Piirrä vuokaavio, joka kuvaa ML-asiantuntijan työvaiheita. Missä vaiheessa prosessia olet mielestäsi nyt? Missä ennakoit kohtaavasi vaikeuksia? Mikä vaikuttaa sinusta helpolta?

## [Jälkikysely](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Kertaus ja itsenäinen opiskelu

Etsi verkosta datatieteilijöiden haastatteluja, joissa he kertovat päivittäisestä työstään. Tässä on [yksi](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Tehtävä

[Haastattele datatieteilijää](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->