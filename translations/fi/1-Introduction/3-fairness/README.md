# Koneoppimisratkaisujen rakentaminen vastuullisen tekoälyn avulla
 
![Yhteenveto vastuullisesta tekoälystä koneoppimisessa sketchnote-kuvana](../../../../translated_images/fi/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnoten tekijä: [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Ennakkotietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Johdanto

Tällä kurssilla alat tutustua siihen, miten koneoppiminen vaikuttaa ja voi vaikuttaa jokapäiväiseen elämäämme. Jo nyt järjestelmät ja mallit osallistuvat päivittäiseen päätöksentekoon esimerkiksi terveydenhuollon diagnooseissa, lainahakemusten käsittelyssä ja petosten havaitsemisessa. Siksi on tärkeää, että nämä mallit toimivat hyvin ja tuottavat luotettavia tuloksia. Kuten kaikilla ohjelmistosovelluksilla, myös tekoälyjärjestelmillä on puutteita tai niiden tulokset voivat olla ei-toivottuja. Siksi on olennaista pystyä ymmärtämään ja selittämään tekoälymallin toimintaa. 

Kuvittele, mitä voi tapahtua, jos näiden mallien rakentamiseen käyttämistäsi tiedoista puuttuu tiettyjä väestöryhmiä, kuten rodun, sukupuolen, poliittisen näkemyksen tai uskonnon mukaan määriteltyjä ryhmiä, tai jos jotkin ryhmät ovat niissä suhteettoman yliedustettuina. Entä jos mallin tulkitaan suosivan jotakin väestöryhmää? Mitä seurauksia sillä on sovellukselle? Entä mitä tapahtuu, jos mallin tulos on haitallinen ja vahingoittaa ihmisiä? Kuka on vastuussa tekoälyjärjestelmän toiminnasta? Näitä kysymyksiä tarkastelemme tällä kurssilla. 

Tässä oppitunnissa: 

- Opit ymmärtämään oikeudenmukaisuuden merkityksen koneoppimisessa ja siihen liittyvät haitat.
- Tutustut poikkeamien ja epätavallisten tilanteiden tarkasteluun luotettavuuden ja turvallisuuden varmistamiseksi.
- Ymmärrät, miksi kaikkia tulisi voimaannuttaa suunnittelemalla osallistavia järjestelmiä.
- Tutkit, miten tärkeää on suojata tietojen ja ihmisten yksityisyyttä ja turvallisuutta.
- Näet, miten tärkeää on käyttää läpinäkyvää lähestymistapaa tekoälymallien toiminnan selittämiseen.
- Opit, miten vastuullisuus on olennaista luottamuksen rakentamisessa tekoälyjärjestelmiin.

## Ennakkovaatimus

Suorita ennakkovaatimuksena "Responsible AI Principles" -oppimispolku ja katso alla oleva aiheeseen liittyvä video:

Tutustu vastuulliseen tekoälyyn tarkemmin seuraamalla tätä [oppimispolkua](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Microsoftin lähestymistapa vastuulliseen tekoälyyn](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Katso video napsauttamalla yllä olevaa kuvaa: Microsoftin lähestymistapa vastuulliseen tekoälyyn

## Oikeudenmukaisuus

Tekoälyjärjestelmien tulee kohdella kaikkia oikeudenmukaisesti ja välttää erilaista vaikutusta samankaltaisiin ihmisryhmiin. Kun tekoälyjärjestelmät esimerkiksi antavat ohjeita lääketieteellisestä hoidosta, lainahakemuksista tai työllistymisestä, niiden tulee antaa samat suositukset kaikille, joilla on samankaltaiset oireet, taloudellinen tilanne tai ammatillinen pätevyys. Meillä kaikilla ihmisillä on perittyjä ennakkoluuloja, jotka vaikuttavat päätöksiimme ja tekoihimme. Nämä ennakkoluulot voivat näkyä tekoälyjärjestelmien koulutuksessa käyttämissämme tiedoissa. Tällaista vääristymää voi joskus syntyä tahattomasti. Usein on vaikea tiedostaa, milloin tietoihin tulee lisänneeksi vinoumaa. 

**“Epäoikeudenmukaisuus”** aiheuttaa kielteisiä vaikutuksia eli ”haittoja” ihmisryhmälle, joka voi olla määritelty esimerkiksi rodun, sukupuolen, iän tai vamman perusteella. Oikeudenmukaisuuteen liittyvät keskeiset haitat voidaan luokitella seuraavasti: 

- **Resurssien jakautuminen**, esimerkiksi silloin, kun yhtä sukupuolta tai etnistä ryhmää suositaan toisen kustannuksella.
- **Palvelun laatu**. Jos koulutat mallin vain yhtä tiettyä tilannetta varten, vaikka todellisuus on paljon monimutkaisempi, palvelu toimii huonosti. Esimerkiksi nestesaippua-annostelija ei tuntunut tunnistavan tummaihoisia ihmisiä. [Viite](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Halventaminen**. Jonkin tai jonkun epäoikeudenmukaista arvostelua ja leimaamista. Esimerkiksi kuvien nimeämistekniikka tunnetusti luokitteli tummaihoisten ihmisten kuvia virheellisesti gorilloiksi.
- **Yli- tai aliedustus**. Tässä on kyse siitä, ettei tiettyä ryhmää nähdä tietyssä ammatissa, ja kaikki tätä käsitystä ylläpitävät palvelut tai toiminnot aiheuttavat haittaa.
- **Stereotypioiden vahvistaminen**. Tietyn ryhmän yhdistäminen ennalta määrättyihin ominaisuuksiin. Esimerkiksi englannin ja turkin välinen käännösjärjestelmä voi tuottaa virheitä sukupuoleen liittyviä stereotypioita sisältävien sanojen vuoksi.

![käännös turkiksi](../../../../translated_images/fi/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> käännös turkiksi

![käännös takaisin englanniksi](../../../../translated_images/fi/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> käännös takaisin englanniksi

Tekoälyjärjestelmiä suunniteltaessa ja testattaessa on varmistettava, että ne ovat oikeudenmukaisia eikä niitä ole ohjelmoitu tekemään puolueellisia tai syrjiviä päätöksiä, joita ihmisetkään eivät saa tehdä. Oikeudenmukaisuuden varmistaminen tekoälyssä ja koneoppimisessa on edelleen monimutkainen sosiotekninen haaste. 

### Luotettavuus ja turvallisuus

Luottamuksen rakentamiseksi tekoälyjärjestelmien on oltava luotettavia, turvallisia ja johdonmukaisia niin tavallisissa kuin odottamattomissakin tilanteissa. On tärkeää tietää, miten tekoälyjärjestelmät toimivat erilaisissa tilanteissa, etenkin poikkeustapauksissa. Tekoälyratkaisuja rakennettaessa on keskityttävä merkittävästi siihen, miten ratkaisut selviytyvät monenlaisista tilanteista. Esimerkiksi itseohjautuvan auton on asetettava ihmisten turvallisuus etusijalle. Siksi autoa ohjaavan tekoälyn on otettava huomioon kaikki mahdolliset tilanteet, kuten yö, ukkosmyrskyt tai lumimyrskyt, kadun yli juoksevat lapset, lemmikit ja tietyöt. Se, miten hyvin tekoälyjärjestelmä selviytyy luotettavasti ja turvallisesti monenlaisista olosuhteista, kertoo siitä, kuinka kattavasti datatieteilijä tai tekoälyn kehittäjä on ennakoinut tilanteita järjestelmää suunnitellessaan tai testatessaan.  

> [🎥 Katso video napsauttamalla tästä: tekoälyn luotettavuus ja turvallisuus](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Osallistavuus

Tekoälyjärjestelmät tulee suunnitella niin, että ne osallistavat ja voimaannuttavat kaikkia. Tekoälyjärjestelmiä suunnitellessaan ja toteuttaessaan datatieteilijöiden ja tekoälyn kehittäjien tulee tunnistaa ja poistaa mahdolliset esteet, jotka voisivat tahattomasti sulkea ihmisiä järjestelmän ulkopuolelle. Esimerkiksi maailmanlaajuisesti miljardilla ihmisellä on jokin vamma. Tekoälyn kehittyessä he voivat saada helpommin käyttöönsä monenlaista tietoa ja mahdollisuuksia jokapäiväisessä elämässään. Esteiden poistaminen luo mahdollisuuksia innovoida ja kehittää tekoälytuotteita, jotka tarjoavat parempia kokemuksia ja hyödyttävät kaikkia. 

> [🎥 Katso video napsauttamalla tästä: tekoälyn osallistavuus](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Turvallisuus ja yksityisyys 

Tekoälyjärjestelmien tulee olla turvallisia ja kunnioittaa ihmisten yksityisyyttä. Ihmiset luottavat vähemmän järjestelmiin, jotka vaarantavat heidän yksityisyytensä, tietonsa tai henkensä. Koneoppimismalleja kouluttaessamme hyödynnämme tietoja parhaiden tulosten saavuttamiseksi. Tällöin on huomioitava tietojen alkuperä ja eheys. Ovatko tiedot esimerkiksi käyttäjien toimittamia vai julkisesti saatavilla? Lisäksi tietojen käsittelyn yhteydessä on ratkaisevan tärkeää kehittää tekoälyjärjestelmiä, jotka suojaavat luottamuksellisia tietoja ja kestävät hyökkäyksiä. Tekoälyn yleistyessä yksityisyyden suojaaminen sekä tärkeiden henkilökohtaisten ja liiketoimintaan liittyvien tietojen turvaaminen käy yhä kriittisemmäksi ja monimutkaisemmaksi. Yksityisyyteen ja tietoturvaan liittyvät kysymykset vaativat tekoälyn yhteydessä erityistä huomiota, sillä tietojen saatavuus on olennaista, jotta tekoälyjärjestelmät voivat tehdä ihmisistä tarkkoja ja perusteltuja ennusteita ja päätöksiä. 

> [🎥 Katso video napsauttamalla tästä: tekoälyn turvallisuus](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Toimialana olemme edistyneet merkittävästi yksityisyyden suojassa ja tietoturvassa, ja kehitystä ovat vauhdittaneet erityisesti GDPR:n kaltaiset säädökset (yleinen tietosuoja-asetus). 
- Tekoälyjärjestelmien kohdalla meidän on kuitenkin tunnistettava jännite sen välillä, että järjestelmistä halutaan henkilökohtaisempia ja tehokkaampia käyttämällä enemmän henkilötietoja, ja yksityisyyden suojan välillä. 
- Aivan kuten internetiin yhdistettyjen tietokoneiden yleistyessä, näemme nyt tekoälyyn liittyvien tietoturvaongelmien määrän kasvavan voimakkaasti. 
- Samalla olemme nähneet, että tekoälyä käytetään tietoturvan parantamiseen. Esimerkiksi useimmat nykyaikaiset virustorjuntaohjelmat hyödyntävät nykyään tekoälyyn perustuvia heuristiikkoja. 
- Meidän on varmistettava, että datatieteen prosessimme sopivat saumattomasti yhteen uusimpien yksityisyyden suojaa ja tietoturvaa koskevien käytäntöjen kanssa. 


### Läpinäkyvyys
Tekoälyjärjestelmien tulee olla ymmärrettäviä. Läpinäkyvyyden keskeinen osa on tekoälyjärjestelmien ja niiden osien toiminnan selittäminen. Tekoälyjärjestelmien ymmärrettävyyden parantaminen edellyttää, että sidosryhmät ymmärtävät, miten ja miksi järjestelmät toimivat. Näin ne voivat tunnistaa mahdolliset suorituskykyongelmat, turvallisuus- ja yksityisyydensuojanäkökohdat, vinoumat, poissulkevat käytännöt ja tahattomat seuraukset. Uskomme myös, että tekoälyjärjestelmien käyttäjien tulee kertoa avoimesti, milloin, miksi ja miten he päättävät ottaa niitä käyttöön. Lisäksi heidän tulee kertoa käyttämiensä järjestelmien rajoituksista. Jos esimerkiksi pankki käyttää tekoälyjärjestelmää kuluttajille myönnettävistä lainoista päättämisen tukena, on tärkeää tarkastella tuloksia ja ymmärtää, mitkä tiedot vaikuttavat järjestelmän suosituksiin. Hallitukset alkavat säännellä tekoälyn käyttöä eri toimialoilla, joten datatieteilijöiden ja organisaatioiden on selitettävä, täyttääkö tekoälyjärjestelmä sääntelyvaatimukset, erityisesti silloin, kun tulos on ei-toivottu. 

> [🎥 Katso video napsauttamalla tästä: tekoälyn läpinäkyvyys](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Tekoälyjärjestelmät ovat niin monimutkaisia, että niiden toimintaa ja tulosten tulkintaa on vaikea ymmärtää. 
- Ymmärryksen puute vaikuttaa siihen, miten näitä järjestelmiä hallitaan, otetaan käyttöön ja dokumentoidaan. 
- Vielä tärkeämpää on, että ymmärryksen puute vaikuttaa päätöksiin, joita tehdään näiden järjestelmien tuottamien tulosten perusteella. 

### Vastuullisuus 
 
Tekoälyjärjestelmien suunnittelijat ja käyttöönottajat ovat vastuussa järjestelmiensä toiminnasta. Vastuullisuus on erityisen tärkeää silloin, kun käytössä on herkkiä teknologioita, kuten kasvojentunnistus. Kasvojentunnistusteknologian kysyntä on viime aikoina kasvanut, erityisesti lainvalvontaviranomaisten keskuudessa, sillä ne näkevät teknologialla olevan käyttöä esimerkiksi kadonneiden lasten löytämisessä. Hallitus voisi kuitenkin käyttää näitä teknologioita vaarantaakseen kansalaistensa perusvapaudet esimerkiksi mahdollistamalla tiettyjen henkilöiden jatkuvan valvonnan. Siksi datatieteilijöiden ja organisaatioiden on kannettava vastuu siitä, miten niiden tekoälyjärjestelmät vaikuttavat yksilöihin tai yhteiskuntaan.

[![Johtava tekoälytutkija varoittaa kasvojentunnistukseen perustuvasta massavalvonnasta](../../../../translated_images/fi/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Katso video napsauttamalla yllä olevaa kuvaa: varoituksia kasvojentunnistukseen perustuvasta massavalvonnasta 

Yksi sukupolvemme suurimmista kysymyksistä on lopulta se, miten tietokoneet pidetään vastuullisina ihmisille ja miten varmistetaan, että tietokoneita suunnittelevat ihmiset ovat vastuussa kaikille muille. Olemme ensimmäinen sukupolvi, joka tuo tekoälyn osaksi yhteiskuntaa.

## Vaikutustenarviointi 

Ennen koneoppimismallin kouluttamista on tärkeää tehdä vaikutustenarviointi, jossa selvitetään tekoälyjärjestelmän tarkoitus, suunniteltu käyttötapa, käyttöönottopaikka ja järjestelmän käyttäjät. Nämä tiedot auttavat järjestelmän arvioijaa(t) tai testaajia tunnistamaan huomioon otettavat tekijät, kun he arvioivat mahdollisia riskejä ja odotettavissa olevia seurauksia.

Vaikutustenarvioinnissa keskitytään seuraaviin osa-alueisiin:

* **Haitalliset vaikutukset yksilöihin**.  On tärkeää tuntea mahdolliset rajoitukset ja vaatimukset, käyttötavat, joita ei tueta, sekä tunnetut suorituskykyä heikentävät rajoitteet, jotta järjestelmää ei käytettäisi tavalla, joka voisi vahingoittaa yksilöitä.
* **Tietovaatimukset**.  Kun arvioijat ymmärtävät, miten ja missä järjestelmä käyttää tietoja, he voivat selvittää, mitkä tietovaatimukset on otettava huomioon (esim. GDPR:n tai HIPAA:n tietosäännökset). Lisäksi on arvioitava, riittävätkö tietolähde tai tietojen määrä koulutukseen.
* **Vaikutusten yhteenveto**.  Laadi luettelo mahdollisista haitoista, joita järjestelmän käytöstä voi seurata. Tarkastele koko ML:n elinkaaren ajan, onko tunnistettuja ongelmia lievennetty tai ratkaistu.
* **Sovellettavat tavoitteet** kunkin kuuden keskeisen periaatteen osalta. Arvioi, täyttyvätkö kunkin periaatteen tavoitteet ja onko niissä puutteita.


## Virheenkorjaus vastuullisen tekoälyn avulla  

Tekoälyjärjestelmän virheenkorjaus on ohjelmistosovelluksen virheenkorjauksen tavoin välttämätön prosessi, jossa järjestelmän ongelmat tunnistetaan ja ratkaistaan. Monet tekijät voivat johtaa siihen, ettei malli toimi odotetulla tai vastuullisella tavalla. Useimmat perinteiset mallin suorituskykymittarit ovat mallin suorituskyvyn määrällisiä yhteenvetoja, eivätkä ne riitä analysoimaan, miten malli rikkoo vastuullisen tekoälyn periaatteita. Lisäksi koneoppimismalli on musta laatikko, minkä vuoksi on vaikea ymmärtää, mikä vaikuttaa sen tulokseen, tai selittää, miksi se tekee virheen. Myöhemmin tällä kurssilla opimme käyttämään vastuullisen tekoälyn koontinäyttöä tekoälyjärjestelmien virheenkorjauksen tukena. Koontinäyttö tarjoaa datatieteilijöille ja tekoälyn kehittäjille kattavan työkalun seuraaviin tehtäviin:

* **Virheanalyysi**.  Mallin virheiden jakauman tunnistamiseen; virheet voivat vaikuttaa järjestelmän oikeudenmukaisuuteen tai luotettavuuteen.
* **Mallin yleiskatsaus**. Mallin suorituskykyerojen tunnistamiseen eri dataryhmien välillä.
* **Data-analyysi**.  Datan jakauman ymmärtämiseen ja mahdollisen vinouman tunnistamiseen; vinouma voi aiheuttaa ongelmia oikeudenmukaisuudessa, osallistavuudessa ja luotettavuudessa.
* **Mallin tulkittavuus**. Mallin ennusteisiin vaikuttavien tekijöiden ymmärtämiseen. Tämä auttaa selittämään mallin toimintaa, mikä on tärkeää läpinäkyvyyden ja vastuullisuuden kannalta.


## 🚀 Haaste 
 
Jotta haittoja ei syntyisi alun perinkään, meidän tulisi: 

- varmistaa, että järjestelmien parissa työskentelevillä on monenlaisia taustoja ja näkökulmia 
- panostaa tietoaineistoihin, jotka heijastavat yhteiskuntamme monimuotoisuutta 
- kehittää parempia menetelmiä vastuuttoman tekoälyn havaitsemiseksi ja korjaamiseksi koneoppimisen elinkaaren kaikissa vaiheissa 

Mieti tosielämän tilanteita, joissa mallin epäluotettavuus näkyy mallin rakentamisessa ja käytössä. Mitä muuta meidän tulisi ottaa huomioon? 

## [Lopputietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Kertaus ja itsenäinen opiskelu 
 
Tässä oppitunnissa opit koneoppimisen oikeudenmukaisuuden ja epäoikeudenmukaisuuden peruskäsitteitä.  
 
Syvenny aiheisiin katsomalla tämä työpaja: 

- Kohti vastuullista tekoälyä: periaatteista käytäntöön. Tekijät: Besmira Nushi, Mehrnoosh Sameki ja Amit Sharma

[![Vastuullisen tekoälyn työkalupakki: avoimen lähdekoodin viitekehys vastuullisen tekoälyn rakentamiseen](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Napsauta yllä olevaa kuvaa katsoaksesi videon: RAI Toolbox: avoimen lähdekoodin viitekehys vastuullisen tekoälyn rakentamiseen, esittäjinä Besmira Nushi, Mehrnoosh Sameki ja Amit Sharma

Lue myös: 

- Microsoftin vastuullisen tekoälyn resurssikeskus: [Vastuullisen tekoälyn resurssit – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsoftin FATE-tutkimusryhmä: [FATE: oikeudenmukaisuus, vastuullisuus, läpinäkyvyys ja etiikka tekoälyssä – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Responsible AI Toolboxin GitHub-tietovarasto](https://github.com/microsoft/responsible-ai-toolbox)

Lue Azure Machine Learningin työkaluista oikeudenmukaisuuden varmistamiseksi:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Tehtävä

[Tutustu RAI Toolboxiin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->