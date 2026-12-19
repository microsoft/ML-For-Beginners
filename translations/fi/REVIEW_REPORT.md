# Tietovaraston kuntoarvio

Tarkastelupäivä: **9. joulukuuta 2026**. Alkuperäinen vertailutilanne: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Myöhemmissä korjauksissa ja ehdokasvalidoinneissa käytettiin alla yksilöityjä haaroja; tämä ei ole **yksi** kaikkien opetusohjelmien yhtenäinen, puhdas korjausten jälkeinen sertifiointi.

Tarkastelussa noudatettiin `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, sekä `TROUBLESHOOTING.md`. Harva checkout jätti pois generoidut `translations/` ja `translated_images/`. Korjaukset koskevat vain englanninkielisiä lähteitä; generoidut opetussuunnitelman käännökset on päivitettävä uudelleen Co-op Translatorilla. Olemassa olevat tekijätiedot, kiitokset, lisenssit ja oppijoiden harjoituspaikkamerkit säilytettiin.

## 1. Yhteenveto

**Kokonaisarvio: 5/10, alustava.** Tämä on ylläpitäjän arvio, ei tilastollinen laatupisteytys. Suoritus, tekninen tarkkuus, linkit, tietoturvan validointi ja ylläpidon automatisointi saavat kukin 1/2: merkittäviä parannuksia on varmennettu, mutta mitään näistä osa-alueista ei ole täysin hyväksytty. Pistemäärää ei pidä tulkita julkaisuluvaksi.

Alkuperäinen suoritusloki sisältää **51 muistikirjaa: 20 läpäisi, 22 epäonnistui ja 9 estyi, koska R ei ollut käytettävissä**. 42 Python-muistikirjasta 20 suoritettiin aluksi loppuun; tyhjät harjoitukset sisältyvät näihin raakalukuihin. Kohdennetuissa uusinta-ajoissa varmennettiin myöhemmin korjatut ratkaisut, palautettu aloitusrakenne, todelliset Flask-ennusteet, ONNX-päättely, tietovisailusovellus ja Docsify-navigointi. Tyhjän aloitusmallin läpäisy on vain jäsentimen/suorituksen savutesti, ei oppitunnin suorittaminen.

Yhdeksän kohdennettua korjaus-PR:ää avattiin. GitHub ilmoitti myöhemmin kaikkien yhdeksän yhdistetyiksi; yhdistämiset tapahtuivat tämän istunnon yhdistämiskomentojen ulkopuolella. Kaikki 25 aiemmin avointa PR:ää tarkistettiin päähaaran suojauksella; kahta suoritusta koskevaa tarkistusta päivitettiin niiden pitkien suoritusten valmistuttua. Alkuperäiset seitsemän issuea ovat yhä avoinna, ja niille on kirjattu ratkaisut sekä laadittu kommentit alla.

### 10 tärkeintä jäljellä olevaa riskiä ja päätöstä

1. **Arviointivuoto:** luokitteludata tasapainotetaan ennen alkuperäisen lähdekoodin koulutus-/testijakoa. #1069 sisältää varsinaisen korjauksen; sen yhdistetty Python-validointi kohteen #1070 kanssa onnistui, mutta se tarvitsee yhä ylläpitäjän tarkistuksen.
2. **Kieltenvälinen kelpuutus puutteellinen:** yhdeksää R-muistikirjaa ja yhdeksää Rmd-lähdettä ei suoritettu/eikä renderöity. R-pakettien yhteensopivuutta ja R:llä tuotettua HTML:ää ei voida sertifioida Python-ajojen perusteella.
3. **Vanhentuneet vahvistusoppimisrajapinnat:** #Gymnasium-ratkaisu PR:ssä 1087 suorittuu, mutta siirtymä on edelleen olemassa oleva toiminnallinen PR, joka vaatii tarkistuksen. Yhdessä stokastisessa ajossa keskimääräinen palkkio oli 190.17; se ei osoittanut, että CartPole-v1 olisi ratkaistu.
4. **Ratkaisematon tietoturvan työjono:** vertailutilanteessa oli 26 Dependabot- ja 60 koodiskannauksen hälytystä. Valittujen ympäristöjen paikalliset puhtaat auditoinnit eivät sulje näitä hälytyksiä eivätkä osoita koko tietovaraston turvallisuutta.
5. **Generoitu R-HTML:** 57 koodiskannauksen hälytystä koskee generoidun R-HTML:n/toimittajasisältöä. Generoi sisältö uudelleen tuetulla R-työkaluketjulla ja skannaa uudelleen; älä muokkaa käsin niputettuja/minimoituja kirjastoja.
6. **Ulkoisen datan esivaatimukset:** Hotelliarvostelujen ratkaisut edellyttävät erikseen hankittua Kaggle-aineistoa ja siitä johdettuja tiedostoja. Todennusta, lisensointia tai aineiston lataamisen esivaatimusta ei ohitettu.
7. **ARIMA-semantiikka:** Tuntikohtaisen/tensoriyhteensopivuuden korjaus on tehty, mutta README:n horisontti-/akselien korjaukset PR:ssä #1072 ovat erillinen tarkastuspäätös. Älä yhdistä lisäkohteita sisältävää taulukkoa PR:ssä #1065.
8. **Jäljellä olevat linkkiongelmat:** 29 yksilöllistä ulkoista kohdetta palautti aluksi virheen 404/tai 410, eikä 32 kohdetta voitu varmentaa. Yksitoista käytöstä poistunutta R-tietovisapäätepistettä korvattiin, mutta koko linkkikierrosta ei ajettu uudelleen yhdellä lopullisella yhdistetyllä versiolla.
9. **Automatisoidut tarkistukset puutteelliset:** nykyiset koontityönkulut eivät kelpuuta jokaista Python-/ja R-ratkaisua, aineiston esivaatimusta ja linkkiä jokaisessa PR:ssä. Tietovaraston automaattinen yhdistäminen on pois käytöstä; sitä ei ohitettu.
10. **Julkaisun alkuperätiedot perustuvat yhä mallipohjan artefakteihin:** SLSA-tulosteen yhteys on korjattu, mutta työnkulku luo edelleen paikkamerkkiartefakteja. Ylläpitäjän on valittava todelliset julkaistavat kohteet tai poistettava käyttämätön mallipohja.

### Ympäristö ja kattavuus

| Osa-alue | Mitattu tulos |
|---|---|
| Python | Eristetty Python 3.11.14 -ympäristö; lähdekoodin suoritus väliaikaisissa kopioissa |
| Testatun ydinkokonaisuuden paketit | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Muut testatut suoritusympäristöt | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / säiliö | `Rscript` ei käytettävissä; Dockerin Linux-moottori ei ollut käytettävissä. R 4.x:n tai devcontainer-koonnin toimivuudesta ei esitetä väitettä |
| Tietovisojen eheys | 52 englanninkielistä tietovisatunnusta, 156 kysymystä, täsmälleen yksi vastausavain kysymystä kohti |
| Linkkiluettelo | 1 409 poimittua linkkiesiintymää; 570 yksilöllistä ulkoista URL-osoitetta: 509 onnistui, 29 palautti HTTP 404/410, 32 estettyä/varmentamatonta; neljä aidosti puuttuvaa sisäistä kohdetta |
| Docsify | Versio 4.13.1 renderöity; juuritason sivupalkissa 19 linkkiä; regression-tools-oppitunnin navigointi renderöity 15 sivupalkkilinkillä ja tietovisatunnuksilla 9/10 |
| Sisällön tarkistus | Kohdennettu tekninen tarkistus epäonnistumisista, rajapinnoista, arviointijärjestyksestä, ennustesemantiikasta ja tietovisoista; ei jokaisen proosaväitteen, kaavion tai tekijätiedon tyhjentävä riippumaton varmennus |

Riippuvuuksien/tuontiluettelo kattaa Python-apuohjelmat ja muistikirjasolut, Pythonin riippuvuusluettelon, molemmat npm-luettelot,/lukitustiedostot ja R-kirjastojen määritykset. Alla olevat lukumäärät ja vanhentuneet rajapinnat ovat luotettavampia kuin oletus, että jokainen ilmoitettu riippuvuus olisi erikseen lukittu tai testattu.

## 2. Oppituntikohtaiset tulokset

Taulukossa erotetaan suoritettu ratkaisu harjoituksia sisältävästä aloitusmallista. **R estynyt** tarkoittaa, ettei R-muistikirjaa eikä vastaavaa Rmd-tiedostoa kelpuutettu. **E/K** tarkoittaa, ettei oppitunnilla ole vastaavaa muistikirjaa, ei sitä, että sen proosa olisi erikseen varmennettu.

Rikkinäisten linkkien sarake laskee yksilölliset ulkoiset kohteet, jotka palauttivat virheen 404/tai 410 alkuperäisessä tilannekuvassa kyseisen oppituntihakemiston sisällä. Nolla ei sulje pois estettyjä pyyntöjä, soft-404-sisältöä, yleisiä tietovisojen etusivulinkkejä tai puuttuvia sisäisiä kohteita. Kaikkien 26 arvioidun englanninkielisen oppitunnin README-tietovisa-parit korjattiin ja tarkistettiin vastaamaan kohteen #1097.

| Oppitunti | Ajot (Py/R) | Tarkkuusongelmat / Rajoitteet | Vanhentuneet rajapinnat | Rikkinäiset linkit, vertailutilanne | Toimenpide |
|---|---|---|---|---:|---|
| 1. Johdatus koneoppimiseen | E/K / E/K | Kolmen tietovisakäsitteen sanamuotoa piti täsmentää; ei väitetä, että kaikki koneoppiminen jäljittelisi aivoja | Kohdennetussa proosatarkistuksessa ei todettu mitään | 0 | #1104 muuttaa neljää englanninkielistä tietovisatekstiä |
| 2. Koneoppimisen historia | E/K / E/K | Kohdennetussa tarkastuksessa ei havaittu teknistä virhettä; historiallisia väitteitä ei lähteistetty uudelleen kattavasti | E/K | 0 | Tietovisan linkit korjattu; sisällön tarkistus jää jatkotoimeksi |
| 3. Oikeudenmukaisuus | E/K / E/K | Vastuullisen tekoälyn resurssien korvaavat linkit toimivat itsenäisesti varmennettuina | Käytöstä poistuneiden resurssien kohteet | 0 | #1046 tarkistettu; automaattinen yhdistäminen hylätty tietovaraston käytäntöjen vuoksi |
| 4. Koneoppimistekniikat | E/K / E/K | Kohdennettua virhettä ei todettu; tämä ei ole täydellinen tarkkuussertifiointi | E/K | 0 | Tietovisan linkit korjattu |
| 5. Regressiotyökalut | Ratkaisu läpäisi; palautetun aloitusmallin savutesti läpäisi / R estynyt | Tyhjän aloitusmallin on säilyttävä harjoituksena, ei kopioituna ratkaisuna | Python-ratkaisua estävää ongelmaa ei ole | 1 | #1096 yhdistetty; R-validointi vaaditaan yhä |
| 6. Regressiodata | Python-aloitusmallin/ratkaisu läpäisi / R estynyt | Uutta suoritusvirhettä ei todettu | Estävää Python-rajapintaongelmaa ei löytynyt | 0 | Säilytä ratkaisun tulosteen ja aloittelijan harjoituksen ero |
| 7. Lineaarinen / polynomiregressio | Python läpäisi / R estynyt | Ehdotettu korvaava kohde PR:ssä #1057 osoittaa lokaritmimuunnosta käsittelevään osioon | Resurssilinkki, ei mallin rajapinta | 3 | Ehdotus polynomiosion ankkuriksi julkaistiin kommenttina; #1048 kattaa useita R-linkkejä/kuviin |
| 8. Logistinen regressio | Python läpäisi / R estynyt | Uutta suoritusvirhettä ei todettu | Poistetulle pandas-dokumentaatiokohteelle tarvitaan oikein vastaava korvaava kohde | 1 | Säilytä mallin semantiikka; viimeistele R-/linkkien kelpuutus |
| 9. UFO-verkkosovellus | Ratkaisu läpäisi; aloitusmallin savutesti läpäisi / E/K | Todellisen ennusteen/ominaisuusjärjestystestit läpäisivät validoinnin/asennuskorjausten jälkeen; tarkkuudesta ei esitetä väitettä | Muuttumattomassa koulutusmuistikirjassa on yhä varoituksia | 0 | #1096 ja #1100 yhdistetty |
| 10. Johdatus luokitteluun | Ratkaisu läpäisi; myös uusinta-ajo ehdokaskorjauksilla / R estynyt | SMOTE on suoritettava alkuperäisen datan jaon jälkeen; vanha tasapainotettu CSV on luotava uudelleen | Arviointijärjestyksen korjaus, ei pelkkä syntaksikorjaus | 2 | #1069 tarkistettu; neljä yhdistettyä Python-ratkaisun ajoa läpäisi |
| 11. Ensimmäiset luokittelijat | Vertailuajo epäonnistui; ehdokasratkaisu läpäisi / R estynyt | Säilytä nimenomainen OvR-tarkoitus poistamalla samalla vanhentunut argumentti | Poistettu `multi_class` | 3 | #1070 + #1069:n yhdistetty ajo läpäisi; ei riippumatonta PR-haaran CI-tarkistusta |
| 12. Lisää luokittelijoita | Ratkaisu läpäisi; ehdokasajo läpäisi / R estynyt | Perii luokitteludatan/arviointijärjestysongelman | Erillistä estävää rajapintaongelmaa ei todettu | 2 | #1069; R ja lähdelinkit vaativat yhä kelpuutuksen |
| 13. Sovellettu luokittelu | Ratkaisu läpäisi; natiivi ja selaimessa tehty ONNX-päättely läpäisivät / E/K | Sama datavuodon huoli; päättelyn savutesti ei ole tarkkuuden validointia | Myös olemassa oleva selaimen CDN-suoritusympäristö latasi mallin | 0 | #1069 tarkistettu; soijakastikevektori tuotti tuloksen `japanese` molemmissa suoritusympäristöissä |
| 14. Klusteroinnin visualisointi | Vertailuajo epäonnistui; korjattu täydellinen ratkaisu läpäisi / R estynyt | Rajaa korrelaatio numeerisiin ominaisuuksiin | `corr` sekamuotoiset tyypit; seaborn `FacetGrid(size=...)` | 3 | #1098 yhdistetty; numeerisen/kuvaajan invarianssitarkistukset läpäisivät |
| 15. K-keskiarvot | Vertailuajo epäonnistui; korjattu täydellinen ratkaisu läpäisi / R estynyt | Testaajamuistikirja luokittelee jatkuvan kohteen virheellisesti; mallia ei tarkoituksella suunniteltu uudelleen | Seabornin sijaintiin perustuva `lineplot`; proosasolu merkitty Python-koodiksi | 2 | #1098 yhdistetty; kyynärpäämenetelmän/klusteritarkistukset läpäisivät; testaajan mallinnuksesta tarvitaan päätös |
| 16. Johdatus NLP:hen | E/K / E/K | NLTK-resurssit on asennettava Python-pakettien lisäksi | Korpuksen/resurssien esivaatimukset | 0 | Älä sekoita pakettien asennusta korpuksen asentamiseen |
| 17. NLP-tehtävät | E/K / E/K | Pelkkien proosaesimerkkien suorittamisesta ei esitetä kohdennettua väitettä | Käytöstä poistunut ulkoisen korpuksen/resurssikohde | 1 | Valmistele resurssille korvaava kohde |
| 18. Kääntäminen / tunnetila | Vertailutilanteesta puuttui paikallinen teksti; kaikki kuusi ratkaisusolua läpäisivät myöhemmin esivaatimusten täyttyessä / E/K | Julkiseen käyttöön vapaa kirja + `punkt_tab` vaaditaan; käännöspalvelun korvaava palvelu rajoitti pyyntöjä | Poistettu `TextBlob.translate()` proosasta | 0 | #1071/#1062 tarkistettu; riippuvuuden hyväksyntä ratkaisematta yksityisesti |
| 19. Hotelliarvostelut 1 | Aloitusmallin savutesti läpäisi; ratkaisun suoritus estyi esivaatimuksen vuoksi / E/K | Kaggle-aineisto vaaditaan; koko ratkaisua ei kelpuutettu | Rajapinnasta ei voida tehdä muuta päätelmää kuin aineiston estävä vaikutus | 0 | #1096 yhdistetty; hanki käyttöön sallittu aineisto ja aja uudelleen |
| 20. Hotelliarvostelut 2 | Aloitusmallin savutesti läpäisi; kolmen ratkaisun suoritus estyi esivaatimusten vuoksi / E/K | Lähde/suodatettu hotellidata vaaditaan; tulosteen tarkkuutta ei varmennettu | Rajapinnasta ei voida tehdä muuta päätelmää kuin aineiston estävä vaikutus | 0 | #1096 yhdistetty; suorita kaikki vaiheet sallitun aineiston valmistelun jälkeen |
| 21. Johdatus aikasarjoihin | Vertailuajo epäonnistui; koko korjattu ratkaisu läpäisi ajassa 46.25 s / E/K | Täsmälleen 26 304 rivin syöte säilyi, kuten varmennettiin | Isoilla kirjaimilla merkitty tuntitiheys | 0 | #1101 yhdistetty; kaikki apuohjelmakopiot katettu |
| 22. ARIMA | Vertailuajo epäonnistui; koko yhteensopivuusratkaisu läpäisi ajassa 581.67 s / E/K | Ennustehorisontin/proosan/akseliongelma on yhä erillinen; raportoitu MAPE riippuu ajosta | `H` tiheys, poistettu `as_matrix` | 0 | #1101 yhdistetty; #1072 tarkistettu, #1065:ssä pyydetään muutoksia |
| 23. SVR | Vertailuajo epäonnistui; ratkaisu läpäisi ajassa 45.81 s / E/K | Toimiva muistikirja päättyy tarkoituksella kohtaan `x_train, y_train = None`; kyseessä ei ole valmiin ratkaisun virhe | Poistettu `as_matrix`, tuntikohtaiset oletukset | 0 | #1101 yhdistetty; ominaisuusnimivaroitus on yhä olemassa |
| 24. Q-oppiminen | Vertailuajo epäonnistui; molemmat ehdokasratkaisut läpäisivät / E/K | Pääohjelma 78.5 s, tehtävä 156.9 s; stokastinen ajoitus ja tulokset eivät ole deterministisiä takuita | Poistettu `np.float`; README:n sisennys | 0 | #1088 tarkistettu lopullisen täyden ajon näytön perusteella |
| 25. Gym | Vertailuajo epäonnistui; ehdokasratkaisun täydellinen suoritus läpäisi ajassa 1 207.9 s / E/K | 100 000 koulutusjaksoa; arviointipalkkion keskiarvo 190.17/100 jaksoa, ei väitettä tehtävän ratkaisemisesta | Gymistä Gymnasiumiin; reset-/step-/render-rajapinnat | 1 | #1087 tarkistettu; yhdistä #1082; työpöytäkäyttöliittymää ei tarkistettu |
| 26. Tosielämän sovellukset | E/K / E/K | Kohdennettua teknistä virhettä ei todettu | Käytöstä poistetut käyttöönoton/segmentointiresurssit | 2 | Tietovisan linkit korjattu; resurssien valikointi vielä kesken |
| Ylimääräinen virheenjäljityksen jälkikirjoitus | E/K / E/K | Määriteltyä englanninkielistä tietovisaparia ei ole; älä keksi tai käytä uudelleen asiaankuulumattomia arviointitunnuksia | E/K | 0 | Opetussuunnitelman omistajan on päätettävä, onko kyseessä arvioitava oppitunti vai arvioimaton jälkikirjoitus |
| Täydennys: PyTorchin perusteet | Koko muistikirja suoritettiin onnistuneesti 18,6 sekunnissa / N/A | Suoritus ei ole kattava pedagogisen/sisällön laadunvarmistus | Testatussa PyTorchissa ei ole estäviä API-ongelmia | Katso juurihakemiston luettelo | Pidä erillään 26 klassisen koneoppimisen arvioinnista |

Kaikissa 27 oppitunnin/jälkikirjoituksen README-tiedostoissa oli tehtävän/haasteen/arvioinnin tai tietotestin merkintöjä. Tämä rakenteellinen tarkistus ei todista kunkin harjoituksen laatua tai kattavuutta. Juurihakemiston navigaatiossa luetellaan 25 numeroitua oppituntia ja kaksi jälkikirjoitusta, kun taas repositoriossa kuvataan 26 arvioitua oppituntia; selkeytä esitystapaa muuttamatta tekijätietoja tai keksimättä arviointeja.

### Sovelluksen tarkistukset

Flask-korjaukselle on kymmenen kohdennettua testiä, joissa käytetään mallia, joka on koulutettu varsinaisesta ratkaisumuistikirjasta tilapäisessä datapuussa. Testit kattavat kelvolliset/uudelleen järjestetyt/desimaalimuotoiset piirteet, täsmällisen kardinaliteetin sekä puuttuvan/ylimääräisen/päällekkäisen/ei-numeerisen/epä äärellisen/ja sallitun alueen ulkopuolisen syötteen, rajat mukaan lukien, mallin sijainnin toisesta työhakemistosta käynnistettäessä, puuttuvaa mallia koskevat ohjeet sekä suoran käynnistyksen ilman debug-tilaa. Vanhaa versionhallintaan tallennettua pickle-tiedostoa ei korvattu eikä esitetty siirrettävänä mallina.

luokitteluun käytetty ONNX-malli latautui ONNX Runtimessa 1.32.0 ja palautti tuloksen `thai` float32-nollavektorisyötteelle, jonka muoto oli `(1, 380)`. Myös varsinainen selainkäyttöliittymä latasi CDN-ajoympäristön/mallin: soijakastikkeen valitseminen tuotti tuloksen `japanese`, joka vastasi natiivia päättelyä, kun piirteen 327 arvo oli asetettu. Tyhjä valinta tuotti odotetun validointiviestin, eikä päättelyvirheitä tallentunut. Nämä ovat lataus-,/syöte-/tuloste- ja käyttöliittymän savutestejä, eivät tarkkuuden tai kaikkien syöteyhdistelmien validointia.

## 3. Ongelmanseuranta

Kaikki seitsemän avointa ongelmaa haettiin komennolla `gh issue list --state open --limit 500` sekä rakenteisine kenttineen. Kaikki seitsemän ovat edelleen aiheellisia alkuperäisen vertailutilanteen perusteella; mitään ei suljettu hiljaisesti vanhentuneena eikä merkitty korjatuksi vain siksi, että mahdollinen PR on olemassa.

Seuraavat kommentit ovat luonnoksia, eikä niitä ole julkaistu ongelmakommentteina. Tunnisteet ovat suosituksia, eivät väitteitä siitä, että tunnisteet olisi lisätty. Näihin julkisiin ongelmakommentteihin ei kuulu haavoittuvuustietoja.

| # | Otsikko | Luokka | Toistaminen / tila | Suositeltu toimenpide |
|---|---|---|---|---|
| #1084 | Tehtävän datalinkki ei toimi (Runollinen lisenssi / Emily Dickinson) | Rikkinäinen linkki / dataedellytys | Aiheellinen; PoetryDB:n korvaava päätepiste palautti 446 runotietuetta, ja paikallinen sentimenttianalyysin savutesti onnistui | Linkki #1085; ylläpitäjän tarkistus ja sulkeminen yhdistämisen jälkeen/vahvistettu |
| #1081 | 8-Vahvistusoppiminen/2-Gym vanhentunut | Virhe / riippuvuus | Aiheellinen vanhan API:n virhe; #1087:n ehdokas suoritetaan kokonaan | Yhdistä #1087/#1082; älä yhdistä migraatiota automaattisesti |
| #1063 | 7-Aikasarjat/2-ARIMA-virheet | Sisältö / ennusteen oikeellisuus | Aiheellinen horisontti-/kaavion ongelma on erillinen korjatusta pandas-yhteensopivuudesta | Tarkista #1072; suosi sitä #1065:n sijaan; pidä ongelma avoinna, kunnes semanttinen korjaus on vahvistettu |
| #1061 | translate-funktiota ei löydy TextBlobista | Virhe / poistettu API | Aiheellinen nykyisellä TextBlobilla; ehdotettu korvaaja kohtasi nopeusrajoituksen | Yhdistä #1071/#1062; riippuvuutta koskeva päätös pysyy yksityisenä |
| #1059 | multi_class käytössä opetusohjelmassa, vanhentunut sklearn 1.5:ssä | Virhe / poistettu API | Nykyinen ratkaisu epäonnistui; nimenomainen OvR-ehdokas onnistui | Tarkista #1070 yhdessä #1069:n kanssa; suosi sitä #1060 |
| #1056 | Polynomiregressioesimerkin linkki on vanhentunut | Rikkinäinen linkki | Aiheellinen; ehdotettu uusi sivu ratkaisee ongelman, mutta sen alaosio on väärä | Tee rivinsisäinen ehdotus kohteeseen #1057; sopiva pieni dokumentaatiotehtävä, jolla on jo aktiivinen PR |
| #1055 | SMOTE ennen train_test_split saastuttaa arvioinnin | Sisältö / arvioinnin oikeellisuus | Aiheellinen; synteettiset näytteet eivät saa päätyä testijakaumaan | Tarkista #1069, luo data uudelleen ja tarkista mittarit; ei sovellu mallinnukseen liittyväksi hyvän ensiaskeleen ongelmaksi |

**Luonnos ongelmalle #1084:** "Kiitos ilmoituksesta. Tehtävän aineistolinkki on vaihdettava. Tarkistin kohdassa #1085 ehdotetun PoetryDB-päätepisteen: JSON sisältää otsikot ja runorivit, ja tallennettua tiedostoa käyttävä/TextBlob-sentimenttiesimerkki toimii. Tarkistathan tämän rajatun korjauksen; ongelman tulisi pysyä avoinna, kunnes tehtävän päivitys on yhdistetty ja vahvistettu."

**Luonnos ongelmalle #1081:** "Vahvistettu nykyisillä riippuvuuksilla. Koko #1087-ratkaisu toimii nyt Gymnasiumilla, mukaan lukien sen 100 000 koulutusjaksoa ja GIF-tuloste päättömässä ympäristössä. Tämä vahvistaa suoritettavuuden, ei tehtävän ratkaisutulosta tai työpöytänäkymän renderöintiä. Yhdistä päällekkäiset #1082-muutokset ja sulje tämä vasta, kun migraatio on tarkistettu ja yhdistetty."

**Luonnos ongelmalle #1063:** "Vahvistettu. Yhteensopivuuskorjaukset kohdassa #1101 eivät yksinään ratkaise README-tiedoston ennustettavan kohteen ja kuvaajien semantiikkaa. #1072 käsittelee näitä huolia; #1065 puolestaan lisää kolmen askeleen horisontille ylimääräisen kohteen. Vahvista horisontit 1 ja 3 ja pidä README sekä ratkaisu yhdenmukaisina ennen tämän sulkemista."

**Luonnos ongelmalle #1061:** "Vahvistettu: nykyinen TextBlob ei enää tarjoa translate(). #1071 tarjoaa erillisen käännösriippuvuuden, kun taas #1062 tekee vanhasta kutsusta toimimattoman. Korvaavan palvelun pyyntöä rajoitettiin tarkistuksen aikana, joten sen ei väitetä olevan täysin pätevä. Ratkaiskaa tuetun valinnaisen palvelun toteutustapa ennen tämän sulkemista."

**Luonnos ongelmalle #1059:** "Vahvistettu nykyisessä scikit-learn-ympäristössä. Kun #1070 ja erillinen arviointijärjestyksen korjaus kohdassa #1069 otetaan käyttöön yhdessä, kaikki neljä Python-luokitteluratkaisua suoritetaan. Tämä on näyttö yhdistetystä korjausjoukosta, ei riippumaton PR:n HEAD-version CI-tulos. Tarkistakaa nimenomainen OneVsRestClassifier-muutos sen sijaan, että vanha ensisijainen kutsu säilytetään."

**Luonnos ongelmalle #1056:** "Vahvistettu. Kohdassa #1057 ehdotettu korvaava sivu on olemassa, mutta sen osio käsittelee logaritmimuunnosta eikä polynomiesimerkkejä. Rivinsisäinen ehdotus osoittaa nyt toimivaan polynomiregressioesimerkkien osioon. Tee tämä rajattu korjaus ja synkronoi luodut käännökset uudelleen englanninkielisestä lähteestä."

**Luonnos ongelmalle #1055:** "Vahvistettu. Jakaminen näytteiden tasapainottamisen jälkeen vaarantaa arviointijakauman. #1069 siirtää näytteiden tasapainottamisen koulutusdataan; kaikki neljä Python-ratkaisumuistikirjaa suoritetaan sen ja #1070:n kanssa. Luo alkuperäinen tasapainottamaton siivottu CSV uudelleen sen sijaan, että käyttäisit aiemmin tasapainotettua tiedostoa, ja tarkista syntyvät testijoukon mittarit ennen tämän sulkemista."

## 4. Pull requestien tarkistus

Alkuperäisessä luettelossa käytettiin `gh pr list --state open --limit 200`. Kaikki 25 olemassa olevaa PR:ää tarkistettiin laajuuden, HEAD-version, tarkistusten, CLA:n, ristiriitojen,/yhdistämistilan, luotujen käännösten ja iän osalta. Arviot julkaistiin vasta sen jälkeen, kun PR:n vahvistettiin olevan yhä avoinna tarkastetussa HEAD-versiossa; väärä polynomiosion ankkuri sai todellisen rivinsisäisen GitHub-ehdotuksen.

Alla oleva CI-sarake sisältää tarkistukset, jotka GitHub raportoi tallennetussa tilannekuvassa. Hyväksytty CLA- tai CodeQL-tarkistus ei tarkoita muistikirjan suorittamista. Alkuperäiset yhdistämistiedot ilmoittivat yhdistämisen olevan mahdollista mutta estetty/vaaditun tarkistuksen vuoksi; myöhemmissä luettelovastauksissa palautui toisinaan arvo `UNKNOWN`, mikä ei todista, että ristiriita tai tarkistusportti olisi poistunut.

Ikä ja toimettomuus ovat UTC-kalenteripäivien erot 9. joulukuuta 2026 asti. Ne laskettiin luonti-/ja päivitysajoista, jotka tallennettiin ennen näiden tarkistusten julkaisemista. Ne eivät ole kuluneita tunteja eivätkä syy sulkea muuten aiheellista korjausta automaattisesti.

<!-- PR_TABLE -->

| # | Otsikko | Ikä / toimettomat päivät | CI-tilannekuva | Riski | Päätös / varsinainen arvio |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Korjaa poistettu np.float ja sisennysvirhe tiedostossa 1-QLearning | 8 / 8 | lisenssi/cla: SUCCESS | Oppitunnin toiminnallinen muutos | Koko ehdokas suoritettiin; ihmisen tarkistus; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Siirrä 2-Gym-oppitunti vanhasta Gymistä Gymnasiumiin | 8 / 8 | lisenssi/cla: SUCCESS | Toiminnallinen migraatio; oppiminen ei ole determinististä | Koko ehdokas suoritettiin; yhdistä #1082; ihmisen tarkistus; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Korjaa tuntidatan lataus pandas 3:ssa | 8 / 8 | lisenssi/cla: SUCCESS | Osittainen yhteensopivuuskattavuus | Suosittele sulkemista; korvattu yhdistetyllä #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Palauta ladattava runokorpus NLP-sentimenttianalyysin tehtävään | 13 / 13 | lisenssi/cla: SUCCESS | Pieni datalähdettä koskeva dokumentaatiomuutos | Päätepiste/paikallinen sentimenttianalyysi tarkistettu; ylläpitäjän päätös; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Päivitä klusteroinnin README-koodi | 19 / 19 | lisenssi/cla: SUCCESS | Työnkulun laajuus vaihtelee; muistikirja virheellinen | Muutoksia pyydetty; pilko osiin/poista korvatut muutokset; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Siirrä Gym-esimerkit Gymnasiumiin | 31 / 18 | lisenssi/cla: QUEUED | Päällekkäinen toiminnallinen migraatio | Yhdistä kohteen kanssa #1087; erillistä HEAD-versiota ei suoritettu; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | ylläpitotehtävä(kansainvälistyminen): synkronoi käännökset uusimpien lähdemuutosten kanssa | 33 / 32 | Analysoi (toiminnot): SUCCESS; analysoi (javascript-typescript): SUCCESS; analysoi (python): SUCCESS; lisenssi/cla: QUEUED; CodeQL: SUCCESS | Luodut käännökset; muokkausalueen ulkopuolella | Käännösten ylläpitäjän tarkistus; ei automaattista yhdistämistä; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Korjaa ARIMA-ennustekohteet ja kuvaajien akselit | 33 / 0 | Analysoi (toiminnot): SUCCESS; analysoi (javascript-typescript): SUCCESS; analysoi (python): SUCCESS; CodeQL: SUCCESS; lisenssi/cla: SUCCESS | Ennusteen oikeellisuus | Ehdotettu horisontin/ja kuvaajan validointi; ihmisen tarkistus; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Korvaa poistettu TextBlob-käännös-API | 33 / 0 | Analysoi (toiminnot): SUCCESS; analysoi (javascript-typescript): SUCCESS; analysoi (python): SUCCESS; CodeQL: SUCCESS; lisenssi/cla: SUCCESS | Uusi palvelu/riippuvuus; ajonaikainen nopeusrajoitus | Ehdotetut muutokset; riippuvuutta koskeva yksityinen päätös odottaa; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Korvaa vanhentunut LogisticRegression multi_class parametri | 33 / 0 | Analysoi (toiminnot): SUCCESS; analysoi (javascript-typescript): SUCCESS; analysoi (python): SUCCESS; CodeQL: SUCCESS; lisenssi/cla: SUCCESS | Poistettu API; säilytä OvR-semanttiikka | Yhdistetyt Python-ajot onnistuivat; ihmisen tarkistus; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Käytä SMOTEA vasta koulutus- ja testidatan jakamisen jälkeen | 33 / 0 | Analysoi (toiminnot): SUCCESS; analysoi (javascript-typescript): SUCCESS; analysoi (python): SUCCESS; CodeQL: SUCCESS; lisenssi/cla: SUCCESS | Arviointivuoto / mittarit | Yhdistetyt Python-ajot onnistuivat; ihmisen/R-tarkistus; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Korjaa ARIMA-oppitunnin tulostaulukko ja kuvaajat | 33 / 33 | lisenssi/cla: SUCCESS | Virheellinen neljäs kohde | Muutoksia pyydetty; suosi #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Korjaa TextBlobin translate-esimerkki oppitunnissa 3-Translation-Sentiment | 35 / 33 | lisenssi/cla: SUCCESS | Harjoitus ei edelleenkään ole suoritettavissa | Yhdistä tuettu lähestymistapa kohteen kanssa #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Korjaa: multi_class parametrin vanhentumisvirhe | 38 / 32 | lisenssi/cla: SUCCESS | Vanhentunut pääkutsu säilytetty | Muutoksia pyydetty; suosi #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Korjaa polynomiregressioesimerkkien rikkinäinen linkki (#1056) | 41 / 33 | lisenssi/cla: SUCCESS | Väärä alaosion kohde | Muutoksia pyydetty; rivinsisäinen korvaava ehdotus julkaistu; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | lisenssi/cla: QUEUED | Juuriprojekti ei liity kokonaisuuteen eikä sitä ole integroitu | Suosittele sulkemista tai erillistä, rajattua ehdotusta; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Korjaa tyhjä muistikirja palauttamalla kelvollinen JSON-rakenne (#1010) | 62 / 33 | lisenssi/cla: QUEUED | Toimiva ratkaisu korvaa oppijan harjoituksen | Suosittele sulkemista; korvattu kohteella #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Korjaa rikkinäiset kuvapolut ja linkit R-ratkaisumuistikirjoissa | 63 / 33 | lisenssi/cla: SUCCESS | Dokumentaatiolinkit R-lähdetiedostoissa | Suosittele uudelleenpohjaamista; R-renderöinti ei ollut käytettävissä; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Ohjaa STAT 501 Polynomial Regression Examples -linkki nykyiselle sivulle | 72 / 33 | lisenssi/cla: SUCCESS | Luodut käännökset; väärä alaosio | Muutoksia pyydetty; yhdistä englanninkielinen korjaus; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Korvaa käytöstä poistettu Microsoft Responsible AI -linkki | 72 / 26 | lisenssi/cla: SUCCESS | Pieni resurssilinkin muutos | Suojattu automaattinen yhdistäminen hylätty; ylläpitäjän päätös; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | Korjaa vanhentunut pandas as_matrix käyttö | 88 / 33 | lisenssi/cla: SUCCESS | Osittainen/päällekkäinen apufunktiomuutos | Suosittele sulkemista; korvattu kohteella #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Lisää README-tiedostoon GitHub Codespaces -pika-aloitus ja opetussuunnitelman polkujen etenemissuunnitelma | 88 / 33 | lisenssi/CLA: HYVÄKSYTTY | Merkittävä asennusohjeiden/etenemissuunnitelman lisäys | Ehdotettu jako/vaatimusten selvennys; omistajan tarkistus; [KOMMENTTI](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | korjaa(dokumentaation): päivitä 2-Regression tools -muistikirjan tekstin muotoilu | 90 / 33 | lisenssi/CLA: JONOSSA | Toimiva esimerkki korvaa aloituspohjan | Suositus sulkea; korvautunut tällä: #1096; [KOMMENTTI](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Korvaa as_matrix() tällä to_numpy() taulukoille | 121 / 33 | lisenssi/CLA: HYVÄKSYTTY | Päällekkäinen keskitetyn apufunktion muutos | Suositus sulkea; korvautunut tällä: #1101; [KOMMENTTI](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Korvaa as_matrix() tällä to_numpy() yhteensopivuuden vuoksi | 121 / 33 | lisenssi/CLA: HYVÄKSYTTY | Vain yksi paikallinen apufunktio | Suositus sulkea; korvautunut tällä: #1101; [KOMMENTTI](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Yhdistämistoimet

Ainoa yhdistämisyritys tehtiin rajatusti `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, kun sen suppea laajuus ja korvaavat kohteet oli tarkistettu. GitHub hylkäsi yrityksen, koska automaattinen yhdistäminen ei ole käytössä tässä repositoriossa. Sen jälkeen ei tehty välitöntä yhdistämistä, vaihtoehtoisen yhdistämisrajapinnan käyttöä, pakkotyöntöä eikä suojausten ohitusta.

Tässä istunnossa ei yhdistetty automaattisesti merkittävän version siirtymää, työnkulun muutosta, luotua käännös-PR:ää eikä olennaista mallinnusmuutosta. GitHub ilmoitti myöhemmin äskettäin avattujen korjaus-PR:ien yhdistämisestä; niiden ajantasaiset tilat on lueteltu alla, mutta näitä ulkoisia yhdistämistoimia ei lueta tämän tarkistuksen ansioksi.

## 5. Tietoturvahavainnot ja rajoitukset

Arkaluonteiset skanneritiedot ja sovellettavuuden selvitykset säilytettiin istunnon yksityisissä aineistoissa. Julkisiin ongelmaraportteihin ei kirjattu haavoittuvuuksien yksityiskohtia. Yksityinen, MSRC:hen liittyvä triage-luonnos **ei ole** toimitettu tietoturvatiedote, eikä siinä väitetä skannerihavaintoja vahvistetuiksi hyödynnettävissä oleviksi haavoittuvuuksiksi.

Lähtötilanteessa oli **26 avointa Dependabot-hälytystä** (3 kriittistä, 8 vakavaa, 13 keskitasoista ja 2 vähäistä), **60 avointa koodin skannauslöydöstä** (43 vakavaa, 17 keskitasoista), eikä tallennetussa API-vastauksessa ollut salaisuuksien skannaukseen liittyviä hälytystietueita. Eri skannereiden lukemat menevät päällekkäin, eikä niitä pidä laskea yhteen hyödynnettävissä olevien haavoittuvuuksien määräksi. Tyhjä salaisuuksien skannauksen vastaus ei todista, ettei historiassa olisi salaisuuksia.

| Vakavuusaste | Alue | Havainto / näytön tila | Korjaus tai seuraava toimenpide | PR |
|---|---|---|---|---|
| KRIITTINEN / VAKAVA / KESKITASOINEN / VÄHÄINEN, skannerin määrittämä | Riippuvuushälytykset | Lähtötilanteen 26 hälytystä; koko repositorion vaikutuksia ja sulkemista ei ole vahvistettu | Skannaa yhdistetyt riippuvuusgraafit uudelleen; käsittele jäljellä olevat manifestikohtaiset hälytykset yksityisesti | #1102 korvaa kyselyn riippuvuusgraafin, ei kaikkia repositorion riippuvuuksia |
| VAKAVA / KESKITASOINEN, skannerin määrittämä | Koodin skannaus | Lähtötilanteen 60 hälytystä; 57 koskee luotua R HTML -sisältöä/toimittajasisältöä | Luo sisältö uudelleen tuetulla R-työkaluketjulla ja skannaa uudelleen; arvioi jäljellä olevat ensisijaiset tietueet yksityisesti | Ei yleisiä ohituksia eikä minifioitujen kirjastojen manuaalisia korjauksia |
| Riippuvuusauditoinnin havainto, ei väite hyödynnettävyydestä | Kyselyn npm-riippuvuusgraafi | Alkuperäinen auditointi: 41 havaintoa; uudessa lukitussa graafissa ei raportoitu havaintoja | Puhdas asennus, koonti, lint-tarkistus, kohdennetut testit ja kattava selainkierros läpäistiin | #1102 |
| VÄHÄINEN kovennus | Työnkulun nykyiset tunnusoikeudet | Lukitse/SLSA-koonnilta puuttui nimenomaiset vähimmäisoikeudet | Issue-lock-työnkululle rajattiin oikeus vain ongelmien kirjoittamiseen; koonnin oletusoikeudet muutettiin vain luku -oikeuksiksi; nykyiset alkuperätietojen oikeudet säilytettiin | #1103 |
| VÄHÄINEN oikeellisuus / eheys | Alkuperätietojen työnkulun tuloste | Tiivistevaihe tuotti eri avaimen kuin työnkulun tulosteen kuluttaja odotti | Yhdistä tuotettu `digests` avain ja tarkista tiedostojen todelliset tiivisteet | #1103; todelliset julkaisuartefaktit vaativat yhä päätöksen |
| Kovennus; etähyökkäystä ei ole vahvistettu | Paikallinen Flask-opas | Syöte/asennus/virheenkorjaustoiminta oli hauras; havaittiin vain luotetun paikallisen mallin lataaminen | Nimetyt, äärelliset/rajoiltaan tarkistetut ominaisuudet, selkeät virheet, deterministinen mallipolku ja käynnistys ilman virheenkorjaustilaa | #1100 |
| Vahvistamaton sovellettavuus | Valinnainen vain validointiin tarkoitettu riippuvuus | Historiallisen tietoturvatiedotteen avoin versioalue tuotti lisämerkinnän; myöhempien versioiden haitallisuutta ei vahvistettu | Lisäys poistettiin tietoturvatiedotetta vaientamatta; palautetun ympäristön auditointi ei raportoi havaintoja; yksityinen seuranta säilytettiin | Tässä tarkistuksessa ei lisätty kokeilusta uusia riippuvuuksia |
| Vahvistamaton | Juuren PDF-työkalut | Juuren npm-auditointi epäonnistui virheeseen "must provide string spec" sekä määritettyä että suoraa rekisteriyhteyttä käytettäessä | Korjaa/toista auditointi/työkaluketju erikseen; tulos ei ole puhdas | Ylläpitäjän seuranta |

Kaikki viisi tarkastettua nykyistä työnkulkua käyttivät jo commit-SHA-viittauksia toimintojen yhteydessä. Rajatussa lähdekoodin tarkistuksessa ei todettu `pull_request_target` käyttöä eikä epäluotettavan tapahtumailmaisun suoraa interpolointia komentotulkin komentoihin. Tämä ei ole kattava varmistus tuleville työnkulkumuutoksille tai kolmannen osapuolen toimintojen sisäiselle toiminnalle.

Lopullinen eristetyn ympäristön `pip-audit` raportti ei tunne haavoittuvuuksia **valinnaisen, vain validointiin tarkoitetun riippuvuuden poistamisen jälkeen**. Se ei todista aiemman suorituksen olleen turvallinen, vahvista artefaktien alkuperää, kata kaikkia mahdollisia oppijoiden asennuksia eikä korvaa GitHub-hälytysten käsittelyä. Luo väliaikaiset validointiympäristöt uudelleen ennen jatkotyötä epäluotettavien riippuvuuksien parissa.

### Tietoturvatarkistuksen yhteenvetomuoto

Alla kuvattu vahvistettu kovennushavainto on vakavuudeltaan vähäinen; kyseessä ei ole uusi todennettu hyödynnettävissä oleva haavoittuvuus. Pelkät skanneritietueet pidetään erillään tästä lähdekooditason havainnosta.

| # | Vakavuusaste | Tiedosto | Rivit | Haavoittuvuus | Varmuus |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ VÄHÄINEN | `.github/workflows/lock.yml` | 10–11, korjattu laajuus | Nimenomaiset vähimmäistunnusoikeudet puuttuivat; korjattu | 10/10 määritystä koskevaa havaintoa |

Ylläpitäjä valitsi tarkistuksen aikana vaihtoehdon "Fix all issues". Rajatut korjaukset toteutettiin; selvittämättä olevat skanneritulosten sovellettavuus, R-sisällön uudelleenluonti ja ympäristön kelpoisuus on jätetty nimenomaisesti avoimiksi sen sijaan, että ne esitettäisiin korjattuina haavoittuvuuksina.

## 6. Avatut korjaus-PR:t

Kukin korjaus käyttää erillistä haaraa/teeman mukaan ja säilyttää repositorion täydellisen käännös-PR-mallipohjan, jossa on N/A-konteksti. Englanninkielinen kyselyn lähdetiedosto osoitteessa `quiz-app/src/assets/translations/en.json` ei ole luotu juuren käännös. Muiden kielten kyselyjen lähdetiedostoja ei muokattu.

Alla olevat tilat ovat ajantasaisia tilannekuvia, eivät lupauksia tulevasta tilasta. Täydelliset näytöt ja jäljellä olevat rajoitukset on kuvattu kunkin PR:n tekstissä; raporttia tulee päivittää sen sijaan, että myöhempiä repositoriomuutoksia käsiteltäisiin hiljaisesti osana tätä tarkistusta.

<!-- FIX_PR_TABLE -->

| PR | Teema | Ajantasainen tila | Validointi |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Palauta neljä kelvollista, tyhjää aloitusmuistikirjaa | YHDISTETTY | Neljä nbformat-/linkki/nbconvert-savukokeen tarkistusta |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Linkitä README-tiedoston 26 englanninkielistä kyselyparia | YHDISTETTY | 52 ajantasaista otsikkoa/tunnusta; täsmällinen vain sisältöä koskeva sallittujen luettelo |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Klusteroi pandas-/seaborn-yhteensopivuus | YHDISTETTY | Kaksi täydellistä ratkaisua ja kuvaaja/klusterien invariantit |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Korjaa vanhat kyselylinkit englanninkielisissä R-lähdetiedostoissa | YHDISTETTY | 14 tiedostoa / 22 korvausta; 11 ajantasaista päätepisteotsikkoa |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flaskin ennustussyötteet ja paikallinen asennus | YHDISTETTY | 10 regressiotestiä varsinaisella mallilla |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Aikasarjojen apufunktioiden/latausyhteensopivuus | YHDISTETTY | Viisi apufunktiota, kolme kohdennettua testiä, kolme täydellistä ratkaisua |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Kyselyn Vue-/suorituksenaikainen ympäristö/koontiversioiden yhteensovitus | YHDISTETTY | Puhdas asennus, auditointi, testit/lint-tarkistus/koonti ja kattava DOM-kierros |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Työnkulun oikeudet ja alkuperätietojen tuloste | YHDISTETTY | Varsinainen Bash-tiivisteputki ja YAML-/rajoitusinvariantit |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Englanninkielisen aloitustason kyselyn oikeellisuus | YHDISTETTY | Vain neljä merkkijonoa; kyselyn eheys/lint-tarkistus/koonti |

Keskeiset tulokset:

- Neljästä nollatavuisesta aloitustiedostosta tehtiin kelvollisia, tyhjiä formaatin 4 muistikirjoja. Kaikki neljä läpäisivät nbformat- ja nbconvert-savukokeet; harjoituksiin ei kopioitu valmiita ratkaisuja eikä ulkoisia tietoaineistoja.
- Kaikki 52 arvioitua englanninkielistä README-kyselyn päätepistettä palauttivat HTTP 200 -vastauksen **ja odotetun kyselyn H1-otsikon**, eikä pelkkää SPA-varasivua. R-lähdetiedostojen jatkokorjaus teki 22 korvausta 14 tiedostossa ja tarkisti kaikki 11 erillistä päätepisteotsikkoa; R-koodin suoritusta ei väitetty.
- Molemmat klusterointiratkaisut suoritettiin numeerisen korrelaation, nykyaikaisen seaborn-version ja solutyyppien korjausten jälkeen. Tarkistettiin kymmenen kasvamatonta kulmakäyrän arvoa ja täydellinen kolmen klusterin määritys.
- Kaikki viisi aikasarjojen lataajan/apufunktiota säilyttivät täsmälliset tuntiarvot ja tensorien invariantit, myös useilla ennustehorisonteilla. Kolme täydellistä ratkaisua läpäisi; nykyiset ominaisuuksien nimien/kovarianssivaroitussuodattimen/rajoitukset on kirjattu #1101.
- Lopullinen kyselyiden tuotanto-DOM-kierros kattoi kaikki 52 englanninkielistä kyselyä, 156 oikean vastauksen napsautusta, 52 väärän vastauksen palautteen tarkistusta, yhden kyselyn kussakin seitsemässä kielialueessa, reittien nollaukset, suoran ranskankielisen kielialueen alustuksen, perityn avaimen kielialuevarmistuksen ja tuntemattoman reitin renderöinnin. Alikansioon julkaiseminen renderöi myös ranskankielisen sisällön oikealla reitittimen/resurssipohjalla.
- Myöhempi neljän merkkijonon kyselyn oikeellisuuskorjaus läpäisi eheystestit, lint-tarkistuksen ja koonnin. Aiemman 52 kyselyn selainkierroksen ei pidä väittää tapahtuneen näiden myöhempien sanamuotomuutosten jälkeen.

## 7. Ylläpitäjän päätökset ja jatkotoimet

Tässä tarkistuksessa ei suljettu ongelmia hiljaisesti, poistettu muiden osallistujien haaroja, muutettu tekijyyttä/tai lisensointia eikä muokattu luotuja käännöksiä käsin. Jäljellä olevat asiat ovat todellisia validoinnin/ja vastuunjaon rajoituksia, eivät väitteitä siitä, että puuttuva ennakkoehto olisi välttämättä koodivirhe.

Seuraavassa kelpuutuksessa tulee käyttää yhtä yhdistettyä revisiota sen jälkeen, kun tarkistetut korjaukset on otettu mukaan. Älä muodosta uutta täysin vihreää kokonaistulosta laskemalla yhteen eri haaroissa, ympäristöissä, tietoaineistoilla ja suorituskäytännöillä saatuja tuloksia.

| Päätös / työ | Vaadittu tulos |
|---|---|
| Luokittelumallinnus | Tarkista #1069/#1070 yhdessä, luo epätasapainoinen lähde-CSV uudelleen, suorita Python ja R uudelleen ja arvioi pidätetyn testijoukon mittarit |
| ARIMA-semantiikka | Tarkista #1072 kohdan jälkeen #1101; testaa horisontit 1/ja 3 sekä kuvaajat; sulje virheellinen vaihtoehto ylimääräisestä kohteesta vasta yhteisymmärryksen jälkeen |
| Vahvistusoppimisen siirto | Yhdistä #1087/#1082, tarkasta työpöytänäkymän renderöinti, dokumentoi oppimistulosten epädeterministisyys; harkitse #1088:a erikseen |
| Käännösharjoitus | Valitse tuettu valinnainen/riippuvuus yksityisen riippuvuustarkistuksen ja nopeusrajoitusten käsittelyn jälkeen; yhdistä #1071/#1062 |
| R-työkaluketju | Tarjoa R 4.x, CRAN-paketit ja R Jupyter -ydin; suorita yhdeksän R-muistikirjaa ja renderöi kaikki yhdeksän Rmd-lähdettä |
| Luotu R HTML | Luo uudelleen ja skannaa; säilytä skanneritulosten sovellettavuutta koskevat todisteet yksityisesti |
| Hotelliaineistot | Hanki tiedot niiden käyttöehtojen mukaisesti, luo edellytetyt suodatetut tiedostot ja suorita sitten kaikki hotelliarvostelujen vaiheet |
| Puuttuvat sisäiset/resurssilinkit | Tarkista #1048, ota käyttöön #1057:n tekstinsisäinen korjaus ja kokoa liitteessä luetellut jäljellä olevat ulkoiset resurssit |
| Arvioinnin rakenne | Päätä, arvioidaanko virheenetsintää; sovita yhteen 25 numeroitua oppituntia ja jälkikirjoitusta sekä 26 arvioinnin esitystapa; synkronoi lokalisoitu kyselyn lähde tarkoituksella |
| Julkaisu/PDF-työkalut | Korvaa SLSA-paikkamerkkikohteet todellisilla artefakteilla tai poista käyttämätön mallipohja; toista juuren PDF-koonnin/auditointi ennen kuin ilmoitat sen olevan tuettu |
| Yhdistämiskäytäntö | Pidä nykyinen kielto voimassa tai ota automaattinen yhdistäminen nimenomaisesti käyttöön repositorion tavanomaisen käytännön mukaisesti; älä koskaan kierrä sitä |
| Sisällön kattavuus | Viimeistele riippumaton kuvaaja-/proosa-/tekijyys- ja/Pythonin ja R:n saatavuuden tarkistus; rakenteelliset merkkihakut ja suoritus eivät varmista jokaisen selityksen oikeellisuutta |

### Ehdotettu CI, jota ei ole toteutettu eikä yhdistetty

Ehdota erillistä PR:ää/viikoittaiselle kelpuutustyönkululle osoitteessa `pull_request` ja viikoittaiselle aikataululle, oletusarvoisesti vain luku -oikeuksin, SHA-tunnisteilla lukituin toiminnoin sekä rajatuin rinnakkaisuuksin/ja aikakatkaisuin sekä epäonnistumisaineiston tallennuksella. Sen tulee suorittaa kyselyn puhdas asennus/testit/lint-tarkistus/koonti ja luotujen resurssien tarkistukset, linkkitarkistukset, valmiit Python-ratkaisut nbconvert-ohjelmalla sekä R-muistikirjat/ja Rmd tiedostot määritetyssä R 4.x -työssä.

Luokittele aloituspohjien paikkamerkit erikseen valmiista ratkaisuista. Tee ulkoisten tietoaineistojen vaatimukset selviksi ja käytä sallittuja välimuistissa olevia testiaineistoja tai erillisiä dataa käyttäviä töitä; älä koskaan tuota vihreää tulosta ohittamalla epäonnistuneita koodisoluja, vaientamalla varoituksia yleisesti tai käyttämällä huomaamatta eri tietoaineistoa. Pidä tunnistetiedot ja käyttörajoitetut tietoaineistot poissa fork-PR-suorituksista. Tämä kattava työnkulku on vain ehdotus; #1103 muokkaa kahta olemassa olevaa työnkulkua, ei tätä ehdotettua uutta porttia.

## Todisteet ja riippuvuusliite

Koneellisesti luettavat todisteet säilytetään istunnon yksityisissä aineistoissa: lähtötilanteen inventaario, kaikkien 51 muistikirjan tulokset/ajoitukset/lokit, poimitut linkkitulokset, lopulliset selainajon tulokset, ehdokas-PR-ajot, työnkulun tiivisteiden tarkistukset, riippuvuusversiot/vanhentuneet tulokset ja julkaistujen tarkistusten tunnukset. Raakamuotoiset tietoturvahälytysten JSON-tiedot, yksityiset tietoturvatiedoteluonnokset ja ladatut korpustiedot **eivät ole** mukana tämän raportin versionhallinnassa.

Alla olevissa luoduissa osioissa esitetään vain arkaluonteisuutta sisältämättömiä suorituksen/riippuvuus- ja/linkkitietoja. Estetty tai epäonnistunut tarkistus säilytetään tarkoituksella sen sijaan, että se korvattaisiin onnistumiselta näyttävällä yhteenvedolla.

<!-- GENERATED_EVIDENCE -->

### A. Riippuvuusinventaario ja versiopäätökset

Alla olevat Python-tuonnit yhdistetään jakelupaketteihin soveltuvin osin. Vakiokirjaston ja repositorion paikalliset moduulit erotellaan; tekstuaalinen tuonti-inventaario ei löydä kaikkia dynaamisesti ladattavia riippuvuuksia. Asennetut versiot kuvaavat eristettyä tarkistusympäristöä, eivät kaikille yhteistä versionlukitustiedostoa.

Koneellisesti luettava [riippuvuusinventaario](../../REVIEW_DEPENDENCIES.json) sisältää lähdekohtaiset tuonti-/R-pakettien vastaavuudet, kaikki molempien npm-lukitustiedostojen merkinnät (ilman rekisterin tunnistetietoja/URL-osoitteet), suorat manifestit, vaatimukset ja eristetyn validointiympäristön. Lukitustiedostojen SHA-256-arvot sitovat inventaarion tarkastettuihin tiedostoihin.

| Tuotu juurimoduuli | Jakelupaketti / asennettu versio | Lähdetiedostot |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Pythonin vakiokirjasto | 1 |
| `collections` | Pythonin vakiokirjasto | 5 |
| `common` | tietovaraston paikallinen moduuli | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Pythonin vakiokirjasto | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Pythonin vakiokirjasto | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Pythonin vakiokirjasto | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Pythonin vakiokirjasto | 2 |
| `random` | Pythonin vakiokirjasto | 8 |
| `rlboard` | tietovaraston paikallinen moduuli | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Pythonin vakiokirjasto | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Pythonin vakiokirjasto | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Pythonin vakiokirjasto | 4 |
| `zipfile` | Pythonin vakiokirjasto | 4 |

Ainoa tarkastelun laajuuden piirissä löytynyt seurattu Pythonin riippuvuusvaatimustiedosto on `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, eikä siinä ole versiorajauksia. Muut oppitunnit perustuvat ohjeissa annettuihin/tuonteihin täydellisen yhteisen lukitustiedoston sijaan.

**R:n suorien pakettien luettelo:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Versioiden/vanhentuneisuutta ei tarkistettu R:n puuttuessa; näiden meta-pakettien asentamia riippuvuuspaketteja ei ole erikseen lukittu tässä.

| npm-manifesti | Suora riippuvuus | Ilmoitettu versioalue |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Sekä juurihakemiston että visailun lukitustiedostot käytiin läpi. Juuren PDF-manifestissa ilmoitetaan docsify-to-pdf 0.0.5; rekisterin mukaan myös uusin versio on 0.0.5, mikä ei kuitenkaan osoita, että sen transitiivinen riippuvuusgraafi tai PDF:n suoritus olisi turvallinen. Auditoinnin epäonnistuminen on yhä ratkaisematta.

| npm outdated -komennon ilmoittama visailun riippuvuus | Nykyinen | Toivottu | Rekisterin uusin |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vuen/kääntäjän versiota 3.6 RC ja Vue I18n 12 alphaa ei otettu käyttöön. Router 5 ja ESLint 10 ovat muita ehdokkaita suurversiopäivityksiksi; niitä ei päivitetty huomaamatta eikä niitä esitetä Router 4:n / ja ESLint 9:n validoinnissa testattuina. Kaikki nykyiset ilmoitetut versioalueet täyttyivät. Ainoa vanhentuneeksi ilmoitettu asennettu Python-paketti oli mpmath 1.3.0, kun uusin on 1.4.1; asennettu SymPy edellyttää versiota `mpmath>=1.1.0,<1.4`, joten sokkona tehty päivitys rikkoisi tämän rajoitteen.

**Vanhentuneita/ja poistettuja rajapintoja jäljiteltiin::** sklearn `multi_class`; pandasin tuntitiheys `H` ja `as_matrix`; NumPyn `np.float`; sekatyyppiset `corr`; seabornin `FacetGrid(size=...)` ja paikkasidonnaiset `lineplot`; TextBlobin `translate`; vanhat Gymin reset-/step-/render-sopimukset. Tarkastelluista englanninkielisistä aikasarjalähteistä ei löytynyt `mean_squared_error(squared=...)` kutsua, joten korvaavaa toteutusta ei tehty arvailun perusteella.

**Selaimen/CDN-riippuvuudet:** Docsify 4.13.1 havaittiin suorituksen aikana. Keittiösovelluksen HTML viittaa ONNX Runtime Web 1.9.0:aan. Varsinainen selainkäyttöliittymä latasi kyseisen ajonaikaisen/mallin, hylkäsi tyhjän valinnan ja palautti arvon japanese soijakastikkeelle, mikä vastasi natiivia ONNX-päättelyä. Nämä savutestit eivät todista kaikkien yhdistelmien, tarkkuuden, CDN:n eheyden tai tulevien selainversioiden tuen toimivuutta.

### B. Alkuperäisten muistikirjojen suoritusten yhteenveto

Nämä ovat alkuperäisen lähtötilanteen tuloksia, eivät riippumattomien korjausten jälkeisiä päivitettyjä kokonaismääriä. Kestot ovat muistikirjakohtaisia prosessiaikoja, eivät yhteenlaskettavaa seinäkelloaikaa.

| Muistikirja | Lähtötilanteen tulos | Sekuntia |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | epäonnistui | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | estynyt – R ei käytettävissä | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | onnistui | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | onnistui | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | estynyt – R ei käytettävissä | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | onnistui | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | onnistui | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | estynyt – R ei käytettävissä | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | onnistui | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | onnistui | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | estynyt – R ei käytettävissä | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | onnistui | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | epäonnistui | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | onnistui | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | onnistui | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | estynyt – R ei käytettävissä | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | onnistui | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | onnistui | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | estynyt – R ei käytettävissä | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | epäonnistui | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | onnistui | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | estynyt – R ei käytettävissä | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | onnistui | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | onnistui | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | onnistui | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | onnistui | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | estynyt – R ei käytettävissä | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | epäonnistui | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | onnistui | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | estynyt – R ei käytettävissä | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | epäonnistui | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | epäonnistui | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | epäonnistui | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | epäonnistui | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | epäonnistui | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | epäonnistui | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | epäonnistui | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | epäonnistui | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | epäonnistui | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | epäonnistui | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | onnistui | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | epäonnistui | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | onnistui | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | epäonnistui | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | epäonnistui | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | epäonnistui | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | epäonnistui | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | epäonnistui | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | epäonnistui | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | epäonnistui | 41.7 |
| `PyTorch_Fundamentals.ipynb` | onnistui | 18.6 |

Myös yhdeksän Rmd-lähdettä luetteloitiin, mutta niitä ei renderöity. Raakavirheet, varoitukset ja suoritetut kopiot eivät ole julkisia. Osa alkuperäisistä muistikirjoista vaimentaa varoitukset sisäisesti, joten varoitusten kerääminen ei ole kattavaa. Windowsin/Jupyterin tapahtumasilmukan ilmoituksia ja harmittomia mallivaroituksia ei merkitty virheellisesti onnistuneiksi vanhentuneiden ominaisuuksien korjauksiksi.

### C. Ulkoiset kohteet, jotka palauttavat 404-virheen/410 lähtötilanteessa

HTTP-tila on tilannekuva, eikä se todista kohteen pysyvää poistumista käytöstä. URL-osoitteet esitetään koodina, jotta tässä näyttöliitteessä ei esitetä tiedossa olevia virheellisiä kohteita suositeltuina oppimislinkkeinä. Yksitoista käytöstä poistettua R-visailun kohdetta korvattiin #osoitteessa 1099; loput lähtötilanteen kohteet on yhä kuratoitava ja/tarkistettava uudelleen.

| Tila | Alkuperäinen kohde |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Neljästä puuttuvasta sisäisestä viittauksesta kaksi olivat regressiotestien R-notebookin kuvapolkuja (`../images/slope.png`, `../images/calculation.png`) ja puuttuva `https://` janitor-URL-osoitteessa R-notebookissa ja Rmd:ssä. #1048 kattaa nämä ja niihin liittyvät aiempien oppituntien polut; sitä ei ole käsitelty jo yhdistettynä.

### D. Toistettavien komentoperheiden rajat

Säilytetyt istuntoskriptit kirjaavat tarkat argumentit ja kertakäyttökopioiden valmistelun. Seuraavat ovat komentoperheitä, eivät väite siitä, että jokainen valinnainen suoritus olisi onnistunut.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Yllä olevat kyselykomennot toimivat uudessa graafissa; tuotantoaineiston testi meni läpi kahdesti. Dokumentoitu `/ml-test/` peruspolun koonti ja selainreitti menivät myös läpi. Vanha, jäädytetty PR-1089-välityspalvelimen testivaljakko ei ole yleinen Viten testi, eikä sen väitetty läpäisseen uuden sovelluksen testejä.

Ehdokkaiden luokittelu/vahvistusoppimisajot suoritettiin kertakäyttökopioissa. Asennuskomennot jätettiin pois, jotta yhteistä validointiympäristöä ei muutettaisi; asennuksen ja/tuonnin yhdistävät solut säilyttivät tuontinsa. Koulutussilmukoita ei lyhennetty. Alkuperäinen ohitettuun tuontiin liittynyt Gym-virhe ja lyhyen budjetin aiheuttama Q-learning-aikakatkaisu olivat korjattavissa olevia testivaljakon/budjettiongelmia; lopulliset kokonaissuoritusten tulokset on kirjattu erikseen, eikä niitä ole pyyhitty pois.

Sentimenttianalyysin ratkaisu läpäisi myöhemmin kaikki kuusi solua sen jälkeen, kun paikallinen, public domain -käyttöön kuuluva Project Gutenbergin kirja 1342 oli valmisteltu ja NLTK:n `punkt_tab` resurssi asennettu. Tätä paikallista aineistoa ei toimitettu mukana, eikä se ole sama asia kuin onnistunut ulkoisen käännöspalvelun pyyntö, johon tuli nopeusrajoitus.

Juurihakemiston npm audit epäonnistui; R:n renderöinti/ytimen suoritukset, säilön koonti, hotelli-arvostelujen täydet ratkaisut sekä yksi yhtenäinen korjausten jälkeinen koko sisällön uudelleensuoritus ovat yhä keskeneräisiä. Nämä puutteet estävät väittämästä, että kaikki olisi mennyt läpi tai että kaikki tietoturvaongelmat olisi korjattu.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->