# Luotujen R-oppituntien HTML:n suojaaminen

Versionhallintaan tallennetut `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
sekä `lesson_12.html` sisältävät Bootstrap 3.3.5:n ja jQuery UI 1.11.4:n (oppitunneissa 1–2) tai
1.13.2 (oppitunneissa 4, 11–12). Nämä ovat paikallisia, kohdennettuja toimittajakorjauksia, eivät
ylävirran kirjastojen päivitys. Olemassa olevat lisenssi-ilmoitukset säilytetään.

Kun olet renderöinyt jonkin niiden viereisistä `.Rmd` tiedostoista komennolla `rmarkdown::render`, suorita
nämä komennot repositorion juuresta (Node.js 18 tai uudempi):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Komento käsittelee viittä komentosarjassa erikseen määritettyä polkua. Se säilyttää
rivinvaihdot, oppituntien sisällön, tyylit, navigoinnin ja upotetun lähdekoodin lataus-
sisällön. Toistuva suoritus ei tee muutoksia. Komento tarkistaa jokaisen syötteen ennen
päällekkäiset käyttöliittymän korjauskuviot,/ja epäonnistuu sen sijaan, että ohittaisi huomaamatta muuttuneen toimittajapaketin.
Kun renderöintityökalut muuttavat näitä paketteja, tarkista niiden uusi koodi ennen odotetun
tiivisteen tai korjauskuvioiden päivittämistä. Bootstrapin SHA-256-sormenjälki tarkistetaan
muuntamalla CRLF-rivinvaihdot LF-muotoon, joten sekä renderöinnin että työkopion rivinvaihdot toimivat.
Kun renderöintityökalut muuttavat näitä paketteja, tarkista niiden uusi koodi ennen odotetun tiivisteen tai korjauskuvioiden päivittämistä. Bootstrapin SHA-256-sormenjälki tarkistetaan muuntamalla CRLF-rivinvaihdot LF-muotoon, joten sekä renderöinnin että työkopion rivinvaihdot toimivat.

## Paikallisten korjausten käytäntö

- Käyttöliittymän välilehdet escapettavat kenoviivat **ennen** välimerkkejä. Vanhan käyttöliittymän radioryhmittely
  vertaa DOM-nimiä kirjaimellisesti sen sijaan, että sijoittaisi ne valitsimiin,
  säilyttäen nykyisen lomake- ja lomakkeettoman rajauksen.
- Bootstrapin hälytys-, karuselli-, supistus-, pudotusvalikko-, modaali- ja välilehtikohteissa käytetään
  vain valitsimia käyttäviä hakuja HTML:ää käsittelevien jQuery-merkkijonojen muodostamisen sijaan.
  Välilehdet hyväksyvät edelleen olemassa olevat DOM-/jQuery-kohteet.
- Työkaluvihjeiden/ja ponnahdusikkunoiden näkymäalueet ja affix-kohteet käsittelevät merkkijonoja valitsimina säilyttäen
  DOM-, jQuery- ja oletusarvoiset window-kohteet. Näkymäalueen takaisinsoitot suoritetaan edelleen
  kerran alkuperäisellä kontekstilla ja argumentilla; merkkijonotuloksissa käytetään myös vain valitsimia käyttävää
  hakua.
- Vanhan käyttöliittymän sijoittelussa merkkijono `of` kohteita käsitellään valitsimina, kuten
  uudemmassa mukana toimitetussa käyttöliittymäversiossa. Molemmat käyttöliittymäversiot käyttävät myös vain valitsimia käyttävää hakua
  merkkijonoille `within` säilöissä säilyttäen elementti-, window- ja document-
  säiliöt. Vanha sijoittelutoiminto käyttää nollasiirtymiä window-/ja document-
  säiliöille, jolloin vältetään elementeille tarkoitettu jQueryn `offset()` kutsu näille objekteille.
- Työkaluvihjeiden otsikot ja ponnahdusikkunoiden otsikot/sekä sisältö ovat **pelkkää tekstiä**, mukaan lukien arvot
  DOM-attribuuteista tai takaisinsoitoista, myös silloin, kun `html: true` tai `data-html="true"`
  annetaan. Merkintä näytetään kirjaimellisesti. Bootstrapin oletusarvoinen työkaluvihjeiden/ja ponnahdusikkunoiden
  mallin muodostus säilytetään; mukautetut mallit ovat edelleen luotettua koodia.

Nämä ovat kerroksellisen suojauksen muutoksia seitsemään puutteelliseen escapointiin liittyvään ja kolmeenkymmeneen
Bootstrapin DOM-käsittelyyn liittyvään vakavaan havaintoon sekä kahteentoista keskivaikeaan
näkymäalue-, affix- ja vanhan sijoittelutoiminnon havaintoon. Myös läheisesti liittyvää `within`
säilöjen käsittelyä on vahvistettu. Näillä staattisilla sivuilla ei ole vahvistettu hyökkääjän hallitsemaa syöttöpolkua.
Nykyaikaisen käyttöliittymän jo suojattu `of` käsittely sekä
vain fragmentteihin perustuva sijainninavigointi ovat ennallaan; niiden kahdeksan hälytystä vaikuttavat
vääriltä positiivisilta, eivätkä ne ole syy suojauksen poistamiseen. Näiden tarkistusten läpäiseminen
ei osoita CodeQL-hälytysten ratkenneen; varmista se erikseen suorittamalla CodeQL uudelleen.
Tämä komento ei hylkää yhtäkään hälytystä.

## Validointi

Riippuvuudettomat Node-testit tarkistavat varsinaisen upotetun JavaScriptin syntaksin ja vertaavat
muuta kuin toimittajakoodia Gitiin `HEAD`, ja tarkistavat uudelleensuorituksen sekä odottamattoman syötteen hylkäämisen. Jos Chrome tai Edge on asennettu, testit suorittavat myös
varsinaiset **upotetut toimittajaskriptit
päättömässä Chromiumissa: vaaralliset merkkijonot, kirjaimelliset** valitsimien
radioryhmien nimet, tavallinen kohdenavigointi, kelluva sisällysluettelo,/työkaluvihjeiden ja ponnahdusikkunoiden tekstikäytäntö, näkymäalueen takaisinsoitot, affix-asetukset, sijoittelun
kohteet/ja säilöt sekä lähdekoodin latauksen
tiedostonimi/ja sisältö./Testit tunnistavat tavalliset Windowsin Chrome-

ja Edge-asennukset tai käyttävät suoritettavan tiedoston/polkua kohdassa
. Selain testit ohitetaan nimenomaisesti, jos sopivaa selainta ei löydy; `R_HTML_BROWSER`ohitus ei ole selaimella tehtyä validointia. Selainajurit ja eristetyt profiilit
luodaan kohteeseen
ja poistetaan sen jälkeen. Testien suorittaja edellyttää selaintestiraportin valmistumista 40 sekunnissa ja lopettaa vain eristettyä profiilia käyttävät `.github\tests` prosessit, joten taustalla toimivat selaimen
kaatumiskäsittelijäprosessit eivät voi jättää
testiä odottamaan loputtomiin. R:ää, R Markdown -renderöintiä eikä CodeQL:ää/suoriteta tässä testikokonaisuudessa.
testiä odottamaan loputtomiin. R:ää, R Markdown -renderöintiä eikä CodeQL:ää ei
suoriteta tässä testikokonaisuudessa.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->