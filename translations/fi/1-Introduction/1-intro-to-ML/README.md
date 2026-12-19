# Johdatus koneoppimiseen

## [Ennakkotietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Koneoppiminen aloittelijoille – johdatus koneoppimiseen aloittelijoille](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Napsauta yllä olevaa kuvaa, niin näet lyhyen videon, jossa tämä oppitunti käydään läpi.

Tervetuloa tälle klassisen koneoppimisen kurssille aloittelijoille! Olitpa sitten täysin uusi aiheen parissa tai kokenut koneoppimisen osaaja, joka haluaa kerrata jotakin osa-aluetta, olemme iloisia, että liityt joukkoomme! Haluamme luoda ystävällisen lähtökohdan koneoppimisen opiskeluusi ja ottaisimme mielellämme vastaan palautettasi, vastaisimme siihen ja hyödyntäisimme sitä [palaute](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Johdatus koneoppimiseen](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Napsauta yllä olevaa kuvaa, niin näet videon, jossa MIT:n John Guttag esittelee koneoppimista

---
## Koneoppimisen aloittaminen

Ennen tämän oppimateriaalin aloittamista sinun on valmisteltava tietokoneesi niin, että voit suorittaa muistikirjoja paikallisesti.

- **Määritä tietokoneesi näiden videoiden avulla**. Seuraavien linkkien avulla opit [asentamaan Pythonin](https://youtu.be/CXZYvNRIAKM) järjestelmääsi ja [ottamaan käyttöön tekstieditorin](https://youtu.be/EU8eayHWoZg) kehitystyötä varten.
- **Opiskele Pythonia**. Suosittelemme myös, että sinulla on perustiedot kielestä [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), joka on datatieteilijöille hyödyllinen ohjelmointikieli ja jota käytämme tällä kurssilla.
- **Opiskele Node.js:ää ja JavaScriptiä**. Käytämme kurssilla muutaman kerran myös JavaScriptiä verkkosovellusten rakentamiseen, joten sinun on asennettava [node](https://nodejs.org) ja [npm](https://www.npmjs.com/) sekä otettava käyttöön [Visual Studio Code](https://code.visualstudio.com/) sekä Python- että JavaScript-kehitystä varten.
- **Luo GitHub-tili**. Koska löysit meidät täältä [GitHubista](https://github.com), sinulla saattaa jo olla tili. Jos ei, luo sellainen ja tee tästä oppimateriaalista oma haarasi. (Voit myös antaa meille tähden 😊)
- **Tutustu Scikit-learniin**. Tutustu [Scikit-learniin](https://scikit-learn.org/stable/user_guide.html), koneoppimiskirjastokokoelmaan, johon viittaamme näissä oppitunneissa.

---
## Mitä koneoppiminen on?

Termi ”koneoppiminen” on nykyään yksi suosituimmista ja useimmin käytetyistä termeistä. On varsin todennäköistä, että olet kuullut sen ainakin kerran, jos tunnet teknologiaa jossain määrin ja alasta riippumatta. Koneoppimisen toimintaperiaatteet ovat kuitenkin useimmille ihmisille mysteeri. Aihe voi joskus tuntua aloittelijasta ylivoimaiselta. Siksi on tärkeää ymmärtää, mitä koneoppiminen oikeastaan on, ja tutustua siihen vaihe vaiheelta käytännön esimerkkien avulla.

---
## Hypen käyrä

![koneoppimisen hypen käyrä](../../../../translated_images/fi/hype.07183d711a17aafe.webp)

> Google Trends näyttää termin ”koneoppiminen” viimeaikaisen ”hypen käyrän”

---
## Salaperäinen maailmankaikkeus

Elämme maailmankaikkeudessa, joka on täynnä kiehtovia mysteerejä. Suuret tiedemiehet, kuten Stephen Hawking, Albert Einstein ja monet muut, ovat omistaneet elämänsä merkityksellisen tiedon etsimiselle, jotta he voisivat paljastaa ympäröivän maailman salaisuuksia. Oppiminen kuuluu ihmisyyteen: lapsi oppii uusia asioita ja löytää ympäröivän maailman rakenteita vuosi vuodelta kasvaessaan aikuiseksi.

---
## Lapsen aivot

Lapsen aivot ja aistit havainnoivat ympäristön tapahtumia ja oppivat vähitellen elämän piileviä lainalaisuuksia, joiden avulla lapsi voi muodostaa loogisia sääntöjä oppimiensa mallien tunnistamiseen. Ihmisaivojen oppimisprosessi tekee ihmisistä tämän maailman kehittyneimpiä eläviä olentoja. Jatkuva oppiminen piileviä malleja löytämällä ja niiden pohjalta innovoimalla auttaa meitä kehittymään yhä paremmiksi koko elämämme ajan. Tämä oppimiskyky ja kehittyvä kyvykkyys liittyvät käsitteeseen nimeltä [aivojen plastisuus](https://www.simplypsychology.org/brain-plasticity.html). Pintapuolisesti tarkasteltuna ihmisaivojen oppimisprosessin ja koneoppimisen käsitteiden välillä voi nähdä motivoivia yhtäläisyyksiä.

---
## Ihmisaivot

Ihmisen [aivot](https://www.livescience.com/29365-human-brain.html) havainnoivat todellista maailmaa, käsittelevät havaittua tietoa, tekevät järkeviä päätöksiä ja toimivat tilanteen mukaan. Tätä kutsumme älykkääksi käyttäytymiseksi. Kun ohjelmoimme koneeseen älykkään käyttäytymisprosessin jäljitelmän, sitä kutsutaan tekoälyksi (AI).

---
## Muutamia käsitteitä

Vaikka käsitteet menevät helposti sekaisin, koneoppiminen (ML) on tärkeä tekoälyn osa-alue. **Koneoppimisessa käytetään erikoistuneita algoritmeja merkityksellisen tiedon löytämiseen ja havaituista tiedoista piilevien mallien tunnistamiseen järkevän päätöksenteon tueksi**.

---
## Tekoäly, koneoppiminen ja syväoppiminen

![Tekoäly, koneoppiminen, syväoppiminen ja datatiede](../../../../translated_images/fi/ai-ml-ds.537ea441b124ebf6.webp)

> Kaavio tekoälyn, koneoppimisen, syväoppimisen ja datatieteen välisistä suhteista. Infografiikan laatinut [Jen Looper](https://twitter.com/jenlooper) inspiraationa [tämä grafiikka](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Käsiteltävät aiheet

Tässä oppimateriaalissa käsittelemme vain koneoppimisen keskeisiä käsitteitä, jotka aloittelijan on hyvä tuntea. Opiskelemme niin sanottua ”klassista koneoppimista” pääasiassa erinomaisen Scikit-learn-kirjaston avulla, jota monet opiskelijat käyttävät perusteiden opetteluun. Tekoälyn tai syväoppimisen laajempien käsitteiden ymmärtäminen edellyttää vankkoja koneoppimisen perusteita, ja siksi haluamme tarjota tämän oppimateriaalin.

---
## Tällä kurssilla opit:

- koneoppimisen keskeiset käsitteet
- koneoppimisen historia
- koneoppimisen ja oikeudenmukaisuuden
- koneoppimisen regressiomenetelmät
- koneoppimisen luokittelumenetelmät
- koneoppimisen klusterointimenetelmät
- koneoppimisen luonnollisen kielen käsittelymenetelmät
- koneoppimisen aikasarjaennustemenetelmät
- vahvistusoppimisen
- koneoppimisen tosielämän sovellukset

---
## Mitä emme käsittele

- syväoppiminen
- neuroverkot
- tekoäly

Oppimisen helpottamiseksi vältämme neuroverkkojen monimutkaisuudet, ”syväoppimisen” eli monikerroksisten mallien rakentamisen neuroverkoilla sekä tekoälyn käsittelyn; näitä aiheita käsittelemme toisessa oppimateriaalissa. Julkaisemme myös myöhemmin datatieteen oppimateriaalin, jossa keskitytään tämän laajemman alan kyseiseen osa-alueeseen.

---
## Miksi opiskella koneoppimista?

Järjestelmien näkökulmasta koneoppiminen määritellään sellaisten automatisoitujen järjestelmien luomiseksi, jotka voivat oppia tiedoista piileviä malleja älykkään päätöksenteon tueksi.

Tätä ajatusta on innoittanut väljästi se, miten ihmisaivot oppivat asioita ulkomaailmasta havaitsemansa tiedon perusteella.

✅ Pohdi hetki, miksi yritys haluaisi käyttää koneoppimisstrategioita sen sijaan, että se loisi kiinteästi koodattuihin sääntöihin perustuvan järjestelmän.

---
## Miksi tiedon laatu on tärkeää

Laadukas tieto parantaa mallin suorituskykyä. Heikkolaatuinen tai kohinainen tieto voi johtaa epätarkkoihin ennusteisiin myös kehittyneitä koneoppimisalgoritmeja käytettäessä.

---
## Koneoppimisen sovellukset

Koneoppimista sovelletaan nykyään lähes kaikkialla, yhtä laajasti kuin yhteiskunnissamme liikkuvaa tietoa, jota älypuhelimemme, verkkoon liitetyt laitteemme ja muut järjestelmämme tuottavat. Tutkijat ovat tarkastelleet huippuluokan koneoppimisalgoritmien valtavaa potentiaalia ja selvittäneet, miten niiden avulla voitaisiin ratkaista moniulotteisia ja monialaisia tosielämän ongelmia erittäin tuloksellisesti.

---
## Esimerkkejä koneoppimisen sovelluksista

**Koneoppimista voi käyttää monin tavoin**:

- Sairauden todennäköisyyden ennustamiseen potilaan sairaushistorian tai tutkimusraporttien perusteella.
- Säätietojen hyödyntämiseen sääilmiöiden ennustamisessa.
- Tekstin sävyn ymmärtämiseen.
- Valeuutisten tunnistamiseen propagandan leviämisen estämiseksi.

Rahoituksessa, taloustieteessä, geotieteissä, avaruustutkimuksessa, biolääketieteellisessä tekniikassa, kognitiotieteessä ja jopa humanistisilla aloilla on otettu käyttöön koneoppimista, jotta voidaan ratkaista alojen vaativia ja runsaasti tiedonkäsittelyä edellyttäviä ongelmia.

---
## Yhteenveto

Koneoppiminen automatisoi mallien löytämistä etsimällä merkityksellisiä havaintoja todellisesta tai tuotetusta tiedosta. Se on osoittautunut erittäin hyödylliseksi muun muassa liiketoiminnassa, terveydenhuollossa ja rahoitusalalla.

Lähitulevaisuudessa koneoppimisen perusteiden ymmärtämisestä tulee sen laajan käyttöönoton vuoksi välttämätöntä kaikilla aloilla toimiville ihmisille.

---
# 🚀 Haaste

Luonnostele paperille tai verkkosovelluksessa, kuten [Excalidrawissa](https://excalidraw.com/), miten ymmärrät tekoälyn, koneoppimisen, syväoppimisen ja datatieteen erot. Lisää mukaan esimerkkejä ongelmista, joiden ratkaisemiseen kukin näistä tekniikoista sopii.

# [Luentojakson jälkeinen tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Kertaus ja itsenäinen opiskelu

Jos haluat oppia lisää koneoppimisalgoritmien käytöstä pilvipalveluissa, seuraa tätä [oppimispolkua](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Suorita [oppimispolku](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) koneoppimisen perusteista.

---
# Tehtävä

[Ota käyttöön](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->