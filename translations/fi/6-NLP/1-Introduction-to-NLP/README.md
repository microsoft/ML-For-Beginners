# Johdanto luonnollisen kielen käsittelyyn

Tällä oppitunnilla käydään lyhyesti läpi historiaa ja tärkeitä käsitteitä aiheesta *luonnollisen kielen käsittely*, , joka on osa-alue *laskennallista kielitiedettä*.

## [Ennakkotietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Johdanto

NLP eli luonnollisen kielen käsittely on yksi tunnetuimmista alueista, joilla koneoppimista on sovellettu ja käytetty tuotanto-ohjelmistoissa.

✅ Tuleeko mieleesi jokin päivittäin käyttämäsi ohjelmisto, jossa todennäköisesti hyödynnetään NLP:tä? Entä tekstinkäsittelyohjelmat tai mobiilisovellukset, joita käytät säännöllisesti?

Opit seuraavista aiheista:

- **Kielet**. Miten kielet ovat kehittyneet ja mitkä ovat olleet niiden tutkimuksen tärkeimmät osa-alueet.
- **Määritelmiä ja käsitteitä**. Opit myös tietokoneiden tekstinkäsittelyyn liittyviä määritelmiä ja käsitteitä, kuten jäsentämisen, kieliopin sekä substantiivien ja verbien tunnistamisen. Oppitunnilla tehdään myös joitakin ohjelmointitehtäviä ja esitellään useita tärkeitä käsitteitä, joita opit ohjelmoimaan myöhemmillä oppitunneilla.

## Laskennallinen kielitiede

Laskennallinen kielitiede on vuosikymmeniä jatkunut tutkimus- ja kehitysala, jolla tutkitaan, miten tietokoneet voivat käsitellä kieliä ja jopa ymmärtää, kääntää ja viestiä niillä. Luonnollisen kielen käsittely (NLP) on tähän liittyvä ala, jossa keskitytään siihen, miten tietokoneet voivat käsitellä luonnollisia eli ihmisten käyttämiä kieliä.

### Esimerkki – puheentunnistus puhelimessa

Jos olet joskus sanellut puhelimellesi kirjoittamisen sijaan tai esittänyt kysymyksen virtuaaliavustajalle, puheesi on muunnettu tekstiksi ja sitten käsitelty eli *jäsennetty* käyttämälläsi kielellä. Tunnistetut avainsanat käsiteltiin sitten muotoon, jonka puhelin tai avustaja pystyi ymmärtämään ja jonka perusteella se saattoi toimia.

![ymmärtäminen](../../../../translated_images/fi/comprehension.619708fc5959b0f6.webp)
> Kielen todellinen ymmärtäminen on vaikeaa! Kuvan tekijä: [Jen Looper](https://twitter.com/jenlooper)

### Miten tämä teknologia on mahdollinen?

Tämä on mahdollista, koska joku kirjoitti tietokoneohjelman sitä varten. Muutama vuosikymmen sitten jotkut tieteiskirjailijat ennustivat, että ihmiset puhuisivat enimmäkseen tietokoneilleen ja että tietokoneet ymmärtäisivät aina täsmälleen, mitä he tarkoittivat. Ongelma osoittautui kuitenkin monien kuvittelemia vaikeammaksi. Vaikka ymmärrämme sitä nykyään paljon paremmin, täydellisen luonnollisen kielen käsittelyn saavuttamiseen liittyy yhä merkittäviä haasteita, kun tavoitteena on ymmärtää lauseen merkitys. Erityisen vaikeaa on huumorin ymmärtäminen tai tunteiden, kuten sarkasmin, tunnistaminen lauseesta.

Ehkä muistat tässä vaiheessa koulun äidinkielentunnit, joilla opettaja käsitteli lauseen kielioppia. Joissakin maissa oppilaille opetetaan kielioppia ja kielitiedettä erillisenä oppiaineena, mutta monissa maissa nämä aiheet sisältyvät kielen opiskeluun: joko oman äidinkielen opiskeluun peruskoulussa (lukemaan ja kirjoittamaan oppimisena) ja ehkä toisen kielen opiskeluun yläkoulussa tai lukiossa. Älä huoli, vaikka et osaisi erottaa substantiiveja verbeistä tai adverbejä adjektiiveista!

Jos sinulla on vaikeuksia erottaa toisistaan *preesens* ja *kestopreesens*, et ole yksin. Tämä on monille ihmisille haastavaa, jopa kielen äidinkielisille puhujille. Hyvä uutinen on, että tietokoneet osaavat soveltaa muodollisia sääntöjä todella hyvin, ja opit kirjoittamaan koodia, jolla voi *jäsentää* lauseen ihmisen tavoin. Myöhemmin tarkastelet suurempaa haastetta: lauseen *merkityksen*, ja *tunnelatauksen*, ymmärtämistä.

## Esitiedot

Tämän oppitunnin tärkein esitieto on, että osaat lukea ja ymmärtää oppitunnin kieltä. Ratkaistavana ei ole matematiikan tehtäviä tai yhtälöitä. Alkuperäinen tekijä kirjoitti oppitunnin englanniksi, mutta se on käännetty myös muille kielille, joten saatat lukea käännöstä. Esimerkeissä käytetään useita eri kieliä (eri kielten kielioppisääntöjen vertailuun). Näitä esimerkkejä *ei* ole käännetty, mutta selittävät tekstit on, joten merkityksen pitäisi olla selvä.

Ohjelmointitehtävissä käytät Pythonia, ja esimerkeissä käytetään Python 3.8:aa.

Tässä osiossa tarvitset seuraavia:

- **Python 3:n perusteet**.  Python 3 -ohjelmoinnin perusteet: tällä oppitunnilla käytetään syötteitä, silmukoita, tiedostojen lukemista ja taulukoita.
- **Visual Studio Code ja laajennus**. Käytämme Visual Studio Codea ja sen Python-laajennusta. Voit käyttää myös haluamaasi Python-IDE:tä.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) on yksinkertaistettu tekstinkäsittelykirjasto Pythonille. Asenna se järjestelmääsi TextBlob-sivuston ohjeiden mukaan (ja asenna myös korpukset alla olevien ohjeiden mukaisesti):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Vinkki: Voit suorittaa Pythonia suoraan VS Code -ympäristöissä. Katso lisätietoja [dokumentaatiosta](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) .

## Keskustelua koneiden kanssa

Yritykset saada tietokoneet ymmärtämään ihmisten kieltä ulottuvat vuosikymmenten taakse. Yksi ensimmäisistä luonnollisen kielen käsittelyä pohtineista tutkijoista oli *Alan Turing*.

### Turingin testi

Tutkiessaan *tekoälyä* 1950-luvulla Turing pohti, voisiko keskusteluun perustuvan testin järjestää ihmiselle ja tietokoneelle (kirjallisen viestinnän avulla) niin, ettei keskusteleva ihminen tietäisi, keskusteliko hän toisen ihmisen vai tietokoneen kanssa.

Jos ihminen ei tietyn mittaisen keskustelun jälkeen pystyisi päättelemään, olivatko vastaukset peräisin tietokoneelta, voisiko silloin sanoa, että tietokone *ajattelee*?

### Innoittajana ”jäljittelypeli”

Ajatus sai alkunsa seurapelistä nimeltä *Jäljittelypeli* jossa kuulustelija on yksin huoneessa ja hänen tehtävänään on päätellä, kumpi kahdesta ihmisestä (toisessa huoneessa) on mies ja kumpi nainen. Kuulustelija voi lähettää viestejä, ja hänen on yritettävä keksiä kysymyksiä, joiden kirjalliset vastaukset paljastavat salaperäisen henkilön sukupuolen. Toisessa huoneessa olevat pelaajat yrittävät tietenkin huijata kuulustelijaa vastaamalla kysymyksiin tavalla, joka johtaa häntä harhaan tai hämmentää häntä, mutta saa vastaukset samalla vaikuttamaan rehellisiltä.

### Elizan kehittäminen

1960-luvulla MIT:n tutkija nimeltä *Joseph Weizenbaum* kehitti [*Elizan*](https://wikipedia.org/wiki/ELIZA), tietokonepohjaisen ”terapeutin”, joka esitti ihmiselle kysymyksiä ja vaikutti ymmärtävän vastauksia. Vaikka Eliza pystyi jäsentämään lauseita ja tunnistamaan tiettyjä kielioppirakenteita ja avainsanoja antaakseen järkevän vastauksen, sen ei kuitenkaan voitu sanoa *ymmärtävän* lausetta. Jos Elizalle annettiin lause, joka noudatti muotoa "**Olen** <u>surullinen</u>”, se saattoi järjestellä lauseen sanoja uudelleen ja korvata niitä muodostaakseen vastauksen ”Kuinka kauan olet ollut **sinä** <u>surullinen</u>". 

Tämä loi vaikutelman, että Eliza ymmärsi lausuman ja esitti jatkokysymyksen, vaikka todellisuudessa se vain muutti aikamuotoa ja lisäsi muutaman sanan. Jos Eliza ei tunnistanut avainsanaa, johon sillä oli vastaus, se antoi satunnaisen vastauksen, joka olisi voinut sopia moneen erilaiseen lausumaan. Elizaa oli helppo huijata: jos käyttäjä esimerkiksi kirjoitti "**Sinä olet** polkupyörä <u>polkupyörä</u>”, se saattoi vastata: ”Kuinka kauan **minä olen ollut** polkupyörä <u>polkupyörä</u>?”, sen sijaan että se olisi antanut harkitumman vastauksen.

[![Keskustelu Elizan kanssa](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Katso video alkuperäisestä ELIZA-ohjelmasta napsauttamalla yllä olevaa kuvaa

> Huomautus: Voit lukea alkuperäisen kuvauksen ohjelmasta [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) vuodelta 1966, jos sinulla on ACM-tili. Voit myös lukea Elizasta [Wikipediasta](https://wikipedia.org/wiki/ELIZA)

## Harjoitus – yksinkertaisen keskustelubotin ohjelmointi

Elizan kaltainen keskustelubotti on ohjelma, joka pyytää käyttäjältä syötteitä ja vaikuttaa ymmärtävän ja vastaavan niihin älykkäästi. Toisin kuin Elizassa, botissamme ei ole useita sääntöjä, joiden avulla se vaikuttaisi käyvän älykästä keskustelua. Sen sijaan botilla on vain yksi kyky: se pitää keskustelua yllä satunnaisilla vastauksilla, jotka sopivat lähes mihin tahansa yksinkertaiseen keskusteluun.

### Suunnitelma

Keskustelubotin rakentamisen vaiheet:

1. Tulosta ohjeet, joissa neuvotaan, miten botin kanssa keskustellaan
2. Aloita silmukka
   1. Pyydä käyttäjältä syöte
   2. Jos käyttäjä haluaa lopettaa, poistu
   3. Käsittele käyttäjän syöte ja määritä vastaus (tässä tapauksessa vastaus valitaan satunnaisesti mahdollisten yleisluontoisten vastausten luettelosta)
   4. Tulosta vastaus
3. palaa vaiheeseen 2

### Botin rakentaminen

Luodaan seuraavaksi botti. Aloitamme määrittelemällä joitakin ilmauksia.

1. Toteuta botti itse Pythonilla käyttämällä seuraavia satunnaisia vastauksia:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Tässä on esimerkki tulosteesta, joka auttaa sinua (käyttäjän syöte on riveillä, jotka alkavat merkkijonolla `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    Yksi mahdollinen ratkaisu tehtävään on [tässä](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Haaste

Valitse jokin yllä olevista ”pysähdy ja pohdi” -kohdista ja kokeile joko toteuttaa se koodina tai kirjoittaa ratkaisu paperille pseudokoodina.

Seuraavalla oppitunnilla opit useista muista tavoista jäsentää luonnollista kieltä ja hyödyntää koneoppimista.

## [Jälkitietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Kertaus ja itsenäinen opiskelu

Tutustu alla oleviin lähteisiin lisälukemiseksi.

### Lähteet

1. Schubert, Lenhart, ”Computational Linguistics”, *The Stanford Encyclopedia of Philosophy* (Kevään 2020 painos), Edward N. Zalta (toim.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University, ”About WordNet.” [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Tehtävä 

[Etsi botti](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->