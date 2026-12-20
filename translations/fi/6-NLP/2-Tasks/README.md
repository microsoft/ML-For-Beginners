# Yleisiä luonnollisen kielen käsittelyn tehtäviä ja tekniikoita

Useimmissa *luonnollisen kielen käsittelyn* tehtävissä käsiteltävä teksti on pilkottava osiin ja tutkittava, ja tulokset on tallennettava tai linkitettävä sääntöihin ja tietojoukkoihin. Näiden tehtävien avulla ohjelmoija voi johtaa _merkityksen_ tai _tarkoituksen_ tai pelkän _esiintymistiheyden_ tekstin termeistä ja sanoista.

## [Ennakkokysely](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Tutustutaan tekstinkäsittelyssä käytettyihin yleisiin tekniikoihin. Yhdessä koneoppimisen kanssa nämä tekniikat auttavat analysoimaan suuria tekstimääriä tehokkaasti. Ennen kuin sovellamme koneoppimista näihin tehtäviin, tutustutaan kuitenkin ongelmiin, joita luonnollisen kielen käsittelyn asiantuntija kohtaa.

## Luonnollisen kielen käsittelyn yleisiä tehtäviä

Käsittelemääsi tekstiä voi analysoida monin eri tavoin. Tekstille voi tehdä erilaisia tehtäviä, joiden avulla tekstistä voi muodostaa käsityksen ja tehdä johtopäätöksiä. Tavallisesti nämä tehtävät suoritetaan tietyssä järjestyksessä.

### Tokenisointi

Useimpien luonnollisen kielen käsittelyn algoritmien on luultavasti ensin jaettava teksti tokeneiksi eli sanoiksi. Tämä saattaa kuulostaa yksinkertaiselta, mutta välimerkkien sekä eri kielten sana- ja lauserajojen huomioon ottaminen voi tehdä siitä hankalaa. Rajojen määrittämiseen saattaa joutua käyttämään erilaisia menetelmiä.

![tokenisointi](../../../../translated_images/fi/tokenization.1641a160c66cd2d9.webp)
> Lauseen tokenisointi teoksesta **Ylpeys ja ennakkoluulo**. Infografiikan tekijä: [Jen Looper](https://twitter.com/jenlooper)

### Sana upotuksina

[Sana upotukset](https://wikipedia.org/wiki/Word_embedding) ovat tapa muuntaa tekstidata numeeriseen muotoon. Upotukset toteutetaan niin, että merkitykseltään samankaltaiset sanat tai yhdessä käytetyt sanat ryhmittyvät yhteen.

![sana upotukset](../../../../translated_images/fi/embedding.2cf8953c4b3101d1.webp)
> ”Kunnioitan suuresti hermojanne, ne ovat vanhoja ystäviäni.” – Lauseen sana upotukset teoksesta **Ylpeys ja ennakkoluulo**. Infografiikan tekijä: [Jen Looper](https://twitter.com/jenlooper)

✅ Kokeile [tätä mielenkiintoista työkalua](https://projector.tensorflow.org/) ja kokeile sana upotuksia. Kun napsautat sanaa, näet samankaltaisten sanojen ryhmiä: ’lelu’ ryhmittyy yhteen sanojen ’Disney’, ’Lego’, ’PlayStation’ ja ’pelikonsoli’ kanssa.

### Jäsennys ja sanaluokkien tunnistus

Jokaiselle tokenisoidulle sanalle voidaan määrittää sanaluokka – substantiivi, verbi tai adjektiivi. Lause `the quick red fox jumped over the lazy brown dog` voitaisiin merkitä sanaluokilla niin, että fox = substantiivi ja jumped = verbi.

![jäsennys](../../../../translated_images/fi/parse.d0c5bbe1106eae8f.webp)

> Lauseen jäsennys teoksesta **Ylpeys ja ennakkoluulo**. Infografiikan tekijä: [Jen Looper](https://twitter.com/jenlooper)

Jäsennys tarkoittaa sen tunnistamista, mitkä sanat liittyvät toisiinsa lauseessa – esimerkiksi `the quick red fox jumped` on adjektiivi-substantiivi-verbi-jono, joka eroaa `lazy brown dog` jonosta.  

### Sanojen ja ilmausten esiintymistiheydet

Hyödyllinen menetelmä suurten tekstimäärien analysoinnissa on muodostaa sanakirja kaikista kiinnostavista sanoista ja ilmauksista sekä niiden esiintymismääristä. Ilmauksen `the quick red fox jumped over the lazy brown dog` sanan esiintymistiheys sanalle ”the” on 2.

Katsotaan esimerkkitekstiä, jossa laskemme sanojen esiintymistiheyksiä. Rudyard Kiplingin runo The Winners sisältää seuraavan säkeistön:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Koska ilmausten esiintymistiheyksiä voidaan tarpeen mukaan laskea kirjainkoosta riippumatta tai kirjainkoko huomioon ottaen, ilmauksen `a friend` esiintymistiheys on 2 ja ilmauksen `the` esiintymistiheys on 6, ja ilmauksen `travels` esiintymistiheys on 2.

### N-grammit

Tekstin voi jakaa tietynpituisiksi sanajaksoiksi: yksittäinen sana on (unigrammi), kaksi sanaa ovat (bigrammeja), kolme sanaa ovat (trigrammeja) ja mikä tahansa määrä sanoja muodostaa (n-grammeja).

Esimerkiksi `the quick red fox jumped over the lazy brown dog` tuottaa n-grammipistemäärällä 2 seuraavat n-grammit:

1. nopea punainen 
2. punainen kettu 
3. kettu hyppäsi
4. hyppäsi yli 
5. yli laiskan 
6. laiskan ruskean 
7. ruskean koiran 
8. koira 
9. koira

Tämän voi ehkä helpommin hahmottaa liukuvana laatikkona, joka kulkee lauseen yli. Tässä esimerkissä n-grammit ovat kolmen sanan pituisia; kunkin lauseen n-grammi on lihavoitu:

1.   <u>**nopea punainen kettu**</u> hyppäsi laiskan ruskean koiran yli
2.   nopea **<u>punainen kettu hyppäsi</u>** laiskan ruskean koiran yli
3.   nopea punainen **<u>kettu hyppäsi laiskan</u>** ruskean koiran yli
4.   nopea punainen kettu **<u>hyppäsi laiskan ruskean</u>** koiran yli
5.   nopea punainen kettu hyppäsi **<u>laiskan ruskean koiran</u>** yli
6.   nopea punainen kettu hyppäsi laiskan **<u>ruskean koiran yli</u>** koira
7.   nopea punainen kettu hyppäsi laiskan ruskean <u>**koiran yli**</u> koira
8.   nopea punainen kettu hyppäsi laiskan ruskean koiran **<u>yli</u>**

![N-grammien liukuva ikkuna](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> N-grammin pituus 3: infografiikan tekijä: [Jen Looper](https://twitter.com/jenlooper)

### Substantiivilausekkeiden poiminta

Useimmissa lauseissa on substantiivi, joka toimii lauseen subjektina tai objektina. Englannissa substantiivin edellä on usein artikkeli ’a’, ’an’ tai ’the’. Lauseen subjektin tai objektin tunnistaminen poimimalla substantiivilauseke on yleinen luonnollisen kielen käsittelyn tehtävä, kun pyritään ymmärtämään lauseen merkitystä.

✅ Pystytkö tunnistamaan substantiivilausekkeet lauseesta ”En pysty tarkasti määrittämään hetkeä, paikkaa, ilmettä tai sanoja, jotka loivat perustan. Siitä on liian kauan. Olin jo mukana ennen kuin tajusin aloittaneeni.”?

Lauseessa `the quick red fox jumped over the lazy brown dog` on kaksi substantiivilauseketta: **nopea punainen kettu** ja **laiska ruskea koira**.

### Sentimenttianalyysi

Lauseesta tai tekstistä voidaan analysoida tunnetta eli sitä, kuinka *myönteinen* tai *kielteinen* se on. Tunnetta mitataan sen *polariteetin* ja *objektiivisuuden/subjektiivisuuden*. Polariteetti mitataan asteikolla −1,0–1,0 (kielteisestä myönteiseen) ja objektiivisuus asteikolla 0,0–1,0 (objektiivisimmasta subjektiivisimpaan).

✅ Opit myöhemmin, että tunteita voidaan määrittää koneoppimisen avulla monella tavalla. Yksi tapa on käyttää ihmisen laatimaa listaa myönteisiksi tai kielteisiksi luokitelluista sanoista ja ilmauksista ja soveltaa tätä mallia tekstiin polariteettipisteen laskemiseksi. Ymmärrätkö, miksi tämä voisi toimia joissakin tilanteissa mutta huonommin toisissa?

Luonnollisen kielen käsittelyn työkalut oppivat toimintamalleja niistä teksteistä, joiden avulla ne on rakennettu. Siksi ne voivat toimia eri tavoin eri kielissä, murteissa ja kulttuurisissa yhteyksissä. Tunnepiste ei välttämättä tunnista sarkasmia, idiomeja, kieltoja tai keskustelun laajempaa asiayhteyttä. Suhtaudu pisteeseen vihjeenä, jota kannattaa tutkia, älä ihmistä koskevana arviona.

### Taivutus

Taivutuksen avulla sanasta voidaan muodostaa sen yksikkö- tai monikkomuoto.

### Lemmatointi

San *lemma* on sanajoukon perusmuoto eli hakusana. Esimerkiksi sanat *flew*, *flies*, *flying* ovat verbin *fly*.

lemmaan kuuluvia muotoja. Luonnollisen kielen käsittelyn tutkijoille on saatavilla myös hyödyllisiä tietokantoja, erityisesti:

### WordNet

[WordNet](https://wordnet.princeton.edu/) on tietokanta, joka sisältää eri kielten sanoja, synonyymejä, antonyymejä ja paljon muita tietoja. Se on erittäin hyödyllinen käännösten, oikolukuohjelmien ja kaikenlaisten kielityökalujen rakentamisessa.

## Luonnollisen kielen käsittelyn kirjastot

Onneksi näitä tekniikoita ei tarvitse rakentaa itse, sillä saatavilla on erinomaisia Python-kirjastoja, jotka helpottavat niiden käyttöä myös kehittäjille, jotka eivät ole erikoistuneet luonnollisen kielen käsittelyyn tai koneoppimiseen. Seuraavilla oppitunneilla tutustutaan näihin kirjastoihin tarkemmin, mutta tässä opit hyödyllisiä esimerkkejä seuraavaa tehtävää varten.

### Harjoitus – käytä `TextBlob` kirjastoa

Käytetään TextBlob-nimistä kirjastoa, sillä se sisältää hyödyllisiä ohjelmointirajapintoja näiden tehtävien suorittamiseen. TextBlob ”nojaa jättiläisten harteille: [NLTK](https://nltk.org) ja [pattern](https://github.com/clips/pattern), ja toimii hyvin niiden kanssa.” Sen ohjelmointirajapintaan sisältyy runsaasti koneoppimista.

> Huomautus: TextBlobille on saatavilla hyödyllinen [pika-aloitusopas](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) , jota suositellaan kokeneille Python-kehittäjille 

Kun yrität tunnistaa *substantiivilausekkeita*, TextBlob tarjoaa useita vaihtoehtoja substantiivilausekkeiden poimintaan. 

1. Tutustu seuraavaan: `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > Mitä tässä tapahtuu? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) on ”substantiivilausekkeiden poimija, joka käyttää ConLL-2000-harjoitusaineistolla opetettua lohk jäsennystä.” ConLL-2000 viittaa vuoden 2000 konferenssiin Computational Natural Language Learning. Konferenssissa järjestettiin vuosittain työpaja, jossa käsiteltiin haastavaa luonnollisen kielen käsittelyn ongelmaa. Vuonna 2000 aiheena oli substantiivilausekkeiden lohkojen tunnistaminen. Malli opetettiin Wall Street Journalin aineistolla, jossa ”osioita 15–18 käytettiin opetusaineistona (211727 tokenia) ja osiota 20 testiaineistona (47377 tokenia)”. Voit lukea [yhteistehtävän artikkelin](https://aclanthology.org/W00-0726/) ja [tulokset](https://ifarm.nl/erikt/research/np-chunking.html).

### Haaste – paranna bottiasi luonnollisen kielen käsittelyn avulla

Edellisellä oppitunnilla rakensit hyvin yksinkertaisen kysymys-vastausbotin. Nyt saat Marvinin vaikuttamaan hieman empaattisemmalta analysoimalla käyttäjän viestin tunnetta ja tulostamalla sitä vastaavan vastauksen. Sinun on myös tunnistettava `noun_phrase` ja kysyttävä siitä.

Näin rakennat paremman keskustelubotin:

1. Tulosta ohjeet, joissa neuvotaan käyttäjää keskustelemaan botin kanssa
2. Aloita silmukka 
   1. Vastaanota käyttäjän syöte
   2. Jos käyttäjä haluaa lopettaa, poistu
   3. Käsittele käyttäjän syöte ja määritä sopiva tunnetta vastaava vastaus
   4. Jos tunnetta ilmaisevasta tekstistä löytyy substantiivilauseke, muuta se monikkoon ja pyydä käyttäjältä lisätietoja aiheesta
   5. Tulosta vastaus
3. palaa silmukan alkuun eli kohtaan 2

Tässä on koodiesimerkki tunteen määrittämiseen TextBlobilla. Huomaa, että siinä on vain neljä *voimakkuustasoa* tunnetta vastaavalle vastaukselle (mutta voit lisätä niitä halutessasi):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Tässä on esimerkkituloste, joka auttaa sinua (käyttäjän syöte näkyy riveillä, jotka alkavat merkillä >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

Yksi mahdollinen ratkaisu tehtävään on [tässä](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Tietovisa

1. Luuletko, että empaattiset vastaukset saisivat jonkun luulemaan, että botti todella ymmärsi häntä?
2. Tekisikö substantiivilausekkeen tunnistaminen botista uskottavamman?
3. Miksi substantiivilausekkeen poimiminen lauseesta voisi olla hyödyllistä?

---

Toteuta botti edellisen tietovisan tehtävässä ja testaa sitä ystävälläsi. Voiko botti huijata häntä? Saatko tehtyä botistasi uskottavamman?

## 🚀 Haaste

Valitse jokin edellisen tietovisan tehtävistä ja yritä toteuttaa se. Testaa bottia ystävälläsi. Voiko botti huijata häntä? Saatko tehtyä botistasi uskottavamman?

## [Oppitunnin jälkeinen kysely](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Kertaus ja itseopiskelu

Seuraavilla oppitunneilla opit lisää sentimenttianalyysistä. Tutustu tähän kiinnostavaan tekniikkaan esimerkiksi seuraavissa artikkeleissa: [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Tehtävä 

[Laita botti vastaamaan](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->