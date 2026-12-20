# Tõlkimine ja sentimentanalüüs masinõppe abil

Eelmistes õppetundides õppisite, kuidas luua lihtsat robotit, kasutades `TextBlob`, teeki, mis kasutab taustal masinõpet põhiliste NLP&#45;ülesannete, näiteks nimisõnafraaside eraldamise jaoks&#46; Arvutuslingvistika teine oluline väljakutse on täpne _tõlkimine_ lausest ühest kõneldavast või kirjalikust keelest teise&#46;

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Tõlkimine on väga keeruline ülesanne, mida raskendab veelgi asjaolu, et keeli on tuhandeid ning igaühel võivad olla väga erinevad grammatikareeglid&#46; Üks lähenemisviis on teisendada ühe keele, näiteks inglise keele, formaalsed grammatikareeglid keelest sõltumatuks struktuuriks ja seejärel tõlkida see, teisendades struktuuri tagasi teise keelde&#46; Selle lähenemisviisi puhul tuleb teha järgmist&#58;

1. **Tuvastamine**. Tuvasta või märgista sisendkeele sõnad nimisõnadeks, tegusõnadeks jne&#46;
2. **Tõlke loomine**. Koosta iga sõna otsene tõlge sihtkeele vormingus&#46;

### Näitelause inglise keelest iiri keelde

Inglise keeles koosneb lause _Tunnen end õnnelikuna_ kolmest sõnast järgmises järjestuses&#58;

- **alus** (mina)
- **tegusõna** (tunnen)
- **omadussõna** (õnnelik)

Iiri keeles on aga sama lause grammatiline struktuur hoopis teistsugune – selliseid emotsioone nagu "*õnnelik*" või "*kurb*" väljendatakse nii, et need on *sinu peal* &#46;

Ingliskeelne väljend `I feel happy` oleks iiri keeles `Tá athas orm`&#46; Iiri keelt *sõna&#45;sõnalt* tõlkides oleks tulemus `Happy is upon me`.

Iiri keelt kõnelev inimene ütleks inglise keelde tõlkides `I feel happy`, mitte `Happy is upon me`, sest ta mõistab lause tähendust ka siis, kui sõnad ja lauseehitus on erinevad&#46;

Iirikeelse lause grammatiline sõnajärg on järgmine&#58;

- **tegusõna** (Tá ehk „on“)
- **omadussõna** (athas ehk „õnnelik“)
- **alus** (orm ehk „minu peal“)

## Tõlkimine

Lihtsakoeline tõlkeprogramm võib tõlkida ainult sõnu, eirates lauseehitust&#46;

✅ Kui õppisid täiskasvanuna teise (või kolmanda või veel enama) keele, võisid alguses mõelda oma emakeeles, tõlkida mõtte oma peas sõna&#45;sõnalt teise keelde ja seejärel öelda tõlke välja&#46; Nii toimivad ka lihtsakoelised arvutitõlkeprogrammid&#46; Sujuva keeleoskuse saavutamiseks on oluline sellest etapist edasi liikuda&#46;!

Lihtsakoeline tõlge annab halbu (ja mõnikord lausa naeruväärseid) väärtõlkeid&#58; `I feel happy` tõlgitakse sõna&#45;sõnalt kui `Mise bhraitheann athas` iiri keeles&#46; See tähendab (sõna&#45;sõnalt) `me feel happy` ning ei ole korrektne iirikeelne lause&#46; Kuigi inglise ja iiri keel on kõrvuti asuvatel saartel kõneldavad keeled, on need väga erinevad ning nende grammatilised struktuurid on erinevad&#46;

> Iiri keele traditsioonide kohta saab vaadata näiteks videoid, nagu [see video](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Masinõppepõhised lähenemisviisid

Seni olete õppinud loomuliku keele töötlemise formaalsete reeglite lähenemisviisi&#46; Teine lähenemisviis on sõnade tähendust eirata ja _kasutada mustrite tuvastamiseks hoopis masinõpet_. See võib tõlkimisel toimida, kui teil on palju tekste (ehk *korpuse*) või tekste (*korpusi*) nii lähte&#45; kui ka sihtkeeles&#46;

Vaatame näiteks *Uhkus ja eelarvamus*, Jane Austeni 1813&#46; aastal kirjutatud tuntud inglise romaani&#46; Kui uurite ingliskeelset raamatut ja selle inimtõlget *prantsuse keelde*, saate tuvastada fraase, mis on ühes keeles _idiomaatiliselt_ teise keelde tõlgitud&#46; Seda teete kohe&#46;

Näiteks ingliskeelne fraas `I have no money` võidakse sõna&#45;sõnalt prantsuse keelde tõlkida nii&#58; `Je n'ai pas de monnaie`&#46; „Monnaie“ on prantsuse keeles keeruline „petlik sarnassõna“, sest „money“ ja „monnaie“ ei tähenda sama&#46; Inimese tehtud parem tõlge oleks `Je n'ai pas d'argent`, sest see annab paremini edasi mõtte, et sul pole raha (mitte aga peenraha, mis on sõna „monnaie“ tähendus).

![monnaie](../../../../translated_images/et/monnaie.606c5fa8369d5c3b.webp)

> Pildi autor [Jen Looper](https://twitter.com/jenlooper)

Kui masinõppemudelil on piisavalt inimeste tehtud tõlkeid, mille põhjal õppida, saab see tõlgete täpsust parandada, tuvastades varem tõlgitud tekstidest levinud mustreid, mida on kasutanud mõlemat keelt valdavad asjatundjad&#46;

### Valikuline harjutus – masintõlge

`TextBlob.translate()` eemaldati TextBlobist versioonis 0&#46;18&#46;0&#46; Allpool olevates kohalikes sentimentanalüüsi harjutustes kasutatakse `TextBlob` ning tõlketeenust pole vaja&#46; Kui soovite masintõlget katsetada, võite soovi korral kasutada `GoogleTranslator` teegist `deep-translator` &#46;

Reaalajas tõlkimine on valikuline&#46; Kui teil on internetiühendus ja Google Translate on saadaval, installige teegid aktiivsesse Pythoni keskkonda&#58;

```bash
python -m pip install deep-translator textblob
```

Proovige **Uhkus ja eelarvamus**. kuulsat esimest lauset&#46; Selle näite käivitamine saadab lause Google&#39;i välisesse tõlketeenusesse, seega kasutage ainult seda avaldatud Jane Austeni teksti, mitte kunagi isiklikke, privaatseid ega tundlikke tekste&#58;

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate võib anda näiteks sellise tõlke&#58; „C&#39;est une vérité universellement reconnue, qu&#39;un homme célibataire en possession d&#39;une bonne fortune doit avoir besoin d&#39;une femme!“&#46; See on näitlik näidis, mitte teie praeguse käivituse tulemus; täpne tulemus võib teenuse uuenedes muutuda&#46;

Võrrelge seda V&#46; Leconte&#39;i ja Ch&#46; Pressoiri 1932&#46; aasta prantsuskeelse tõlkega&#58;

„C&#39;est une vérité universelle qu&#39;un célibataire pourvu d&#39;une belle fortune doit avoir envie de se marier, et, si peu que l&#39;on sache de son sentiment à cet egard, lorsqu&#39;il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l&#39;esprit de ses voisins qu&#39;ils le considèrent sur&#45;le&#45;champ comme la propriété légitime de l&#39;une ou l&#39;autre de leurs filles&#46;“

1932&#46; aasta versioon sisaldab algses lauses puuduvaid üksikasju&#46; Kasutage näiteid, et mõelda, kuidas tõlkevalikud võivad tähendust ja konteksti mõjutada; ei masintõlge ega inimtõlge pole alati parem&#46;

> Mis siin toimub? Taustal `GoogleTranslator` kasutab Google Translate&#39;i – keerukat tehisintellekti, mis suudab analüüsida miljoneid fraase, et ennustada konkreetse ülesande jaoks parimaid sõnastusi&#46; Näite kasutamiseks on vaja internetiühendust, kuid API&#45;võtit pole vaja&#46; Tekst saadetakse välisesse teenusesse, seega ärge kasutage tundlikke ega privaatseid tekste&#46; Teenuse kättesaadavus ja päringupiirangud võivad harjutuse läbiviimist mõjutada&#46;

Kui te ei pääse Google Translate&#39;ile ligi, see pole saadaval või päringute arv on piiratud, jätke reaalajas näide vahele ja kasutage kaht ülaltoodud näidist&#46; Te ei pea oskama prantsuse keelt ega teeki installima&#58; ingliskeelne lause ütleb, et jõukalt ja vallaliselt mehelt oodatakse soovi naist võtta&#46; 1932&#46; aasta tekst kirjeldab edasi, kuidas naabrid peavad teda oma tütardele sobivaks abikaasaks&#46; See kontekst aitab tähenduse üle arutleda, kuid üksnes teksti pikkusest ei saa järeldada selle täpsust ega tooni&#46; Seejärel mõelge järgmiste küsimuste üle&#58;

- Millised ingliskeelse lause mõtted esinevad kummaski näidises? Milline lisamõte on 1932&#46; aasta tekstis?
- Kuidas mõjutab lisatud kontekst tähendust ja täpsust?
- Mida märkate pikkuse ja sõnastuse kohta? Milliste hinnangute andmiseks täpse tähenduse või tooni kohta peaksite oskama prantsuse keelt?
- Kas detailide lisamine muudab tõlke automaatselt paremaks? Miks või miks mitte?

✅ Kui reaalajas tõlkimine on saadaval, proovige veel mõnda lauset&#46; Võrrelge tulemusi näidistega ja arutlege, millal võivad erinevad tõlkevalikud kasulikud olla&#46;

## Sentimentanalüüs

Teine valdkond, kus masinõpe võib väga hästi toimida, on sentimentanalüüs&#46; Sentimendi määramiseks ilma masinõppeta võib tuvastada sõnad ja fraasid, mis on „positiivsed“ ja „negatiivsed“&#46; Seejärel saab uue tekstilõigu puhul positiivsete, negatiivsete ja neutraalsete sõnade väärtused kokku liita, et määrata teksti üldine sentiment&#46; 

Nagu võisite Marvini ülesandes näha, on seda lähenemisviisi lihtne eksitada – lause `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` väljendab sarkastilist negatiivset sentimenti, kuid lihtne algoritm tunneb sõnad „great“, „wonderful“ ja „glad“ positiivsetena ning „waste“, „lost“ ja „dark“ negatiivsetena&#46; Üldist sentimenti mõjutavad need vastandlikud sõnad&#46;

✅ Peatuge hetkeks ja mõelge, kuidas me inimestena sarkasmi edasi anname&#46; Hääle intonatsioonil on suur roll&#46; Öelge fraas „Well, that film was awesome“ eri viisidel ja märgake, kuidas teie hääl tähendust edasi annab&#46;

### Masinõppepõhised lähenemisviisid

Masinõppepõhise lähenemisviisi korral kogutaks käsitsi kokku negatiivse ja positiivse sisuga tekstid – säutsud, filmiretsensioonid või muu, millele inimene on hinde andnud *ja* kirjaliku arvamuse lisanud&#46; Seejärel saab arvamustele ja hinnetele rakendada NLP&#45;meetodeid, et ilmneksid mustrid (näiteks kasutavad positiivsed filmiretsensioonid fraasi „Oscarile kandideerimist väärt“ sagedamini kui negatiivsed filmiretsensioonid või ütlevad positiivsed restoraniretsensioonid „gurmee“ palju sagedamini kui „vastik“&#46;).

> ⚖️ **Näide**: Kui töötaksite poliitiku büroos ja arutlusel oleks uus seadus, võiksid valijad saata büroole e&#45;kirju, milles nad seadust toetavad või selle vastu on&#46; Oletame, et teie ülesanne on e&#45;kirjad läbi lugeda ja jagada need kahte kuhja&#58; *poolt* ja *vastu*. Kui e&#45;kirju oleks palju, võiks nende kõigi läbilugemine osutuda üle jõu käivaks&#46; Kas poleks tore, kui robot saaks need kõik teie eest läbi lugeda, neist aru saada ja öelda, millisesse hunnikusse iga e&#45;kiri kuulub? 
> 
> Üks võimalus selle saavutamiseks on kasutada masinõpet&#46; Treeniksite mudelit osaga *vastu olevatest* kirjadest ja osaga *poolt olevatest* kirjadest&#46; Mudel seostaks tõenäoliselt teatud fraase ja sõnu vastuseisu või toetusega, *kuid see ei mõistaks sisu*, vaid teaks üksnes, et teatud sõnad ja mustrid esinevad tõenäolisemalt *vastu olevas* või *poolt olevas* kirjas&#46; Võiksite katsetada seda mõne e&#45;kirjaga, mida te mudeli treenimiseks ei kasutanud, ja vaadata, kas see jõuab teiega samale järeldusele&#46; Kui olete mudeli täpsusega rahul, saate edaspidi e&#45;kirju töödelda, ilma et peaksite igaühte ise läbi lugema&#46;

✅ Kas see protsess meenutab mõnda varasemates õppetundides kasutatud protsessi?

## Harjutus – sentimenti väljendavad laused

Sentimenti mõõdetakse *polaarsusega* vahemikus &#45;1 kuni 1&#58; &#45;1 tähendab kõige negatiivsemat ja 1 kõige positiivsemat sentimenti&#46; Objektiivsust mõõdetakse ka skaalal 0–1 (0) ning subjektiivsust&#46; (1).

Vaadake uuesti Jane Austeni teost *Uhkus ja eelarvamus*. Tekst on saadaval siin&#58; [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm)&#46; Allolevas näites analüüsib lühike programm raamatu esimese ja viimase lause sentimenti ning kuvab nende polaarsuse ja subjektiivsuse/ning objektiivsuse skoori&#46;

See harjutus töötab kohapeal TextBlobiga, mis kuulub [kursuse nõuete hulka](../../../../requirements.txt)&#46; Kui teete ainult seda harjutust, installige see aktiivsesse keskkonda käsuga `python -m pip install textblob` &#46; Te ei vaja raamatu allalaadimist ega `deep-translator` nende kahe lause hindamiseks&#46;

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Lugege iga lause kõrvale prinditud `polarity` ja `subjectivity` väärtusi&#46; Millise lause hindab TextBlob positiivsemaks? Võrrelge selle valikut oma hinnanguga sõnadele *hea õnn* ja *suurim tänutunne*.

## Väljakutse – kontrollige sentimendi polaarsust

Teie ülesanne on sentimendi polaarsuse abil kindlaks teha, kas teoses *Uhkus ja eelarvamus* on täiesti positiivseid lauseid rohkem kui täiesti negatiivseid&#46; Selle ülesande puhul võite eeldada, et polaarsusskoor 1 tähendab täiesti positiivset ja &#45;1 täiesti negatiivset sentimenti&#46;

**Sammud:**

1. Valige **Plain Text UTF-8** raamatu [Project Gutenbergi lehel](https://www.gutenberg.org/ebooks/1342)&#46; Salvestage fail nimega `pride.txt` märkmiku kõrvale, kus programmi käivitate&#46; Eemaldage algusest ja lõpust metaandmed ning jätke alles ainult raamatu tekst&#46; Kogu raamatu harjutuse jaoks vajab TextBlob ka NLTK ingliskeelsete lausete tokeniseerijat&#58; käivitage aktiivses keskkonnas üks kord `python -m nltk.downloader punkt_tab` &#46;
2. Avage fail Pythonis ja eraldage selle sisu stringina
3. Looge raamatu stringi põhjal TextBlob
4. Analüüsige tsüklis raamatu iga lauset
   1. Kui polaarsus on 1 või &#45;1, salvestage lause positiivsete või negatiivsete sõnumite massiivi või loendisse
5. Lõpus väljastage kõik positiivsed ja negatiivsed laused (eraldi) ning kummagi arv&#46;

Siin on näidis [lahendus](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Teadmiste kontroll

1. Sentiment põhineb lauses kasutatud sõnadel, aga kas kood *mõistab* neid sõnu?
2. Kas teie arvates on sentimendi polaarsus täpne ehk kas te *nõustute* skooridega?
   1. Eelkõige, kas nõustute või ei nõustu sellega, et järgmiste lausete polaarsus on täiesti **positiivne** ?
      * „Milline suurepärane isa teil on, tüdrukud!,“ ütles ta, kui uks oli suletud&#46;
      * „Olete vist härra Darcy hindamise lõpetanud,“ ütles preili Bingley; „ja palun, millisele tulemusele jõudsite?“ „Olen täiesti veendunud, et härra Darcyl pole ühtegi puudust&#46;“
      * Kui imeliselt sellised asjad juhtuvad!
      * Ma ei salli maailmas midagi sellist rohkem kui seda&#46;
      * Charlotte on minu arvates suurepärane majapidaja&#46;
      * „See on tõesti võrratu“!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Järgmised kolm lauset said absoluutse positiivse sentimenti hinnangu, kuid lähemal vaatlusel pole need positiivsed laused. Miks pidas sentimentanalüüs neid positiivseteks?
      * Küll ma olen õnnelik, kui tema viibimine Netherfieldis läbi saab!” „Sooviksin, et oskaksin öelda midagi, mis teid lohutaks,“ vastas Elizabeth; „aga see on täiesti üle minu võimete.
      * Kui ma vaid näeksin teid õnnelikuna!
      * Meie mure, kallis Lizzy, on väga suur.
   3. Kas nõustute või ei nõustu järgmiste lausete absoluutse **negatiivse** polaarsusega?
      - Kõik jälestavad tema uhkust.
      - „Tahaksin teada, kuidas ta võõraste seltsis käitub.“ „Siis saad teada — aga valmistu millekski väga kohutavaks.“
      - Paus mõjus Elizabethi tunnetele kohutavalt.
      - See oleks kohutav.!

✅ Iga Jane Austeni austaja mõistab, et ta kasutab oma raamatuid sageli Inglise regendiaja ühiskonna naeruväärsemate külgede kritiseerimiseks. Elizabeth Bennett, peategelane romaanis *Uhkus ja eelarvamus*, on tähelepanelik ühiskonnaelu vaatleja (nagu autor) ning tema keelekasutus on sageli väga nüansirikas. Isegi härra Darcy (loo armastushuvi) märgib Elizabethi mängulist ja tögavat keelekasutust: „Olen sind piisavalt kaua tundnud, et teada, kui suurt naudingut pakub sulle aeg-ajalt arvamuste avaldamine, mis tegelikult pole sinu omad.“

---

## 🚀Väljakutse

Kas suudad Marvinit veelgi paremaks muuta, eraldades kasutaja sisendist muid tunnuseid?

## [Loengujärgne test](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Kordamine ja iseseisev õpe

Sentimenti saab tekstist hinnata mitmel moel. Mõelge, millised ärirakendused võiksid seda tehnikat kasutada ja kuidas see võib valesti minna. Vaadake uuesti üle *Uhkus ja eelarvamus* ülaltoodud näited: millise konteksti või nüansi jätab sõnapõhine skoor arvestamata?

## Ülesanne 

[Poeetiline vabadus](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->