# Sissejuhatus loomuliku keele töötlusse

See õppetund annab lühikese ülevaate ajaloost ja olulistest mõistetest valdkonnas *loomuliku keele töötlus*, alamvaldkonnas *arvutuslingvistika*.

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Sissejuhatus

NLP, nagu seda tavaliselt nimetatakse, on üks tuntumaid valdkondi, kus masinõpet on rakendatud ja tootmistarkvaras kasutatud&#46;

✅ Kas oskad nimetada tarkvara, mida kasutad iga päev ja millesse on tõenäoliselt NLP põimitud? Aga tekstitöötlusprogrammid või mobiilirakendused, mida regulaarselt kasutad?

Sa õpid järgmist&#58;

- **Keelte idee**. Kuidas keeled arenesid ja millised on olnud peamised uurimisvaldkonnad&#46;
- **Määratlused ja mõisted**. Õpid ka määratlusi ja mõisteid selle kohta, kuidas arvutid teksti töötlevad, sealhulgas sõelumine, grammatika ning nimisõnade ja tegusõnade tuvastamine&#46; Selles õppetunnis on mõned kodeerimisülesanded ning tutvustatakse mitut olulist mõistet, mille kohta õpid koodi kirjutama hilisemates õppetundides&#46;

## Arvutuslingvistika

Arvutuslingvistika on aastakümneid kestnud uurimis&#45; ja arendusvaldkond, mis uurib, kuidas arvutid saavad keeltega töötada ning neid isegi mõista, tõlkida ja nendes suhelda&#46; Loomuliku keele töötlus (NLP) on seotud valdkond, mis keskendub sellele, kuidas arvutid saavad töödelda „loomulikke“ ehk inimkeeli&#46;

### Näide – telefoni dikteerimine

Kui oled kunagi teksti sisestamise asemel telefonile dikteerinud või virtuaalabilisele küsimuse esitanud, teisendati sinu kõne tekstiks ja seejärel töödeldi seda või *sõeluti* sinu räägitud keelest&#46; Tuvastatud märksõnad töödeldi seejärel vormingusse, millest telefon või abiline sai aru ja mille põhjal tegutseda&#46;

![mõistmine](../../../../translated_images/et/comprehension.619708fc5959b0f6.webp)
> Tõeline keeleline mõistmine on keeruline! Pildi autor [Jen Looper](https://twitter.com/jenlooper)

### Kuidas see tehnoloogia võimalikuks saab?

See on võimalik, sest keegi kirjutas selleks arvutiprogrammi&#46; Mõned ulmekirjanikud ennustasid aastakümneid tagasi, et inimesed räägivad enamasti oma arvutitega ja arvutid saavad alati täpselt aru, mida nad mõtlevad&#46; Kahjuks osutus see arvatust keerulisemaks probleemiks&#46; Kuigi tänapäeval mõistetakse seda palju paremini, on lause tähenduse mõistmisel „täiusliku“ loomuliku keele töötluse saavutamiseks endiselt märkimisväärseid takistusi&#46; Eriti keeruline on mõista huumorit või tuvastada lauses selliseid emotsioone nagu sarkasm&#46;

Võib&#45;olla meenub sulle nüüd koolitund, kus õpetaja käsitles lause grammatilisi osi&#46; Mõnes riigis õpetatakse õpilastele grammatikat ja lingvistikat eraldi ainena, kuid paljudes riikides käsitletakse neid teemasid keeleõppe osana&#58; kas algkoolis esimese keele õppimisel (lugema ja kirjutama õppimine) ja võib&#45;olla põhikooli vanemas astmes või keskkoolis teise keele õppimisel&#46; Ära muretse, kui sa ei oska nimisõnu tegusõnadest või määrsõnu omadussõnadest eristada!

Kui sul on raske eristada *lihtolevikku* ja *kestvat olevikku*, pole sa üksi&#46; See valmistab raskusi paljudele inimestele, isegi keele emakeelena kõnelejatele&#46; Hea uudis on see, et arvutid oskavad väga hästi formaalseid reegleid rakendada ning sa õpid kirjutama koodi, mis suudab *sõeluda* lauset sama hästi kui inimene&#46; Suurem väljakutse, mida hiljem uurid, on lause *tähenduse*, ja *sentimendi*, mõistmine&#46;

## Eelteadmised

Selle õppetunni peamine eeldus on oskus lugeda ja mõista selle keelt&#46; Lahendamist vajavaid matemaatikaülesandeid ega võrrandeid pole&#46; Kuigi algne autor kirjutas selle õppetunni inglise keeles, on see tõlgitud ka teistesse keeltesse, nii et võid lugeda tõlget&#46; Näidetes kasutatakse mitut eri keelt (eri keelte grammatikareeglite võrdlemiseks)&#46; Neid *ei ole* tõlgitud, kuid selgitav tekst on tõlgitud, nii et tähendus peaks olema arusaadav&#46;

Kodeerimisülesannetes kasutad Pythoni ning näidetes kasutatakse Python 3&#46;8 versiooni&#46;

Selles jaotises läheb sul vaja järgmist ja kasutad seda&#58;

- **Pythoni 3 tundmine**.  Programmeerimiskeele Python 3 tundmine; selles õppetunnis kasutatakse sisendit, tsükleid, failide lugemist ja massiive&#46;
- **Visual Studio Code &#43; laiendus**. Kasutame Visual Studio Code’i ja selle Pythoni laiendust&#46; Võid kasutada ka enda valitud Pythoni IDE&#45;d&#46;
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) on Pythoni lihtsustatud tekstitöötlusteek&#46; Järgi TextBlobi veebisaidil olevaid juhiseid selle oma süsteemi installimiseks (paigalda ka korpused, nagu allpool näidatud):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Nõuanne&#58; saad Pythoni käivitada otse VS Code’i keskkondades&#46; Lisateavet leiad [dokumentatsioonist](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) lisateavet&#46;

## Masinatega suhtlemine

Arvutite inimkeelt mõistma panemise ajalugu ulatub aastakümnete taha ning üks esimesi teadlasi, kes loomuliku keele töötlust käsitles, oli *Alan Turing*.

### „Turingi test“

Uurides *tehisintellekti* 1950&#46; aastatel mõtles Turing, kas inimesele ja arvutile saaks korraldada vestlusliku testi (kirjaliku kirjavahetuse teel) nii, et vestluses osalev inimene ei teaks, kas ta suhtleb teise inimese või arvutiga&#46;

Kui inimene ei suudaks pärast teatava pikkusega vestlust kindlaks teha, kas vastused pärinevad arvutilt või mitte, kas saaks siis öelda, et arvuti *mõtleb*?

### Inspiratsioon – „jäljendamismäng“

Selle idee aluseks oli seltskonnamäng nimega *Jäljendamismäng* kus küsitleja on üksi toas ja peab kindlaks tegema, kumb kahest inimesest (teises toas) on mees ja kumb naine&#46; Küsitleja saab saata kirjalikke küsimusi ning peab püüdma leida küsimusi, mille kirjalikud vastused paljastavad salapärase inimese soo&#46; Loomulikult püüavad teises toas olevad mängijad küsitlejat vastustega eksitada või segadusse ajada, jättes samal ajal mulje, et vastavad ausalt&#46;

### Eliza arendamine

1960&#46; aastatel töötas üks MIT&#45;i teadlane nimega *Joseph Weizenbaum* välja [*Eliza*](https://wikipedia.org/wiki/ELIZA), arvutist „terapeudi“, kes esitas inimesele küsimusi ja jättis mulje, et mõistab tema vastuseid&#46; Kuigi Eliza oskas lauset sõeluda ning tuvastada teatud grammatilisi konstruktsioone ja märksõnu, et anda mõistlikuna näiv vastus, ei saa öelda, et ta oleks lausest *aru saanud* &#46; Kui Elizale esitati lause kujul "**Ma olen** <u>kurb</u>“, võis ta lauses sõnu ümber järjestada ja asendada, et moodustada vastus „Kui kaua oled **sa olnud** <u>kurb“&#46; Nii jäi mulje, et Eliza mõistis ütlust ja esitas jätkuküsimuse, kuigi tegelikult muutis ta aega ja lisas mõned sõnad&#46; Kui Eliza ei suutnud tuvastada märksõna, millele tal oli vastus, andis ta selle asemel juhusliku vastuse, mis võis sobida paljude erinevate ütlustega&#46; Elizat oli lihtne haneks tõmmata&#58; näiteks kui kasutaja kirjutas</u>". 

See jättis mulje, et Eliza mõistis väidet ja esitas jätkuküsimuse, kuigi tegelikult muutis ta aega ja lisas mõned sõnad&#46; Kui Eliza ei suutnud tuvastada märksõna, millele tal oli vastus, andis ta selle asemel juhusliku vastuse, mis võis sobida paljude erinevate ütlustega&#46; Elizat oli lihtne haneks tõmmata&#58; näiteks kui kasutaja kirjutas "**Sa oled** üks <u>jalgratas</u>“, võis ta vastata „Kui kaua olen **ma olnud** üks <u>jalgratas</u>?“, selle asemel et anda läbimõeldum vastus&#46;

[![Vestlus Elizaga](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Algse ELIZA programmi tutvustava video vaatamiseks klõpsa ülaloleval pildil

> Märkus&#58; ACM&#45;i kontoga saad lugeda algset kirjeldust [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) mis avaldati 1966&#46; aastal&#46; Teise võimalusena saad Eliza kohta lugeda [Vikipeediast](https://wikipedia.org/wiki/ELIZA)

## Harjutus – lihtsa vestlusroboti kirjutamine

Vestlusrobot, näiteks Eliza, on programm, mis küsib kasutajalt sisendit ning näib seda mõistvat ja arukalt vastavat&#46; Erinevalt Elizast pole meie robotil mitut reeglit, mis jätaksid mulje arukast vestlusest&#46; Selle asemel oskab meie robot ainult vestlust jätkata juhuslike vastustega, mis võivad sobida peaaegu igasse lihtsasse vestlusse&#46;

### Plaan

Vestlusroboti loomise etapid&#58;

1. Kuva juhised, mis selgitavad kasutajale, kuidas robotiga suhelda
2. Alusta tsüklit
   1. Võta vastu kasutaja sisend
   2. Kui kasutaja soovib väljuda, siis lõpeta
   3. Töötle kasutaja sisendit ja määra vastus (antud juhul valitakse vastus juhuslikult võimalike üldiste vastuste loendist)
   4. Kuva vastus
3. naase 2&#46; sammu juurde

### Roboti loomine

Loome nüüd roboti&#46; Alustame mõne fraasi määratlemisest&#46;

1. Loo see robot ise Pythonis, kasutades järgmisi juhuslikke vastuseid&#58;

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Siin on näidisväljund, millest juhinduda (kasutaja sisend on ridadel, mis algavad tekstiga `>`):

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

    Üks võimalik lahendus ülesandele on [siin](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Väljakutse

Vali üks ülaltoodud „peatu ja mõtle“ element ning proovi see kas koodis teostada või kirjuta lahendus paberile pseudokoodi abil&#46;

Järgmises õppetunnis saad teada veel mitmest loomuliku keele sõelumise ja masinõppe meetodist&#46;

## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Kordamine ja iseseisev õpe

Tutvu allolevate viidetega lisalugemiseks&#46;

### Viited

1. Schubert, Lenhart, „Arvutuslingvistika“, *Stanfordi filosoofiaentsüklopeedia* (2020&#46; aasta kevadväljaanne), Edward N. Zalta (toim&#46;), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princetoni ülikool „Teave WordNeti kohta&#46;“ [WordNet](https://wordnet.princeton.edu/)&#46; Princetoni ülikool&#46; 2010&#46; 

## Ülesanne 

[Otsi vestlusrobotit](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->