# Įvadas į natūraliosios kalbos apdorojimą

Šioje pamokoje trumpai apžvelgiama istorija ir svarbios sąvokos, susijusios su *natūraliosios kalbos apdorojimu*, kompiuterinės lingvistikos *pokrypiu*.

## [Testas prieš paskaitą](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Įvadas

NLP, kaip ji paprastai vadinama, yra viena žinomiausių sričių, kurioje mašininis mokymasis taikomas ir naudojamas gamybinėje programinėje įrangoje.

✅ Ar galite prisiminti programinę įrangą, kurią naudojate kasdien ir kurioje tikriausiai įdiegta NLP? O kaip dėl tekstų rengyklės ar mobiliųjų programėlių, kurias reguliariai naudojate?

Sužinosite apie:

- **Kalbų sampratą**. Kaip vystėsi kalbos ir kokios buvo pagrindinės jų tyrimų sritys.
- **Apibrėžtis ir sąvokas**. Taip pat sužinosite apibrėžtis ir sąvokas, susijusias su tekstų apdorojimu kompiuteriais, įskaitant sintaksinę analizę, gramatiką ir daiktavardžių bei veiksmažodžių atpažinimą. Šioje pamokoje bus kelios programavimo užduotys ir pristatytos kelios svarbios sąvokos, kurias išmoksite programuoti vėlesnėse pamokose.

## Kompiuterinė lingvistika

Kompiuterinė lingvistika – tai daugelį dešimtmečių vykdoma tyrimų ir plėtros sritis, nagrinėjanti, kaip kompiuteriai gali apdoroti kalbas ir net jas suprasti, versti bei jomis bendrauti. Natūraliosios kalbos apdorojimas (NLP) yra susijusi sritis, kurioje daugiausia dėmesio skiriama tam, kaip kompiuteriai apdoroja „natūralias“, arba žmonių, kalbas.

### Pavyzdys – diktavimas telefonu

Jei kada nors diktavote tekstą telefonui, užuot jį rašę, arba uždavėte klausimą virtualiajam asistentui, jūsų kalba buvo paversta tekstu, tada apdorota arba *išanalizuota* pagal kalbos, kuria kalbėjote, taisykles. Tada aptikti raktiniai žodžiai buvo paversti formatu, kurį telefonas ar asistentas galėjo suprasti ir pagal kurį galėjo atlikti veiksmus.

![supratimas](../../../../translated_images/lt/comprehension.619708fc5959b0f6.webp)
> Tikras kalbinis supratimas yra sudėtingas! Paveikslėlio autorė [Jen Looper](https://twitter.com/jenlooper)

### Kaip veikia ši technologija?

Tai įmanoma todėl, kad kažkas parašė tam skirtą kompiuterinę programą. Prieš kelis dešimtmečius kai kurie mokslinės fantastikos rašytojai prognozavo, kad žmonės dažniausiai kalbėsis su kompiuteriais, o šie visada tiksliai supras, ką žmonės turi omenyje. Deja, paaiškėjo, kad ši problema sudėtingesnė, nei daugelis įsivaizdavo. Nors šiandien ji suprantama kur kas geriau, siekiant „tobulai“ apdoroti natūraliąją kalbą vis dar kyla didelių iššūkių, ypač bandant suprasti sakinio prasmę. Tai ypač sudėtinga, kai reikia suprasti humorą ar atpažinti sakinyje tokias emocijas kaip sarkazmas.

Galbūt dabar prisiminėte mokyklos pamokas, kuriose mokytojas aiškino sakinio gramatines dalis. Kai kuriose šalyse mokiniai gramatikos ir lingvistikos mokosi kaip atskiro dalyko, tačiau daugelyje šalių šios temos įtrauktos į kalbos mokymąsi: tiek mokantis gimtosios kalbos pradinėje mokykloje, (mokantis skaityti ir rašyti,) tiek galbūt mokantis antrosios kalbos pagrindinėje ar vidurinėje mokykloje. Nesijaudinkite, jei nesate įgudę atskirti daiktavardžių nuo veiksmažodžių ar prieveiksmių nuo būdvardžių!

Jei jums sunku atskirti *paprastąjį esamąjį laiką* nuo *esamojo tęstinio laiko,*, jūs ne vieni. Daugeliui žmonių, net ir tiems, kuriems ši kalba yra gimtoji, tai sudėtinga. Gera žinia ta, kad kompiuteriai puikiai taiko formaliąsias taisykles, o jūs išmoksite rašyti kodą, kuris gali *atlikti sintaksinę analizę* taip pat gerai kaip žmogus. Vėliau nagrinėsite didesnį iššūkį – suprasti sakinio *reikšmę*, ir *nuotaiką*, .

## Būtinosios žinios

Pagrindinė šios pamokos būtinoji sąlyga – gebėti skaityti ir suprasti kalbą, kuria ji parašyta. Nereikės spręsti matematinių uždavinių ar lygčių. Nors pradinis autorius šią pamoką parašė anglų kalba, ji išversta ir į kitas kalbas, todėl galbūt skaitote vertimą. Pateikiama pavyzdžių, kuriuose lyginamos kelių skirtingų kalbų gramatikos taisyklės (ir nagrinėjami jų skirtumai). Šie pavyzdžiai *nėra* išversti, tačiau aiškinamasis tekstas yra, todėl prasmė turėtų būti aiški.

Programavimo užduotims naudosite Python, o pavyzdžiai parašyti naudojant Python 3.8.

Šiame skyriuje jums reikės ir naudosite:

- **Python 3 pagrindų**.  Python 3 programavimo kalbos pagrindų: šioje pamokoje naudojama įvestis, ciklai, failų skaitymas ir masyvai.
- **Visual Studio Code ir plėtinio**. Naudosime Visual Studio Code ir jos Python plėtinį. Taip pat galite naudoti bet kurią pasirinktą Python IDE.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) yra supaprastinta tekstų apdorojimo biblioteka, skirta Python. Vadovaudamiesi TextBlob svetainėje pateiktomis instrukcijomis įdiekite ją savo sistemoje (taip pat įdiekite korpusus, kaip parodyta toliau):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Patarimas: Python galite vykdyti tiesiogiai VS Code aplinkose. Daugiau informacijos rasite [dokumentacijoje](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) .

## Pokalbiai su kompiuteriais

Bandymų išmokyti kompiuterius suprasti žmonių kalbą istorija siekia kelis dešimtmečius, o vienas pirmųjų mokslininkų, nagrinėjusių natūraliosios kalbos apdorojimą, buvo *Alan Turing*.

### Tiuringo testas

Kai Turingas XX a. šeštajame dešimtmetyje tyrinėjo *dirbtinį intelektą,* jis svarstė, ar žmogui ir kompiuteriui būtų galima surengti pokalbį (susirašinėjant tekstu,) kurio metu žmogus nežinotų, ar bendrauja su kitu žmogumi, ar su kompiuteriu.

Jei po tam tikro pokalbio žmogus negalėtų nustatyti, ar atsakymus pateikė kompiuteris, ar ne, ar būtų galima sakyti, kad kompiuteris *mąsto*?

### Įkvėpimo šaltinis – „imitacijos žaidimas“

Šios idėjos šaltinis buvo vakarėlių žaidimas, vadinamas *„Imitacijos žaidimu“,* kuriame tardytojas būna vienas kambaryje ir turi nustatyti, kuris iš dviejų žmonių (yra kitame kambaryje,) yra vyras, o kuris – moteris. Tardytojas gali siųsti raštelius ir turi sugalvoti klausimų, į kuriuos pateikti rašytiniai atsakymai atskleistų paslaptingo asmens lytį. Žinoma, kitame kambaryje esantys žaidėjai stengiasi suklaidinti tardytoją: atsako taip, kad jį apgautų ar supainiotų, kartu sudarydami įspūdį, jog atsako nuoširdžiai.

### Elizos kūrimas

XX a. septintajame dešimtmetyje MIT mokslininkas, vardu *Joseph Weizenbaum,* sukūrė [*Elizą*](https://wikipedia.org/wiki/ELIZA)– kompiuterinę „terapeutę“, kuri užduodavo žmogui klausimus ir sudarydavo įspūdį, kad supranta jo atsakymus. Tačiau nors Eliza galėjo atlikti sakinio sintaksinę analizę, atpažinti tam tikras gramatines konstrukcijas ir raktinius žodžius bei pateikti tinkamą atsakymą, negalima sakyti, kad ji *suprato* sakinį. Jei Elizai būtų pateiktas šabloną atitinkantis sakinys "**Aš esu** <u>liūdnas</u>“, ji galėtų pakeisti žodžių tvarką ir pakeisti kai kuriuos sakinio žodžius, kad atsakytų: „Kiek laiko jūs **jau esate buvęs** <u>liūdnas?“</u>". 

Taip susidarydavo įspūdis, kad Eliza suprato teiginį ir uždavė su juo susijusį klausimą, nors iš tikrųjų ji tik pakeitė laiką ir pridėjo kelis žodžius. Jei Eliza neatpažindavo raktinio žodžio, į kurį turėjo atsakymą, ji pateikdavo atsitiktinį atsakymą, tinkantį daugeliui skirtingų teiginių. Elizą buvo lengva apgauti: pavyzdžiui, jei naudotojas parašydavo "**Tu esi** dviratis <u>“</u>, ji galėtų atsakyti: „Kiek laiko aš **jau esu buvęs** dviratis <u>?“</u>užuot pateikusi labiau apgalvotą atsakymą.

[![Pokalbis su Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Spustelėkite aukščiau esantį paveikslėlį, jei norite žiūrėti vaizdo įrašą apie originalią ELIZA programą

> Pastaba. Jei turite ACM paskyrą, galite perskaityti originalų [Elizos](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) aprašymą, paskelbtą 1966 m. Taip pat galite paskaityti apie Elizą [Vikipedijoje](https://wikipedia.org/wiki/ELIZA)

## Praktinė užduotis – paprasto pokalbių roboto programavimas

Pokalbių robotas, kaip Eliza, yra programa, kuri gauna naudotojo įvestį ir, regis, ją supranta bei protingai atsako. Kitaip nei Eliza, mūsų robotas neturės kelių taisyklių, kurios sudarytų įspūdį, kad jis geba protingai bendrauti. Vietoj to jis turės tik vieną gebėjimą – palaikyti pokalbį atsitiktiniais atsakymais, kurie gali tikti beveik bet kokiam paprastam pokalbiui.

### Planavimas

Pokalbių roboto kūrimo veiksmai:

1. Parodykite instrukcijas, kuriose naudotojui paaiškinama, kaip bendrauti su robotu
2. Pradėkite ciklą
   1. Priimkite naudotojo įvestį
   2. Jei naudotojas nori išeiti, užbaikite ciklą
   3. Apdorokite naudotojo įvestį ir parinkite atsakymą (šiuo atveju atsakymas atsitiktinai parenkamas iš bendrinių atsakymų sąrašo)
   4. Parodykite atsakymą
3. grįžkite prie 2 veiksmo

### Roboto kūrimas

Dabar sukurkime robotą. Pradėsime nuo kelių frazių apibrėžimo.

1. Sukurkite šį robotą patys, naudodami Python ir šiuos atsitiktinius atsakymus:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Štai pavyzdinė išvestis, kuria galite vadovautis (naudotojo įvestis pateikta eilutėse, prasidedančiose `>`):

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

    Vienas iš galimų užduoties sprendimų pateiktas [čia](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀 Iššūkis

Pasirinkite vieną iš pirmiau pateiktų skirsnių „Sustokite ir pagalvokite“ ir pabandykite tai įgyvendinti kodu arba užrašykite sprendimą popieriuje, naudodami pseudokodą.

Kitoje pamokoje sužinosite apie kelis kitus natūraliosios kalbos sintaksinės analizės ir mašininio mokymosi metodus.

## [Testas po paskaitos](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Apžvalga ir savarankiškas mokymasis

Peržiūrėkite toliau pateiktus šaltinius ir pasinaudokite jais kaip papildoma literatūra.

### Šaltiniai

1. Schubert, Lenhart, „Computational Linguistics“, *Stanfordo filosofijos enciklopedija* (2020 m. pavasario leidimas), Edward N. Zalta (red.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University „About WordNet“. [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010 m. 

## Užduotis 

[Paieškokite pokalbių roboto](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->