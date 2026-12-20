# Uvod u obradu prirodnog jezika

Ova lekcija donosi kratak pregled povijesti i važnih pojmova iz područja *obrade prirodnog jezika*, područja *računalne lingvistike*.

## [Kviz prije lekcije](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Uvod

Obrada prirodnog jezika (NLP), kako se obično naziva, jedno je od najpoznatijih područja u kojima se strojno učenje primjenjuje i koristi u produkcijskom softveru.

✅ Možete li se sjetiti softvera koji svakodnevno koristite, a koji vjerojatno sadrži neku funkcionalnost za obradu prirodnog jezika? A što je s programima za obradu teksta ili mobilnim aplikacijama koje redovito koristite?

Naučit ćete o:

- **Pojmu jezika**. Kako su se jezici razvijali i koja su bila glavna područja njihova proučavanja.
- **Definicijama i pojmovima**. Naučit ćete i definicije i pojmove koji se odnose na način na koji računala obrađuju tekst, uključujući parsiranje, gramatiku te prepoznavanje imenica i glagola. U ovoj lekciji ima nekoliko zadataka programiranja i uvodi se nekoliko važnih pojmova čije ćete kodiranje naučiti u sljedećim lekcijama.

## Računalna lingvistika

Računalna lingvistika područje je istraživanja i razvoja koje se proučava već mnogo desetljeća. Bavi se time kako računala mogu raditi s jezicima, pa ih čak i razumjeti, prevoditi i njima komunicirati. Obrada prirodnog jezika (NLP) srodno je područje usmjereno na to kako računala mogu obrađivati „prirodne”, odnosno ljudske jezike.

### Primjer – diktiranje na telefonu

Ako ste ikada diktirali tekst telefonu umjesto da ga tipkate ili postavili pitanje virtualnom asistentu, vaš je govor pretvoren u tekst, a zatim obrađen ili *raščlanjen* na temelju jezika kojim ste govorili. Prepoznate ključne riječi zatim su obrađene u oblik koji je telefon ili asistent mogao razumjeti i na temelju njega djelovati.

![razumijevanje](../../../../translated_images/hr/comprehension.619708fc5959b0f6.webp)
> Pravo jezično razumijevanje teško je postići! Slika: [Jen Looper](https://twitter.com/jenlooper)

### Kako je omogućena ova tehnologija?

To je moguće jer je netko napisao računalni program koji to radi. Prije nekoliko desetljeća neki su pisci znanstvene fantastike predviđali da će ljudi uglavnom razgovarati sa svojim računalima, a da će računala uvijek točno razumjeti što misle. Nažalost, pokazalo se da je to teži problem nego što su mnogi zamišljali. Iako se danas mnogo bolje razumije, i dalje postoje znatni izazovi u postizanju „savršene” obrade prirodnog jezika kada je riječ o razumijevanju značenja rečenice. To je posebno težak problem kada treba razumjeti humor ili prepoznati emocije poput sarkazma u rečenici.

Možda se sada prisjećate školskih sati na kojima je učitelj obrađivao rečenične dijelove. U nekim se zemljama učenici gramatiku i lingvistiku uče kao zaseban predmet, no u mnogima su te teme dio učenja jezika: bilo da je riječ o vašem materinskom jeziku u osnovnoj školi (učenje čitanja i pisanja) i možda drugom jeziku u višim razredima osnovne škole ili u srednjoj školi. Ne brinite ako niste stručnjak za razlikovanje imenica od glagola ili priloga od pridjeva!

Ako vam je teško razlikovati *prezent* i *prezent kontinuirani*, niste jedini. Mnogima je to teško, čak i izvornim govornicima nekog jezika. Dobra je vijest da su računala vrlo dobra u primjeni formalnih pravila, a naučit ćete pisati kod koji može *raščlaniti* rečenicu jednako dobro kao čovjek. Veći je izazov, kojim ćete se pozabaviti kasnije, razumijevanje *značenja*, i *sentimenta*, rečenice.

## Preduvjeti

Glavni je preduvjet za ovu lekciju sposobnost čitanja i razumijevanja jezika na kojem je napisana. Nema matematičkih zadataka ni jednadžbi koje treba riješiti. Iako je izvorni autor lekciju napisao na engleskom, prevedena je i na druge jezike, pa možda čitate prijevod. U primjerima se koristi nekoliko različitih jezika (radi usporedbe različitih gramatičkih pravila pojedinih jezika). Ti primjeri *nisu* prevedeni, ali popratni je tekst preveden, pa bi značenje trebalo biti jasno.

Za zadatke programiranja koristit ćete Python, a u primjerima se koristi Python 3.8.

U ovom će vam odjeljku trebati i koristit ćete:

- **Poznavanje Pythona 3**.  Poznavanje programiranja u Pythonu 3; u ovoj se lekciji koriste unos, petlje, čitanje datoteka i polja.
- **Visual Studio Code + proširenje**. Koristit ćemo Visual Studio Code i njegovo proširenje za Python. Možete koristiti i neki Python IDE po vlastitom izboru.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) pojednostavljena je biblioteka za obradu teksta u Pythonu. Slijedite upute na stranici TextBloba da biste ga instalirali na svoj sustav (instalirajte i korpuse, kao što je prikazano u nastavku):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Savjet: Python možete izravno pokretati u okruženjima VS Codea. Više informacija potražite u [dokumentaciji](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) .

## Razgovor sa strojevima

Povijest pokušaja da se računala nauče razumjeti ljudski jezik seže desetljećima unatrag, a jedan od prvih znanstvenika koji se bavio obradom prirodnog jezika bio je *Alan Turing*.

### „Turingov test”

Dok je Turing istraživao *umjetnu inteligenciju* pedesetih godina 20. stoljeća, razmatrao je može li se čovjeku i računalu zadati razgovorni test (putem dopisivanja tipkanjem) u kojem čovjek koji sudjeluje u razgovoru ne bi znao razgovara li s drugim čovjekom ili s računalom.

Ako čovjek nakon određenog trajanja razgovora ne bi mogao utvrditi potječu li odgovori od računala, bi li se tada moglo reći da računalo *razmišlja*?

### Nadahnuće – „igra oponašanja”

Ideja za to potekla je iz društvene igre pod nazivom *Igra oponašanja* u kojoj se ispitivač nalazi sam u prostoriji i treba utvrditi koje su dvije osobe (u drugoj prostoriji) muškarac, a koja žena. Ispitivač može slati poruke i mora pokušati smisliti pitanja čiji bi pisani odgovori otkrili spol tajanstvene osobe. Naravno, igrači u drugoj prostoriji pokušavaju zavarati ispitivača tako što odgovaraju na pitanja na način koji ga može navesti na pogrešan zaključak ili ga zbuniti, a istodobno ostavljaju dojam da odgovaraju iskreno.

### Razvoj Elize

Šezdesetih godina 20. stoljeća znanstvenik s MIT-a *Joseph Weizenbaum* razvio je [*Elizu*](https://wikipedia.org/wiki/ELIZA), računalnu „terapeutkinju” koja je postavljala pitanja čovjeku i ostavljala dojam da razumije njegove odgovore. Međutim, iako je Eliza mogla raščlaniti rečenicu te prepoznati određene gramatičke konstrukcije i ključne riječi kako bi pružila razuman odgovor, ne može se reći da je *razumjela* rečenicu. Ako bi Elizi bila zadana rečenica u obliku "**Ja sam** <u>tužan</u>”, mogla bi preurediti i zamijeniti riječi u rečenici kako bi sastavila odgovor „Koliko ste dugo **već** <u>tužni</u>". 

Time se stvarao dojam da je Eliza razumjela izjavu i postavila dodatno pitanje, dok je zapravo samo mijenjala glagolsko vrijeme i dodavala nekoliko riječi. Ako Eliza nije mogla prepoznati ključnu riječ za koju je imala pripremljen odgovor, umjesto toga dala bi nasumičan odgovor koji bi mogao odgovarati mnogim različitim izjavama. Elizu se lako moglo zavarati; primjerice, ako bi korisnik napisao "**Vi ste** bicikl <u>bicikl</u>”, mogla bi odgovoriti „Koliko sam dugo ja **bio** bicikl <u>bicikl</u>?”, umjesto da pruži smisleniji odgovor.

[![Razgovor s Elizom](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Kliknite gornju sliku za video o izvornom programu ELIZA

> Napomena: Izvorni opis programa [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) objavljen 1966. možete pročitati ako imate račun na ACM-u. Možete pročitati i o Elizi na [Wikipediji](https://wikipedia.org/wiki/ELIZA)

## Vježba – programiranje jednostavnog razgovornog bota

Razgovorni bot, poput Elize, program je koji potiče korisnika na unos i ostavlja dojam da razumije te inteligentno odgovara. Za razliku od Elize, naš bot neće imati više pravila koja bi mu omogućila da ostavlja dojam inteligentnog razgovora. Umjesto toga, imat će samo jednu sposobnost: održavati razgovor nasumičnim odgovorima koji bi mogli odgovarati gotovo svakom jednostavnom razgovoru.

### Plan

Koraci za izradu razgovornog bota:

1. Ispišite upute koje korisniku objašnjavaju kako komunicirati s botom
2. Pokrenite petlju
   1. Prihvatite korisnikov unos
   2. Ako je korisnik zatražio izlaz, izađite iz petlje
   3. Obradite korisnikov unos i odredite odgovor (u ovom je slučaju odgovor nasumično odabran s popisa mogućih općenitih odgovora)
   4. Ispišite odgovor
3. vratite se na 2. korak

### Izrada bota

Izradimo sada bota. Započet ćemo definiranjem nekoliko fraza.

1. Sami izradite ovaj bot u Pythonu koristeći sljedeće nasumične odgovore:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Ovdje je primjer izlaza koji vam može poslužiti kao vodič (unos korisnika nalazi se u recima koji počinju s `>`):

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

    Jedno moguće rješenje zadatka nalazi se [ovdje](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Izazov

Odaberite jedan od gornjih elemenata „Zastanite i razmislite” pa ga pokušajte implementirati u kodu ili na papir napišite rješenje u pseudokodu.

U sljedećoj ćete lekciji naučiti o nekoliko drugih pristupa raščlanjivanju prirodnog jezika i strojnom učenju.

## [Kviz nakon lekcije](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Ponavljanje i samostalno učenje

Pročitajte sljedeće izvore za dodatno čitanje.

### Literatura

1. Schubert, Lenhart, „Računalna lingvistika”, *Stanfordova enciklopedija filozofije* (izdanje iz proljeća 2020.), Edward N. Zalta (ur.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Sveučilište Princeton, „O WordNetu.” [WordNet](https://wordnet.princeton.edu/). Sveučilište Princeton. 2010. 

## Zadatak 

[Potražite bota](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->