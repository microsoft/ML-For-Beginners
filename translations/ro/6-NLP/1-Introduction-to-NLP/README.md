# Introducere în procesarea limbajului natural

Această lecție prezintă pe scurt istoria și conceptele importante ale *procesării limbajului natural*, un subdomeniu al *lingvisticii computaționale*.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introducere

Procesarea limbajului natural (NLP), cum este cunoscută de obicei, este unul dintre cele mai cunoscute domenii în care învățarea automată a fost aplicată și utilizată în software-ul de producție.

✅ Te poți gândi la un software pe care îl folosești în fiecare zi și care probabil include funcții de NLP? Dar la programele de procesare a textului sau la aplicațiile mobile pe care le folosești în mod regulat?

Vei învăța despre:

- **Ideea limbajelor**. Cum s-au dezvoltat limbajele și care au fost principalele domenii de studiu.
- **Definiții și concepte**. Vei învăța și definiții și concepte despre modul în care computerele procesează textul, inclusiv analiza sintactică, gramatica și identificarea substantivelor și verbelor. În această lecție există câteva sarcini de programare și sunt introduse mai multe concepte importante pe care vei învăța să le programezi în lecțiile următoare.

## Lingvistică computațională

Lingvistica computațională este un domeniu de cercetare și dezvoltare care există de multe decenii și studiază modul în care computerele pot lucra cu limbajele și chiar le pot înțelege, traduce și comunica. Procesarea limbajului natural (NLP) este un domeniu înrudit, axat pe modul în care computerele pot procesa limbajele „naturale”, adică limbile umane.

### Exemplu – dictare pe telefon

Dacă ai dictat vreodată text telefonului în loc să tastezi sau i-ai adresat o întrebare unui asistent virtual, vorbirea ta a fost convertită în text și apoi procesată sau *analizată sintactic* pornind de la limba în care ai vorbit. Cuvintele-cheie detectate au fost apoi prelucrate într-un format pe care telefonul sau asistentul îl putea înțelege și pe baza căruia putea acționa.

![înțelegere](../../../../translated_images/ro/comprehension.619708fc5959b0f6.webp)
> Înțelegerea lingvistică autentică este dificilă! Imagine de [Jen Looper](https://twitter.com/jenlooper)

### Cum este posibilă această tehnologie?

Acest lucru este posibil deoarece cineva a scris un program de calculator care îl realizează. Cu câteva decenii în urmă, unii autori de literatură științifico-fantastică au prezis că oamenii vor vorbi în mare parte cu computerele lor, iar computerele vor înțelege întotdeauna exact ce au vrut să spună. Din păcate, problema s-a dovedit mai dificilă decât și-au imaginat mulți și, deși astăzi o înțelegem mult mai bine, există provocări semnificative în obținerea unei procesări „perfecte” a limbajului natural, mai ales când vine vorba de înțelegerea sensului unei propoziții. Problema este deosebit de dificilă când trebuie înțelese umorul sau emoțiile, precum sarcasmul, dintr-o propoziție.

În acest moment, poate îți amintești de orele de la școală în care profesorul explica părțile de vorbire dintr-o propoziție. În unele țări, elevii învață gramatica și lingvistica ca materii de sine stătătoare, dar în multe altele aceste subiecte sunt incluse în procesul de învățare a unei limbi: fie limba maternă, în ciclul primar, (învățând să citești și să scrii) și, poate, o a doua limbă, în ciclul gimnazial sau liceal. Nu-ți face griji dacă nu ești expert în deosebirea substantivelor de verbe sau a adverbelor de adjective!

Dacă ai dificultăți în a deosebi *prezentul simplu* de *prezentul continuu*, nu ești singur. Pentru mulți oameni, chiar și pentru vorbitorii nativi, este un lucru dificil. Vestea bună este că computerele aplică foarte bine regulile formale, iar tu vei învăța să scrii cod care poate *analiza sintactic* o propoziție la fel de bine ca un om. Provocarea mai mare pe care o vei explora mai târziu este înțelegerea *sensului*, și *a sentimentului*, unei propoziții.

## Cunoștințe necesare

Principala condiție preliminară pentru această lecție este să poți citi și înțelege limba în care este scrisă. Nu există probleme de matematică sau ecuații de rezolvat. Deși autorul inițial a scris această lecție în engleză, ea este tradusă și în alte limbi, așa că este posibil să citești o traducere. Există exemple în care sunt folosite mai multe limbi diferite (pentru a compara regulile gramaticale ale diferitelor limbi). Acestea *nu sunt* traduse, însă textul explicativ este, așa că sensul ar trebui să fie clar.

Pentru sarcinile de programare, vei folosi Python, iar exemplele sunt scrise pentru Python 3.8.

În această secțiune, vei avea nevoie de următoarele și le vei folosi:

- **Cunoștințe de Python 3**.  Cunoștințe de programare în Python 3; în această lecție se folosesc intrări, bucle, citirea fișierelor și tablouri.
- **Visual Studio Code + extensie**. Vom folosi Visual Studio Code și extensia sa pentru Python. Poți folosi și un IDE Python la alegere.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) este o bibliotecă simplificată de procesare a textului pentru Python. Urmează instrucțiunile de pe site-ul TextBlob pentru a o instala pe sistemul tău (instalează și corpusurile, așa cum se arată mai jos):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Sfat: poți rula Python direct în mediile VS Code. Consultă [documentația](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) pentru mai multe informații.

## Comunicarea cu mașinile

Istoria încercărilor de a face computerele să înțeleagă limbajul uman se întinde pe parcursul mai multor decenii, iar unul dintre primii oameni de știință care au luat în considerare procesarea limbajului natural a fost *Alan Turing*.

### „Testul Turing”

Când Turing cerceta *inteligența artificială* în anii 1950, s-a întrebat dacă unei persoane și unui computer li s-ar putea administra un test conversațional (prin corespondență scrisă) în care persoana să nu știe dacă poartă o conversație cu un alt om sau cu un computer.

Dacă, după o conversație de o anumită durată, persoana nu putea stabili dacă răspunsurile proveneau sau nu de la un computer, s-ar putea spune atunci că acel computer *gândește*?

### Inspirația – „jocul imitației”

Ideea a pornit de la un joc de societate numit *Jocul imitației* în care un interogator se află singur într-o cameră și trebuie să determine care dintre două persoane (aflate într-o altă cameră) este bărbat și care este femeie. Interogatorul poate trimite bilețele și trebuie să încerce să găsească întrebări ale căror răspunsuri scrise dezvăluie genul persoanei misterioase. Desigur, jucătorii din cealaltă cameră încearcă să-l păcălească pe interogator răspunzând într-un mod care să-l inducă în eroare sau să-l deruteze, părând totodată că răspund sincer.

### Dezvoltarea lui Eliza

În anii 1960, un om de știință de la MIT, pe nume *Joseph Weizenbaum* a dezvoltat [*Eliza*](https://wikipedia.org/wiki/ELIZA), un „terapeut” computerizat care îi punea întrebări interlocutorului uman și crea impresia că îi înțelege răspunsurile. Totuși, deși Eliza putea analiza sintactic o propoziție și identifica anumite structuri gramaticale și cuvinte-cheie pentru a oferi un răspuns potrivit, nu se putea spune că *înțelegea* propoziția. Dacă Elizei i se prezenta o propoziție cu structura "**Sunt** <u>trist</u>”, putea reordona și înlocui cuvinte în propoziție pentru a formula răspunsul „De cât timp ești **tu** <u>trist</u>". 

?”. Acest lucru crea impresia că Eliza înțelegea afirmația și punea o întrebare de continuare, când, de fapt, schimba timpul verbal și adăuga câteva cuvinte. Dacă Eliza nu putea identifica un cuvânt-cheie pentru care avea un răspuns, oferea în schimb un răspuns aleatoriu care s-ar fi putut potrivi multor afirmații diferite. Eliza putea fi păcălită cu ușurință; de exemplu, dacă un utilizator scria "**Ești** o <u>bicicletă</u>”, putea răspunde „De cât timp sunt **eu** o <u>bicicletă</u>?”, în loc să ofere un răspuns mai logic.

[![Conversație cu Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Dă clic pe imaginea de mai sus pentru a viziona un videoclip despre programul ELIZA original

> Notă: poți citi descrierea originală a programului [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) publicată în 1966, dacă ai un cont ACM. Alternativ, poți citi despre Eliza pe [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Exercițiu – programarea unui bot conversațional simplu

Un bot conversațional, precum Eliza, este un program care solicită intervenția utilizatorului și pare să înțeleagă și să răspundă inteligent. Spre deosebire de Eliza, botul nostru nu va avea mai multe reguli care să-i dea impresia unei conversații inteligente. În schimb, va avea o singură abilitate: să mențină conversația prin răspunsuri aleatorii care s-ar putea potrivi în aproape orice conversație banală.

### Planul

Pașii pentru construirea unui bot conversațional:

1. Afișează instrucțiuni care îi explică utilizatorului cum să interacționeze cu botul
2. Începe o buclă
   1. Solicită introducerea textului de către utilizator
   2. Dacă utilizatorul a cerut să iasă, încheie execuția
   3. Procesează textul introdus de utilizator și determină răspunsul (în acest caz, răspunsul este ales aleatoriu dintr-o listă de răspunsuri generice posibile)
   4. Afișează răspunsul
3. revino la pasul 2

### Construirea botului

Să creăm botul. Vom începe prin a defini câteva expresii.

1. Creează singur acest bot în Python, folosind următoarele răspunsuri aleatorii:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Iată un exemplu de rezultat care te poate ghida (textul introdus de utilizator apare pe liniile care încep cu `>`):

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

    O posibilă soluție pentru sarcină este [aici](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Provocare

Alege unul dintre elementele „Oprește-te și gândește-te” de mai sus și încearcă fie să-l implementezi în cod, fie să scrii o soluție pe hârtie folosind pseudocod.

În lecția următoare, vei învăța despre alte metode de analiză sintactică a limbajului natural și despre învățarea automată.

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Recapitulare și studiu individual

Consultă referințele de mai jos pentru lecturi suplimentare.

### Referințe

1. Schubert, Lenhart, „Computational Linguistics”, *The Stanford Encyclopedia of Philosophy* (Ediția de primăvară 2020), Edward N. Zalta (ed.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University, „About WordNet.” [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Temă 

[Caută un bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->