# Introducere în procesarea limbajului natural

Această lecție prezintă pe scurt istoria și conceptele importante ale *procesării limbajului natural*, un subdomeniu al *lingvisticii computaționale*.

## [Chestionar înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introducere

Procesarea limbajului natural (NLP), așa cum este cunoscută în mod obișnuit, este unul dintre cele mai cunoscute domenii în care învățarea automată a fost aplicată și utilizată în software-ul de producție.

✅ Te poți gândi la un software pe care îl folosești zilnic și care probabil include funcții de procesare a limbajului natural? Dar la programele de procesare a textului sau la aplicațiile mobile pe care le folosești în mod regulat?

Vei învăța despre:

- **Ideea de limbă**. Cum s-au dezvoltat limbile și care au fost principalele domenii de studiu.
- **Definiții și concepte**. Vei învăța, de asemenea, definiții și concepte despre modul în care computerele procesează textul, inclusiv analiza sintactică, gramatica și identificarea substantivelor și verbelor. Această lecție include câteva sarcini de programare și introduce mai multe concepte importante pe care vei învăța să le transpui în cod în lecțiile următoare.

## Lingvistica computațională

Lingvistica computațională este un domeniu de cercetare și dezvoltare cu o istorie de mai multe decenii, care studiază modul în care computerele pot lucra cu limbile și chiar le pot înțelege, traduce și folosi pentru a comunica. Procesarea limbajului natural (NLP) este un domeniu conex, axat pe modul în care computerele pot procesa limbile „naturale”, adică limbile umane.

### Exemplu – dictarea pe telefon

Dacă ai dictat vreodată ceva pe telefon în loc să tastezi sau ai adresat o întrebare unui asistent virtual, vorbirea ta a fost transformată în text și apoi procesată sau *analizată sintactic* în limba pe care ai vorbit-o. Cuvintele-cheie detectate au fost apoi procesate într-un format pe care telefonul sau asistentul îl putea înțelege și la care putea reacționa.

![înțelegere](../../../../translated_images/ro/comprehension.619708fc5959b0f6.webp)
> Înțelegerea lingvistică reală este dificilă! Imagine realizată de [Jen Looper](https://twitter.com/jenlooper)

### Cum este posibilă această tehnologie?

Acest lucru este posibil deoarece cineva a scris un program pentru computer care să-l realizeze. Cu câteva decenii în urmă, unii scriitori de science-fiction au prezis că oamenii vor vorbi mai ales cu computerele lor, iar acestea vor înțelege întotdeauna exact ce au vrut să spună. Din păcate, s-a dovedit că problema era mai dificilă decât își imaginaseră mulți și, deși astăzi este mult mai bine înțeleasă, există provocări semnificative în obținerea unei procesări „perfecte” a limbajului natural atunci când vine vorba de înțelegerea sensului unei propoziții. Este o problemă deosebit de dificilă când trebuie înțelese umorul sau emoțiile, cum ar fi sarcasmul, dintr-o propoziție.

Poate că în acest moment îți amintești de orele de la școală în care profesorul a predat părțile de vorbire dintr-o propoziție. În unele țări, elevii studiază gramatica și lingvistica ca materii separate, dar în multe altele aceste subiecte fac parte din învățarea unei limbi: fie a limbii materne, în școala primară, unde înveți să citești și să scrii (să citești și să scrii) fie, poate, a unei a doua limbi, în ciclul gimnazial sau liceal. Nu-ți face griji dacă nu poți deosebi cu ușurință substantivele de verbe sau adverbele de adjective!

Dacă ai dificultăți în a distinge între *prezentul simplu* și *prezentul continuu*, nu ești singur. Pentru mulți oameni, chiar și pentru vorbitorii nativi ai unei limbi, este dificil. Vestea bună este că computerele se pricep foarte bine să aplice reguli formale, iar tu vei învăța să scrii cod care poate *analiza sintactic* o propoziție la fel de bine ca un om. Provocarea mai mare, pe care o vei explora mai târziu, este înțelegerea *sensului*, și *sentimentului*, unei propoziții.

## Cunoștințe necesare

Principala condiție prealabilă pentru această lecție este să poți citi și înțelege limba în care este scrisă. Nu există probleme de matematică sau ecuații de rezolvat. Deși autorul original a scris această lecție în engleză, ea a fost tradusă și în alte limbi, așa că este posibil să citești o traducere. Există exemple în care sunt folosite mai multe limbi diferite (pentru a compara regulile gramaticale ale diferitelor limbi). Acestea sunt *nu* traduse, dar textul explicativ este tradus, așa că sensul ar trebui să fie clar.

Pentru sarcinile de programare vei folosi Python, iar exemplele sunt scrise în Python 3.8.

În această secțiune, vei avea nevoie de următoarele și le vei folosi:

- **Cunoștințe despre Python 3**.  Cunoștințe de programare în Python 3; în această lecție vei folosi input, bucle, citirea fișierelor și tablouri.
- **Visual Studio Code + extensia**. Vom folosi Visual Studio Code și extensia sa Python. Poți folosi și un IDE Python la alegere.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) este o bibliotecă simplificată de procesare a textului pentru Python. Urmează instrucțiunile de pe site-ul TextBlob pentru a o instala pe sistemul tău (instalează și corpusurile, așa cum se arată mai jos):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Sfat: poți rula Python direct în mediile VS Code. Consultă [documentația](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) pentru mai multe informații.

## Comunicarea cu mașinile

Istoria încercărilor de a face computerele să înțeleagă limbajul uman se întinde pe mai multe decenii, iar unul dintre primii oameni de știință care au luat în considerare procesarea limbajului natural a fost *Alan Turing*.

### „Testul Turing”

Când Turing cerceta *inteligența artificială* în anii 1950, s-a întrebat dacă un test conversațional ar putea fi susținut de un om și un computer (prin corespondență scrisă la tastatură) astfel încât omul participant la conversație să nu știe dacă vorbește cu un alt om sau cu un computer.

Dacă, după o anumită durată a conversației, omul nu putea stabili dacă răspunsurile veneau sau nu de la un computer, s-ar putea spune că acel computer *gândea*?

### Inspirația – „jocul imitației”

Ideea i-a venit de la un joc de petrecere numit *Jocul imitației* în care un interogator se află singur într-o cameră și trebuie să determine care dintre două persoane (aflate într-o altă cameră) sunt, respectiv, bărbat și femeie. Interogatorul poate trimite bilețele și trebuie să încerce să formuleze întrebări ale căror răspunsuri scrise să dezvăluie genul persoanei misterioase. Desigur, jucătorii din cealaltă cameră încearcă să-l păcălească pe interogator răspunzând într-un mod menit să-l inducă în eroare sau să-l deruteze, dar care să pară totodată sincer.

### Dezvoltarea Elizei

În anii 1960, un cercetător de la MIT pe nume *Joseph Weizenbaum* a dezvoltat [*Eliza*](https://wikipedia.org/wiki/ELIZA), un „terapeut” computerizat care îi punea întrebări omului și crea impresia că îi înțelegea răspunsurile. Cu toate acestea, deși Eliza putea analiza sintactic o propoziție și identifica anumite construcții gramaticale și cuvinte-cheie pentru a oferi un răspuns rezonabil, nu se putea spune că *înțelegea* propoziția. Dacă Eliza primea o propoziție care urma tiparul "**Sunt** <u>trist</u>”, putea reordona și înlocui cuvinte din propoziție pentru a formula răspunsul „De cât timp ai fost **tu** <u>trist</u>". 

Acest lucru crea impresia că Eliza înțelesese afirmația și punea o întrebare de continuare, când, de fapt, schimba timpul verbal și adăuga câteva cuvinte. Dacă Eliza nu identifica un cuvânt-cheie la care să știe să răspundă, oferea în schimb un răspuns aleatoriu, potrivit pentru multe afirmații diferite. Eliza putea fi păcălită cu ușurință; de exemplu, dacă un utilizator scria "**Ești** o <u>bicicletă</u>”, putea răspunde cu „De cât timp **am fost eu** o <u>bicicletă</u>?”, în loc să dea un răspuns mai rațional.

[![O conversație cu Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Dă clic pe imaginea de mai sus pentru a viziona un videoclip despre programul ELIZA original

> Notă: Poți citi descrierea originală a programului [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) publicată în 1966, dacă ai un cont ACM. Alternativ, poți citi despre Eliza pe [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Exercițiu – programarea unui bot conversațional de bază

Un bot conversațional, precum Eliza, este un program care solicită informații de la utilizator și pare să le înțeleagă și să răspundă inteligent. Spre deosebire de Eliza, botul nostru nu va avea mai multe reguli care să-i dea impresia că poartă o conversație inteligentă. În schimb, va avea o singură abilitate: să mențină conversația prin răspunsuri aleatorii care s-ar putea potrivi în aproape orice conversație simplă.

### Planul

Pașii pentru construirea unui bot conversațional:

1. Afișează instrucțiuni care explică utilizatorului cum să interacționeze cu botul
2. Începe o buclă
   1. Acceptă datele introduse de utilizator
   2. Dacă utilizatorul a cerut să iasă, atunci ieși
   3. Procesează datele introduse de utilizator și stabilește răspunsul (în acest caz, răspunsul este ales aleatoriu dintr-o listă de răspunsuri generice posibile)
   4. Afișează răspunsul
3. revino la pasul 2

### Construirea botului

Hai să creăm botul. Vom începe prin a defini câteva expresii.

1. Creează singur acest bot în Python, folosind următoarele răspunsuri aleatorii:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Iată un exemplu de rezultat care te poate ghida (datele introduse de utilizator se află pe liniile care încep cu `>`):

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

## 🚀 Provocare

Alege unul dintre elementele „Oprește-te și gândește-te” de mai sus și încearcă fie să-l implementezi în cod, fie să scrii o soluție pe hârtie folosind pseudocod.

În lecția următoare, vei învăța despre alte câteva metode de analiză sintactică a limbajului natural și de învățare automată.

## [Chestionar după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Recapitulare și studiu individual

Consultă referințele de mai jos pentru lecturi suplimentare.

### Referințe

1. Schubert, Lenhart, „Lingvistică computațională”, *Enciclopedia Stanford de Filosofie* (Ediția din primăvara anului 2020), Edward N. Zalta (ed.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Universitatea Princeton, „Despre WordNet.” [WordNet](https://wordnet.princeton.edu/). Universitatea Princeton. 2010. 

## Temă 

[Caută un bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->