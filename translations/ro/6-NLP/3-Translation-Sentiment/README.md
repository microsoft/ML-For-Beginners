# Traducerea și analiza sentimentelor cu ML

În lecțiile anterioare ai învățat cum să construiești un bot de bază folosind `TextBlob`, o bibliotecă ce integrează ML în culise pentru a efectua sarcini NLP de bază, precum extragerea grupurilor nominale. O altă provocare importantă în lingvistica computațională este _traducerea_ unei propoziții dintr-o limbă vorbită sau scrisă în alta.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Traducerea este o problemă foarte dificilă, agravată de faptul că există mii de limbi, fiecare cu reguli gramaticale foarte diferite. O abordare constă în convertirea regulilor gramaticii formale pentru o limbă, precum engleza, într-o structură independentă de limbă, apoi traducerea prin convertirea acesteia înapoi într-o altă limbă. Această abordare presupune următorii pași:

1. **Identificare**. Identifică sau etichetează cuvintele din limba-sursă drept substantive, verbe etc.
2. **Crearea traducerii**. Generează o traducere directă a fiecărui cuvânt în formatul limbii-țintă.

### Exemplu de propoziție: din engleză în irlandeză

În „engleză”, propoziția _Mă simt fericit_ are trei cuvinte în ordinea:

- **subiect** (eu)
- **verb** (simt)
- **adjectiv** (fericit)

Totuși, în limba „irlandeză”, aceeași propoziție are o structură gramaticală foarte diferită — emoții precum "*fericit*" sau "*trist*" sunt exprimate ca fiind *asupra* ta.

Expresia engleză `I feel happy` în irlandeză ar fi `Tá athas orm`. O *traducere literală* ar fi `Happy is upon me`.

Un vorbitor de irlandeză care ar traduce în engleză ar spune `I feel happy`, nu `Happy is upon me`, deoarece înțelege sensul propoziției, chiar dacă cuvintele și structura propoziției sunt diferite.

Ordinea formală a propoziției în irlandeză este:

- **verb** (Tá sau este)
- **adjectiv** (áthas, adică fericit)
- **subiect** (orm, adică asupra mea)

## Traducerea

Un program de traducere simplist ar putea traduce doar cuvintele, ignorând structura propoziției.

✅ Dacă ai învățat o a doua (sau a treia ori chiar mai multe) limbi ca adult, poate că ai început prin a gândi în limba ta maternă, traducând în minte un concept cuvânt cu cuvânt în a doua limbă, apoi rostind traducerea. Așa funcționează și programele de traducere computerizată simpliste. Este important să depășești această etapă pentru a ajunge la fluență!

Traducerea simplistă duce la traduceri greșite (și uneori hilare) : `I feel happy` se traduce literal prin `Mise bhraitheann athas` în irlandeză. Asta înseamnă (literalmente) `me feel happy` și nu este o propoziție validă în irlandeză. Deși engleza și irlandeza sunt limbi vorbite pe două insule învecinate, ele sunt foarte diferite și au structuri gramaticale diferite.

> Poți urmări câteva videoclipuri despre tradițiile lingvistice irlandeze, precum [acesta](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Abordări bazate pe învățarea automată

Până acum, ai învățat despre abordarea bazată pe reguli formale pentru procesarea limbajului natural. O altă abordare este să ignori sensul cuvintelor și _să folosești în schimb învățarea automată pentru a detecta tipare_. Acest lucru poate funcționa în traducere dacă ai multe texte (un *corpus*) sau texte (*corpusuri*) atât în limbile-sursă, cât și în cele-țintă.

De exemplu, să analizăm cazul romanului *Mândrie și prejudecată*, un roman englezesc celebru, scris de Jane Austen în 1813. Dacă ai la dispoziție cartea în engleză și o traducere realizată de un om în *franceză*, ai putea detecta expresii dintr-o limbă care sunt _traduse idiomatic_ în cealaltă. Vei face acest lucru în curând.

De exemplu, când o expresie engleză precum `I have no money` este tradusă literal în franceză, ar putea deveni `Je n'ai pas de monnaie`. „Monnaie” este un fals prieten dificil din franceză, deoarece „money” și „monnaie” nu sunt sinonime. O traducere mai bună, pe care ar putea-o face un om, ar fi `Je n'ai pas d'argent`, deoarece transmite mai bine ideea că nu ai bani (și nu „mărunțiș”, care este sensul cuvântului „monnaie”).

![monnaie](../../../../translated_images/ro/monnaie.606c5fa8369d5c3b.webp)

> Imagine realizată de [Jen Looper](https://twitter.com/jenlooper)

Dacă un model ML are suficiente traduceri umane pe baza cărora să fie construit, poate îmbunătăți acuratețea traducerilor identificând tipare comune în texte traduse anterior de vorbitori umani experți ai ambelor limbi.

### Exercițiu — traducere

`TextBlob.translate()` a fost eliminat din TextBlob 0.18.0. Folosește `GoogleTranslator` din biblioteca `deep-translator` pentru a traduce propoziții. Păstrează `TextBlob` pentru exercițiul de analiză a sentimentelor de mai jos.

Instalează bibliotecile în mediul Python activ:

```bash
python -m pip install deep-translator textblob
```

Încearcă prima frază celebră din **Mândrie și prejudecată**:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate poate genera o traducere precum: „C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!”. Rezultatul exact poate varia pe măsură ce serviciul este actualizat.

Se poate susține că această traducere automată este, de fapt, mult mai exactă decât traducerea franceză a cărții din 1932, realizată de V. Leconte și Ch. Pressoir:

„C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.”

În acest caz, traducerea bazată pe ML se descurcă mai bine decât traducătorul uman, care adaugă inutil cuvinte în textul autoarei originale pentru a-l face mai „clar”.

> Ce se întâmplă aici? În culise, `GoogleTranslator` folosește Google Translate, o IA sofisticată, capabilă să analizeze milioane de expresii pentru a prezice cele mai potrivite șiruri pentru sarcina respectivă. Acest exemplu necesită o conexiune la internet, dar nu și o cheie API. Textul este trimis către un serviciu extern, așa că nu folosi texte sensibile sau private. Disponibilitatea serviciului și limitele de utilizare pot afecta exercițiul.

✅ Încearcă și alte propoziții. Care traducere este mai bună, cea ML sau cea umană? În ce cazuri?

## Analiza sentimentelor

Un alt domeniu în care învățarea automată poate funcționa foarte bine este analiza sentimentelor. O abordare a analizei sentimentelor fără ML constă în identificarea cuvintelor și expresiilor „pozitive” și „negative”. Apoi, pentru un text nou, se calculează valoarea totală a cuvintelor pozitive, negative și neutre pentru a identifica sentimentul general. 

Această abordare poate fi păcălită cu ușurință, așa cum poate ai văzut în sarcina Marvin — propoziția `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` exprimă sarcasm și un sentiment negativ, dar algoritmul simplu detectează „grozav”, „minunat”, „bucuros” ca pozitive și „risipă”, „pierdut” și „întunecat” ca negative. Sentimentul general este influențat de aceste cuvinte contradictorii.

✅ Oprește-te o clipă și gândește-te cum exprimăm sarcasmul ca vorbitori. Intonația joacă un rol important. Încearcă să rostești expresia „Ei bine, filmul acela a fost grozav” în moduri diferite, ca să descoperi cum transmite vocea ta sensul.

### Abordări ML

Abordarea ML ar presupune colectarea manuală a unor texte negative și pozitive — tweeturi, recenzii de filme sau orice altceva pentru care oamenii au acordat un punctaj *și* o opinie scrisă. Apoi, tehnicile NLP pot fi aplicate opiniilor și punctajelor, astfel încât să iasă la iveală tipare (de exemplu, recenziile pozitive de film tind să conțină expresia „demn de Oscar” mai des decât cele negative, iar recenziile pozitive ale restaurantelor folosesc „gourmet” mult mai des decât „dezgustător”).

> ⚖️ **Exemplu**: Dacă ai lucra în biroul unui politician și s-ar dezbate o lege nouă, alegătorii ar putea trimite biroului e-mailuri în favoarea sau împotriva legii respective. Să presupunem că ți se cere să citești e-mailurile și să le sortezi în două teancuri: *în favoarea* și *împotrivă*. Dacă ar fi multe e-mailuri, te-ai putea simți copleșit încercând să le citești pe toate. N-ar fi grozav dacă un bot le-ar putea citi pe toate în locul tău, le-ar înțelege și ți-ar spune în ce teanc trebuie pus fiecare e-mail? 
> 
> O modalitate de a realiza acest lucru este să folosești învățarea automată. Ai antrena modelul cu o parte dintre e-mailurile *împotrivă* și o parte dintre cele *în favoarea* . Modelul ar tinde să asocieze expresii și cuvinte cu tabăra împotrivă sau cu cea în favoare, *dar nu ar înțelege conținutul*, ci doar că anumite cuvinte și tipare apar mai des într-un e-mail *împotrivă* sau într-unul *în favoare* . Ai putea să-l testezi cu câteva e-mailuri pe care nu le-ai folosit la antrenarea modelului și să vezi dacă ajunge la aceeași concluzie ca tine. Apoi, odată ce ai fi mulțumit de acuratețea modelului, ai putea procesa e-mailurile viitoare fără să le citești pe fiecare în parte.

✅ Ți se pare că acest proces seamănă cu procesele folosite în lecțiile anterioare?

## Exercițiu — propoziții cu sentiment

Sentimentul este măsurat printr-o valoare de *polaritate* între -1 și 1, unde -1 indică sentimentul cel mai negativ, iar 1 cel mai pozitiv. Sentimentul este măsurat și printr-un scor de obiectivitate între 0 și 1 (0) și subiectivitate (1).

Recitește romanul lui Jane Austen *Mândrie și prejudecată*. Textul este disponibil aici, pe site-ul [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Exemplul de mai jos prezintă un program scurt care analizează sentimentul primei și ultimei propoziții din carte și afișează polaritatea și subiectivitatea sentimentului/scorul de obiectivitate.

Ar trebui să folosești biblioteca `TextBlob` biblioteca (descrisă mai sus) pentru a determina `sentiment` (nu trebuie să-ți scrii propriul calculator de sentimente) în următoarea sarcină.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Vei vedea următorul rezultat:

```output
It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want # of a wife. has a sentiment of Sentiment(polarity=0.20952380952380953, subjectivity=0.27142857142857146)

Darcy, as well as Elizabeth, really loved them; and they were
     both ever sensible of the warmest gratitude towards the persons
      who, by bringing her into Derbyshire, had been the means of
      uniting them. has a sentiment of Sentiment(polarity=0.7, subjectivity=0.8)
```

## Provocare — verifică polaritatea sentimentului

Sarcina ta este să determini, folosind polaritatea sentimentului, dacă *Mândrie și prejudecată* conține mai multe propoziții absolut pozitive decât absolut negative. Pentru această sarcină, poți presupune că un scor de polaritate de 1 sau -1 indică, respectiv, un sentiment absolut pozitiv sau negativ.

**Pași:**

1. Descarcă o [copie a romanului Mândrie și prejudecată](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) de pe Project Gutenberg, ca fișier .txt. Elimină metadatele de la începutul și sfârșitul fișierului, păstrând doar textul original
2. Deschide fișierul în Python și extrage conținutul sub formă de șir de caractere
3. Creează un obiect TextBlob folosind șirul cu textul cărții
4. Analizează fiecare propoziție din carte într-o buclă
   1. Dacă polaritatea este 1 sau -1, stochează propoziția într-un tablou sau într-o listă de mesaje pozitive ori negative
5. La final, afișează toate propozițiile pozitive și negative (separat) precum și numărul fiecăreia.

Iată un exemplu de [soluție](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Verificarea cunoștințelor

1. Sentimentul se bazează pe cuvintele folosite în propoziție, dar codul *înțelege* cuvintele?
2. Crezi că polaritatea sentimentului este exactă sau, cu alte cuvinte, *ești de acord* cu scorurile?
   1. În special, ești de acord sau nu cu polaritatea absolut **pozitivă** a următoarelor propoziții?
      * „Ce tată minunat aveți, fetelor!”, a spus ea după ce ușa s-a închis.
      * „Presupun că ți-ai încheiat evaluarea domnului Darcy”, spuse domnișoara Bingley; „și, te rog, care este rezultatul?” „Sunt pe deplin convinsă că domnul Darcy nu are niciun defect.”
      * Cât de minunat se întâmplă astfel de lucruri!
      * Detest din tot sufletul lucrurile de acest fel.
      * Charlotte este o gospodină excelentă, aș zice.
      * „Este într-adevăr încântător!
      * Sunt atât de fericită!
      * Ideea ta cu poneii este încântătoare.
   2. Următoarele trei propoziții au primit un scor de sentiment absolut pozitiv, dar, citite cu atenție, nu sunt pozitive. De ce a considerat analiza sentimentelor că sunt propoziții pozitive?
      * Voi fi fericită când șederea lui la Netherfield se va încheia!” „Aș vrea să pot spune ceva care să te consoleze”, răspunse Elizabeth; „dar nu-mi stă deloc în putere.”
      * Dacă aș putea doar să te văd fericită!
      * Suferința noastră este foarte mare, draga mea Lizzy.
   3. Ești de acord sau nu cu polaritatea absolut **negativă** a următoarelor propoziții?
      - Toată lumea este dezgustată de mândria lui.
      - „Aș vrea să știu cum se poartă cu străinii.” „Atunci vei afla — dar pregătește-te pentru ceva îngrozitor.”
      - Pauza i se păru îngrozitoare lui Elizabeth.
      - Ar fi îngrozitor!

✅ Orice admirator al lui Jane Austen știe că aceasta își folosește adesea cărțile pentru a critica aspectele mai ridicole ale societății engleze din perioada Regenței. Elizabeth Bennet, personajul principal din *Mândrie și prejudecată*, este o observatoare atentă a societății, (la fel ca autoarea,) iar limbajul ei este adesea bogat în nuanțe. Chiar și domnul Darcy, (interesul amoros din poveste,) remarcă felul jucăuș și ironic în care Elizabeth folosește limbajul: „Te cunosc de destulă vreme ca să știu că îți place mult să susții uneori opinii care, de fapt, nu sunt ale tale.”

---

## 🚀 Provocare

Poți să-l faci pe Marvin și mai bun extrăgând și alte caracteristici din inputul utilizatorului?

## [Test de verificare după curs](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Recapitulare și studiu individual

Există multe modalități de a extrage sentimentul din text. Gândiți-vă la aplicațiile de business care ar putea folosi această tehnică. Gândiți-vă la felul în care poate da greș. Aflați mai multe despre sistemele sofisticate, pregătite pentru mediul enterprise, care analizează sentimentul, precum [Azure Text Analysis](https://docs.microsoft.com/azure/cognitive-services/Text-Analytics/how-tos/text-analytics-how-to-sentiment-analysis?tabs=version-3-1?WT.mc_id=academic-77952-leestott). Testați câteva dintre propozițiile din Mândrie și prejudecată de mai sus și vedeți dacă poate detecta nuanțele.

## Temă 

[Licență poetică](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->