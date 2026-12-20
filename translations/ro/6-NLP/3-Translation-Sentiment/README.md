# Traducerea și analiza sentimentelor cu ML

În lecțiile anterioare ai învățat cum să construiești un bot de bază folosind `TextBlob`, o bibliotecă ce încorporează ML în fundal pentru a efectua sarcini NLP de bază, precum extragerea sintagmelor nominale. O altă provocare importantă în lingvistica computațională este _traducerea_ exactă a unei propoziții dintr-o limbă vorbită sau scrisă în alta.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Traducerea este o problemă foarte dificilă, complicată de faptul că există mii de limbi, fiecare cu reguli gramaticale foarte diferite. O abordare constă în convertirea regulilor gramaticale formale ale unei limbi, precum engleza, într-o structură independentă de limbă, apoi traducerea prin reconvertirea acesteia într-o altă limbă. Această abordare presupune următorii pași:

1. **Identificare**. Identifică sau etichetează cuvintele din limba de intrare ca substantive, verbe etc.
2. **Crearea traducerii**. Produce o traducere directă a fiecărui cuvânt, conform formatului limbii țintă.

### Exemplu de propoziție, din engleză în irlandeză

În „engleză”, propoziția _Mă simt fericit_ are trei cuvinte, în această ordine:

- **subiect** (eu)
- **verb** (simt)
- **adjectiv** (fericit)

Totuși, în limba „irlandeză”, aceeași propoziție are o structură gramaticală foarte diferită — emoții precum "*fericit*" sau "*trist*" sunt exprimate ca fiind *asupra* ta.

Expresia engleză `I feel happy` în irlandeză ar fi `Tá athas orm`. O *literală* traducere ar fi `Happy is upon me`.

Un vorbitor de irlandeză care traduce în engleză ar spune `I feel happy`, nu `Happy is upon me`, deoarece înțelege sensul propoziției, chiar dacă cuvintele și structura propoziției sunt diferite.

Ordinea formală a propoziției în irlandeză este:

- **verb** (Tá sau este)
- **adjectiv** (áthas, adică fericit)
- **subiect** (orm, adică asupra mea)

## Traducerea

Un program de traducere naiv ar putea traduce doar cuvintele, ignorând structura propoziției.

✅ Dacă ai învățat o a doua (sau o a treia ori mai multe) limbi ca adult, este posibil să fi început prin a gândi în limba ta maternă, traducând în minte, cuvânt cu cuvânt, un concept în a doua limbă, apoi rostind traducerea. Așa funcționează și programele de traducere computerizată naive. Este important să depășești această etapă pentru a ajunge la fluență!

Traducerea naivă duce la traduceri greșite (și uneori hilare) : `I feel happy` se traduce literal prin `Mise bhraitheann athas` în irlandeză. Asta înseamnă (literal) `me feel happy` și nu este o propoziție validă în irlandeză. Deși engleza și irlandeza sunt limbi vorbite pe două insule foarte apropiate, sunt limbi foarte diferite, cu structuri gramaticale diferite.

> Poți urmări câteva videoclipuri despre tradițiile lingvistice irlandeze, precum [acesta](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Abordări bazate pe învățarea automată

Până acum, ai învățat despre abordarea procesării limbajului natural bazată pe reguli formale. O altă abordare este să ignori sensul cuvintelor și _să folosești în schimb învățarea automată pentru a detecta tipare_. Aceasta poate funcționa în traducere dacă ai multe texte (un *corpus*) sau texte (*corpusuri*) atât în limbile-sursă, cât și în limbile-țintă.

De exemplu, să luăm cazul romanului *Mândrie și prejudecată*, un roman englezesc celebru, scris de Jane Austen în 1813. Dacă consulți cartea în engleză și traducerea ei realizată de un om în *franceză*, ai putea identifica expresii dintr-o limbă care sunt _traduse idiomatic_ în cealaltă. Vei face asta în curând.

De exemplu, când o expresie engleză precum `I have no money` este tradusă literal în franceză, ar putea deveni `Je n'ai pas de monnaie`. „Monnaie” este un fals prieten înșelător în franceză, deoarece „money” și „monnaie” nu sunt sinonime. O traducere mai bună, pe care ar putea-o face un om, ar fi `Je n'ai pas d'argent`, deoarece transmite mai bine sensul că nu ai bani (și nu „mărunțiș”, care este sensul cuvântului „monnaie”).

![monnaie](../../../../translated_images/ro/monnaie.606c5fa8369d5c3b.webp)

> Imagine realizată de [Jen Looper](https://twitter.com/jenlooper)

Dacă un model ML are suficiente traduceri realizate de oameni pe care să se bazeze, poate îmbunătăți acuratețea traducerilor identificând tipare comune în texte traduse anterior de vorbitori experți ai ambelor limbi.

### Exercițiu opțional – traducere automată

`TextBlob.translate()` a fost eliminat din TextBlob 0.18.0. Exercițiile locale despre sentiment de mai jos folosesc `TextBlob` și nu au nevoie de un serviciu de traducere. Dacă vrei să explorezi traducerea automată, poți folosi opțional `GoogleTranslator` din biblioteca `deep-translator` .

Traducerea în direct este opțională. Dacă ai acces la internet și Google Translate este disponibil, instalează bibliotecile în mediul Python activ:

```bash
python -m pip install deep-translator textblob
```

Încearcă prima replică celebră din **Mândrie și prejudecată**. Rularea acestui exemplu trimite propoziția către serviciul extern de traducere Google, așa că folosește doar acest text publicat de Jane Austen, niciodată texte personale, private sau sensibile:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate poate produce o traducere precum: „C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!”. Acesta este un exemplu ilustrativ, nu rezultatul rulării tale curente; rezultatul exact se poate schimba pe măsură ce serviciul este actualizat.

Compar-o cu traducerea franceză a cărții din 1932, realizată de V. Leconte și Ch. Pressoir:

„C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.”

Versiunea din 1932 include detalii care nu apar în propoziția originală. Folosește exemplele pentru a reflecta la felul în care alegerile de traducere pot afecta sensul și contextul; nici traducerea automată, nici cea realizată de oameni nu este întotdeauna mai bună.

> Ce se întâmplă aici? În fundal, `GoogleTranslator` folosește Google Translate, o inteligență artificială sofisticată, capabilă să analizeze milioane de expresii pentru a prezice cele mai potrivite șiruri de text pentru sarcina respectivă. Acest exemplu necesită o conexiune la internet, dar nu și o cheie API. Trimite textul către un serviciu extern, așa că nu folosi texte sensibile sau private. Disponibilitatea serviciului și limitele de solicitări pot afecta exercițiul.

Dacă nu poți accesa Google Translate sau serviciul nu este disponibil ori a fost atinsă limita de solicitări, sari peste exemplul în direct și folosește cele două exemple de mai sus. Nu trebuie să cunoști franceza sau să instalezi o bibliotecă: propoziția engleză spune că se așteaptă ca un bărbat bogat și necăsătorit să-și dorească o soție. Pasajul din 1932 continuă descriind vecinii care îl consideră un posibil soț pentru fiicele lor. Acest context te ajută să discuți despre sens, dar lungimea singură nu indică acuratețea sau tonul. Apoi gândește-te la următoarele:

- Ce idei din propoziția engleză apar în fiecare exemplu? Ce idee suplimentară apare în pasajul din 1932?
- Cum afectează contextul adăugat sensul și acuratețea?
- Ce poți observa în privința lungimii și a formulării? Ce aprecieri despre sensul exact sau ton ar necesita cunoașterea limbii franceze?
- Adăugarea de detalii face automat ca o traducere să fie mai bună? De ce da sau de ce nu?

✅ Dacă traducerea în direct este disponibilă, încearcă și alte propoziții. Compară rezultatele cu exemplele oferite și discută când ar putea fi utile diferite alegeri de traducere.

## Analiza sentimentelor

Un alt domeniu în care învățarea automată poate funcționa foarte bine este analiza sentimentelor. O abordare a sentimentelor care nu folosește ML constă în identificarea cuvintelor și expresiilor „pozitive” și „negative”. Apoi, pentru un text nou, se calculează valoarea totală a cuvintelor pozitive, negative și neutre pentru a identifica sentimentul general. 

Această abordare poate fi ușor păcălită, după cum ai văzut în sarcina despre Marvin — propoziția `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` exprimă sarcasm și un sentiment negativ, dar algoritmul simplu detectează „grozav”, „minunat” și „bucuros” ca pozitive, iar „risipă”, „pierdut” și „întunecat” ca negative. Sentimentul general este influențat de aceste cuvinte contradictorii.

✅ Oprește-te o clipă și gândește-te cum transmitem sarcasmul atunci când vorbim. Intonația joacă un rol important. Încearcă să rostești expresia „Ei bine, filmul acela a fost grozav” în moduri diferite și observă cum transmite vocea ta sensul.

### Abordări ML

Abordarea ML ar presupune colectarea manuală a unor texte negative și pozitive — postări pe Twitter, recenzii de filme sau orice altceva căruia oamenii i-au dat un punctaj *și* o opinie scrisă. Apoi se pot aplica tehnici NLP opiniilor și punctajelor, astfel încât să apară tipare (de exemplu, recenziile pozitive de filme conțin mai des expresia „demn de Oscar” decât cele negative, iar recenziile pozitive ale restaurantelor folosesc mult mai des cuvântul „rafinat” decât „dezgustător”).

> ⚖️ **Exemplu**: Dacă ai lucra în biroul unui politician și s-ar dezbate o lege nouă, alegătorii ar putea trimite biroului e-mailuri în favoarea sau împotriva legii. Să presupunem că ți s-a cerut să citești e-mailurile și să le sortezi în două grămezi, *în favoarea* și *împotrivă*. Dacă ar fi multe e-mailuri, te-ai putea simți copleșit încercând să le citești pe toate. N-ar fi bine dacă un bot le-ar putea citi pe toate în locul tău, le-ar putea înțelege și ți-ar spune în care grămadă se încadrează fiecare e-mail? 
> 
> O modalitate de a realiza acest lucru este să folosești învățarea automată. Ai antrena modelul cu o parte dintre *mesajele de opoziție* și o parte dintre *mesajele de susținere* . Modelul ar tinde să asocieze expresii și cuvinte cu opoziția și cu susținerea, *dar nu ar înțelege conținutul*, ci doar că anumite cuvinte și tipare sunt mai susceptibile să apară într-un mesaj *de opoziție* sau într-un mesaj *de susținere* . Ai putea să-l testezi cu e-mailuri pe care nu le-ai folosit la antrenarea modelului și să vezi dacă ajunge la aceeași concluzie ca tine. Apoi, când ești mulțumit de acuratețea modelului, ai putea procesa e-mailurile viitoare fără să fie nevoie să le citești pe fiecare.

✅ Acest proces seamănă cu procesele pe care le-ai folosit în lecțiile anterioare?

## Exercițiu – propoziții cu sentiment

Sentimentul este măsurat printr-o *polaritate* de la -1 la 1, unde -1 indică cel mai negativ sentiment, iar 1 cel mai pozitiv. Sentimentul este măsurat și printr-un scor de la 0 la 1 pentru obiectivitate (0) și subiectivitate (1).

Aruncă din nou o privire asupra romanului lui Jane Austen *Mândrie și prejudecată*. Textul este disponibil aici, la [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Exemplul de mai jos prezintă un program scurt care analizează sentimentul primei și ultimei propoziții din carte și afișează polaritatea și subiectivitatea sentimentului/și scorul de obiectivitate.

Acest exercițiu rulează local cu TextBlob, inclus în [cerințele cursului](../../../../requirements.txt). Dacă faci doar acest exercițiu, instalează-l cu `python -m pip install textblob` în mediul tău activ. Nu ai nevoie să descarci cartea și nici `deep-translator` să calculezi scorul acestor două propoziții.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Citește valorile `polarity` și `subjectivity` afișate lângă fiecare propoziție. Care propoziție este evaluată de TextBlob ca fiind mai pozitivă? Compară alegerea cu felul în care interpretezi cuvintele *noroc* și *cea mai caldă recunoștință*.

## Provocare – verifică polaritatea sentimentului

Sarcina ta este să determini, folosind polaritatea sentimentului, dacă *Mândrie și prejudecată* conține mai multe propoziții absolut pozitive decât absolut negative. Pentru această sarcină, poți presupune că un scor de polaritate de 1 sau -1 indică un sentiment absolut pozitiv, respectiv negativ.

**Pași:**

1. Alege **Text simplu UTF-8** de pe [pagina cărții de pe Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Salveaz-o ca `pride.txt` lângă notebookul pe care îl vei rula. Elimină metadatele de la început și de la sfârșit, păstrând doar textul cărții. Pentru acest exercițiu care folosește întreaga carte, TextBlob are nevoie și de tokenizerul de propoziții în engleză din NLTK: rulează `python -m nltk.downloader punkt_tab` o dată în mediul tău activ.
2. Deschide fișierul în Python și extrage conținutul ca șir de caractere
3. Creează un TextBlob folosind șirul care conține cartea
4. Analizează fiecare propoziție din carte într-o buclă
   1. Dacă polaritatea este 1 sau -1, stochează propoziția într-un tablou sau într-o listă de mesaje pozitive sau negative
5. La final, afișează toate propozițiile pozitive și negative (separat) precum și numărul fiecăreia.

Iată un exemplu de [soluție](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Verificarea cunoștințelor

1. Sentimentul se bazează pe cuvintele folosite în propoziție, dar oare codul *înțelege* cuvintele?
2. Crezi că polaritatea sentimentului este exactă sau, cu alte cuvinte, *ești de acord* cu scorurile?
   1. Mai ales, ești de acord sau nu cu polaritatea absolut **pozitivă** a următoarelor propoziții?
      * „Ce tată minunat aveți, fetelor!”, spuse ea după ce ușa se închise.
      * „Presupun că ți-ai încheiat examinarea domnului Darcy”, spuse domnișoara Bingley; „și, te rog, care este rezultatul?” „Sunt pe deplin convinsă că domnul Darcy nu are niciun defect.”
      * Cât de minunat se întâmplă astfel de lucruri!
      * Detest din tot sufletul astfel de lucruri.
      * Charlotte este, fără îndoială, o gospodină excelentă.
      * „Este într-adevăr încântător”!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Următoarele 3 propoziții au primit un scor de sentiment absolut pozitiv, dar, la o lectură atentă, nu sunt propoziții pozitive. De ce a considerat analiza sentimentului că sunt pozitive?
      * Mă voi bucura nespus când șederea lui la Netherfield se va încheia!” „Aș vrea să pot spune ceva ca să te consolez”, a răspuns Elizabeth; „dar este cu totul în afara puterilor mele.
      * Dacă aș putea doar să te văd fericită!
      * Suferința noastră, draga mea Lizzy, este foarte mare.
   3. Ești de acord sau nu cu caracterul absolut **negativ** al polarității următoarelor propoziții?
      - Toată lumea este dezgustată de mândria lui.
      - „Aș vrea să știu cum se poartă printre străini.” „Atunci vei auzi — dar pregătește-te pentru ceva foarte îngrozitor.”
      - Pauza i s-a părut îngrozitoare lui Elizabeth.
      - Ar fi îngrozitor!

✅ Orice admirator al lui Jane Austen va înțelege că ea își folosește adesea cărțile pentru a critica aspectele mai ridicole ale societății engleze din perioada Regenței. Elizabeth Bennett, personajul principal din *Mândrie și prejudecată*, este o observatoare socială perspicace (ca autoarea) iar limbajul ei este adesea bogat în nuanțe. Chiar și dl. Darcy (personajul de care se îndrăgostește în poveste) remarcă felul jucăuș și ironic în care Elizabeth folosește limbajul: „Am avut plăcerea să vă cunosc suficient de mult ca să știu că vă bucurați foarte mult când susțineți, din când în când, opinii care, de fapt, nu vă aparțin.”

---

## 🚀Provocare

Poți îmbunătăți și mai mult Marvin extrăgând alte caracteristici din datele introduse de utilizator?

## [Test după prelegere](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Recapitulare și studiu individual

Există multe modalități de a estima sentimentul unui text. Gândiți-vă la aplicații de afaceri care ar putea folosi această tehnică și la felul în care ar putea da greș. Revedeți exemplele din *Mândrie și prejudecată* de mai sus: ce context sau nuanță nu surprinde un scor bazat pe cuvinte?

## Temă 

[Licență poetică](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->