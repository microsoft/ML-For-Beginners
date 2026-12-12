# Tehnici de învățare automată

Procesul de creare, utilizare și întreținere a modelelor de învățare automată și a datelor pe care le folosesc este foarte diferit de multe alte fluxuri de lucru pentru dezvoltare. În această lecție, vom clarifica acest proces și vom prezenta principalele tehnici pe care trebuie să le cunoști. Vei:

- Înțelege la nivel general procesele care stau la baza învățării automate.
- Explora concepte de bază precum „modele”, „predicții” și „date de antrenare”.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Învățare automată pentru începători - Tehnici de învățare automată](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Dă clic pe imaginea de mai sus pentru un videoclip scurt care prezintă această lecție.

## Introducere

La nivel general, procesul de creare a învățării automate (ML) este alcătuit din mai mulți pași:

1. **Stabilește întrebarea**. Majoritatea proceselor de ML încep cu o întrebare la care nu se poate răspunde printr-un program simplu bazat pe condiții sau printr-un motor bazat pe reguli. Aceste întrebări se referă adesea la predicții bazate pe un set de date.
2. **Colectează și pregătește datele**. Pentru a putea răspunde la întrebarea ta, ai nevoie de date. Calitatea și, uneori, cantitatea datelor tale vor determina cât de bine poți răspunde la întrebarea inițială. Vizualizarea datelor este un aspect important al acestei etape. Această etapă include și împărțirea datelor într-un set de antrenare și unul de testare, pentru a construi un model.
3. **Alege o metodă de antrenare**. În funcție de întrebarea ta și de natura datelor, trebuie să alegi cum vrei să antrenezi un model astfel încât să reflecte cât mai bine datele tale și să facă predicții precise pe baza lor. Aceasta este partea procesului tău de ML care necesită expertiză specifică și, adesea, o cantitate considerabilă de experimente.
4. **Antrenează modelul**. Folosind datele de antrenare, vei utiliza diverși algoritmi pentru a antrena un model să recunoască tipare în date. Modelul poate folosi ponderi interne care pot fi ajustate pentru a acorda prioritate anumitor părți ale datelor față de altele și pentru a construi un model mai bun.
5. **Evaluează modelul**. Folosești date care nu au mai fost văzute până acum (datele de testare) din setul pe care l-ai colectat, pentru a vedea cum funcționează modelul.
6. **Ajustarea parametrilor**. În funcție de performanța modelului, poți relua procesul folosind parametri sau variabile diferite, care controlează comportamentul algoritmilor utilizați pentru antrenarea modelului.
7. **Fă predicții**. Folosește intrări noi pentru a testa precizia modelului.

## Ce întrebare să pui

Calculatoarele sunt deosebit de bune la descoperirea tiparelor ascunse în date. Această capacitate este foarte utilă cercetătorilor care au întrebări despre un anumit domeniu, la care nu se poate răspunde cu ușurință prin crearea unui motor bazat pe reguli condiționale. De exemplu, într-o sarcină actuarială, un cercetător de date ar putea construi reguli elaborate manual privind mortalitatea fumătorilor și a nefumătorilor.

Totuși, atunci când se iau în calcul multe alte variabile, un model de ML s-ar putea dovedi mai eficient pentru a prezice ratele viitoare ale mortalității pe baza istoricului de sănătate din trecut. Un exemplu mai optimist ar putea fi realizarea unor predicții meteorologice pentru luna aprilie într-o anumită locație, pe baza unor date precum latitudinea, longitudinea, schimbările climatice, apropierea de ocean, tiparele curenților-jet și altele.

✅ Acest [set de diapozitive](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) despre modelele meteorologice oferă o perspectivă istorică asupra utilizării ML în analiza vremii.  

## Sarcini preliminare

Înainte de a începe construirea modelului, trebuie să îndeplinești câteva sarcini. Pentru a-ți testa întrebarea și a formula o ipoteză bazată pe predicțiile unui model, trebuie să identifici și să configurezi mai multe elemente.

### Date

Pentru a putea răspunde cu un anumit grad de certitudine la întrebarea ta, ai nevoie de suficiente date de tipul potrivit. În această etapă, trebuie să faci două lucruri:

- **Colectarea datelor**. Ținând cont de lecția anterioară despre corectitudinea în analiza datelor, colectează datele cu atenție. Informează-te despre sursele acestor date, despre eventualele prejudecăți inerente și documentează-le proveniența.
- **Pregătirea datelor**. Procesul de pregătire a datelor cuprinde mai mulți pași. Poate fi necesar să reunești datele și să le normalizezi dacă provin din surse diverse. Poți îmbunătăți calitatea și cantitatea datelor prin diverse metode, cum ar fi convertirea șirurilor de caractere în numere (așa cum facem în [Grupare](../../5-Clustering/1-Visualize/README.md)). De asemenea, poți genera date noi pe baza celor originale (așa cum facem în [Clasificare](../../4-Classification/1-Introduction/README.md)). Poți curăța și edita datele (așa cum vom face înainte de lecția [Aplicație web](../../3-Web-App/README.md) lecție). În cele din urmă, poate fi necesar și să le randomizezi și să le amesteci, în funcție de tehnicile tale de antrenare.

✅ După ce colectezi și prelucrezi datele, verifică dacă structura lor îți permite să răspunzi la întrebarea vizată. Este posibil ca datele să nu funcționeze bine pentru sarcina respectivă, așa cum descoperim în lecțiile noastre despre [Grupare](../../5-Clustering/1-Visualize/README.md) lecțiile!

### Caracteristici și țintă

O [caracteristică](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) este o proprietate măsurabilă a datelor tale. În multe seturi de date, aceasta este exprimată printr-un titlu de coloană, precum „dată”, „dimensiune” sau „culoare”. Variabila caracteristică, reprezentată de obicei ca `X` în cod, reprezintă variabila de intrare care va fi folosită pentru a antrena un model.

O țintă este ceea ce încerci să prezici. Ținta, reprezentată de obicei ca `y` în cod, reprezintă răspunsul la întrebarea pe care vrei să o adresezi datelor tale: în decembrie, ce **culoare de** dovleci va avea cel mai mic preț? În San Francisco, ce cartiere vor avea cele mai bune prețuri la proprietățile imobiliare **prețuri**? Uneori, ținta este numită și atribut de etichetă.

### Selectarea variabilei caracteristice

🎓 **Selectarea și extragerea caracteristicilor** Cum știi ce variabilă să alegi atunci când construiești un model? Probabil vei parcurge un proces de selectare sau de extragere a caracteristicilor pentru a alege variabilele potrivite modelului cu cele mai bune performanțe. Totuși, nu sunt același lucru: „Extragerea caracteristicilor creează caracteristici noi din funcții ale caracteristicilor originale, în timp ce selectarea caracteristicilor returnează un subset al acestora.” ([sursă](https://wikipedia.org/wiki/Feature_selection))

### Vizualizează datele

Un aspect important al setului de instrumente al unui cercetător de date este capacitatea de a vizualiza datele folosind câteva biblioteci excelente, precum Seaborn sau MatPlotLib. Reprezentarea vizuală a datelor te poate ajuta să descoperi corelații ascunse de care poți profita. Vizualizările te pot ajuta, de asemenea, să identifici prejudecăți sau date dezechilibrate (așa cum descoperim în [Clasificare](../../4-Classification/2-Classifiers-1/README.md)).

### Împarte setul de date

Înainte de antrenare, trebuie să împarți setul de date în două sau mai multe părți de dimensiuni diferite, care să reprezinte totuși bine datele.

- **Antrenare**. Această parte a setului de date este folosită pentru a antrena modelul. Acest set constituie majoritatea setului de date inițial.
- **Testare**. Un set de date de testare este un grup independent de date, adesea obținut din datele originale, pe care îl folosești pentru a confirma performanța modelului construit.
- **Validare**. Un set de validare este un grup independent, mai mic, de exemple, pe care îl folosești pentru a ajusta hiperparametrii sau arhitectura modelului și a-i îmbunătăți performanța. În funcție de dimensiunea datelor și de întrebarea pe care o pui, poate să nu fie nevoie să construiești acest al treilea set (așa cum menționăm în [Prognozarea seriilor temporale](../../7-TimeSeries/1-Introduction/README.md)).

## Construirea unui model

Folosind datele de antrenare, scopul tău este să construiești un model, adică o reprezentare statistică a datelor tale, folosind diverși algoritmi pentru a-l **antrena** . Antrenarea unui model îl expune la date și îi permite să facă presupuneri despre tiparele percepute pe care le descoperă, le validează și le acceptă sau le respinge.

### Alege o metodă de antrenare

În funcție de întrebarea ta și de natura datelor, vei alege o metodă de antrenare. Parcurgând [documentația Scikit-learn](https://scikit-learn.org/stable/user_guide.html) — pe care o folosim în acest curs — poți explora multe metode de antrenare a unui model. În funcție de experiența ta, poate fi necesar să încerci mai multe metode pentru a construi cel mai bun model. Probabil vei parcurge un proces în care cercetătorii de date evaluează performanța unui model furnizându-i date nevăzute anterior, verificând precizia, prejudecățile și alte probleme care îi pot degrada calitatea și alegând cea mai potrivită metodă de antrenare pentru sarcina respectivă.

### Antrenează un model

Având la dispoziție datele de antrenare, ești gata să le „potrivești” pentru a crea un model. Vei observa că în multe biblioteci de ML există codul „model.fit” — în acest moment, trimiți variabila caracteristică sub forma unui tablou de valori (de obicei „X”) și o variabilă țintă (de obicei „y”).

### Evaluează modelul

După încheierea procesului de antrenare (antrenarea unui model mare poate necesita multe iterații sau „epoci”), vei putea evalua calitatea modelului folosind date de testare pentru a-i măsura performanța. Aceste date sunt un subset al datelor originale pe care modelul nu le-a analizat anterior. Poți afișa un tabel cu indicatori despre calitatea modelului.

🎓 **Potrivirea modelului**

În contextul învățării automate, potrivirea modelului se referă la acuratețea funcției care stă la baza modelului, atunci când acesta încearcă să analizeze date cu care nu este familiarizat.

🎓 **Subpotrivirea** și **suprapotrivirea** sunt probleme frecvente care degradează calitatea modelului: potrivirea modelului este fie insuficientă, fie excesivă. Acest lucru face ca predicțiile modelului să fie fie prea apropiate, fie prea îndepărtate de datele de antrenare. Un model suprapotrivit prezice prea bine datele de antrenare, deoarece a învățat prea bine detaliile și zgomotul acestora. Un model subpotrivit nu este precis, deoarece nu poate analiza cu acuratețe nici datele de antrenare, nici datele pe care încă nu le-a „văzut”.

![model cu suprapotrivire](../../../../translated_images/ro/overfitting.1c132d92bfd93cb6.webp)
> Infografic realizat de [Jen Looper](https://twitter.com/jenlooper)

## Ajustarea parametrilor

După ce se încheie antrenarea inițială, observă calitatea modelului și ia în considerare îmbunătățirea lui prin modificarea „hiperparametrilor”. Citește mai multe despre acest proces [în documentație](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Predicție

Acesta este momentul în care poți folosi date complet noi pentru a testa precizia modelului. Într-un context de ML „aplicat”, în care construiești resurse web pentru a folosi modelul în producție, acest proces poate presupune colectarea de date de la utilizatori (de exemplu, apăsarea unui buton) pentru a seta o variabilă și a o trimite modelului pentru inferență sau evaluare.

În aceste lecții, vei descoperi cum să folosești acești pași pentru a pregăti, construi, testa și evalua modele și pentru a face predicții — toate activitățile unui cercetător de date și multe altele — pe măsură ce înaintezi în călătoria ta spre a deveni inginer de ML „full-stack”.

---

## 🚀 Provocare

Desenează o diagramă de flux care să ilustreze pașii parcurși de un specialist în ML. Unde te afli acum în acest proces? Unde crezi că vei întâmpina dificultăți? Ce ți se pare ușor?

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Recapitulare și studiu individual

Caută online interviuri cu cercetători de date care vorbesc despre activitatea lor zilnică. Iată [unul](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Temă

[Intervievează un cercetător de date](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->