# Tehnici de învățare automată

Procesul de construire, utilizare și întreținere a modelelor de învățare automată și a datelor pe care le folosesc este foarte diferit de multe alte fluxuri de lucru de dezvoltare. În această lecție, vom clarifica acest proces și vom prezenta principalele tehnici pe care trebuie să le cunoști. Vei:

- Înțelege, la nivel general, procesele care stau la baza învățării automate.
- Explora concepte de bază precum „modele”, „predicții” și „date de antrenare”.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Învățare automată pentru începători - Tehnici de învățare automată](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Fă clic pe imaginea de mai sus pentru un scurt videoclip care prezintă această lecție.

## Introducere

La nivel general, procesul de creare a modelelor de învățare automată (ML) este alcătuit din mai mulți pași:

1. **Stabilește întrebarea**. Majoritatea proceselor de ML încep cu o întrebare la care nu se poate răspunde printr-un simplu program condițional sau printr-un motor bazat pe reguli. Aceste întrebări vizează adesea predicții bazate pe o colecție de date.
2. **Colectează și pregătește datele**. Pentru a putea răspunde la întrebare, ai nevoie de date. Calitatea și, uneori, cantitatea datelor vor determina cât de bine poți răspunde la întrebarea inițială. Vizualizarea datelor este un aspect important al acestei etape. Tot în această etapă, datele sunt împărțite într-un set de antrenare și unul de testare pentru a construi un model.
3. **Alege o metodă de antrenare**. În funcție de întrebare și de natura datelor, trebuie să alegi cum vrei să antrenezi un model, astfel încât să reflecte cât mai bine datele și să facă predicții precise pe baza lor. Aceasta este partea procesului tău de ML care necesită expertiză specifică și, adesea, o cantitate considerabilă de experimentare.
4. **Antrenează modelul**. Folosind datele de antrenare, vei utiliza diverși algoritmi pentru a antrena un model să recunoască tipare în date. Modelul poate folosi ponderi interne care pot fi ajustate pentru a acorda prioritate anumitor părți ale datelor în detrimentul altora și pentru a construi un model mai bun.
5. **Evaluează modelul**. Folosește date care nu au mai fost văzute până acum (datele de testare) din setul pe care l-ai colectat pentru a vedea cum funcționează modelul.
6. **Ajustarea parametrilor**. Pe baza performanței modelului, poți relua procesul folosind parametri sau variabile diferite, care controlează comportamentul algoritmilor folosiți pentru antrenarea modelului.
7. **Fă predicții**. Folosește date noi pentru a testa precizia modelului.

## Ce întrebare să pui

Computerele sunt deosebit de pricepute la descoperirea tiparelor ascunse în date. Această capacitate este foarte utilă cercetătorilor care au întrebări despre un anumit domeniu, la care nu se poate răspunde cu ușurință prin crearea unui motor bazat pe reguli condiționale. De exemplu, într-o sarcină actuarială, un specialist în știința datelor ar putea construi reguli manuale privind mortalitatea fumătorilor în comparație cu cea a nefumătorilor.

Totuși, atunci când sunt luate în considerare multe alte variabile, un model de ML s-ar putea dovedi mai eficient pentru a prezice ratele mortalității viitoare pe baza istoricului de sănătate din trecut. Un exemplu mai optimist ar fi realizarea unor predicții meteorologice pentru luna aprilie într-o anumită locație, pe baza unor date care includ latitudinea, longitudinea, schimbările climatice, apropierea de ocean, tiparele curentului jet și multe altele.

✅ Acest [set de diapozitive](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) despre modelele meteorologice oferă o perspectivă istorică asupra utilizării ML în analiza vremii.  

## Etape pregătitoare

Înainte de a începe construirea modelului, trebuie să finalizezi mai multe sarcini. Pentru a-ți testa întrebarea și a formula o ipoteză pe baza predicțiilor unui model, trebuie să identifici și să configurezi mai multe elemente.

### Date

Pentru a putea răspunde cu un anumit grad de certitudine la întrebarea ta, ai nevoie de o cantitate suficientă de date de tipul potrivit. În această etapă, trebuie să faci două lucruri:

- **Colectarea datelor**. Ținând cont de lecția anterioară despre echitatea în analiza datelor, colectează datele cu grijă. Fii atent la sursele acestor date, la eventualele prejudecăți inerente și documentează-le originea.
- **Pregătirea datelor**. Procesul de pregătire a datelor cuprinde mai mulți pași. Este posibil să fie nevoie să reunești datele și să le normalizezi dacă provin din surse diverse. Poți îmbunătăți calitatea și cantitatea datelor prin diverse metode, cum ar fi conversia șirurilor de caractere în numere (așa cum facem în [Grupare](../../5-Clustering/1-Visualize/README.md)). De asemenea, poți genera date noi pe baza celor originale (așa cum facem în [Clasificare](../../4-Classification/1-Introduction/README.md)). Poți curăța și edita datele (așa cum vom face înainte de lecția despre [Aplicația web](../../3-Web-App/README.md) lecție). În cele din urmă, poate fi nevoie și să le randomizezi și să le amesteci, în funcție de tehnicile de antrenare folosite.

✅ După ce ai colectat și prelucrat datele, acordă-ți un moment pentru a verifica dacă structura lor îți permite să răspunzi la întrebarea propusă. Este posibil ca datele să nu funcționeze bine pentru sarcina ta, așa cum descoperim în lecțiile noastre despre [Grupare](../../5-Clustering/1-Visualize/README.md) lecții!

### Caracteristici și țintă

O [caracteristică](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) este o proprietate măsurabilă a datelor tale. În multe seturi de date, aceasta este exprimată ca antet de coloană, de exemplu „dată”, „dimensiune” sau „culoare”. Variabila caracteristică, reprezentată de obicei ca `X` în cod, reprezintă variabila de intrare care va fi folosită pentru a antrena un model.

O țintă este ceea ce încerci să prezici. Ținta, reprezentată de obicei ca `y` în cod, reprezintă răspunsul la întrebarea pe care încerci să o adresezi datelor tale: în decembrie, ce **culoare** de dovleci va fi cea mai ieftină? În San Francisco, în ce cartiere va fi cel mai bun **preț**? Uneori, ținta este numită și atribut etichetă.

### Selectarea variabilei caracteristică

🎓 **Selectarea și extragerea caracteristicilor** Cum știi ce variabilă să alegi atunci când construiești un model? Probabil vei parcurge un proces de selectare sau de extragere a caracteristicilor pentru a alege variabilele potrivite pentru un model cât mai performant. Totuși, acestea nu sunt același lucru: „Extragerea caracteristicilor creează caracteristici noi din funcții ale caracteristicilor originale, în timp ce selectarea caracteristicilor returnează un subset al acestora.” ([sursa](https://wikipedia.org/wiki/Feature_selection))

### Vizualizează datele

Un aspect important al trusei de instrumente a specialistului în știința datelor este capacitatea de a vizualiza datele folosind câteva biblioteci excelente, precum Seaborn sau MatPlotLib. Reprezentarea vizuală a datelor te poate ajuta să descoperi corelații ascunse de care poți profita. De asemenea, vizualizările te pot ajuta să descoperi prejudecăți sau date dezechilibrate (așa cum descoperim în [Clasificare](../../4-Classification/2-Classifiers-1/README.md)).

### Împarte setul de date

Înainte de antrenare, trebuie să împarți setul de date în două sau mai multe părți de dimensiuni diferite, care să reprezinte totuși bine datele.

- **Antrenare**. Această parte a setului de date este adaptată modelului pentru a-l antrena. Acest set constituie cea mai mare parte a setului de date original.
- **Testare**. Un set de testare este un grup independent de date, adesea colectat din datele originale, pe care îl folosești pentru a confirma performanța modelului construit.
- **Validare**. Un set de validare este un grup independent, mai mic, de exemple pe care îl folosești pentru a ajusta hiperparametrii sau arhitectura modelului și a-i îmbunătăți performanța. În funcție de dimensiunea datelor și de întrebarea pe care o adresezi, este posibil să nu fie nevoie să construiești acest al treilea set (așa cum menționăm în [Prognozarea seriilor temporale](../../7-TimeSeries/1-Introduction/README.md)).

## Construirea unui model

Folosind datele de antrenare, scopul tău este să construiești un model, adică o reprezentare statistică a datelor, utilizând diverși algoritmi pentru a-l **antrena** . Antrenarea unui model îl expune la date și îi permite să facă presupuneri despre tiparele percepute pe care le descoperă, le validează și le acceptă sau le respinge.

### Alege o metodă de antrenare

În funcție de întrebare și de natura datelor, vei alege o metodă de antrenare. Parcurgând [documentația Scikit-learn](https://scikit-learn.org/stable/user_guide.html) — pe care o folosim în acest curs — poți explora numeroase modalități de a antrena un model. În funcție de experiența ta, s-ar putea să fie nevoie să încerci mai multe metode diferite pentru a construi cel mai bun model. Probabil vei parcurge un proces în care specialiștii în știința datelor evaluează performanța unui model furnizându-i date nevăzute, verificând precizia, prejudecățile și alte probleme care îi pot degrada calitatea și alegând metoda de antrenare cea mai potrivită pentru sarcina respectivă.

### Antrenează un model

Cu datele de antrenare la dispoziție, ești gata să le „potrivești” pentru a crea un model. Vei observa că în multe biblioteci de ML găsești codul „model.fit” — acesta este momentul în care trimiți variabila caracteristică sub forma unei matrice de valori (de obicei „X”) și o variabilă țintă (de obicei „y”).

### Evaluează modelul

După încheierea procesului de antrenare (care poate necesita multe iterații sau „epoci” pentru a antrena un model mare), vei putea evalua calitatea modelului folosind date de testare pentru a-i măsura performanța. Aceste date reprezintă un subset al datelor originale pe care modelul nu le-a analizat anterior. Poți afișa un tabel cu valorile care măsoară calitatea modelului.

🎓 **Potrivirea modelului**

În contextul învățării automate, potrivirea modelului se referă la precizia funcției care stă la baza modelului atunci când acesta încearcă să analizeze date cu care nu este familiarizat.

🎓 **Subajustarea** și **supraadaptarea** sunt probleme frecvente care degradează calitatea modelului, deoarece acesta se potrivește insuficient sau excesiv datelor. Astfel, modelul face predicții care se aliniază prea strâns sau prea vag la datele de antrenare. Un model supraajustat prezice foarte bine datele de antrenare deoarece a învățat prea bine detaliile și zgomotul din acestea. Un model subajustat nu este precis, deoarece nu poate analiza cu precizie nici datele de antrenare, nici datele pe care încă nu le-a „văzut”.

![model supraajustat](../../../../translated_images/ro/overfitting.1c132d92bfd93cb6.webp)
> Infografic realizat de [Jen Looper](https://twitter.com/jenlooper)

## Ajustarea parametrilor

După finalizarea antrenării inițiale, observă calitatea modelului și gândește-te cum o poți îmbunătăți modificând „hiperparametrii”. Citește mai multe despre acest proces [în documentație](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Predicție

Acesta este momentul în care poți folosi date complet noi pentru a testa precizia modelului. Într-un context de ML „aplicat”, în care construiești resurse web pentru a utiliza modelul în producție, acest proces poate presupune colectarea datelor de la utilizatori (de exemplu, apăsarea unui buton) pentru a seta o variabilă și a o trimite modelului pentru inferență sau evaluare.

În aceste lecții, vei descoperi cum să folosești acești pași pentru a pregăti, construi, testa, evalua și face predicții — toate acțiunile unui specialist în știința datelor și multe altele — pe măsură ce înaintezi în călătoria ta pentru a deveni inginer ML „full stack”.

---

## 🚀Provocare

Desenează o diagramă de flux care să reprezinte pașii parcurși de un specialist în ML. Unde te afli acum în acest proces? Unde crezi că vei întâmpina dificultăți? Ce ți se pare ușor?

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Recapitulare și studiu individual

Caută online interviuri cu specialiști în știința datelor care vorbesc despre activitatea lor zilnică. Iată [unul](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Temă

[Intervievează un specialist în știința datelor](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->