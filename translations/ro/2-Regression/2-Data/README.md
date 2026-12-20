# Construiește un model de regresie folosind Scikit-learn: pregătește și vizualizează datele

![Infografică despre vizualizarea datelor](../../../../translated_images/ro/data-visualization.54e56dded7c1a804.webp)

Infografic realizat de [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Quiz înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Această lecție este disponibilă în R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Introducere

Acum că ai configurat instrumentele necesare pentru a începe să construiești modele de învățare automată cu Scikit-learn, ești gata să începi să pui întrebări despre datele tale. Când lucrezi cu date și aplici soluții de învățare automată, este foarte important să înțelegi cum să pui întrebarea potrivită pentru a valorifica la maximum potențialul setului tău de date.

În această lecție, vei învăța:

- Cum să-ți pregătești datele pentru construirea unui model.
- Cum să folosești Matplotlib pentru vizualizarea datelor.
- Cum să folosești Seaborn pentru o vizualizare mai expresivă a datelor.

## Pune întrebarea potrivită despre datele tale

Răspunsul pe care trebuie să-l obții va determina tipul de algoritmi de învățare automată pe care îi vei folosi. Iar calitatea răspunsului obținut va depinde în mare măsură de natura datelor tale.

Aruncă o privire asupra [datelor](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) furnizate pentru această lecție. Poți deschide acest fișier .csv în VS Code. O privire rapidă arată imediat că există celule goale și un amestec de șiruri de caractere și date numerice. Există și o coloană ciudată numită „Package”, în care datele includ valori precum „sacks”, „bins” și altele. De fapt, datele sunt puțin cam dezordonate.

[![Învățare automată pentru începători - Cum să analizezi și să cureți un set de date](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Dă clic pe imaginea de mai sus pentru a urmări un scurt videoclip despre pregătirea datelor pentru această lecție.

De fapt, nu se întâmplă prea des să primești un set de date complet pregătit pentru a crea imediat un model de învățare automată. În această lecție, vei învăța cum să pregătești un set de date brut folosind biblioteci Python standard. Vei învăța și diverse tehnici de vizualizare a datelor.

## Studiu de caz: „piața dovlecilor”

În acest dosar vei găsi un fișier .csv în dosarul rădăcină `data` numit [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) care conține 1757 de rânduri de date despre piața dovlecilor, grupate în funcție de oraș. Acestea sunt date brute extrase din [Rapoartele standard ale piețelor terminale pentru culturi speciale](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) distribuite de Departamentul Agriculturii al Statelor Unite.

### Pregătirea datelor

Aceste date sunt în domeniul public. Pot fi descărcate de pe site-ul USDA, în multe fișiere separate, câte unul pentru fiecare oraș. Pentru a evita prea multe fișiere separate, am concatenat toate datele orașelor într-o singură foaie de calcul, așa că am _pregătit deja_ puțin datele. În continuare, să le examinăm mai îndeaproape.

### Datele despre dovleci - primele concluzii

Ce observi în aceste date? Ai văzut deja că există un amestec de șiruri de caractere, numere, celule goale și valori neobișnuite, pe care trebuie să le interpretezi.

Ce întrebare poți pune despre aceste date folosind o tehnică de regresie? De exemplu: „Prezice prețul unui dovleac de vânzare într-o anumită lună.” Dacă examinăm din nou datele, observăm că trebuie să facem câteva modificări pentru a crea structura de date necesară acestei sarcini.
## Exercițiu - analizează datele despre dovleci

Să folosim [Pandas](https://pandas.pydata.org/), (numele înseamnă `Python Data Analysis`) un instrument foarte util pentru structurarea datelor, pentru a analiza și pregăti aceste date despre dovleci.

### Mai întâi, verifică datele lipsă

Mai întâi, va trebui să verifici dacă lipsesc date:

1. Convertește datele în formatul lunii (acestea sunt date din SUA, așadar formatul este `MM/DD/YYYY`).
2. Extrage luna într-o coloană nouă.

Deschide fișierul _notebook.ipynb_ în Visual Studio Code și importă foaia de calcul într-un nou dataframe Pandas.

1. Folosește funcția `head()` pentru a vedea primele cinci rânduri.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Ce funcție ai folosi pentru a vedea ultimele cinci rânduri?

1. Verifică dacă există date lipsă în dataframe-ul actual:

    ```python
    pumpkins.isnull().sum()
    ```

    Lipsesc unele date, dar poate că acest lucru nu contează pentru sarcina de față.

1. Pentru a lucra mai ușor cu dataframe-ul, selectează doar coloanele de care ai nevoie, folosind funcția `loc` care extrage din dataframe-ul original un grup de rânduri (transmis ca prim parametru) și coloane (transmise ca al doilea parametru). Expresia `:` din exemplul de mai jos înseamnă „toate rândurile”.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### În al doilea rând, determină prețul mediu al dovlecilor

Gândește-te cum poți determina prețul mediu al unui dovleac într-o anumită lună. Ce coloane ai alege pentru această sarcină? Indiciu: vei avea nevoie de 3 coloane.

Soluție: calculează media coloanelor `Low Price` și `High Price` pentru a completa noua coloană Price și convertește coloana Date astfel încât să afișeze doar luna. Din fericire, conform verificării de mai sus, nu lipsesc date sau prețuri.

1. Pentru a calcula media, adaugă următorul cod:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Poți afișa orice date dorești pentru verificare folosind `print(month)`.

2. Acum, copiază datele convertite într-un dataframe Pandas nou:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Afișarea dataframe-ului îți va arăta un set de date curat și bine organizat, pe baza căruia poți construi noul model de regresie.

### Dar stai! Aici este ceva ciudat

Dacă te uiți la coloana `Package` , dovlecii se vând în multe unități de măsură diferite. Unii se vând în măsuri de „1 1/9 bushel”, iar alții în măsuri de „1/2 bushel”, unii la bucată, alții la kilogram, iar alții în cutii mari cu lățimi diferite.

> Se pare că este foarte greu să cântărești dovlecii în mod consecvent

Dacă examinăm datele originale, observăm că orice valoare din `Unit of Sale` egală cu „EACH” sau „PER BIN” are și `Package` tipul „per inch”, „per bin” sau „each”. Se pare că este foarte greu să cântărești dovlecii în mod consecvent, așa că îi vom filtra selectând doar dovlecii care au șirul „bushel” în coloana `Package` .

1. Adaugă un filtru în partea de sus a fișierului, sub importul inițial al fișierului .csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Dacă afișezi acum datele, vei vedea că obții doar aproximativ 415 de rânduri care conțin dovleci vânduți la bushel.

### Dar stai! Mai este un lucru de făcut

Ai observat că valoarea bushelului variază de la un rând la altul? Trebuie să normalizezi prețurile astfel încât să le afișezi per bushel, așa că fă niște calcule pentru a le standardiza.

1. Adaugă aceste linii după blocul care creează dataframe-ul new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Potrivit informațiilor de pe [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), greutatea unui bushel depinde de tipul produsului, deoarece este o măsură de volum. „Un bushel de roșii, de exemplu, ar trebui să cântărească 56 de livre... Frunzele și verdețurile ocupă mai mult spațiu la o greutate mai mică, așa că un bushel de spanac cântărește doar 20 de livre.” Totul este destul de complicat! Să nu ne complicăm cu transformarea bushelurilor în livre și să calculăm, în schimb, prețul per bushel. Tot acest studiu al bushelurilor de dovleci arată însă cât de important este să înțelegi natura datelor tale!

Acum poți analiza prețurile pe unitate în funcție de măsura bushelului. Dacă afișezi datele încă o dată, vei vedea că sunt standardizate.

✅ Ai observat că dovlecii vânduți la jumătate de bushel sunt foarte scumpi? Îți poți da seama de ce? Indiciu: dovlecii mici sunt mult mai scumpi decât cei mari, probabil fiindcă sunt mult mai mulți într-un bushel, având în vedere spațiul nefolosit ocupat de un dovleac mare, gol, pentru plăcintă.

## Strategii de vizualizare

O parte din rolul specialistului în știința datelor este să demonstreze calitatea și natura datelor cu care lucrează. Pentru aceasta, creează adesea vizualizări interesante - diagrame, grafice și reprezentări - care ilustrează diferite aspecte ale datelor. Astfel, pot arăta vizual relații și lacune care altfel ar fi greu de identificat.

[![Învățare automată pentru începători - Cum să vizualizezi datele cu Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Dă clic pe imaginea de mai sus pentru a urmări un scurt videoclip despre vizualizarea datelor pentru această lecție.

Vizualizările pot ajuta și la determinarea tehnicii de învățare automată cea mai potrivită pentru date. De exemplu, o diagramă de dispersie ale cărei puncte par să urmeze o linie indică faptul că datele sunt potrivite pentru o regresie liniară.

O bibliotecă de vizualizare a datelor care funcționează bine în notebook-urile Jupyter este [Matplotlib](https://matplotlib.org/) (pe care ai văzut-o și în lecția anterioară).

> Aprofundează-ți experiența de vizualizare a datelor cu [aceste tutoriale](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Exercițiu - experimentează cu Matplotlib

Încearcă să creezi câteva grafice simple pentru a afișa noul dataframe pe care tocmai l-ai creat. Ce ar arăta un grafic liniar simplu?

1. Importă Matplotlib în partea de sus a fișierului, sub importul Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Execută din nou întregul notebook pentru a-l actualiza.
1. În partea de jos a notebook-ului, adaugă o celulă pentru a reprezenta datele sub formă de diagramă boxplot:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![O diagramă de dispersie care arată relația dintre preț și lună](../../../../translated_images/ro/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Fă-l util

Pentru ca diagramele să afișeze date utile, de obicei trebuie să grupezi datele într-un fel. Să încercăm să creăm un grafic în care axa y arată lunile, iar datele ilustrează distribuția valorilor.

1. Adaugă o celulă pentru a crea o diagramă cu bare grupate:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![O diagramă cu bare care arată relația dintre preț și lună](../../../../translated_images/ro/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Exercițiu - experimentează cu Seaborn

Matplotlib este puternic, dar poate necesita mult cod pentru a produce o diagramă finisată. [Seaborn](https://seaborn.pydata.org/) este o bibliotecă construită _pe baza_ Matplotlib, concepută pentru vizualizarea statistică a datelor. Funcționează direct cu dataframe-uri Pandas, aplică stiluri implicite atractive și îți permite să creezi grafice informative cu mult mai puțin cod. Deoarece Seaborn returnează obiecte Matplotlib, poți folosi în continuare tot ce știi deja despre Matplotlib pentru a ajusta rezultatul.

> Dacă nu ai instalat deja Seaborn, instaleaz-o cu `pip install seaborn`.

1. Importă Seaborn în partea de sus a notebook-ului, sub celelalte importuri. În mod convențional, se importă ca `sns`:

    ```python
    import seaborn as sns
    ```

### Diagrame de dispersie pentru a evidenția relațiile

O mare parte din explorarea datelor înainte de construirea unui model constă în căutarea _relațiilor_ dintre variabile. O [diagramă de dispersie](https://en.wikipedia.org/wiki/Scatter_plot) este unul dintre cele mai bune instrumente pentru aceasta: dacă punctele par să urmeze o linie, cele două variabile ar putea fi corelate, ceea ce indică faptul că un model de regresie liniară ar putea funcționa.

1. Recreează diagrama de dispersie preț-lună de mai devreme, de data aceasta folosind funcția Seaborn [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (grafic relațional), care funcționează direct cu coloanele dataframe-ului tău:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![O diagramă de dispersie Seaborn care arată relația dintre preț și lună](../../../../translated_images/ro/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Poți folosi un grafic liniar în locul acestuia transmițând `kind="line"`. Seaborn desenează chiar și o bandă umbrită care arată intervalul de încredere din jurul liniei:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Un grafic liniar Seaborn care arată relația dintre preț și lună](../../../../translated_images/ro/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Diagrame cu bare pentru a evidenția distribuțiile

Mai devreme, ai grupat manual datele pentru a crea o diagramă cu bare folosind Matplotlib. Funcția [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (grafic categorial) poate face gruparea și agregarea în locul tău. În mod implicit, `kind="bar"` afișează media fiecărei categorii împreună cu o linie neagră care indică intervalul de încredere.

1. Creează o diagramă cu bare a prețului mediu pentru fiecare lună:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![O diagramă cu bare Seaborn care arată distribuția prețurilor pe luni](../../../../translated_images/ro/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Hărți termice pentru a evidenția corelațiile

Diagramele de dispersie compară câte două variabile. Când ai mai multe coloane numerice, o [hartă termică](https://en.wikipedia.org/wiki/Heat_map) îți permite să vezi intensitatea relației dintre _fiecare_ pereche de coloane simultan. Aceasta este o metodă obișnuită de a identifica caracteristicile cu cele mai puternice corelații înainte de a alege ce să folosești ca intrare pentru un model (iar mai târziu, același tip de diagramă este folosit pentru a afișa matricele de confuzie în clasificare).

1. Construiește o matrice de corelație cu Pandas, apoi deseneaz-o cu funcția [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Opțiunea `annot=True` afișează valorile corelației în fiecare celulă:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![O hartă termică Seaborn care arată corelațiile dintre coloanele numerice](../../../../translated_images/ro/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib sau Seaborn?

Merită să cunoști ambele biblioteci:

- **Matplotlib** îți oferă un control detaliat asupra fiecărui element al unei diagrame și stă la baza aproape tuturor celorlalte biblioteci Python pentru reprezentarea grafică.
- **Seaborn** oferă funcții de nivel superior și setări implicite atractive pentru diagrame statistice, funcționează direct cu cadre de date și este adesea mai rapidă pentru analiza exploratorie a datelor.

O abordare obișnuită este să folosești Seaborn pentru a-ți explora rapid datele, apoi să treci la Matplotlib când ai nevoie să personalizezi detaliile.

---

## 🚀Provocare

Explorează diferitele tipuri de vizualizări oferite de Matplotlib și Seaborn. Care tipuri sunt cele mai potrivite pentru problemele de regresie?

## [Chestionar de după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Recapitulare și studiu individual

Analizează numeroasele modalități de a vizualiza datele. Fă o listă cu diversele biblioteci disponibile și notează care sunt cele mai potrivite pentru anumite tipuri de sarcini, de exemplu, vizualizări 2D față de vizualizări 3D. Ce descoperi?

## Temă

[Explorarea vizualizărilor](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->