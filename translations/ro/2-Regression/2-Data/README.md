# Creează un model de regresie folosind Scikit-learn: pregătește și vizualizează datele

![Infografic despre vizualizarea datelor](../../../../translated_images/ro/data-visualization.54e56dded7c1a804.webp)

Infografic realizat de [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Această lecție este disponibilă în R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Introducere

Acum că ai configurat instrumentele de care ai nevoie pentru a începe să construiești modele de învățare automată cu Scikit-learn, poți începe să-ți pui întrebări despre datele tale. Când lucrezi cu date și aplici soluții de învățare automată, este foarte important să înțelegi cum să formulezi întrebarea potrivită pentru a valorifica la maximum potențialul setului tău de date.

În această lecție, vei învăța:

- Cum să-ți pregătești datele pentru construirea modelului.
- Cum să folosești Matplotlib pentru vizualizarea datelor.
- Cum să folosești Seaborn pentru o vizualizare mai expresivă a datelor.

## Cum să pui întrebarea potrivită despre datele tale

Întrebarea la care ai nevoie de un răspuns va determina ce tipuri de algoritmi de învățare automată vei folosi. Iar calitatea răspunsului pe care îl obții va depinde în mare măsură de natura datelor tale.

Aruncă o privire la [datele](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) furnizate pentru această lecție. Poți deschide acest fișier .csv în VS Code. O privire rapidă arată imediat că există celule goale și un amestec de șiruri de caractere și date numerice. Există și o coloană ciudată numită „Package”, în care datele includ valori precum „sacks”, „bins” și altele. De fapt, datele sunt puțin dezordonate.

[![ML pentru începători - Cum să analizezi și să cureți un set de date](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Dă clic pe imaginea de mai sus pentru a viziona un scurt videoclip despre pregătirea datelor pentru această lecție.

De fapt, nu se întâmplă prea des să primești un set de date complet pregătit pentru a crea din el un model de învățare automată. În această lecție, vei învăța cum să pregătești un set de date brut folosind biblioteci Python standard. Vei învăța și diverse tehnici de vizualizare a datelor.

## Studiu de caz: „piața dovlecilor”

În acest folder vei găsi un fișier .csv în folderul rădăcină `data` numit [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) care include 1757 de rânduri de date despre piața dovlecilor, grupate în funcție de oraș. Acestea sunt date brute extrase din [Rapoartele standard ale piețelor terminale pentru culturi de specialitate](https://www.marketnews.usda.gov/mnp/fv-report-config-step1?type=termPrice) distribuite de Departamentul Agriculturii al Statelor Unite.

### Pregătirea datelor

Aceste date sunt în domeniul public. Pot fi descărcate de pe site-ul USDA în mai multe fișiere separate, câte unul pentru fiecare oraș. Pentru a evita prea multe fișiere separate, am concatenat datele tuturor orașelor într-o singură foaie de calcul, așa că le-am _pregătit_ deja puțin. Acum, să analizăm datele mai îndeaproape.

### Datele despre dovleci – primele concluzii

Ce observi în aceste date? Ai văzut deja că există un amestec de șiruri de caractere, numere, celule goale și valori ciudate pe care trebuie să le interpretezi.

Ce întrebare poți formula despre aceste date folosind o tehnică de regresie? Ce zici de „Prezice prețul unui dovleac vândut într-o anumită lună”? Dacă analizăm din nou datele, observăm că trebuie să facem câteva modificări pentru a crea structura necesară sarcinii.
## Exercițiu – analiza datelor despre dovleci

Să folosim [Pandas](https://pandas.pydata.org/), (numele reprezintă `Python Data Analysis`) un instrument foarte util pentru structurarea datelor, pentru a analiza și pregăti aceste date despre dovleci.

### Mai întâi, verifică dacă lipsesc date

Mai întâi, va trebui să verifici dacă lipsesc date:

1. Convertește datele într-un format care indică luna (acestea sunt date din SUA, deci formatul este `MM/DD/YYYY`).
2. Extrage luna într-o coloană nouă.

Deschide fișierul _notebook.ipynb_ în Visual Studio Code și importă foaia de calcul într-un dataframe Pandas nou.

1. Folosește funcția `head()` pentru a afișa primele cinci rânduri.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Ce funcție ai folosi pentru a afișa ultimele cinci rânduri?

1. Verifică dacă există date lipsă în dataframe-ul curent:

    ```python
    pumpkins.isnull().sum()
    ```

    Există date lipsă, dar poate că nu vor conta pentru sarcina de față.

1. Pentru a lucra mai ușor cu dataframe-ul, selectează doar coloanele de care ai nevoie, folosind funcția `loc` care extrage din dataframe-ul original un grup de rânduri (transmis ca primul parametru) și coloane (transmise ca al doilea parametru). Expresia `:` din exemplul de mai jos înseamnă „toate rândurile”.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### În al doilea rând, determină prețul mediu al dovlecilor

Gândește-te cum ai putea determina prețul mediu al unui dovleac într-o anumită lună. Ce coloane ai alege pentru această sarcină? Indiciu: vei avea nevoie de 3 coloane.

Soluție: calculează media coloanelor `Low Price` și `High Price` pentru a completa noua coloană Price și convertește coloana Date astfel încât să afișeze doar luna. Din fericire, conform verificării de mai sus, nu lipsesc date sau prețuri.

1. Pentru a calcula media, adaugă următorul cod:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Poți afișa orice date dorești să verifici folosind `print(month)`.

2. Acum, copiază datele convertite într-un dataframe Pandas nou:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Dacă afișezi dataframe-ul, vei obține un set de date curat și ordonat, pe baza căruia poți construi noul model de regresie.

### Dar stai! Ceva nu pare în regulă

Dacă te uiți la coloana `Package` , dovlecii sunt vânduți în multe unități de măsură diferite. Unii sunt vânduți în unități de „1 1/9 bushel”, iar alții în unități de „1/2 bushel”; unii sunt vânduți la bucată, alții la livră, iar alții în cutii mari cu dimensiuni variabile.

> Se pare că este foarte greu să cântărești dovlecii în mod consecvent

Analizând datele originale, este interesant că toate valorile pentru care `Unit of Sale` este „EACH” sau „PER BIN” au și un `Package` de tipul per inch, per bin sau „each”. Se pare că este foarte greu să cântărești dovlecii în mod consecvent, așa că îi vom filtra selectând doar dovlecii care au șirul „bushel” în coloana `Package` .

1. Adaugă un filtru în partea de sus a fișierului, sub importul inițial al fișierului .csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Dacă afișezi acum datele, vei vedea că obții doar aproximativ 415 de rânduri cu date despre dovlecii vânduți la bushel.

### Dar stai! Mai este un lucru de făcut

Ai observat că volumul unui bushel variază de la un rând la altul? Trebuie să normalizezi prețurile astfel încât să afișeze prețul per bushel; pentru aceasta, fă câteva calcule pentru a le standardiza.

1. Adaugă aceste linii după blocul care creează dataframe-ul new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Potrivit publicației [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), greutatea unui bushel depinde de tipul produsului, deoarece este o unitate de volum. „Un bushel de roșii, de exemplu, ar trebui să cântărească 56 de livre... Frunzele și verdețurile ocupă mai mult spațiu și cântăresc mai puțin, așa că un bushel de spanac cântărește doar 20 de livre.” E destul de complicat! Nu ne vom complica cu conversia dintre bushel și livră, ci vom calcula prețul per bushel. Toată această analiză a bushelilor de dovleci arată însă cât de important este să înțelegi natura datelor tale!

Acum poți analiza prețurile pe unitate pe baza măsurii în busheli. Dacă afișezi datele încă o dată, vei vedea că au fost standardizate.

✅ Ai observat că dovlecii vânduți la jumătate de bushel sunt foarte scumpi? Îți poți da seama de ce? Indiciu: dovlecii mici sunt mult mai scumpi decât cei mari, probabil pentru că încap mult mai mulți într-un bushel, având în vedere spațiul nefolosit ocupat de un dovleac mare și gol, folosit pentru plăcintă.

## Strategii de vizualizare

Unul dintre rolurile unui specialist în știința datelor este să demonstreze calitatea și natura datelor cu care lucrează. Pentru aceasta, creează adesea vizualizări interesante, grafice și diagrame care evidențiază diferite aspecte ale datelor. Astfel, pot reprezenta vizual relații și lacune care altfel sunt greu de observat.

[![ML pentru începători - Cum să vizualizezi datele cu Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Dă clic pe imaginea de mai sus pentru a viziona un scurt videoclip despre vizualizarea datelor din această lecție.

Vizualizările pot ajuta și la determinarea tehnicii de învățare automată cea mai potrivită pentru date. De exemplu, o diagramă de dispersie ale cărei puncte par să urmeze o linie indică faptul că datele sunt potrivite pentru o regresie liniară.

O bibliotecă de vizualizare a datelor care funcționează bine în notebook-urile Jupyter este [Matplotlib](https://matplotlib.org/) (pe care ai văzut-o și în lecția precedentă).

> Aprofundează-ți experiența în vizualizarea datelor cu ajutorul [acestor tutoriale](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Exercițiu – experimentează cu Matplotlib

Încearcă să creezi câteva grafice de bază pentru a afișa dataframe-ul nou creat. Ce ar arăta un grafic liniar simplu?

1. Importă Matplotlib în partea de sus a fișierului, sub importul Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Rulează din nou întregul notebook pentru a-l actualiza.
1. Adaugă la sfârșitul notebook-ului o celulă care să reprezinte datele sub formă de diagramă boxplot:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Diagramă de dispersie care arată relația dintre preț și lună](../../../../translated_images/ro/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Fă-o utilă

Pentru ca diagramele să afișeze date utile, de obicei trebuie să grupezi datele într-un fel. Să încercăm să creăm un grafic în care axa y să afișeze lunile, iar datele să ilustreze distribuția lor.

1. Adaugă o celulă pentru a crea o diagramă cu bare grupate:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Diagramă cu bare care arată relația dintre preț și lună](../../../../translated_images/ro/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Exercițiu – experimentează cu Seaborn

Matplotlib este puternic, dar poate necesita mult cod pentru a crea o diagramă finisată. [Seaborn](https://seaborn.pydata.org/) este o bibliotecă construită _pe baza_ Matplotlib și concepută pentru vizualizarea statistică a datelor. Funcționează direct cu dataframe-uri Pandas, aplică stiluri prestabilite atractive și îți permite să creezi grafice informative cu mult mai puțin cod. Deoarece Seaborn returnează obiecte Matplotlib, poți folosi în continuare tot ce știi deja despre Matplotlib pentru a ajusta fin rezultatul.

> Dacă nu ai instalat deja Seaborn, instaleaz-o cu `pip install seaborn`.

1. Importă Seaborn la începutul notebook-ului, sub celelalte importuri. În mod convențional, biblioteca este importată ca `sns`:

    ```python
    import seaborn as sns
    ```

### Diagrame de dispersie pentru a evidenția relațiile

O parte importantă a explorării datelor înainte de a construi un model este căutarea _relațiilor_ dintre variabile. O [diagramă de dispersie](https://en.wikipedia.org/wiki/Scatter_plot) este unul dintre cele mai bune instrumente pentru aceasta: dacă punctele par să urmeze o linie, cele două variabile ar putea fi corelate, ceea ce este un semn bun că un model de regresie liniară ar putea funcționa.

1. Recreează diagrama de dispersie a prețului în funcție de lună, folosind de data aceasta funcția Seaborn [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (de reprezentare relațională), care funcționează direct cu coloanele dataframe-ului tău:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Diagramă de dispersie Seaborn care arată relația dintre preț și lună](../../../../translated_images/ro/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Poți trece la un grafic liniar transmițând `kind="line"`. Seaborn desenează chiar și o bandă umbrită care arată intervalul de încredere din jurul liniei:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Grafic liniar Seaborn care arată relația dintre preț și lună](../../../../translated_images/ro/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Diagrame cu bare pentru afișarea distribuțiilor

Mai devreme, ai grupat manual datele pentru a crea o diagramă cu bare folosind Matplotlib. Funcția [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (de reprezentare a datelor categoriale) poate efectua gruparea și agregarea în locul tău. În mod implicit, `kind="bar"` afișează media fiecărei categorii, împreună cu o linie neagră care indică intervalul de încredere.

1. Creează o diagramă cu bare a prețului mediu pentru fiecare lună:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![O diagramă cu bare Seaborn care prezintă distribuția prețurilor pe lună](../../../../translated_images/ro/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Hărți termice pentru afișarea corelațiilor

Diagramele de dispersie compară câte două variabile. Când ai mai multe coloane numerice, o [hartă termică](https://en.wikipedia.org/wiki/Heat_map) îți permite să vezi intensitatea relației dintre _fiecare_ pereche de coloane simultan. Aceasta este o metodă obișnuită de a identifica caracteristicile cel mai puternic corelate înainte de a alege ce să introduci într-un model (iar același tip de diagramă este folosit ulterior pentru a afișa matricile de confuzie în clasificare).

1. Construiește o matrice de corelație cu Pandas, apoi reprezint-o cu Seaborn folosind [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Opțiunea `annot=True` afișează valorile corelației în fiecare celulă:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![O hartă termică Seaborn care prezintă corelațiile dintre coloanele numerice](../../../../translated_images/ro/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib sau Seaborn?

Merită să cunoști ambele biblioteci:

- **Matplotlib** îți oferă control detaliat asupra fiecărui element al unei diagrame și stă la baza aproape tuturor celorlalte biblioteci Python pentru reprezentarea grafică.
- **Seaborn** oferă funcții de nivel superior și setări implicite atractive pentru diagrame statistice, funcționează direct cu dataframe-uri și este adesea mai rapidă pentru analiza exploratorie a datelor.

Un flux de lucru obișnuit este să folosești Seaborn pentru a explora rapid datele, apoi să recurgi la Matplotlib când ai nevoie să personalizezi detaliile.

---

## 🚀 Provocare

Explorează diferitele tipuri de vizualizări oferite de Matplotlib și Seaborn. Care tipuri sunt cele mai potrivite pentru problemele de regresie?

## [Chestionar de după curs](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Recapitulare și studiu individual

Analizează numeroasele moduri de a vizualiza datele. Fă o listă cu diversele biblioteci disponibile și notează care sunt cele mai potrivite pentru anumite tipuri de sarcini, de exemplu vizualizări 2D față de vizualizări 3D. Ce descoperi?

## Temă

[Explorarea vizualizării](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->