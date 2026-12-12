# Începe să lucrezi cu Python și Scikit-learn pentru modele de regresie

![Rezumatul regresiei, într-o schiță vizuală](../../../../translated_images/ro/ml-regression.4e4f70e3b3ed446e.webp)

> Schiță vizuală realizată de [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Această lecție este disponibilă în R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Introducere

În aceste patru lecții, vei descoperi cum să construiești modele de regresie. Vom discuta în curând la ce folosesc acestea. Dar, înainte de a începe, asigură-te că ai instalate instrumentele necesare!

În această lecție, vei învăța cum să:

- Configurezi computerul pentru sarcini locale de învățare automată.
- Lucrezi cu Jupyter Notebooks.
- Folosești Scikit-learn, inclusiv să îl instalezi.
- Explorezi regresia liniară printr-un exercițiu practic.

## Instalare și configurare

[![Învățare automată pentru începători - Configurează-ți instrumentele pentru a crea modele de învățare automată](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Dă clic pe imaginea de mai sus pentru un scurt videoclip care te ghidează prin configurarea computerului pentru învățarea automată.

1. **Instalează Python**. Asigură-te că [Python](https://www.python.org/downloads/) este instalat pe computer. Vei folosi Python pentru multe sarcini de știința datelor și de învățare automată. Majoritatea sistemelor de calcul includ deja o instalare Python. Există și [pachete Python pentru programare](https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott) care pot simplifica instalarea pentru unii utilizatori.

   Totuși, unele utilizări ale Python necesită o anumită versiune a software-ului, în timp ce altele necesită o versiune diferită. Din acest motiv, este util să lucrezi într-un [mediu virtual](https://docs.python.org/3/library/venv.html).

2. **Instalează Visual Studio Code**. Asigură-te că ai instalat Visual Studio Code pe computer. Urmează aceste instrucțiuni pentru a [instala Visual Studio Code](https://code.visualstudio.com/) pentru instalarea de bază. În acest curs vei folosi Python în Visual Studio Code, așa că poate vrei să recapitulezi cum să [configurezi Visual Studio Code](https://docs.microsoft.com/learn/modules/python-install-vscode?WT.mc_id=academic-77952-leestott) pentru dezvoltarea în Python.

   > Familiarizează-te cu Python parcurgând această colecție de [module de învățare](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Configurează Python cu Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Dă clic pe imaginea de mai sus pentru un videoclip despre utilizarea Python în VS Code.

3. **Instalează Scikit-learn**, urmând [aceste instrucțiuni](https://scikit-learn.org/stable/install.html). Deoarece trebuie să te asiguri că folosești Python 3, îți recomandăm să utilizezi un mediu virtual. Reține că, dacă instalezi această bibliotecă pe un Mac M1, pe pagina menționată mai sus vei găsi instrucțiuni speciale.

1. **Instalează Jupyter Notebook**. Va trebui să [instalezi pachetul Jupyter](https://pypi.org/project/jupyter/).

## Mediul tău de lucru pentru dezvoltarea ML

Vei folosi **notebookuri** pentru a-ți dezvolta codul Python și a crea modele de învățare automată. Acest tip de fișier este un instrument obișnuit pentru specialiștii în știința datelor și poate fi identificat după sufixul sau extensia sa `.ipynb`.

Notebookurile sunt un mediu interactiv care le permite dezvoltatorilor atât să scrie cod, cât și să adauge note și documentație în jurul acestuia, lucru foarte util pentru proiectele experimentale sau orientate spre cercetare.

[![Învățare automată pentru începători - Configurează Jupyter Notebooks pentru a începe să creezi modele de regresie](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Dă clic pe imaginea de mai sus pentru un scurt videoclip care te ghidează prin acest exercițiu.

### Exercițiu - lucrează cu un notebook

În acest folder vei găsi fișierul _notebook.ipynb_.

1. Deschide _notebook.ipynb_ în Visual Studio Code.

   Va porni un server Jupyter cu Python 3 sau o versiune ulterioară. Vei găsi în notebook zone care pot fi `run`, fragmente de cod. Poți rula un bloc de cod selectând pictograma care arată ca un buton de redare.

1. Selectează pictograma `md` și adaugă puțin text Markdown, apoi următorul text **# Bun venit în notebookul tău**.

   Apoi, adaugă niște cod Python.

1. Tastează **print('hello notebook')** în blocul de cod.
1. Selectează săgeata pentru a rula codul.

   Ar trebui să vezi instrucțiunea afișată:

    ```output
    hello notebook
    ```

![VS Code cu un notebook deschis](../../../../translated_images/ro/notebook.4a3ee31f396b8832.webp)

Îți poți intercala codul cu comentarii pentru a documenta notebookul.

✅ Gândește-te un minut cât de diferit este mediul de lucru al unui dezvoltator web față de cel al unui specialist în știința datelor.

## Începe să folosești Scikit-learn

Acum că Python este configurat în mediul tău local și te-ai familiarizat cu Jupyter Notebooks, hai să ne familiarizăm la fel de bine și cu Scikit-learn (se pronunță `sci` ca în `science`). Scikit-learn oferă un [API extins](https://scikit-learn.org/stable/modules/classes.html#api-ref) care te ajută să efectuezi sarcini de învățare automată.

Potrivit [site-ului lor](https://scikit-learn.org/stable/getting_started.html), „Scikit-learn este o bibliotecă open source de învățare automată care acceptă învățarea supervizată și nesupervizată. Oferă, de asemenea, diverse instrumente pentru ajustarea modelelor, preprocesarea datelor, selectarea și evaluarea modelelor, precum și multe alte utilitare.”

În acest curs, vei folosi Scikit-learn și alte instrumente pentru a construi modele de învățare automată și a realiza ceea ce numim sarcini de „învățare automată tradițională”. Am evitat în mod intenționat rețelele neuronale și învățarea profundă, deoarece acestea sunt abordate mai bine în programa noastră viitoare „AI pentru începători”.

Scikit-learn facilitează construirea și evaluarea modelelor pentru utilizare. Se concentrează în principal pe folosirea datelor numerice și include mai multe seturi de date gata pregătite, utile pentru învățare. Include, de asemenea, modele predefinite pe care le pot încerca cursanții. Hai să explorăm procesul de încărcare a datelor preambalate și de folosire a unui estimator integrat pentru a crea primul tău model de învățare automată cu Scikit-learn, folosind niște date de bază.

## Exercițiu - primul tău notebook Scikit-learn

> Acest tutorial a fost inspirat de [exemplul de regresie liniară](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) de pe site-ul Scikit-learn.


[![Învățare automată pentru începători - Primul tău proiect de regresie liniară în Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Dă clic pe imaginea de mai sus pentru un scurt videoclip care te ghidează prin acest exercițiu.

În fișierul _notebook.ipynb_ asociat acestei lecții, golește toate celulele apăsând pictograma „coș de gunoi”.

În această secțiune, vei lucra cu un mic set de date despre diabet, inclus în Scikit-learn în scopuri de învățare. Imaginează-ți că ai vrea să testezi un tratament pentru pacienții cu diabet. Modelele de învățare automată te-ar putea ajuta să determini, pe baza unor combinații de variabile, care pacienți ar răspunde mai bine la tratament. Chiar și un model de regresie foarte simplu, atunci când este vizualizat, ar putea evidenția informații despre variabile care te-ar ajuta să-ți organizezi studiile clinice teoretice.

✅ Există multe tipuri de metode de regresie, iar alegerea uneia depinde de răspunsul pe care îl cauți. Dacă vrei să prezici înălțimea probabilă a unei persoane de o anumită vârstă, ai folosi regresia liniară, deoarece urmărești o **valoare numerică**. Dacă vrei să afli dacă un anumit tip de bucătărie ar trebui considerat vegan sau nu, cauți o **încadrare într-o categorie** așadar ai folosi regresia logistică. Vei afla mai multe despre regresia logistică mai târziu. Gândește-te la câteva întrebări pe care le-ai putea adresa datelor și la care dintre aceste metode s-ar potrivi mai bine.

Hai să începem această sarcină.

### Importă bibliotecile

Pentru această sarcină vom importa câteva biblioteci:

- **matplotlib**. Este un instrument util pentru [crearea de grafice](https://matplotlib.org/) și îl vom folosi pentru a crea un grafic liniar.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) este o bibliotecă utilă pentru gestionarea datelor numerice în Python.
- **sklearn**. Aceasta este biblioteca [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Importă câteva biblioteci care te vor ajuta în sarcinile tale.

1. Adaugă importurile tastând următorul cod:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Mai sus imporți `matplotlib`, `numpy` și imporți `datasets`, `linear_model` și `model_selection` din `sklearn`. `model_selection` este folosit pentru a împărți datele în seturi de antrenare și testare.

### Setul de date despre diabet

Setul integrat de date despre [diabet](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) conține 442 de eșantioane de date despre diabet, cu 10 variabile caracteristice, printre care:

- age: vârsta în ani
- bmi: indicele de masă corporală
- bp: tensiunea arterială medie
- s1 tc: celule T (un tip de globule albe)

✅ Acest set de date include conceptul de „sex” ca variabilă caracteristică importantă în cercetarea diabetului. Multe seturi de date medicale includ acest tip de clasificare binară. Gândește-te puțin la modul în care astfel de clasificări ar putea exclude anumite segmente ale populației de la tratamente.

Acum, încarcă datele X și y.

> 🎓 Reține, aceasta este învățare supervizată și avem nevoie de o variabilă-țintă numită „y”.

Într-o celulă nouă de cod, încarcă setul de date despre diabet apelând `load_diabetes()`. Intrarea `return_X_y=True` indică faptul că `X` va fi o matrice de date, iar `y` va fi ținta regresiei.

1. Adaugă câteva comenzi print pentru a afișa forma matricei de date și primul ei element:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Valoarea returnată este un tuplu. Atribuie primele două valori ale tuplului variabilelor `X` și `y` respectiv. Află mai multe [despre tupluri](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Gândește-te puțin la relația dintre date și ținta regresiei. Regresia liniară prezice relațiile dintre caracteristica X și variabila-țintă y. Poți găsi [ținta](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) setului de date despre diabet în documentație? Ce demonstrează acest set de date, având în vedere acea țintă?

2. Apoi, selectează o parte din acest set de date pentru a o reprezenta grafic, alegând a treia coloană a setului. Poți face acest lucru folosind operatorul `:` pentru a selecta toate rândurile, apoi alegând a treia coloană folosind indexul (2). De asemenea, poți remodela datele într-o matrice bidimensională — așa cum este necesar pentru reprezentarea grafică — folosind `reshape(n_rows, n_columns)`. Dacă unul dintre parametri este -1, dimensiunea corespunzătoare este calculată automat.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Poți afișa datele oricând pentru a le verifica forma.

3. Acum că ai datele pregătite pentru reprezentarea grafică, poți vedea dacă un algoritm poate ajuta la determinarea unei separări logice între numerele din acest set de date. Pentru aceasta, trebuie să împarți atât datele (X) cât și ținta (y) în seturi de testare și de antrenare. Scikit-learn oferă o metodă simplă pentru a face acest lucru; poți împărți datele de testare într-un anumit punct.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Acum ești gata să-ți antrenezi modelul! Încarcă modelul de regresie liniară și antrenează-l folosind seturile de antrenare X și y, cu ajutorul funcției `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` este o funcție pe care o vei întâlni în multe biblioteci de învățare automată, precum TensorFlow

5. Apoi, creează o predicție folosind datele de testare și funcția `predict()`. Aceasta va fi folosită pentru a trasa linia dintre grupurile de date

    ```python
    y_pred = model.predict(X_test)
    ```

6. Acum este timpul să reprezinți datele într-un grafic. Matplotlib este un instrument foarte util pentru această sarcină. Creează o diagramă de dispersie pentru toate datele de testare X și y și folosește predicția pentru a trasa o linie în locul cel mai potrivit, între grupurile de date ale modelului.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![o diagramă de dispersie care arată puncte de date despre diabet](../../../../translated_images/ro/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Gândește-te puțin la ce se întâmplă aici. O linie dreaptă trece prin multe puncte mici de date, dar ce face mai exact? Îți dai seama cum ai putea folosi această linie pentru a prezice unde s-ar potrivi un punct de date nou, nevăzut, în raport cu axa y a graficului? Încearcă să exprimi în cuvinte utilitatea practică a acestui model.

Felicitări, ai construit primul tău model de regresie liniară, ai creat o predicție cu ajutorul lui și ai afișat-o într-un grafic!

---
## 🚀Provocare

Reprezintă grafic o altă variabilă din acest set de date. Indiciu: editează această linie: `X = X[:,2]`. Având în vedere ținta acestui set de date, ce poți afla despre evoluția diabetului ca boală?
## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Recapitulare și studiu individual

În acest tutorial, ai lucrat cu regresia liniară simplă, nu cu regresia liniară univariată sau multiplă. Citește puțin despre diferențele dintre aceste metode sau urmărește [acest videoclip](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Citește mai multe despre conceptul de regresie și gândește-te la ce tipuri de întrebări pot primi răspuns cu această tehnică. Parcurge acest [tutorial](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) pentru a-ți aprofunda înțelegerea.

## Temă

[Un set de date diferit](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->