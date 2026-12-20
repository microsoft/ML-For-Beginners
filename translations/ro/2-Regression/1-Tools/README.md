# Începeți cu Python și Scikit-learn pentru modele de regresie

![Rezumat al regresiilor sub forma unei schițe](../../../../translated_images/ro/ml-regression.4e4f70e3b3ed446e.webp)

> Schiță de [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Această lecție este disponibilă în R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Introducere

În aceste patru lecții, veți descoperi cum să construiți modele de regresie. În curând vom discuta la ce folosesc acestea. Dar, înainte de a începe, asigurați-vă că aveți instrumentele potrivite pentru a porni!

În această lecție, veți învăța cum să:

- Configurați computerul pentru sarcini locale de învățare automată.
- Lucrați cu Jupyter Notebooks.
- Utilizați Scikit-learn, inclusiv instalarea acestuia.
- Explorați regresia liniară printr-un exercițiu practic.

## Instalări și configurări

[![Învățare automată pentru începători - Configurați instrumentele necesare pentru a construi modele de învățare automată](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Dați clic pe imaginea de mai sus pentru un videoclip scurt care vă arată cum să configurați computerul pentru învățarea automată.

1. **Instalați Python**. Asigurați-vă că [Python](https://www.python.org/downloads/) este instalat pe computer. Veți folosi Python pentru multe sarcini de știința datelor și de învățare automată. Majoritatea sistemelor informatice includ deja o instalare Python. Pentru o configurare ghidată, urmați [tutorialul Python pentru Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Unele utilizări ale Python necesită însă o versiune a software-ului, în timp ce altele necesită o versiune diferită. Din acest motiv, este util să lucrați într-un [mediu virtual](https://docs.python.org/3/library/venv.html).

2. **Instalați Visual Studio Code**. Asigurați-vă că aveți Visual Studio Code instalat pe computer. Urmați aceste instrucțiuni pentru a [instala Visual Studio Code](https://code.visualstudio.com/) pentru instalarea de bază. În acest curs veți folosi Python în Visual Studio Code, așa că poate doriți să învățați cum să [utilizați Python în Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Familiarizați-vă cu Python parcurgând această colecție de [module de învățare](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Configurați Python cu Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Dați clic pe imaginea de mai sus pentru un videoclip despre utilizarea Python în VS Code.

3. **Instalați Scikit-learn**, urmând [aceste instrucțiuni](https://scikit-learn.org/stable/install.html). Deoarece trebuie să vă asigurați că folosiți Python 3, se recomandă să utilizați un mediu virtual. Rețineți că, dacă instalați această bibliotecă pe un Mac M1, există instrucțiuni speciale pe pagina menționată mai sus.

1. **Instalați Jupyter Notebook**. Va trebui să [instalați pachetul Jupyter](https://pypi.org/project/jupyter/).

## Mediul de lucru pentru dezvoltarea ML

Veți folosi **notebook-uri** pentru a dezvolta codul Python și a crea modele de învățare automată. Acest tip de fișier este un instrument obișnuit pentru specialiștii în știința datelor și poate fi identificat după sufixul sau extensia sa `.ipynb`.

Notebook-urile sunt un mediu interactiv care le permite dezvoltatorilor atât să scrie cod, cât și să adauge note și documentație în jurul acestuia, ceea ce este foarte util pentru proiectele experimentale sau orientate spre cercetare.

[![Învățare automată pentru începători - Configurați Jupyter Notebooks pentru a începe să construiți modele de regresie](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Dați clic pe imaginea de mai sus pentru un videoclip scurt care vă ghidează prin acest exercițiu.

### Exercițiu - lucrați cu un notebook

În acest folder, veți găsi fișierul _notebook.ipynb_.

1. Deschideți _notebook.ipynb_ în Visual Studio Code.

   Va porni un server Jupyter cu Python 3+ activ. Veți găsi în notebook zone care pot fi `run`, fragmente de cod. Puteți rula un bloc de cod selectând pictograma care arată ca un buton de redare.

1. Selectați `md` pictograma și adăugați puțin text Markdown, apoi textul următor **# Bun venit în notebook-ul dvs.**.

   Apoi, adăugați cod Python.

1. Tastați **print('hello notebook')** în blocul de cod.
1. Selectați săgeata pentru a rula codul.

   Ar trebui să vedeți instrucțiunea afișată:

    ```output
    hello notebook
    ```

![VS Code cu un notebook deschis](../../../../translated_images/ro/notebook.4a3ee31f396b8832.webp)

Puteți intercala codul cu comentarii pentru a documenta notebook-ul.

✅ Gândiți-vă un minut la cât de diferit este mediul de lucru al unui dezvoltator web față de cel al unui specialist în știința datelor.

## Începeți să lucrați cu Scikit-learn

Acum că Python este configurat în mediul local și că v-ați familiarizat cu Jupyter Notebooks, să ne familiarizăm la fel de bine și cu Scikit-learn (pronunțați-l `sci` ca în `science`). Scikit-learn oferă un [API cuprinzător](https://scikit-learn.org/stable/modules/classes.html#api-ref) care vă ajută să efectuați sarcini de ML.

Potrivit [site-ului](https://scikit-learn.org/stable/getting_started.html), „Scikit-learn este o bibliotecă open source de învățare automată care acceptă învățarea supervizată și nesupervizată. De asemenea, oferă diverse instrumente pentru ajustarea modelelor, preprocesarea datelor, selectarea și evaluarea modelelor, precum și multe alte utilitare.”

În acest curs, veți folosi Scikit-learn și alte instrumente pentru a construi modele de învățare automată care să realizeze ceea ce numim sarcini de „învățare automată tradițională”. Am evitat în mod intenționat rețelele neuronale și învățarea profundă, deoarece acestea sunt abordate mai bine în programa noastră „AI pentru începători”, care va apărea în curând.

Scikit-learn facilitează construirea modelelor și evaluarea lor în vederea utilizării. Se concentrează în principal pe utilizarea datelor numerice și include mai multe seturi de date gata de utilizat ca instrumente de învățare. De asemenea, include modele predefinite pe care studenții le pot încerca. Să explorăm procesul de încărcare a datelor preambalate și de utilizare a unui estimator încorporat pentru a crea primul model ML cu Scikit-learn, folosind date simple.

## Exercițiu - primul notebook Scikit-learn

> Acest tutorial a fost inspirat de [exemplul de regresie liniară](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) de pe site-ul Scikit-learn.


[![Învățare automată pentru începători - Primul proiect de regresie liniară în Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Dați clic pe imaginea de mai sus pentru un videoclip scurt care vă ghidează prin acest exercițiu.

În fișierul _notebook.ipynb_ asociat acestei lecții, ștergeți toate celulele apăsând pictograma „coș de gunoi”.

În această secțiune, veți lucra cu un set mic de date despre diabet, inclus în Scikit-learn în scopuri educaționale. Imaginați-vă că ați dori să testați un tratament pentru pacienții cu diabet. Modelele de învățare automată v-ar putea ajuta să stabiliți care pacienți ar răspunde mai bine la tratament, pe baza combinațiilor de variabile. Chiar și un model de regresie foarte simplu, atunci când este vizualizat, ar putea oferi informații despre variabile care v-ar ajuta să vă organizați studiile clinice teoretice.

✅ Există multe tipuri de metode de regresie, iar alegerea uneia depinde de răspunsul pe care îl căutați. Dacă doriți să estimați înălțimea probabilă a unei persoane de o anumită vârstă, ați folosi regresia liniară, deoarece căutați o **valoare numerică**. Dacă vă interesează să aflați dacă un anumit tip de bucătărie ar trebui considerat vegan sau nu, căutați o **încadrare într-o categorie** așadar, ați folosi regresia logistică. Veți afla mai multe despre regresia logistică mai târziu. Gândiți-vă la câteva întrebări pe care le puteți adresa datelor și la care dintre aceste metode ar fi mai potrivită.

Să începem această sarcină.

### Importați bibliotecile

Pentru această sarcină vom importa câteva biblioteci:

- **matplotlib**. Este un instrument util pentru [crearea graficelor](https://matplotlib.org/) și îl vom folosi pentru a crea un grafic liniar.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) este o bibliotecă utilă pentru gestionarea datelor numerice în Python.
- **sklearn**. Aceasta este biblioteca [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Importați câteva biblioteci care să vă ajute cu sarcinile.

1. Adăugați importurile tastând codul următor:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Mai sus importați `matplotlib`, `numpy` și importați `datasets`, `linear_model` și `model_selection` din `sklearn`. `model_selection` este utilizat pentru împărțirea datelor în seturi de antrenare și de testare.

### Setul de date despre diabet

Setul de date încorporat [despre diabet](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) include 442 de eșantioane de date despre diabet și 10 variabile caracteristice, printre care:

- age: vârsta în ani
- bmi: indicele de masă corporală
- bp: tensiunea arterială medie
- s1 tc: celule T (un tip de globule albe)

✅ Acest set de date include conceptul de „sex” ca variabilă caracteristică importantă pentru cercetarea diabetului. Multe seturi de date medicale includ acest tip de clasificare binară. Gândiți-vă puțin la modul în care categorizări precum aceasta ar putea exclude anumite categorii ale populației de la tratamente.

Acum, încărcați datele X și y.

> 🎓 Rețineți că aceasta este învățare supervizată și că avem nevoie de o țintă denumită „y”.

Într-o celulă de cod nouă, încărcați setul de date despre diabet apelând `load_diabetes()`. Intrarea `return_X_y=True` indică faptul că `X` va fi o matrice de date, iar `y` va fi ținta regresiei.

1. Adăugați câteva comenzi print pentru a afișa forma matricei de date și primul ei element:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Răspunsul pe care îl primiți este un tuplu. Ceea ce faceți este să atribuiți primele două valori ale tuplului lui `X` și `y` respectiv. Aflați mai multe [despre tupluri](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Gândiți-vă puțin la relația dintre date și ținta regresiei. Regresia liniară prezice relațiile dintre caracteristica X și variabila țintă y. Puteți găsi [ținta](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) pentru setul de date despre diabet în documentație? Ce demonstrează acest set de date, având în vedere acea țintă?

2. Apoi, selectați o parte din acest set de date pentru a o reprezenta grafic, alegând a treia coloană a setului de date. Puteți face acest lucru folosind operatorul `:` pentru a selecta toate rândurile, apoi selectând a treia coloană folosind indexul (2). De asemenea, puteți remodela datele într-o matrice 2D — așa cum este necesar pentru reprezentarea grafică — folosind `reshape(n_rows, n_columns)`. Dacă unul dintre parametri este -1, dimensiunea corespunzătoare este calculată automat.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Puteți afișa datele oricând pentru a le verifica forma.

3. Acum că aveți datele pregătite pentru reprezentarea grafică, puteți vedea dacă o mașină poate ajuta la identificarea unei separări logice între numerele din acest set de date. Pentru aceasta, trebuie să împărțiți atât datele (X) cât și ținta (y) în seturi de testare și de antrenare. Scikit-learn oferă o modalitate simplă de a face acest lucru; puteți împărți datele de testare într-un punct dat.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Acum sunteți gata să vă antrenați modelul! Încărcați modelul de regresie liniară și antrenați-l cu seturile de antrenare X și y folosind `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` este o funcție pe care o veți întâlni în multe biblioteci ML, precum TensorFlow

5. Apoi, creați o predicție folosind datele de testare și funcția `predict()`. Aceasta va fi folosită pentru a trasa linia dintre grupurile de date

    ```python
    y_pred = model.predict(X_test)
    ```

6. Acum este timpul să afișați datele într-un grafic. Matplotlib este un instrument foarte util pentru această sarcină. Creați o diagramă de dispersie cu toate datele de testare X și y și folosiți predicția pentru a trasa o linie în locul cel mai potrivit, între grupurile de date ale modelului.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![o diagramă de dispersie care prezintă puncte de date despre diabet](../../../../translated_images/ro/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Gândiți-vă puțin la ce se întâmplă aici. O linie dreaptă trece prin multe puncte mici de date, dar ce face mai exact? Vedeți cum ați putea folosi această linie pentru a prezice unde s-ar potrivi un punct de date nou, încă neobservat, în raport cu axa y a graficului? Încercați să descrieți în cuvintele voastre utilitatea practică a acestui model.

Felicitări, ați construit primul model de regresie liniară, ați creat o predicție cu acesta și ați afișat-o într-un grafic!

---
## 🚀 Provocare

Reprezentați grafic o altă variabilă din acest set de date. Indiciu: modificați această linie: `X = X[:,2]`. Având în vedere ținta acestui set de date, ce puteți descoperi despre evoluția diabetului ca boală?
## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Recapitulare și studiu individual

În acest tutorial, ați lucrat cu regresia liniară simplă, nu cu regresia liniară univariată sau multivariată. Citiți puțin despre diferențele dintre aceste metode sau urmăriți [acest videoclip](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Citiți mai multe despre conceptul de regresie și gândiți-vă la tipurile de întrebări la care se poate răspunde prin această tehnică. Parcurgeți acest [tutorial](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) pentru a vă aprofunda înțelegerea.

## Temă

[Un set de date diferit](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->