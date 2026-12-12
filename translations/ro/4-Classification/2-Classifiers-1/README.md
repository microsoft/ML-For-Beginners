# Clasificatori de bucătării 1

În această lecție, vei folosi setul de date salvat în lecția precedentă, care conține date curate și dezechilibrate despre bucătării.

Vei folosi acest set de date cu o varietate de clasificatori pentru a _prezice bucătăria națională pe baza unui grup de ingrediente_. În acest proces, vei afla mai multe despre unele dintre modurile în care algoritmii pot fi utilizați pentru sarcini de clasificare.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Pregătire

Presupunând că ai finalizat [Lecția 1](../1-Introduction/README.md), asigură-te că există un fișier _curățat_cuisines.csv_ în folderul rădăcină `/data` al acestor patru lecții.

## Exercițiu - prezicerea unei bucătării naționale

1. Lucrând în folderul _notebook.ipynb_ al acestei lecții, importă fișierul respectiv împreună cu biblioteca Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Datele arată astfel:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Acum, importă câteva biblioteci suplimentare:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Împarte coordonatele X și y în două cadre de date pentru antrenare. `cuisine` poate fi cadrul de date cu etichetele:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Va arăta astfel:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Elimină acea `Unnamed: 0` coloană și `cuisine` coloana, denumind `drop()`. Salvează restul datelor ca caracteristici pentru antrenare:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Caracteristicile tale arată astfel:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Acum ești gata să-ți antrenezi modelul!

## Alegerea clasificatorului

Acum că datele sunt curate și gata pentru antrenare, trebuie să decizi ce algoritm să folosești pentru această sarcină. 

Scikit-learn grupează clasificarea în categoria învățării supervizate, unde vei găsi numeroase modalități de clasificare. [Diversitatea](https://scikit-learn.org/stable/supervised_learning.html) este destul de derutantă la prima vedere. Toate metodele următoare includ tehnici de clasificare:

- Modele liniare
- Mașini cu vectori suport
- Descendentă stocastică a gradientului
- Cei mai apropiați vecini
- Procese gaussiene
- Arbori de decizie
- Metode de ansamblu (Clasificator prin vot)
- Algoritmi multiclasă și cu ieșiri multiple (clasificare multiclasă și multilabel, clasificare multiclasă cu ieșiri multiple)

> Poți folosi și [rețele neuronale pentru a clasifica datele](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), dar acest subiect nu intră în domeniul de aplicare al acestei lecții.

### Ce clasificator să alegi?

Așadar, ce clasificator ar trebui să alegi? Adesea, o modalitate de a testa este să încerci mai mulți și să cauți un rezultat bun. Scikit-learn oferă o [comparație alăturată](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) pe un set de date creat, comparând KNeighbors, SVC în două variante, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB și QuadraticDiscrinationAnalysis și afișând vizual rezultatele: 

![comparație între clasificatori](../../../../translated_images/ro/comparison.edfab56193a85e7f.webp)
> Grafice generate din documentația Scikit-learn

> AutoML rezolvă elegant această problemă efectuând comparațiile în cloud, astfel încât să poți alege cel mai bun algoritm pentru datele tale. Încearcă [aici](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### O abordare mai bună

Totuși, o abordare mai bună decât să ghicești la întâmplare este să urmezi ideile din această [fișă de referință pentru ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)descărcabilă. Aici aflăm că, pentru problema noastră de clasificare multiclasă, avem câteva opțiuni:

![fișă de referință pentru probleme multiclasă](../../../../translated_images/ro/cheatsheet.07a475ea444d2223.webp)
> O secțiune din fișa de referință pentru algoritmi a Microsoft, care prezintă opțiunile de clasificare multiclasă

✅ Descarcă această fișă de referință, imprim-o și agaț-o pe perete!

### Raționament

Să vedem dacă putem găsi o abordare potrivită, ținând cont de constrângerile pe care le avem:

- **Rețelele neuronale sunt prea complexe**. Având în vedere setul nostru de date curat, dar restrâns, și faptul că antrenarea se desfășoară local, în notebookuri, rețelele neuronale sunt prea complexe pentru această sarcină.
- **Un clasificator cu două clase necesită o strategie multiclasă**. Putem folosi abordarea unu-contra-restului pentru a antrena un clasificator binar pentru fiecare bucătărie, în raport cu toate celelalte.
- **Ar putea funcționa un arbore de decizie sau o regresie logistică**. Ar putea funcționa un arbore de decizie sau o regresie logistică pentru date multiclasă. 
- **Arborii de decizie multiclasă cu boosting rezolvă o altă problemă**. Arborele de decizie multiclasă cu boosting este cel mai potrivit pentru sarcini neparametrice, de exemplu, sarcini concepute pentru a crea clasamente, așa că nu ne este util.

### Folosirea Scikit-learn 

Vom folosi Scikit-learn pentru a analiza datele. Totuși, există multe moduri de a utiliza regresia logistică în Scikit-learn. Consultă [parametrii care trebuie transmiși](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Trebuie să alegem o strategie multiclasă și un `solver` atunci când îi cerem lui Scikit-learn să efectueze o regresie logistică. Solverul determină algoritmul folosit pentru ajustarea modelului. Parametrul `multi_class` a fost învechit în Scikit-learn 1.5 și a fost eliminat ulterior, așa că folosim `OneVsRestClassifier` pentru a selecta explicit strategia unu-contra-restului.

Conform documentației, în cazul multiclasă, algoritmul de antrenare:

- **Folosește schema unu-contra-restului (OvR) schema** atunci când `LogisticRegression` este încapsulat în [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Astfel, se antrenează un clasificator binar pentru fiecare clasă și putem folosi solverul `liblinear` , care acceptă doar clasificarea binară.
- **Folosește funcția de pierdere entropie încrucișată multinomială** atunci când `LogisticRegression` este folosit direct cu un solver care acceptă clasificarea multiclasă, cum ar fi `lbfgs`, `sag`, `saga`sau `newton-cg`.

> 🎓 „Schema” de aici poate fi fie „ovr” (unu-contra-restului) fie „multinomial”. Deoarece regresia logistică este concepută în principal pentru a accepta clasificarea binară, aceste scheme îi permit să gestioneze mai bine sarcinile de clasificare multiclasă. [sursă](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 „Solverul” este definit ca „algoritmul de folosit în problema de optimizare”. [sursă](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn oferă acest tabel pentru a explica modul în care solverele gestionează diferitele provocări asociate cu diverse tipuri de structuri de date:

![solverele](../../../../translated_images/ro/solvers.5fc648618529e627.webp)

## Exercițiu - împărțirea datelor

Pentru primul nostru test de antrenare, ne putem concentra pe regresia logistică, deoarece ai învățat recent despre aceasta într-o lecție anterioară.
Împarte datele în grupuri de antrenare și testare apelând `train_test_split()`, păstrând proporțiile claselor cu `stratify`. Apoi aplică SMOTE doar datelor de antrenare:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Nu reeșantiona niciodată setul de testare: acesta trebuie să conțină doar rețete originale, cu distribuția naturală a claselor. Aplicarea SMOTE înainte de împărțire scurge informații între seturile de antrenare și de testare și poate umfla scorurile de evaluare.

## Exercițiu - aplicarea regresiei logistice

Deoarece lucrezi cu un caz multiclasă, trebuie să alegi ce _schemă_ să folosești și ce _solver_ să setezi. Încapsulează LogisticRegression în OneVsRestClassifier și folosește solverul **liblinear** pentru antrenare.

1. Creează o regresie logistică unu-contra-restului cu solverul setat la `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Încearcă un alt solver, precum `lbfgs`, care este adesea setat ca implicit

    > Note, use Pandas [`ravel`](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Poți vedea acest model în acțiune testând un rând de date (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Rezultatul este afișat:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Încearcă un alt număr de rând și verifică rezultatele

1. Pentru a aprofunda, poți verifica acuratețea acestei predicții:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Rezultatul este afișat — cea mai bună estimare a modelului este bucătăria coreeană, cu o probabilitate ridicată:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Obține mai multe detalii afișând un raport de clasificare, așa cum ai făcut în lecțiile despre regresie:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | precizie | rată de recuperare | scor F1 | suport |
    | ------------ | --------- | ------ | -------- | ------- |
    | chineză      | 0.72      | 0.71   | 0.72     | 133     |
    | indiană       | 0.92      | 0.95   | 0.94     | 179     |
    | japoneză     | 0.62      | 0.68   | 0.65     | 96      |
    | coreeană       | 0.85      | 0.77   | 0.81     | 240     |
    | thailandeză         | 0.70      | 0.77   | 0.73     | 87      |
    | acuratețe     |           |        | 0.79     | 735     |
    | medie macro    | 0.76      | 0.78   | 0.77     | 735     |
    | medie ponderată | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Provocare

În această lecție, ai folosit datele curățate pentru a construi un model de învățare automată care poate prezice o bucătărie națională pe baza unei serii de ingrediente. Acordă-ți timp să parcurgi numeroasele opțiuni oferite de Scikit-learn pentru clasificarea datelor. Aprofundează conceptul de „solver” pentru a înțelege ce se întâmplă în culise.

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Recapitulare și studiu individual

Aprofundează puțin matematica din spatele regresiei logistice în [această lecție](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Temă 

[Studiază algoritmii de optimizare](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->