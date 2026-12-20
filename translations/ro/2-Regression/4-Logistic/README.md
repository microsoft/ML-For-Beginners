# Regresie logistică pentru a prezice categorii

![Infografic despre regresia logistică și regresia liniară](../../../../translated_images/ro/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Această lecție este disponibilă în R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Introducere

În această ultimă lecție despre regresie, vom analiza una dintre tehnicile de bază _clasice_ de învățare automată. Vom analiza regresia logistică. Ai folosi această tehnică pentru a descoperi tipare și a prezice categorii binare. Este această bomboană din ciocolată sau nu? Este această boală contagioasă sau nu? Va alege acest client acest produs sau nu? 

În această lecție vei învăța:

- O bibliotecă nouă pentru vizualizarea datelor
- Tehnici pentru regresia logistică

✅ Aprofundează-ți înțelegerea modului de lucru cu acest tip de regresie în acest [modul de învățare](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Cerințe preliminare

După ce am lucrat cu datele despre dovleci, le cunoaștem suficient de bine pentru a ne da seama că există o categorie binară cu care putem lucra: `Color`.

Să construim un model de regresie logistică pentru a prezice, pe baza unor variabile, _ce culoare este probabil să aibă un anumit dovleac_ ((portocaliu 🎃 sau alb 👻)).

> De ce vorbim despre clasificare binară într-un grup de lecții despre regresie? Doar din motive de comoditate lingvistică, deoarece regresia logistică este [într-adevăr o metodă de clasificare](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), deși se bazează pe o abordare liniară. În grupul următor de lecții vei afla despre alte moduri de a clasifica datele.

## Formulează întrebarea

În scopurile noastre, vom exprima acest lucru în termeni binari: „Alb” sau „Nu este alb”. În setul nostru de date există și o categorie „dungat”, dar are puține exemple, așa că nu o vom folosi. Oricum, aceasta dispare după ce eliminăm valorile nule din setul de date.

> 🎃 Un fapt amuzant: uneori numim dovlecii albi dovleci „fantomă”. Nu sunt prea ușor de sculptat, așa că nu sunt la fel de populari ca cei portocalii, dar au un aspect interesant! Așadar, am putea reformula întrebarea astfel: „Fantoma” sau „Nu e fantomă”. 👻

## Despre regresia logistică

Regresia logistică diferă de regresia liniară, despre care ai învățat anterior, în câteva privințe importante.

[![Învățare automată pentru începători - Înțelegerea regresiei logistice pentru clasificarea în învățarea automată](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Dă clic pe imaginea de mai sus pentru o scurtă prezentare video a regresiei logistice.

### Clasificare binară

Regresia logistică nu oferă aceleași caracteristici ca regresia liniară. Prima oferă o predicție despre o categorie binară („alb sau nu alb”) în timp ce cea din urmă poate prezice valori continue; de exemplu, cunoscând originea unui dovleac și momentul recoltării, _cu cât îi va crește prețul_.

![Model de clasificare a dovlecilor](../../../../translated_images/ro/pumpkin-classifier.562771f104ad5436.webp)
> Infografic realizat de [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Alte tipuri de clasificare

Există și alte tipuri de regresie logistică, inclusiv cea multinomială și cea ordinală:

- **Multinomială**, care presupune existența a mai mult de o categorie — „Portocaliu, Alb și Dungat”.
- **Ordinală**, care presupune categorii ordonate; este utilă dacă dorim să ne ordonăm rezultatele în mod logic, precum dovlecii noștri, ordonați după un număr finit de dimensiuni (mini,sm,med,lg,xl,xxl).

![Regresie multinomială și ordinală](../../../../translated_images/ro/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Variabilele NU trebuie să fie corelate

Îți amintești că regresia liniară funcționa mai bine cu variabile mai corelate? În cazul regresiei logistice este invers: variabilele nu trebuie să fie aliniate. Acest lucru se potrivește datelor noastre, care au corelații relativ slabe.

### Ai nevoie de multe date curate

Regresia logistică va oferi rezultate mai precise dacă folosești mai multe date; setul nostru de date mic nu este optim pentru această sarcină, așa că ține cont de acest lucru.

[![Învățare automată pentru începători - Analiza și pregătirea datelor pentru regresia logistică](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Dă clic pe imaginea de mai sus pentru o scurtă prezentare video despre pregătirea datelor pentru regresia liniară

✅ Gândește-te la tipurile de date care ar fi potrivite pentru regresia logistică

## Exercițiu - curățarea datelor

Mai întâi, curăță puțin datele, eliminând valorile nule și selectând doar unele dintre coloane:

1. Adaugă următorul cod:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Poți arunca oricând o privire asupra noului tău dataframe:

    ```python
    pumpkins.info
    ```

### Vizualizare - grafic categorial

Până acum ai încărcat [notebookul de pornire](./notebook.ipynb) cu datele despre dovleci și l-ai curățat astfel încât să păstrezi un set de date cu câteva variabile, inclusiv `Color`. Să vizualizăm dataframe-ul în notebook folosind o altă bibliotecă: [Seaborn](https://seaborn.pydata.org/index.html), care este construită pe Matplotlib, folosită mai devreme. 

Seaborn oferă câteva modalități elegante de a vizualiza datele. De exemplu, poți compara distribuțiile datelor pentru fiecare `Variety` și `Color` într-un grafic categorial.

1. Creează un astfel de grafic folosind `catplot` funcția, cu datele noastre despre dovleci `pumpkins`și specificând o mapare a culorilor pentru fiecare categorie de dovleac (portocaliu sau alb):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![O grilă de date vizualizate](../../../../translated_images/ro/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Preprocesarea datelor: codificarea caracteristicilor și a etichetelor
Setul nostru de date despre dovleci conține valori de tip șir de caractere în toate coloanele. Lucrul cu date categoriale este intuitiv pentru oameni, dar nu și pentru mașini. Algoritmii de învățare automată funcționează bine cu numere. De aceea, codificarea este o etapă foarte importantă în faza de preprocesare a datelor, deoarece ne permite să transformăm datele categoriale în date numerice fără a pierde informații. O codificare bună ajută la construirea unui model bun.

Pentru codificarea caracteristicilor, există două tipuri principale de codificatoare:

1. Codificator ordinal: este potrivit pentru variabile ordinale, adică variabile categoriale ale căror date urmează o ordine logică, precum coloana `Item Size` din setul nostru de date. Acesta creează o mapare în care fiecare categorie este reprezentată printr-un număr, corespunzător poziției categoriei în coloană.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Codificator categorial: este potrivit pentru variabile nominale, adică variabile categoriale ale căror date nu urmează o ordine logică, precum toate caracteristicile diferite de `Item Size` din setul nostru de date. Acesta folosește codificarea one-hot, ceea ce înseamnă că fiecare categorie este reprezentată printr-o coloană binară: variabila codificată este egală cu 1 dacă dovleacul aparține acelei varietăți și cu 0 în caz contrar.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Apoi, `ColumnTransformer` este folosit pentru a combina mai multe codificatoare într-un singur pas și pentru a le aplica coloanelor corespunzătoare.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Pe de altă parte, pentru a codifica eticheta, folosim clasa din scikit-learn `LabelEncoder` care este o clasă utilitară ce ajută la normalizarea etichetelor, astfel încât acestea să conțină doar valori între 0 și n_classes-1 (aici, 0 și 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
După ce am codificat caracteristicile și eticheta, le putem îmbina într-un dataframe nou `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Care sunt avantajele utilizării unui codificator ordinal pentru coloana `Item Size` ?

### Analizează relațiile dintre variabile

Acum că am preprocesat datele, putem analiza relațiile dintre caracteristici și etichetă pentru a ne face o idee despre cât de bine va putea modelul să prezică eticheta pe baza caracteristicilor.
Cel mai bun mod de a efectua acest tip de analiză este să reprezentăm datele grafic. Vom folosi din nou funcția Seaborn `catplot` pentru a vizualiza relațiile dintre `Item Size`,  `Variety` și `Color` într-un grafic categorial. Pentru a reprezenta mai bine datele, vom folosi coloana codificată `Item Size` și coloana necodificată `Variety` .

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Un catplot cu date vizualizate](../../../../translated_images/ro/pumpkins_catplot_2.87a354447880b388.webp)

### Folosește un grafic swarm

Deoarece Color este o categorie binară (Alb sau nu), este necesară „o [abordare specializată](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) pentru vizualizare”. Există și alte moduri de a vizualiza relația acestei categorii cu alte variabile. 

Poți vizualiza variabilele una lângă alta folosind graficele Seaborn.

1. Încearcă un grafic „swarm” pentru a arăta distribuția valorilor:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Un roi de date vizualizate](../../../../translated_images/ro/swarm_2.efeacfca536c2b57.webp)

**Atenție**: codul de mai sus poate genera un avertisment, deoarece seaborn nu reușește să reprezinte un număr atât de mare de puncte de date într-un grafic swarm. O posibilă soluție este să micșorezi dimensiunea marcatorului folosind parametrul „size”. Totuși, reține că acest lucru afectează lizibilitatea graficului.


> **🧮 Să vedem matematica**
>
> Regresia logistică se bazează pe conceptul de „verosimilitate maximă”, folosind [funcții sigmoidale](https://wikipedia.org/wiki/Sigmoid_function). O „funcție sigmoidă” are forma literei „S” atunci când este reprezentată grafic. Aceasta preia o valoare și o mapează la o valoare între 0 și 1. Curba sa se mai numește și „curbă logistică”. Formula sa arată astfel:
>
> ![funcție logistică](../../../../translated_images/ro/sigmoid.8b7ba9d095c789cf.webp)
>
> unde punctul median al funcției sigmoidale se află la x = 0, L este valoarea maximă a curbei, iar k reprezintă panta acesteia. Dacă rezultatul funcției este mai mare de 0,5, etichetei respective i se atribuie clasa „1” din alegerea binară. În caz contrar, va fi clasificată ca „0”.

## Construiește-ți modelul

Construirea unui model pentru a realiza această clasificare binară este surprinzător de simplă în Scikit-learn.

[![Învățare automată pentru începători - Regresia logistică pentru clasificarea datelor](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Dă clic pe imaginea de mai sus pentru o scurtă prezentare video despre construirea unui model de regresie liniară

1. Selectează variabilele pe care dorești să le folosești în modelul de clasificare și împarte seturile de antrenare și testare apelând `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Acum poți antrena modelul apelând `fit()` cu datele de antrenare și îi poți afișa rezultatul:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Aruncă o privire la tabelul de evaluare al modelului tău. Nu este rău, având în vedere că ai doar aproximativ 1000 de rânduri de date:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Înțelegere mai bună cu ajutorul unei matrice de confuzie

Deși poți obține un raport cu rezultatele [termenilor](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) imprimând elementele de mai sus, s-ar putea să-ți fie mai ușor să înțelegi modelul folosind o [matrice de confuzie](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) care să ne ajute să înțelegem performanța modelului.

> 🎓 O „[matrice de confuzie](https://wikipedia.org/wiki/Confusion_matrix)' (sau „matrice a erorilor”) este un tabel care arată rezultatele pozitive și negative reale și false ale modelului, permițând astfel evaluarea acurateței predicțiilor.

1. Pentru a folosi o matrice de confuzie, apelează `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Privește matricea de confuzie a modelului tău:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

În Scikit-learn, rândurile matricelor de confuzie (axa 0) reprezintă etichetele reale, iar coloanele (axa 1) reprezintă etichetele prezise.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Ce se întâmplă aici? Să presupunem că modelului nostru i se cere să clasifice dovlecii în două categorii binare: categoria „alb” și categoria „nu este alb”.

- Dacă modelul tău prezice că un dovleac nu este alb, iar în realitate acesta aparține categoriei „nu este alb”, numim rezultatul un negativ adevărat, reprezentat de numărul din stânga sus.
- Dacă modelul tău prezice că un dovleac este alb, iar în realitate acesta aparține categoriei „nu este alb”, numim rezultatul un negativ fals, reprezentat de numărul din stânga jos. 
- Dacă modelul tău prezice că un dovleac nu este alb, iar în realitate acesta aparține categoriei „alb”, numim rezultatul un pozitiv fals, reprezentat de numărul din dreapta sus. 
- Dacă modelul tău prezice că un dovleac este alb, iar în realitate acesta aparține categoriei „alb”, numim rezultatul un pozitiv adevărat, reprezentat de numărul din dreapta jos.

După cum probabil ai ghicit, este de preferat să avem un număr mai mare de rezultate pozitive și negative adevărate și un număr mai mic de rezultate pozitive și negative false, ceea ce înseamnă că modelul are performanțe mai bune.

Cum se raportează matricea de confuzie la precizie și la acoperire? Reține că raportul de clasificare afișat mai sus prezenta precizia (0.85) și acoperirea (0.67).

Precizie = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Acoperire = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ Î: Conform matricei de confuzie, cum s-a descurcat modelul? R: Nu rău; există un număr bun de adevărate negative, dar și câteva false negative. 

Să revenim la termenii pe care i-am văzut mai devreme, cu ajutorul corespondenței din matricea de confuzie pentru TP/TN și FP/FN:

🎓 Precizie: TP/(TP + FP) Fracția instanțelor relevante dintre instanțele recuperate (de exemplu, etichetele care au fost etichetate corect)

🎓 Recall: TP/(TP + FN) Fracția instanțelor relevante care au fost recuperate, indiferent dacă au fost etichetate corect sau nu

🎓 scorul f1: (2 * precizie * recall)/(precizie + recall) O medie ponderată a preciziei și a valorii recall, cea mai bună valoare fiind 1, iar cea mai slabă 0

🎓 Suport: Numărul de apariții ale fiecărei etichete recuperate

🎓 Acuratețe: (TP + TN)/(TP + TN + FP + FN) Procentul etichetelor prezise corect pentru un eșantion.

🎓 Media macro: Calculul mediei neponderate a valorilor metricilor pentru fiecare etichetă, fără a ține cont de dezechilibrul etichetelor.

🎓 Media ponderată: Calculul mediei valorilor metricilor pentru fiecare etichetă, ținând cont de dezechilibrul etichetelor prin ponderarea lor în funcție de suport (numărul instanțelor adevărate pentru fiecare etichetă).

✅ Îți poți da seama ce metrică ar trebui să urmărești dacă vrei ca modelul tău să reducă numărul de rezultate false negative?

## Vizualizează curba ROC a acestui model

[![Învățare automată pentru începători - Analizarea performanței regresiei logistice cu ajutorul curbelor ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Dă clic pe imaginea de mai sus pentru o scurtă prezentare video a curbelor ROC

Să mai facem o vizualizare pentru a vedea așa-numita curbă „ROC”:

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

Folosind Matplotlib, trasează [Caracteristica de funcționare a receptorului](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) modelului sau ROC. Curbele ROC sunt adesea folosite pentru a obține o imagine de ansamblu asupra rezultatelor unui clasificator în ceea ce privește rezultatele pozitive adevărate și false. „Curbele ROC prezintă de obicei rata rezultatelor pozitive adevărate pe axa Y și rata rezultatelor pozitive false pe axa X.” Așadar, contează abruptul curbei și spațiul dintre linia mediană și curbă: îți dorești o curbă care urcă rapid și trece deasupra liniei. În cazul nostru, există rezultate pozitive false la început, iar apoi linia urcă și trece corect deasupra:

![ROC](../../../../translated_images/ro/ROC_2.777f20cdfc4988ca.webp)

În final, folosește [`roc_auc_score` API-ul](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) Scikit-learn pentru a calcula „Aria de sub curbă” efectivă (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Rezultatul este `0.9749908725812341`. Având în vedere că AUC variază de la 0 la 1, îți dorești un scor mare, deoarece un model care face predicții corecte în proporție de 100% va avea un AUC de 1; în acest caz, modelul este _destul de bun_. 

În lecțiile viitoare despre clasificări, vei învăța cum să iterezi pentru a îmbunătăți scorurile modelului tău. Dar, deocamdată, felicitări! Ai încheiat aceste lecții despre regresie!

---
## 🚀Provocare

Mai sunt multe de explorat în legătură cu regresia logistică! Dar cel mai bun mod de a învăța este să experimentezi. Găsește un set de date potrivit pentru acest tip de analiză și construiește un model folosindu-l. Ce înveți? Sfat: încearcă [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) pentru seturi de date interesante.

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Recapitulare și studiu individual

Citește primele pagini din [această lucrare de la Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) despre câteva utilizări practice ale regresiei logistice. Gândește-te la sarcinile care se potrivesc mai bine unuia sau altuia dintre tipurile de regresie studiate până acum. Care ar funcționa cel mai bine?

## Temă 

[Reîncearcă această regresie](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->