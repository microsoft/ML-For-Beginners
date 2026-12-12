# Classificatori di cucina 1

In questa lezione userai il dataset salvato nella lezione precedente, ricco di dati puliti e sbilanciati sulle cucine.

Utilizzerai questo dataset con diversi classificatori per _prevedere una determinata cucina nazionale sulla base di un gruppo di ingredienti_. Nel farlo, imparerai di più su alcuni dei modi in cui gli algoritmi possono essere sfruttati per le attività di classificazione.

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Preparazione

Supponendo che tu abbia completato [Lezione 1](../1-Introduction/README.md), assicurati che un file _ripulito_cuisines.csv_ esista nella cartella principale `/data` di queste quattro lezioni.

## Esercizio: prevedere una cucina nazionale

1. Nella cartella _notebook.ipynb_ di questa lezione, importa quel file insieme alla libreria Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    I dati hanno questo aspetto:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Ora importa altre librerie:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Dividi le coordinate X e y in due dataframe per l'addestramento. `cuisine` può essere il dataframe delle etichette:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Avrà questo aspetto:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Elimina la colonna `Unnamed: 0` e la colonna `cuisine` e chiama `drop()`. Salva il resto dei dati come caratteristiche utilizzabili per l'addestramento:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Le tue caratteristiche hanno questo aspetto:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Ora sei pronto per addestrare il modello!

## Scelta del classificatore

Ora che i dati sono puliti e pronti per l'addestramento, devi decidere quale algoritmo usare. 

Scikit-learn raggruppa la classificazione nell'apprendimento supervisionato e in questa categoria troverai molti modi per classificare. [La varietà](https://scikit-learn.org/stable/supervised_learning.html) a prima vista è piuttosto disorientante. Tutti i metodi seguenti includono tecniche di classificazione:

- Modelli lineari
- Macchine a vettori di supporto
- Discesa stocastica del gradiente
- Vicini più prossimi
- Processi gaussiani
- Alberi decisionali
- Metodi ensemble (Classificatore per votazione)
- Algoritmi multiclass e multioutput (classificazione multiclass e multilabel, classificazione multiclass-multioutput)

> Puoi anche usare [reti neurali per classificare i dati](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), ma questo esula dall'ambito di questa lezione.

### Quale classificatore scegliere?

Quindi, quale classificatore dovresti scegliere? Spesso, provarne diversi e cercare un buon risultato è un modo per verificarlo. Scikit-learn offre un [confronto affiancato](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) su un dataset creato, confrontando KNeighbors, SVC in due varianti, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB e QuadraticDiscrinationAnalysis e mostrando i risultati in forma visuale: 

![confronto tra classificatori](../../../../translated_images/it/comparison.edfab56193a85e7f.webp)
> Grafici generati dalla documentazione di Scikit-learn

> AutoML risolve elegantemente questo problema eseguendo questi confronti nel cloud e permettendoti di scegliere l'algoritmo migliore per i tuoi dati. Provalo [qui](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Un approccio migliore

Un approccio migliore che procedere a tentoni consiste nel seguire le indicazioni di questo [promemoria di ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott), scaricabile. Qui scopriamo che, per il nostro problema multiclass, abbiamo alcune possibilità:

![promemoria per problemi multiclass](../../../../translated_images/it/cheatsheet.07a475ea444d2223.webp)
> Una sezione dell'Algorithm Cheat Sheet di Microsoft, con le opzioni per la classificazione multiclass

✅ Scarica questo promemoria, stampalo e appendilo alla parete!

### Ragionamento

Vediamo se riusciamo a ragionare sui diversi approcci alla luce dei vincoli che abbiamo:

- **Le reti neurali sono troppo impegnative**. Considerati il nostro dataset pulito ma limitato e il fatto che eseguiamo l'addestramento localmente tramite notebook, le reti neurali sono troppo impegnative per questa attività.
- **Un classificatore a due classi richiede una strategia multiclass**. Possiamo usare one-vs-rest per addestrare un classificatore binario per ciascuna cucina, confrontandola con tutte le altre.
- **Un albero decisionale o la regressione logistica potrebbero funzionare**. Potrebbe funzionare un albero decisionale oppure la regressione logistica per dati multiclass. 
- **Gli alberi decisionali potenziati multiclass risolvono un problema diverso**. L'albero decisionale potenziato multiclass è particolarmente adatto alle attività non parametriche, ad esempio quelle pensate per creare classifiche, quindi non è utile nel nostro caso.

### Utilizzo di Scikit-learn 

Useremo Scikit-learn per analizzare i nostri dati. Tuttavia, Scikit-learn offre molti modi per usare la regressione logistica. Dai un'occhiata ai [parametri da passare](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Dobbiamo scegliere una strategia multiclass e un `solver` quando chiediamo a Scikit-learn di eseguire la regressione logistica. Il solver determina quale algoritmo viene usato per adattare il modello. Il parametro `multi_class` è stato deprecato in Scikit-learn 1.5 e in seguito rimosso, quindi usiamo `OneVsRestClassifier` per selezionare esplicitamente la strategia one-vs-rest.

Secondo la documentazione, nel caso multiclass, l'algoritmo di addestramento:

- **Usa lo schema one-vs-rest (OvR) quando** è racchiuso in `LogisticRegression` . In questo modo viene addestrato un classificatore binario per ogni classe e possiamo usare il solver [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html), che supporta solo la classificazione binaria. `liblinear` Usa la funzione di perdita di entropia incrociata multinomiale
- **quando** viene usato direttamente con un solver che supporta la classificazione multiclass, come `LogisticRegression` , oppure `lbfgs`, `sag`, `saga`. `newton-cg`.

> 🎓 Lo «schema» qui può essere «ovr» (one-vs-rest) oppure «multinomial». Poiché la regressione logistica è progettata soprattutto per supportare la classificazione binaria, questi schemi le consentono di gestire meglio le attività di classificazione multiclass. [fonte](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 Il «solver» è definito come «l'algoritmo da usare nel problema di ottimizzazione». [fonte](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn offre questa tabella per spiegare come i solver gestiscono le diverse problematiche presentate dai vari tipi di strutture dei dati:

![solver](../../../../translated_images/it/solvers.5fc648618529e627.webp)

## Esercizio: suddividere i dati

Possiamo concentrarci sulla regressione logistica per il primo tentativo di addestramento, dato che hai imparato da poco a conoscerla in una lezione precedente.
Suddividi i dati in gruppi di addestramento e test chiamando `train_test_split()`, mantenendo le proporzioni delle classi tramite `stratify`. Applica quindi SMOTE solo ai dati di addestramento:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Non ricampionare mai il set di test: deve contenere solo ricette originali con la loro distribuzione naturale delle classi. Applicare SMOTE prima della suddivisione fa trapelare informazioni tra i set di addestramento e di test e può gonfiare i punteggi di valutazione.

## Esercizio: applicare la regressione logistica

Poiché stai usando il caso multiclass, devi scegliere quale _schema_ usare e quale _solver_ impostare. Racchiudi LogisticRegression in OneVsRestClassifier e usa il solver **liblinear** per l'addestramento.

1. Crea una regressione logistica one-vs-rest con il solver impostato su `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Prova un solver diverso, come `lbfgs`, spesso impostato come valore predefinito

    > Note, use Pandas [`ravel`](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Puoi vedere questo modello in azione testando una riga di dati (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Il risultato viene stampato:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Prova un numero di riga diverso e controlla i risultati

1. Per approfondire, puoi verificare l'accuratezza di questa previsione:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Il risultato viene stampato: la cucina coreana è la sua ipotesi migliore, con una buona probabilità:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Ottieni maggiori dettagli stampando un rapporto di classificazione, come hai fatto nelle lezioni sulla regressione:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | precisione | richiamo | punteggio F1 | supporto |
    | ------------ | --------- | ------ | -------- | ------- |
    | cinese      | 0.72      | 0.71   | 0.72     | 133     |
    | indiana       | 0.92      | 0.95   | 0.94     | 179     |
    | giapponese     | 0.62      | 0.68   | 0.65     | 96      |
    | coreana       | 0.85      | 0.77   | 0.81     | 240     |
    | thailandese         | 0.70      | 0.77   | 0.73     | 87      |
    | accuratezza     |           |        | 0.79     | 735     |
    | media macro    | 0.76      | 0.78   | 0.77     | 735     |
    | media ponderata | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Sfida

In questa lezione hai usato i dati ripuliti per creare un modello di machine learning in grado di prevedere una cucina nazionale sulla base di una serie di ingredienti. Dedica un po' di tempo a esaminare le numerose opzioni che Scikit-learn mette a disposizione per classificare i dati. Approfondisci il concetto di "solver" per capire cosa succede dietro le quinte.

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Ripasso e studio autonomo

Approfondisci un po' la matematica alla base della regressione logistica in [questa lezione](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Compito 

[Studia i solver](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->