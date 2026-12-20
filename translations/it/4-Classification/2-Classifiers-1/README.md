# Classificatori di cucina 1

In questa lezione userai il dataset che hai salvato dalla lezione precedente, contenente dati puliti e sbilanciati sulle cucine.

Userai questo dataset con diversi classificatori per _prevedere una cucina nazionale a partire da un gruppo di ingredienti_. Nel farlo, imparerai di più su alcuni modi in cui gli algoritmi possono essere sfruttati per attività di classificazione.

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Preparazione

Supponendo che tu abbia completato [Lezione 1](../1-Introduction/README.md), assicurati che esista un file _pulito_cuisines.csv_ nella cartella principale `/data` per queste quattro lezioni.

## Esercizio: prevedere una cucina nazionale

1. Nella cartella _notebook.ipynb_ di questa lezione, importa quel file insieme alla libreria Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    I dati si presentano così:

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

1. Suddividi le coordinate X e y in due dataframe per l'addestramento. `cuisine` può essere il dataframe delle etichette:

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

1. Elimina la `Unnamed: 0` colonna e la `cuisine` colonna, chiamandola `drop()`. Salva il resto dei dati come caratteristiche utilizzabili per l'addestramento:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Le caratteristiche si presentano così:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Ora sei pronto per addestrare il modello!

## Scelta del classificatore

Ora che i dati sono puliti e pronti per l'addestramento, devi decidere quale algoritmo usare per il compito. 

Scikit-learn include la classificazione nell'apprendimento supervisionato e in questa categoria troverai molti metodi per classificare. [La varietà](https://scikit-learn.org/stable/supervised_learning.html) a prima vista può disorientare. Tutti i metodi seguenti includono tecniche di classificazione:

- Modelli lineari
- Macchine a vettori di supporto
- Discesa stocastica del gradiente
- Vicini più prossimi
- Processi gaussiani
- Alberi decisionali
- Metodi ensemble (Voting Classifier)
- Algoritmi multiclasse e multioutput (classificazione multiclasse e multilabel, classificazione multioutput multiclasse)

> Puoi anche usare [reti neurali per classificare i dati](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), ma questo esula dallo scopo della lezione.

### Quale classificatore scegliere?

Quindi, quale classificatore dovresti scegliere? Spesso, provarne diversi e cercare un buon risultato è un modo per valutare. Scikit-learn offre un [confronto affiancato](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) su un dataset creato, confrontando KNeighbors, SVC in due modalità, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB e QuadraticDiscrinationAnalysis, con i risultati visualizzati: 

![confronto tra classificatori](../../../../translated_images/it/comparison.edfab56193a85e7f.webp)
> Grafici generati dalla documentazione di Scikit-learn

> AutoML risolve efficacemente questo problema eseguendo questi confronti nel cloud e permettendoti di scegliere l'algoritmo più adatto ai tuoi dati. Provalo [qui](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Un approccio migliore

Un metodo migliore che procedere a tentoni, tuttavia, è seguire le indicazioni di questo [promemoria ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)scaricabile. Qui scopriamo che, per il nostro problema multiclasse, abbiamo alcune possibilità:

![promemoria per problemi multiclasse](../../../../translated_images/it/cheatsheet.07a475ea444d2223.webp)
> Una sezione del promemoria sugli algoritmi di Microsoft, che illustra le opzioni per la classificazione multiclasse

✅ Scarica questo promemoria, stampalo e appendilo alla parete!

### Ragionamento

Vediamo se riusciamo a ragionare sui diversi approcci tenendo conto dei vincoli che abbiamo:

- **Le reti neurali sono troppo impegnative**. Considerati il nostro dataset pulito ma ridotto e il fatto che eseguiamo l'addestramento in locale tramite notebook, le reti neurali sono troppo impegnative per questo compito.
- **Un classificatore binario richiede una strategia multiclasse**. Possiamo usare uno contro il resto per addestrare un classificatore binario per ogni cucina, contrapponendola a tutte le altre.
- **Un albero decisionale o la regressione logistica potrebbero funzionare**. Potrebbe funzionare un albero decisionale oppure la regressione logistica per dati multiclasse. 
- **Gli alberi decisionali potenziati multiclasse risolvono un problema diverso**. L'albero decisionale potenziato multiclasse è più adatto alle attività non parametriche, ad esempio quelle progettate per creare classifiche, quindi non è utile nel nostro caso.

### Uso di Scikit-learn 

Useremo Scikit-learn per analizzare i dati. Tuttavia, in Scikit-learn esistono molti modi per usare la regressione logistica. Dai un'occhiata ai [parametri da passare](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Dobbiamo scegliere una strategia multiclasse e un `solver` quando chiediamo a Scikit-learn di eseguire la regressione logistica. Il solver determina quale algoritmo viene usato per adattare il modello. Il parametro `multi_class` è stato deprecato in Scikit-learn 1.5 e successivamente rimosso, quindi usiamo `OneVsRestClassifier` per selezionare esplicitamente la strategia uno contro il resto.

Secondo la documentazione, nel caso multiclasse, l'algoritmo di addestramento:

- **Usa lo schema uno contro il resto (OvR) quando** è racchiuso in `LogisticRegression` . Questo addestra un classificatore binario per ogni classe e ci consente di usare il solver [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html), che supporta solo la classificazione binaria. `liblinear` Usa la funzione di perdita di entropia incrociata multinomiale
- **quando** viene usato direttamente con un solver che supporta la classificazione multiclasse, come `LogisticRegression` , oppure `lbfgs`, `sag`, `saga`. `newton-cg`.

> 🎓 Lo «schema» può essere «ovr» (uno contro il resto) oppure «multinomial». Poiché la regressione logistica è progettata principalmente per supportare la classificazione binaria, questi schemi le consentono di gestire meglio le attività di classificazione multiclasse. [fonte](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 Il «solver» è definito come «l'algoritmo da usare nel problema di ottimizzazione». [fonte](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn offre questa tabella per spiegare come i solver gestiscono le diverse sfide poste da vari tipi di strutture dati:

![solver](../../../../translated_images/it/solvers.5fc648618529e627.webp)

## Esercizio: suddividere i dati

Per la prima prova di addestramento possiamo concentrarci sulla regressione logistica, dato che hai imparato a conoscerla di recente in una lezione precedente.
Suddividi i dati in gruppi di addestramento e di test chiamando `train_test_split()`, mantenendo le proporzioni delle classi con `stratify`. Poi applica SMOTE solo ai dati di addestramento:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Non ricampionare mai il set di test: deve contenere solo ricette originali con la loro distribuzione naturale delle classi. Applicare SMOTE prima della suddivisione causa una fuga di informazioni tra i set di addestramento e di test e può gonfiare i punteggi di valutazione.

## Esercizio: applicare la regressione logistica

Dato che stai usando il caso multiclasse, devi scegliere quale _schema_ usare e quale _solver_ impostare. Avvolgi LogisticRegression in OneVsRestClassifier e usa il solver **liblinear** per l'addestramento.

1. Crea una regressione logistica uno contro il resto con il solver impostato su `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Prova un solver diverso, come `lbfgs`, che spesso è impostato come predefinito

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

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

## 🚀 Sfida

In questa lezione hai usato i dati ripuliti per creare un modello di machine learning in grado di prevedere la cucina di una nazione in base a una serie di ingredienti. Dedica un po' di tempo a leggere le numerose opzioni che Scikit-learn mette a disposizione per classificare i dati. Approfondisci il concetto di «solver» per capire cosa succede dietro le quinte.

## [Quiz di fine lezione](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Ripasso e studio autonomo

Approfondisci un po' la matematica alla base della regressione logistica in [questa lezione](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Compito 

[Studia i solver](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->