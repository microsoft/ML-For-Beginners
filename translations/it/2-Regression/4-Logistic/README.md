# Regressione logistica per prevedere le categorie

![Infografica sulla regressione logistica e lineare](../../../../translated_images/it/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Questa lezione è disponibile in R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Introduzione

In questa lezione finale sulla regressione, una delle tecniche di ML _classiche_ di base, daremo un'occhiata alla regressione logistica. Questa tecnica si usa per individuare schemi e prevedere categorie binarie. Questa caramella è al cioccolato oppure no? Questa malattia è contagiosa oppure no? Questo cliente sceglierà questo prodotto oppure no? 

In questa lezione imparerai:

- Una nuova libreria per la visualizzazione dei dati
- Tecniche per la regressione logistica

✅ Approfondisci la tua comprensione di questo tipo di regressione in questo [modulo didattico](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Prerequisiti

Dopo aver lavorato con i dati sulle zucche, li conosciamo abbastanza bene da capire che esiste una categoria binaria su cui possiamo lavorare: `Color`.

Costruiamo un modello di regressione logistica per prevedere, date alcune variabili, _di che colore potrebbe essere una determinata zucca_ (arancione 🎃 o bianca 👻).

> Perché parliamo di classificazione binaria in un gruppo di lezioni sulla regressione? Solo per comodità linguistica: la regressione logistica è [in realtà un metodo di classificazione](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), sebbene basato su una funzione lineare. Nel prossimo gruppo di lezioni scoprirai altri modi per classificare i dati.

## Definire la domanda

Ai fini di questa lezione, esprimeremo il risultato in forma binaria: «Bianca» o «Non bianca». Nel nostro dataset è presente anche la categoria «striato», ma i casi sono pochi, quindi non la useremo. In ogni caso, scompare quando rimuoviamo i valori nulli dal dataset.

> 🎃 Curiosità: a volte chiamiamo le zucche bianche zucche «fantasma». Non sono molto facili da intagliare, quindi non sono popolari quanto quelle arancioni, ma hanno un bell'aspetto! Possiamo quindi riformulare la domanda anche così: «Fantasma» o «Non fantasma». 👻

## Informazioni sulla regressione logistica

La regressione logistica differisce dalla regressione lineare, che hai imparato in precedenza, sotto alcuni aspetti importanti.

[![ML per principianti - Comprendere la regressione logistica per la classificazione con il machine learning](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Fai clic sull'immagine qui sopra per una breve panoramica video sulla regressione logistica.

### Classificazione binaria

La regressione logistica non offre le stesse funzionalità della regressione lineare. La prima fornisce una previsione relativa a una categoria binaria («bianca o non bianca») mentre la seconda è in grado di prevedere valori continui, per esempio, data la provenienza di una zucca e il momento del raccolto, _di quanto aumenterà il suo prezzo_.

![Modello di classificazione delle zucche](../../../../translated_images/it/pumpkin-classifier.562771f104ad5436.webp)
> Infografica di [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Altre classificazioni

Esistono altri tipi di regressione logistica, tra cui la multinomiale e l'ordinale:

- **Multinomiale**, prevede più di una categoria: «arancione, bianca e striata».
- **Ordinale**, prevede categorie ordinate; è utile se vogliamo ordinare logicamente i risultati, come nel caso delle zucche ordinate in base a un numero finito di dimensioni (mini, piccola, media, grande, XL, XXL).

![Regressione multinomiale e ordinale](../../../../translated_images/it/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Le variabili NON devono essere correlate

Ricordi che la regressione lineare funzionava meglio con variabili più correlate? Per la regressione logistica è il contrario: le variabili non devono essere allineate. Questo va bene per questi dati, che presentano correlazioni piuttosto deboli.

### Servono molti dati puliti

La regressione logistica fornirà risultati più accurati se usi più dati; il nostro piccolo dataset non è ottimale per questo compito, quindi tienilo presente.

[![ML per principianti - Analisi e preparazione dei dati per la regressione logistica](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Fai clic sull'immagine qui sopra per una breve panoramica video sulla preparazione dei dati per la regressione lineare

✅ Rifletti sui tipi di dati che si presterebbero bene alla regressione logistica

## Esercizio - riordinare i dati

Per prima cosa, ripuliamo un po' i dati, eliminando i valori nulli e selezionando solo alcune colonne:

1. Aggiungi il codice seguente:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Puoi sempre dare un'occhiata al nuovo dataframe:

    ```python
    pumpkins.info
    ```

### Visualizzazione - grafico categorico

A questo punto hai caricato di nuovo il [notebook iniziale](./notebook.ipynb) con i dati sulle zucche e li hai ripuliti in modo da mantenere un dataset contenente alcune variabili, tra cui `Color`. Visualizziamo il dataframe nel notebook usando una libreria diversa: [Seaborn](https://seaborn.pydata.org/index.html), basata su Matplotlib, che abbiamo usato in precedenza. 

Seaborn offre alcuni modi interessanti per visualizzare i dati. Per esempio, puoi confrontare le distribuzioni dei dati per ciascuna `Variety` e `Color` in un grafico categorico.

1. Crea un grafico di questo tipo usando la `catplot` funzione, con i nostri dati sulle zucche `pumpkins`, e specificando una mappatura dei colori per ciascuna categoria di zucca (arancione o bianca):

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

    ![Una griglia di dati visualizzati](../../../../translated_images/it/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Pre-elaborazione dei dati: codifica delle caratteristiche e delle etichette
Il nostro dataset sulle zucche contiene valori stringa in tutte le colonne. Lavorare con dati categorici è intuitivo per gli esseri umani, ma non per le macchine. Gli algoritmi di machine learning funzionano bene con i numeri. Ecco perché la codifica è un passaggio molto importante nella fase di pre-elaborazione dei dati: consente di trasformare i dati categorici in dati numerici senza perdere alcuna informazione. Una buona codifica permette di costruire un buon modello.

Per codificare le caratteristiche, esistono due tipi principali di codificatori:

1. Codificatore ordinale: è adatto alle variabili ordinali, ovvero variabili categoriche i cui dati seguono un ordine logico, come la colonna `Item Size` del nostro dataset. Crea una mappatura in cui ogni categoria è rappresentata da un numero, corrispondente alla posizione della categoria nella colonna.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Codificatore categorico: è adatto alle variabili nominali, ovvero variabili categoriche i cui dati non seguono un ordine logico, come tutte le caratteristiche diverse da `Item Size` nel nostro dataset. Si tratta di una codifica one-hot, il che significa che ogni categoria è rappresentata da una colonna binaria: la variabile codificata è uguale a 1 se la zucca appartiene a quella varietà e a 0 in caso contrario.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Quindi, `ColumnTransformer` si usa per combinare più codificatori in un unico passaggio e applicarli alle colonne appropriate.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
D'altra parte, per codificare l'etichetta usiamo la classe scikit-learn `LabelEncoder` che è una classe di utilità che aiuta a normalizzare le etichette, in modo che contengano solo valori compresi tra 0 e n_classes-1 (qui, 0 e 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Una volta codificate le caratteristiche e l'etichetta, possiamo unirle in un nuovo dataframe `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Quali sono i vantaggi dell'uso di un codificatore ordinale per la colonna `Item Size` ?

### Analizzare le relazioni tra le variabili

Ora che abbiamo pre-elaborato i dati, possiamo analizzare le relazioni tra le caratteristiche e l'etichetta per farci un'idea della capacità del modello di prevedere l'etichetta date le caratteristiche.
Il modo migliore per svolgere questo tipo di analisi consiste nel tracciare i dati. Useremo di nuovo la funzione Seaborn `catplot` per visualizzare le relazioni tra `Item Size`,  `Variety` e `Color` in un grafico categorico. Per tracciare i dati meglio, useremo la colonna codificata `Item Size` e la colonna non codificata `Variety` .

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
![Un catplot dei dati visualizzati](../../../../translated_images/it/pumpkins_catplot_2.87a354447880b388.webp)

### Usare un grafico a sciame

Poiché Color è una categoria binaria (Bianca o no), è necessario adottare un approccio « [specializzato](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) per la visualizzazione». Esistono altri modi per visualizzare la relazione tra questa categoria e le altre variabili. 

Puoi visualizzare le variabili affiancate usando i grafici Seaborn.

1. Prova un grafico «a sciame» per mostrare la distribuzione dei valori:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Uno sciame di dati visualizzati](../../../../translated_images/it/swarm_2.efeacfca536c2b57.webp)

**Attenzione**: il codice qui sopra potrebbe generare un avviso, poiché seaborn non riesce a rappresentare un numero così elevato di punti dati in un grafico a sciame. Una possibile soluzione consiste nel ridurre la dimensione dei marcatori usando il parametro «size». Tieni però presente che questo influisce sulla leggibilità del grafico.


> **🧮 La matematica spiegata**
>
> La regressione logistica si basa sul concetto di «massima verosimiglianza», usando le [funzioni sigmoidi](https://wikipedia.org/wiki/Sigmoid_function). Una «funzione sigmoide» tracciata su un grafico ha la forma di una «S». Prende un valore e lo mappa in un punto compreso tra 0 e 1. La sua curva è chiamata anche «curva logistica». La formula è la seguente:
>
> ![funzione logistica](../../../../translated_images/it/sigmoid.8b7ba9d095c789cf.webp)
>
> dove il punto medio della sigmoide si trova in corrispondenza del valore x pari a 0, L è il valore massimo della curva e k ne indica la pendenza. Se il risultato della funzione è maggiore di 0,5, all'etichetta in questione verrà assegnata la classe «1» della scelta binaria. Altrimenti, sarà classificata come «0».

## Costruisci il modello

Costruire un modello per individuare queste categorie di classificazione binaria è sorprendentemente semplice con Scikit-learn.

[![ML per principianti - Regressione logistica per la classificazione dei dati](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Fai clic sull'immagine qui sopra per una breve panoramica video sulla creazione di un modello di regressione lineare

1. Seleziona le variabili che vuoi usare nel modello di classificazione e suddividi i set di addestramento e di test chiamando `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Ora puoi addestrare il modello chiamando `fit()` con i dati di addestramento e visualizzarne il risultato:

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

    Dai un'occhiata al punteggio del modello. Non è male, considerando che disponi solo di circa 1000 righe di dati:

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

## Una migliore comprensione con la matrice di confusione

Anche se puoi ottenere un resoconto del punteggio [delle metriche](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) stampando gli elementi qui sopra, potresti riuscire a capire più facilmente il tuo modello usando una [matrice di confusione](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) che ci aiuti a capire come si comporta il modello.

> 🎓 Una «[matrice di confusione](https://wikipedia.org/wiki/Confusion_matrix)' (o «matrice degli errori») è una tabella che mostra i veri e falsi positivi e negativi del modello, permettendo così di valutare l'accuratezza delle previsioni.

1. Per usare le metriche della matrice di confusione, chiama `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Dai un'occhiata alla matrice di confusione del modello:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

In Scikit-learn, le righe della matrice di confusione (asse 0) sono le etichette effettive, mentre le colonne (asse 1) sono le etichette previste.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  VN   |  FP   |
|   1   |  FN   |  VP   |

Cosa sta succedendo? Supponiamo che al nostro modello venga chiesto di classificare le zucche in due categorie binarie: «bianca» e «non bianca».

- Se il modello prevede che una zucca non sia bianca e nella realtà appartiene alla categoria «non bianca», si parla di vero negativo, rappresentato dal numero in alto a sinistra.
- Se il modello prevede che una zucca sia bianca e nella realtà appartiene alla categoria «non bianca», si parla di falso negativo, rappresentato dal numero in basso a sinistra. 
- Se il modello prevede che una zucca non sia bianca e nella realtà appartiene alla categoria «bianca», si parla di falso positivo, rappresentato dal numero in alto a destra. 
- Se il modello prevede che una zucca sia bianca e nella realtà appartiene alla categoria «bianca», si parla di vero positivo, rappresentato dal numero in basso a destra.

Come avrai intuito, è preferibile avere un numero maggiore di veri positivi e veri negativi e un numero minore di falsi positivi e falsi negativi: ciò significa che il modello funziona meglio.

Come si collega la matrice di confusione alla precisione e al richiamo? Ricorda: il rapporto di classificazione stampato qui sopra mostrava la precisione (0.85) e il richiamo (0.67).

Precisione = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Richiamo = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ D: In base alla matrice di confusione, com'è andato il modello? R: Non male; ci sono molti veri negativi, ma anche alcuni falsi negativi. 

Rivediamo i termini visti in precedenza con l'aiuto della corrispondenza della matrice di confusione per TP/TN e FP/FN:

🎓 Precisione: TP/(TP + FP) La frazione di istanze pertinenti tra quelle recuperate (ad es. quali etichette sono state classificate correttamente)

🎓 Richiamo: TP/(TP + FN) La frazione di istanze pertinenti che sono state recuperate, indipendentemente dal fatto che siano state classificate correttamente o meno

🎓 Punteggio F1: (2 * precisione * richiamo)/(precisione + richiamo) Una media ponderata della precisione e del richiamo; il valore migliore è 1 e il peggiore è 0

🎓 Supporto: il numero di occorrenze recuperate per ciascuna etichetta

🎓 Accuratezza: (TP + TN)/(TP + TN + FP + FN) La percentuale di etichette previste correttamente per un campione.

🎓 Media macro: il calcolo della media non ponderata delle metriche per ciascuna etichetta, senza tenere conto dello sbilanciamento tra le etichette.

🎓 Media ponderata: il calcolo della media delle metriche per ciascuna etichetta, tenendo conto dello sbilanciamento tra le etichette e ponderandole in base al supporto (il numero di istanze effettive per ciascuna etichetta).

✅ Riesci a capire quale metrica dovresti tenere d'occhio se vuoi che il tuo modello riduca il numero di falsi negativi?

## Visualizza la curva ROC di questo modello

[![ML per principianti - Analisi delle prestazioni della regressione logistica con le curve ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Fai clic sull'immagine qui sopra per una breve panoramica video delle curve ROC

Facciamo un'altra visualizzazione per vedere la cosiddetta curva «ROC»:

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

Usando Matplotlib, traccia la [Caratteristica operativa del ricevitore](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) o ROC. Le curve ROC vengono spesso usate per visualizzare l'output di un classificatore in termini di veri e falsi positivi. «Le curve ROC mostrano in genere il tasso di veri positivi sull'asse Y e il tasso di falsi positivi sull'asse X». Pertanto, contano la pendenza della curva e lo spazio tra la linea mediana e la curva: si desidera una curva che salga rapidamente e superi la linea. Nel nostro caso, ci sono falsi positivi all'inizio, poi la linea sale e supera correttamente la linea:

![ROC](../../../../translated_images/it/ROC_2.777f20cdfc4988ca.webp)

Infine, usa l' [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) di Scikit-learn per calcolare l'effettiva «Area sotto la curva» (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Il risultato è `0.9749908725812341`. Poiché l'AUC varia da 0 a 1, si desidera un punteggio alto, dato che un modello con previsioni corrette al 100% avrà un'AUC pari a 1; in questo caso, il modello è _piuttosto buono_. 

Nelle prossime lezioni sulla classificazione imparerai a iterare per migliorare i punteggi del tuo modello. Ma per ora, congratulazioni! Hai completato queste lezioni sulla regressione!

---
## 🚀 Sfida

C'è molto altro da approfondire sulla regressione logistica! Ma il modo migliore per imparare è sperimentare. Trova un set di dati adatto a questo tipo di analisi e crea un modello. Cosa impari? Suggerimento: prova [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) per trovare set di dati interessanti.

## [Quiz post-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Ripasso e studio autonomo

Leggi le prime pagine di [questo articolo di Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) su alcuni usi pratici della regressione logistica. Rifletti sulle attività più adatte all'uno o all'altro tipo di regressione tra quelli che abbiamo studiato finora. Quale funzionerebbe meglio?

## Compito 

[Riprovare questa regressione](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->