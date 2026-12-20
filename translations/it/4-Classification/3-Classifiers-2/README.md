# Classificatori di cucina 2

In questa seconda lezione sulla classificazione, esplorerai altri modi per classificare dati numerici. Imparerai anche le implicazioni della scelta di un classificatore rispetto a un altro.

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Prerequisito

Supponiamo che tu abbia completato le lezioni precedenti e che abbia un set di dati pulito nella tua `data` cartella chiamata _cleaned_cuisines.csv_ nella cartella principale di questa cartella con 4 lezioni.

### Preparazione

Abbiamo caricato il tuo file _notebook.ipynb_ con il set di dati pulito e lo abbiamo suddiviso nei dataframe X e y, pronti per la creazione del modello.

## Una mappa della classificazione

In precedenza, hai imparato a conoscere le varie opzioni disponibili per classificare i dati usando il promemoria di Microsoft. Scikit-learn offre un promemoria simile, ma più dettagliato, che può aiutarti a restringere ulteriormente la scelta degli stimatori (un altro termine per indicare i classificatori):

![Mappa ML di Scikit-learn](../../../../translated_images/it/map.e963a6a51349425a.webp)
> Suggerimento: [visita questa mappa online](https://scikit-learn.org/stable/tutorial/machine_learning_map/) e segui il percorso per leggere la documentazione.

### Il piano

Questa mappa è molto utile quando hai compreso bene i tuoi dati, perché puoi 'seguire' i suoi percorsi fino a una decisione:

- Abbiamo >50 campioni
- Vogliamo prevedere una categoria
- Abbiamo dati etichettati
- Abbiamo meno di 100K campioni
- ✨ Possiamo scegliere un Linear SVC
- Se non funziona, dato che abbiamo dati numerici
    - Possiamo provare un ✨ KNeighbors Classifier 
      - Se non funziona, prova ✨ SVC e ✨ Ensemble Classifiers

È un percorso molto utile da seguire.

## Esercizio - suddividere i dati

Seguendo questo percorso, dovremmo iniziare importando alcune librerie da usare.

1. Importa le librerie necessarie:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Suddividi i dati di addestramento e di test:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Mantieni il set di test senza ricampionamento, in modo che contenga solo ricette originali con la loro distribuzione naturale delle classi. SMOTE deve essere eseguito dopo la suddivisione, solo sui dati di addestramento, per evitare la fuga di informazioni nella valutazione. I risultati seguenti sono esempi; i punteggi possono variare in base alle versioni delle librerie e alla casualità del classificatore.

## Classificatore Linear SVC

Raggruppamento con vettori di supporto (SVC) appartiene alla famiglia delle macchine a vettori di supporto, una famiglia di tecniche di ML (scopri di più qui sotto). Con questo metodo, puoi scegliere un 'kernel' per decidere come raggruppare le etichette. Il parametro 'C' si riferisce alla 'regolarizzazione', che regola l'influenza dei parametri. Il kernel può essere uno dei [diversi](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); qui lo impostiamo su 'linear' per assicurarci di usare Linear SVC. Per impostazione predefinita, probability è 'false'; qui lo impostiamo su 'true' per ottenere stime di probabilità. Impostiamo lo stato casuale su '0' per mescolare i dati e ottenere le probabilità.

### Esercizio - applicare un Linear SVC

Inizia creando un array di classificatori. Lo amplierai progressivamente man mano che eseguiamo i test. 

1. Inizia con un Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Addestra il modello usando Linear SVC e stampa un report:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Il risultato è piuttosto buono:

    ```output
    Accuracy (test) for Linear SVC: 74.0%
                  precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

## Classificatore K-Neighbors

K-Neighbors fa parte della famiglia di metodi di ML "neighbors", utilizzabili sia per l'apprendimento supervisionato sia per quello non supervisionato. Con questo metodo viene creato un numero predefinito di punti e i dati vengono raccolti attorno a questi punti, così da poter prevedere etichette generalizzate per i dati.

### Esercizio - applicare il classificatore K-Neighbors

Il classificatore precedente era valido e funzionava bene con i dati, ma forse possiamo ottenere una precisione migliore. Prova un classificatore K-Neighbors.

1. Aggiungi una riga all'array dei classificatori (aggiungi una virgola dopo l'elemento Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Il risultato è leggermente peggiore:

    ```output
    Accuracy (test) for KNN classifier: 66.0%
                  precision    recall  f1-score   support
    
         chinese       0.57      0.69      0.63       133
          indian       0.86      0.82      0.84       179
        japanese       0.41      0.73      0.53        96
          korean       0.86      0.53      0.66       240
            thai       0.56      0.56      0.56        87
    
        accuracy                           0.66       735
       macro avg       0.65      0.67      0.64       735
    weighted avg       0.72      0.66      0.67       735
    ```

    ✅ Scopri di più su [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Classificatore a vettori di supporto

I classificatori a vettori di supporto fanno parte della famiglia delle [macchine a vettori di supporto](https://wikipedia.org/wiki/Support-vector_machine) di metodi di ML usati per attività di classificazione e regressione. Le SVM "mappano gli esempi di addestramento in punti nello spazio" per massimizzare la distanza tra due categorie. I dati successivi vengono mappati in questo spazio, così da poterne prevedere la categoria.

### Esercizio - applicare un classificatore a vettori di supporto

Proviamo a ottenere una precisione leggermente migliore con un classificatore a vettori di supporto.

1. Aggiungi una virgola dopo l'elemento K-Neighbors, quindi aggiungi questa riga:

    ```python
    'SVC': SVC(),
    ```

    Il risultato è piuttosto buono!

    ```output
    Accuracy (test) for SVC: 77.4%
                  precision    recall  f1-score   support
    
         chinese       0.68      0.71      0.69       133
          indian       0.91      0.93      0.92       179
        japanese       0.61      0.70      0.65        96
          korean       0.85      0.75      0.80       240
            thai       0.67      0.69      0.68        87
    
        accuracy                           0.77       735
       macro avg       0.74      0.76      0.75       735
    weighted avg       0.78      0.77      0.78       735
    ```

    ✅ Scopri di più su [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Classificatori Ensemble

Seguiamo il percorso fino in fondo, anche se il test precedente è andato piuttosto bene. Proviamo alcuni 'classificatori Ensemble', nello specifico Random Forest e AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

I risultati ci permettono di confrontare Random Forest e AdaBoost sugli stessi dati di test originali:

```output
Accuracy (test) for RFST: 77.3%
              precision    recall  f1-score   support

     chinese       0.69      0.65      0.67       133
      indian       0.91      0.93      0.92       179
    japanese       0.61      0.68      0.64        96
      korean       0.81      0.79      0.80       240
        thai       0.70      0.70      0.70        87

    accuracy                           0.77       735
   macro avg       0.74      0.75      0.75       735
weighted avg       0.77      0.77      0.77       735

Accuracy (test) for ADA: 70.7%
              precision    recall  f1-score   support

     chinese       0.61      0.42      0.50       133
      indian       0.92      0.88      0.90       179
    japanese       0.52      0.60      0.56        96
      korean       0.73      0.79      0.76       240
        thai       0.59      0.68      0.63        87

    accuracy                           0.71       735
   macro avg       0.67      0.67      0.67       735
weighted avg       0.71      0.71      0.70       735
```

✅ Scopri di più su [Classificatori Ensemble](https://scikit-learn.org/stable/modules/ensemble.html)

Questo metodo di Machine Learning "combina le previsioni di diversi stimatori di base" per migliorare la qualità del modello. Nel nostro esempio, abbiamo usato Random Trees e AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), un metodo di media, crea una 'foresta' di 'alberi decisionali' che incorpora casualità per evitare l'overfitting. Il parametro n_estimators n_estimators è impostato sul numero di alberi.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) adatta un classificatore a un set di dati, quindi ne adatta copie allo stesso set di dati. Si concentra sui pesi degli elementi classificati in modo errato e regola l'adattamento per il classificatore successivo, in modo da correggere gli errori.

---

## 🚀Sfida

Ognuna di queste tecniche ha numerosi parametri che puoi modificare. Cerca i valori predefiniti di ciascun parametro e rifletti su come la loro modifica influirebbe sulla qualità del modello.

## [Quiz post-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Ripasso e studio autonomo

In queste lezioni c'è molto gergo tecnico, quindi prenditi un minuto per ripassare [questo elenco](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) di termini utili!

## Compito 

[Modifica dei parametri](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->