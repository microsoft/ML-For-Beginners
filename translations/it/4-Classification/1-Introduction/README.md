# Introduzione alla classificazione

In queste quattro lezioni esplorerai un tema fondamentale del machine learning classico: _la classificazione_. Vedremo come usare vari algoritmi di classificazione con un dataset dedicato alle brillanti cucine dell'Asia e dell'India. Speriamo che tu abbia fame!

![solo un pizzico!](../../../../translated_images/it/pinch.1b035ec9ba7e0d40.webp)

> Celebra le cucine panasiatiche in queste lezioni! Immagine di [Jen Looper](https://twitter.com/jenlooper)

La classificazione è una forma di [apprendimento supervisionato](https://wikipedia.org/wiki/Supervised_learning) che ha molto in comune con le tecniche di regressione. Se il machine learning consiste nel prevedere valori o nomi per elementi usando dataset, la classificazione si suddivide generalmente in due gruppi: _classificazione binaria_ e _classificazione multiclasse_.

[![Introduzione alla classificazione](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Fai clic sull'immagine qui sopra per un video: John Guttag del MIT presenta la classificazione

Ricorda:

- **La regressione lineare** ti ha aiutato a prevedere le relazioni tra le variabili e a fare previsioni accurate su dove si sarebbe collocato un nuovo punto dati rispetto a quella retta. Quindi, potevi prevedere _quale sarebbe stato il prezzo di una zucca a settembre rispetto a dicembre_, per esempio.
- **La regressione logistica** ti ha aiutato a individuare «categorie binarie»: a questo prezzo, _questa zucca è arancione oppure no_?

La classificazione usa vari algoritmi per determinare in altri modi l'etichetta o la classe di un punto dati. Lavoriamo con questi dati sulle cucine per scoprire se, osservando un gruppo di ingredienti, possiamo determinare la cucina di origine.

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Questa lezione è disponibile in R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Introduzione

La classificazione è una delle attività fondamentali di chi fa ricerca nel machine learning e di chi lavora nella scienza dei dati. Dalla classificazione di base di un valore binario («questa email è spam oppure no?»), alla complessa classificazione e segmentazione di immagini tramite la visione artificiale, è sempre utile poter suddividere i dati in classi e porre loro delle domande.

Per descrivere il processo in modo più scientifico, il metodo di classificazione crea un modello predittivo che consente di mappare la relazione tra le variabili di input e quelle di output.

![classificazione binaria e multiclasse](../../../../translated_images/it/binary-multiclass.b56d0c86c81105a6.webp)

> Problemi di classificazione binaria e multiclasse da affrontare con gli algoritmi di classificazione. Infografica di [Jen Looper](https://twitter.com/jenlooper)

Prima di iniziare a ripulire i dati, visualizzarli e prepararli per le nostre attività di ML, scopriamo alcuni dei vari modi in cui il machine learning può essere usato per classificare i dati.

Derivata dalla [statistica](https://wikipedia.org/wiki/Statistical_classification), la classificazione con il machine learning classico utilizza caratteristiche, come `smoker`, `weight`, e `age` per determinare la _probabilità di sviluppare la malattia X_. Come tecnica di apprendimento supervisionato, simile agli esercizi di regressione svolti in precedenza, i dati sono etichettati e gli algoritmi di ML usano queste etichette per classificare e prevedere le classi (o «caratteristiche») di un dataset e assegnarle a un gruppo o a un risultato.

✅ Immagina per un momento un dataset sulle cucine. A quali domande potrebbe rispondere un modello multiclasse? E un modello binario? E se volessi determinare se una cucina ha probabilità di usare il fieno greco? E se volessi capire se, avendo in regalo una borsa della spesa piena di anice stellato, carciofi, cavolfiore e rafano, riusciresti a preparare un piatto tipico indiano?

[![Cestini misteriosi pazzeschi](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Fai clic sull'immagine qui sopra per un video. L'intero presupposto del programma «Chopped» è il «cestino misterioso», in cui gli chef devono preparare un piatto con una selezione casuale di ingredienti. Di certo un modello di ML sarebbe stato d'aiuto!

## Ciao, «classificatore»

La domanda che vogliamo porci su questo dataset di cucine è in realtà una domanda **multiclasse**, dato che abbiamo diverse cucine nazionali tra cui scegliere. Dato un insieme di ingredienti, a quale di queste numerose classi apparterranno i dati?

Scikit-learn offre vari algoritmi per classificare i dati, a seconda del tipo di problema che vuoi risolvere. Nelle prossime due lezioni imparerai a conoscere alcuni di questi algoritmi.

## Esercizio: pulire e bilanciare i dati

Il primo compito, prima di iniziare questo progetto, è ripulire i dati ed esplorare come **bilanciarli** . Inizia dal file vuoto _notebook.ipynb_ nella cartella principale.

La prima cosa da installare è [imblearn](https://imbalanced-learn.org/stable/). È un pacchetto di Scikit-learn che ti permetterà di bilanciare meglio i dati (imparerai di più su questa attività tra poco).

1. Per installare `imblearn`, esegui `pip install`, in questo modo:

    ```python
    pip install imblearn
    ```

1. Importa i pacchetti necessari per importare e visualizzare i dati; importa anche `SMOTE` da `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Ora è tutto pronto per leggere e importare i dati.

1. Il prossimo compito sarà importare i dati:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Usando `read_csv()` leggerai il contenuto del file csv _cusines.csv_ e lo inserirai nella variabile `df`.

1. Controlla la forma dei dati:

    ```python
    df.head()
    ```

   Le prime cinque righe sono così:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Ottieni informazioni su questi dati chiamando `info()`:

    ```python
    df.info()
    ```

    Il tuo output sarà simile a questo:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Esercizio: conoscere le cucine

Ora il lavoro inizia a farsi più interessante. Scopriamo la distribuzione dei dati per ogni cucina 

1. Traccia i dati in un grafico a barre chiamando `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![distribuzione dei dati sulle cucine](../../../../translated_images/it/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Scopri quanti dati sono disponibili per ogni cucina e stampali:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    l'output sarà simile a questo:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Scoprire gli ingredienti

Ora puoi approfondire i dati e scoprire quali sono gli ingredienti tipici di ogni cucina. Dovresti eliminare i dati ricorrenti che creano confusione tra le cucine; vediamo quindi come fare.

1. Crea una funzione `create_ingredient()` in Python per creare un dataframe degli ingredienti. Questa funzione inizierà eliminando una colonna poco utile e ordinerà gli ingredienti in base al conteggio:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Ora puoi usare questa funzione per farti un'idea dei dieci ingredienti più popolari per ogni cucina.

1. Chiama `create_ingredient()` e crea un grafico chiamando `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![tailandese](../../../../translated_images/it/thai.0269dbab2e78bd38.webp)

1. Fai lo stesso per i dati giapponesi:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![giapponese](../../../../translated_images/it/japanese.30260486f2a05c46.webp)

1. Ora passiamo agli ingredienti cinesi:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![cinese](../../../../translated_images/it/chinese.e62cafa5309f111a.webp)

1. Traccia gli ingredienti indiani:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indiano](../../../../translated_images/it/indian.2c4292002af1a1f9.webp)

1. Infine, traccia gli ingredienti coreani:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![coreano](../../../../translated_images/it/korean.4a4f0274f3d9805a.webp)

1. Ora elimina gli ingredienti più comuni che creano confusione tra cucine diverse, chiamando `drop()`: 

   A tutti piacciono riso, aglio e zenzero!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Bilancia il dataset

Ora che hai ripulito i dati, usa [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) - «Synthetic Minority Over-sampling Technique» (tecnica di sovracampionamento sintetico delle classi minoritarie) - per bilanciarli.

Questa è solo una dimostrazione: salveremo i dati originali ripuliti, non questi campioni sintetici. Nelle prossime lezioni, suddividi prima i dati e applica SMOTE solo al set di addestramento. Ricampionare prima della suddivisione causa una perdita di informazioni tra i campioni di addestramento e di test e può gonfiare i punteggi di valutazione. Il set di test dovrebbe contenere solo campioni originali, con la distribuzione naturale delle classi. Per la convalida incrociata, usa una `imblearn` pipeline, in modo che SMOTE venga eseguito solo all'interno di ciascun fold di addestramento.

1. Chiama `fit_resample()`, questa strategia genera nuovi campioni mediante interpolazione.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Bilanciando i dati, otterrai risultati migliori nella classificazione. Pensa a una classificazione binaria. Se la maggior parte dei dati appartiene a una classe, un modello di ML tenderà a prevedere quella classe più spesso, semplicemente perché ci sono più dati per essa. Il bilanciamento dei dati corregge eventuali distorsioni e aiuta a ridurre questo squilibrio. 

1. Ora puoi controllare il numero di etichette per ingrediente:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    L'output sarà simile a questo:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    I dati sono puliti e ben bilanciati, oltre che molto appetitosi! 

1. L'ultimo passaggio consiste nel combinare le etichette originali e le caratteristiche ripulite, conservando i dati non bilanciati per le lezioni future:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Puoi dare un'altra occhiata ai dati usando `cleaned_df.head()` e `cleaned_df.info()`. Salva una copia di questi dati da usare nelle lezioni future:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Questo nuovo CSV si trova ora nella cartella principale dei dati.

---

## 🚀Sfida

Questo programma didattico contiene diversi dataset interessanti. Esplora le `data` cartelle e verifica se contengono dataset adatti alla classificazione binaria o multiclasse. Quali domande porresti a proposito di questi dataset?

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Ripasso e studio autonomo

Esplora l'API di SMOTE. Per quali casi d'uso è più indicata? Quali problemi risolve?

## Compito 

[Esplora i metodi di classificazione](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->