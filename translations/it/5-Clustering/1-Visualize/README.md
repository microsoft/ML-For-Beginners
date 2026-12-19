# Introduzione al clustering

Il clustering è un tipo di [apprendimento non supervisionato](https://wikipedia.org/wiki/Unsupervised_learning) che presuppone che un set di dati non sia etichettato o che i suoi input non siano associati a output predefiniti. Utilizza vari algoritmi per esaminare dati non etichettati e creare raggruppamenti in base agli schemi individuati nei dati. 

[![No One Like You di PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Fai clic sull’immagine qui sopra per guardare un video. Mentre studi il machine learning con il clustering, goditi alcuni brani Nigerian Dance Hall: questa canzone dei PSquare, molto apprezzata, è del 2014.

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Introduzione

[Il clustering](https://doi.org/10.1007/978-0-387-30164-8_124) è molto utile per esplorare i dati. Vediamo se può aiutare a individuare tendenze e schemi nel modo in cui il pubblico nigeriano ascolta la musica.

✅ Dedica un minuto a riflettere sugli usi del clustering. Nella vita reale, il clustering si verifica ogni volta che hai un mucchio di bucato e devi separare i vestiti dei tuoi familiari 🧦👕👖🩲. Nella data science, si ricorre al clustering per analizzare le preferenze di un utente o determinare le caratteristiche di un set di dati privo di etichette. In un certo senso, il clustering aiuta a dare un senso al caos, come nel cassetto dei calzini.

[![Introduzione al ML](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Fai clic sull’immagine qui sopra per guardare un video: John Guttag del MIT introduce il clustering

In ambito professionale, il clustering può essere usato per determinare aspetti come la segmentazione del mercato, ad esempio per capire quali articoli acquistano le persone di diverse fasce d’età. Un altro uso è il rilevamento delle anomalie, magari per individuare frodi in un set di dati contenente transazioni con carta di credito. Oppure potresti usare il clustering per individuare tumori in una serie di scansioni mediche. 

✅ Dedica un minuto a pensare a quando potresti aver incontrato il clustering «nella vita reale», in ambito bancario, nell’e-commerce o nel mondo degli affari.

> 🎓 È interessante notare che l’analisi dei cluster ha avuto origine nei campi dell’antropologia e della psicologia negli anni Trenta. Riesci a immaginare come potrebbe essere stata usata?

In alternativa, potresti usarlo per raggruppare i risultati di ricerca, ad esempio per link a negozi, immagini o recensioni. Il clustering è utile quando hai un grande set di dati che vuoi ridurre e su cui vuoi eseguire un’analisi più granulare; questa tecnica può quindi essere usata per conoscere i dati prima di costruire altri modelli.

✅ Una volta organizzati i dati in cluster, assegni loro un ID di cluster. Questa tecnica può essere utile per tutelare la privacy di un set di dati: puoi fare riferimento a un punto dati tramite il suo ID di cluster, anziché tramite dati identificativi più rivelatori. Ti vengono in mente altri motivi per cui potresti usare un ID di cluster, invece di altri elementi del cluster, per identificarlo?

Approfondisci la tua conoscenza delle tecniche di clustering in questo [modulo didattico](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Introduzione al clustering

[Scikit-learn offre un’ampia gamma](https://scikit-learn.org/stable/modules/clustering.html) di metodi per eseguire il clustering. Il tipo da scegliere dipende dal tuo caso d’uso. Secondo la documentazione, ogni metodo presenta vari vantaggi. Ecco una tabella semplificata dei metodi supportati da Scikit-learn e dei relativi casi d’uso:

| Nome del metodo                  | Caso d’uso                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | generico, induttivo                                             |
| Propagazione dell’affinità         | molti cluster non uniformi, induttivo                                       |
| Mean-shift                   | molti cluster non uniformi, induttivo                                       |
| Clustering spettrale          | pochi cluster uniformi, trasduttivo                                       |
| Clustering gerarchico di Ward | molti cluster vincolati, trasduttivo                               |
| Clustering agglomerativo     | molti cluster vincolati, distanze non euclidee, trasduttivo               |
| DBSCAN                       | geometria non piatta, cluster non uniformi, trasduttivo                       |
| OPTICS                       | geometria non piatta, cluster non uniformi con densità variabile, trasduttivo |
| Miscele gaussiane            | geometria piatta, induttivo                                               |
| BIRCH                        | grande set di dati con valori anomali, induttivo                                 |

> 🎓 Il modo in cui creiamo i cluster dipende molto da come raggruppiamo i punti dati. Esaminiamo alcuni termini:
>
> 🎓 [«Trasduttivo» e «induttivo»](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> L’inferenza trasduttiva deriva da casi di addestramento osservati che vengono associati a casi di test specifici. L’inferenza induttiva deriva da casi di addestramento che vengono usati per ricavare regole generali, poi applicate ai casi di test. 
> 
> Un esempio: immagina di avere un set di dati etichettato solo in parte. Alcuni elementi sono «dischi», altri «CD» e altri ancora sono vuoti. Il tuo compito è assegnare etichette agli elementi vuoti. Se scegli un approccio induttivo, addestreresti un modello a riconoscere «dischi» e «CD» e applicheresti queste etichette ai dati senza etichetta. Questo approccio farebbe fatica a classificare gli elementi che in realtà sono «musicassette». Un approccio trasduttivo, invece, gestisce questi dati sconosciuti in modo più efficace, perché raggruppa gli elementi simili e poi assegna un’etichetta al gruppo. In questo caso, i cluster potrebbero rappresentare «oggetti musicali rotondi» e «oggetti musicali quadrati». 
> 
> 🎓 [Geometria «non piatta» e «piatta»](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Derivata dalla terminologia matematica, la geometria non piatta e quella piatta si riferiscono al modo in cui si misurano le distanze tra punti, usando metodi «piatti» ([euclidei](https://wikipedia.org/wiki/Euclidean_geometry)) o «non piatti» (non euclidei) geometrici. 
>
>In questo contesto, «piatto» si riferisce alla geometria euclidea (alcune parti della quale si studiano come geometria «piana»), mentre «non piatto» si riferisce alla geometria non euclidea. Cosa c’entra la geometria con il machine learning? Ebbene, poiché entrambi i campi si basano sulla matematica, deve esistere un modo comune per misurare le distanze tra i punti nei cluster; questo può essere fatto in modo «piatto» o «non piatto», a seconda della natura dei dati. [Le distanze euclidee](https://wikipedia.org/wiki/Euclidean_distance) si misurano come la lunghezza del segmento che unisce due punti. [Le distanze non euclidee](https://wikipedia.org/wiki/Non-Euclidean_geometry) si misurano lungo una curva. Se, una volta visualizzati, i tuoi dati non sembrano trovarsi su un piano, potresti dover usare un algoritmo specializzato per gestirli.
>
![Infografica sulla geometria piatta e non piatta](../../../../translated_images/it/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografica di [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [«Distanze»](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> I cluster sono definiti dalla loro matrice delle distanze, ad esempio dalle distanze tra i punti. Questa distanza può essere misurata in diversi modi. I cluster euclidei sono definiti dalla media dei valori dei punti e contengono un «centroide», ovvero un punto centrale. Le distanze si misurano quindi rispetto a quel centroide. Le distanze non euclidee si riferiscono ai «clustroid», ossia ai punti più vicini agli altri punti. I clustroid, a loro volta, possono essere definiti in vari modi.
> 
> 🎓 [«Vincolati»](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Il clustering vincolato](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) introduce l’apprendimento «semi-supervisionato» in questo metodo non supervisionato. Le relazioni tra i punti sono indicate come «collegamento impossibile» o «collegamento obbligatorio», imponendo così alcune regole al set di dati.
>
>Un esempio: se si lascia libero un algoritmo di analizzare una serie di dati non etichettati o semi-etichettati, i cluster che produce potrebbero essere di scarsa qualità. Nell’esempio qui sopra, i cluster potrebbero raggruppare «oggetti musicali rotondi», «oggetti musicali quadrati», «oggetti triangolari» e «biscotti». Se gli si forniscono alcuni vincoli, o regole da seguire («l’oggetto deve essere di plastica», «l’oggetto deve poter produrre musica») questo può aiutare a «vincolare» l’algoritmo affinché faccia scelte migliori.
> 
> 🎓 «Densità»
> 
> I dati «rumorosi» sono considerati «densi». Esaminando le distanze tra i punti di ciascun cluster, si può scoprire che sono più o meno dense, ovvero «affollate»; questi dati devono quindi essere analizzati con il metodo di clustering appropriato. [Questo articolo](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) mostra la differenza tra l’uso del clustering K-Means e degli algoritmi HDBSCAN per esplorare un set di dati rumoroso con densità dei cluster disomogenea.

## Algoritmi di clustering

Esistono oltre 100 algoritmi di clustering e il loro utilizzo dipende dalla natura dei dati a disposizione. Esaminiamo alcuni dei principali:

- **Clustering gerarchico**. Se un oggetto viene classificato in base alla sua vicinanza a un oggetto vicino, anziché a uno più distante, i cluster si formano in base alla distanza tra i loro elementi e gli altri oggetti. Il clustering agglomerativo di Scikit-learn è gerarchico.

   ![Infografica sul clustering gerarchico](../../../../translated_images/it/hierarchical.bf59403aa43c8c47.webp)
   > Infografica di [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Clustering basato sui centroidi**. Questo popolare algoritmo richiede di scegliere «k», ovvero il numero di cluster da formare; l’algoritmo determina quindi il punto centrale di un cluster e raccoglie i dati intorno a quel punto. [Il clustering K-means](https://wikipedia.org/wiki/K-means_clustering) è una popolare variante del clustering basato sui centroidi. Il centro viene determinato dalla media più vicina, da cui il nome. La distanza quadratica dal cluster viene minimizzata.

   ![Infografica sul clustering basato sui centroidi](../../../../translated_images/it/centroid.097fde836cf6c918.webp)
   > Infografica di [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Clustering basato sulla distribuzione**. Basato su modelli statistici, il clustering basato sulla distribuzione determina la probabilità che un punto dati appartenga a un cluster e lo assegna di conseguenza. I metodi delle miscele gaussiane appartengono a questa categoria.

- **Clustering basato sulla densità**. I punti dati vengono assegnati ai cluster in base alla loro densità, ovvero al modo in cui si raggruppano. I punti dati lontani dal gruppo sono considerati valori anomali o rumore. DBSCAN, Mean-shift e OPTICS appartengono a questa categoria di clustering.

- **Clustering basato su griglia**. Per i set di dati multidimensionali, si crea una griglia e i dati vengono suddivisi tra le celle della griglia, formando così i cluster.

## Esercizio: raggruppa i tuoi dati

La tecnica del clustering trae grande beneficio da una visualizzazione adeguata; iniziamo quindi visualizzando i nostri dati musicali. Questo esercizio ci aiuterà a decidere quali metodi di clustering usare in modo più efficace, data la natura di questi dati.

1. Apri il file [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) in questa cartella.

1. Importa il `Seaborn` pacchetto per una buona visualizzazione dei dati.

    ```python
    !pip install seaborn
    ```

1. Aggiungi i dati dei brani da [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Carica in un dataframe alcuni dati sui brani. Preparati a esplorarli importando le librerie e visualizzando i dati:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Controlla le prime righe dei dati:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Ottieni alcune informazioni sul dataframe chiamando `info()`:

    ```python
    df.info()
    ```

   L'output è simile a questo:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 530 entries, 0 to 529
    Data columns (total 16 columns):
     #   Column            Non-Null Count  Dtype  
    ---  ------            --------------  -----  
     0   name              530 non-null    object 
     1   album             530 non-null    object 
     2   artist            530 non-null    object 
     3   artist_top_genre  530 non-null    object 
     4   release_date      530 non-null    int64  
     5   length            530 non-null    int64  
     6   popularity        530 non-null    int64  
     7   danceability      530 non-null    float64
     8   acousticness      530 non-null    float64
     9   energy            530 non-null    float64
     10  instrumentalness  530 non-null    float64
     11  liveness          530 non-null    float64
     12  loudness          530 non-null    float64
     13  speechiness       530 non-null    float64
     14  tempo             530 non-null    float64
     15  time_signature    530 non-null    int64  
    dtypes: float64(8), int64(4), object(4)
    memory usage: 66.4+ KB
    ```

1. Controlla di nuovo la presenza di valori nulli chiamando `isnull()` e verificando che la somma sia 0:

    ```python
    df.isnull().sum()
    ```

    Tutto a posto:

    ```output
    name                0
    album               0
    artist              0
    artist_top_genre    0
    release_date        0
    length              0
    popularity          0
    danceability        0
    acousticness        0
    energy              0
    instrumentalness    0
    liveness            0
    loudness            0
    speechiness         0
    tempo               0
    time_signature      0
    dtype: int64
    ```

1. Descrivi i dati:

    ```python
    df.describe()
    ```

    |       | release_date | length      | popularity | danceability | acousticness | energy   | instrumentalness | liveness | loudness  | speechiness | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | count | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | mean  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | std   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | min   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | max   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Se lavoriamo con il clustering, un metodo non supervisionato che non richiede dati etichettati, perché mostriamo questi dati con le etichette? Sono utili nella fase di esplorazione dei dati, ma non sono indispensabili per il funzionamento degli algoritmi di clustering. Potresti anche rimuovere le intestazioni delle colonne e fare riferimento ai dati tramite il numero della colonna. 

Esamina i valori generali dei dati. Nota che popularity può essere '0', indicando brani senza una classificazione. Rimuoviamoli tra poco.

1. Usa un grafico a barre per scoprire i generi più popolari:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![più popolari](../../../../translated_images/it/popular.9c48d84b3386705f.webp)

✅ Se vuoi vedere altri valori principali, modifica top `[:5]` impostandolo su un valore più alto, oppure rimuovilo per visualizzarli tutti.

Nota: quando il genere principale è indicato come 'Missing', significa che Spotify non l'ha classificato. Rimuoviamolo quindi.

1. Elimina i dati mancanti filtrandoli

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Ora controlla di nuovo i generi:

    ![most popular](../../../../translated_images/it/all-genres.1d56ef06cefbfcd6.webp)

1. I primi tre generi dominano nettamente questo dataset. Concentriamoci su `afro dancehall`, `afropop`, e `nigerian pop`, inoltre filtra il dataset per rimuovere tutti i valori di popularity pari a 0 (cioè i brani che non sono stati classificati in base alla popolarità nel dataset e che, ai fini della nostra analisi, possono essere considerati rumore):

    ```python
    # value_counts() lists genres from most to least common; keep the names of the top three
    top_genres = df['artist_top_genre'].value_counts().index[:3]
    # Keep rows in one of those genres (isin) that also have a popularity above 0
    df = df[df['artist_top_genre'].isin(top_genres) & (df['popularity'] > 0)]
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

1. Fai una prova rapida per verificare se i dati presentano correlazioni particolarmente forti:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![correlazioni](../../../../translated_images/it/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

In questo dataset c'è una convergenza tra la popolarità percepita di un brano e la sua ballabilità? Un FacetGrid mostra cerchi concentrici allineati, indipendentemente dal genere. È possibile che i gusti nigeriani convergano verso un certo livello di ballabilità per questo genere?  

✅ Prova datapoint diversi (energy, loudness, speechiness) e altre caratteristiche, oppure generi musicali diversi. Cosa riesci a scoprire? Dai un'occhiata alla `df.describe()` tabella per vedere la distribuzione generale dei datapoint.

### Esercizio - distribuzione dei dati

Questi tre generi si differenziano significativamente nella percezione della loro ballabilità in base alla popolarità?

1. Esamina la distribuzione dei dati relativi a popolarità e ballabilità dei nostri tre generi principali, lungo gli assi x e y.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Puoi individuare cerchi concentrici attorno a un punto di convergenza generale, che mostrano la distribuzione dei punti.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/it/distribution.9be11df42356ca95.webp)

1. Crea un grafico a dispersione:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Un grafico a dispersione sugli stessi assi mostra un modello di convergenza simile

    ![Facetgrid](../../../../translated_images/it/facetgrid.9b2e65ce707eba1f.webp)

In generale, per il clustering puoi usare grafici a dispersione per visualizzare i cluster di dati; imparare a padroneggiare questo tipo di visualizzazione è quindi molto utile. Nella prossima lezione useremo questi dati filtrati e il clustering k-means per individuare gruppi di dati che sembrano sovrapporsi in modi interessanti.

---

## 🚀 Sfida

In preparazione alla prossima lezione, crea un grafico sui vari algoritmi di clustering che potresti individuare e usare in un ambiente di produzione. Quali tipi di problemi cerca di risolvere il clustering?

## [Quiz post-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Ripasso e studio autonomo

Prima di applicare gli algoritmi di clustering, come abbiamo imparato, è utile comprendere la natura del proprio dataset. Approfondisci questo argomento [qui](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Questo utile articolo](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) illustra i diversi modi in cui si comportano i vari algoritmi di clustering in base alle diverse forme dei dati.

## Compito

[Fai una ricerca su altre visualizzazioni per il clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->