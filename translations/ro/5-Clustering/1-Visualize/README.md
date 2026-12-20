# Introducere în clusterizare

Clusterizarea este un tip de [învățare nesupravegheată](https://wikipedia.org/wiki/Unsupervised_learning) care presupune că un set de date nu este etichetat sau că intrările sale nu sunt asociate cu rezultate prestabilite. Folosește diverși algoritmi pentru a parcurge datele neetichetate și a le grupa în funcție de tiparele pe care le identifică în date. 

[![No One Like You de PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Dați clic pe imaginea de mai sus pentru a viziona un videoclip. În timp ce studiați învățarea automată prin clusterizare, bucurați-vă de câteva melodii Nigerian Dance Hall — aceasta este o piesă foarte apreciată din 2014, interpretată de PSquare.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Introducere

[Clusterizarea](https://doi.org/10.1007/978-0-387-30164-8_124) este foarte utilă pentru explorarea datelor. Să vedem dacă ne poate ajuta să descoperim tendințe și tipare în modul în care publicul nigerian consumă muzică.

✅ Luați-vă un minut să vă gândiți la utilizările clusterizării. În viața reală, gruparea are loc ori de câte ori aveți un morman de rufe și trebuie să sortați hainele membrilor familiei 🧦👕👖🩲. În știința datelor, clusterizarea are loc atunci când încercați să analizați preferințele unui utilizator sau să determinați caracteristicile unui set de date neetichetat. Într-un fel, clusterizarea ajută la organizarea haosului, asemenea unui sertar cu șosete.

[![Introducere în ML](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Dați clic pe imaginea de mai sus pentru un videoclip: John Guttag de la MIT prezintă clusterizarea

Într-un cadru profesional, clusterizarea poate fi folosită pentru a determina lucruri precum segmentarea pieței, de exemplu ce grupe de vârstă cumpără anumite produse. O altă utilizare ar fi detectarea anomaliilor, poate pentru a detecta fraude într-un set de date cu tranzacții cu cardul de credit. Sau ați putea folosi clusterizarea pentru a identifica tumori într-un lot de imagini medicale. 

✅ Gândiți-vă un minut la situațiile în care ați putea întâlni clusterizarea „în lumea reală”, într-un context bancar, de comerț electronic sau de afaceri.

> 🎓 Interesant este că analiza clusterelor își are originea în domeniile antropologiei și psihologiei, în anii 1930. Vă puteți imagina cum ar fi putut fi folosită?

Alternativ, ați putea s-o folosiți pentru a grupa rezultatele căutării — de exemplu, după linkuri către magazine, imagini sau recenzii. Clusterizarea este utilă când aveți un set mare de date pe care doriți să-l reduceți și asupra căruia doriți să efectuați o analiză mai detaliată; astfel, tehnica poate fi folosită pentru a înțelege datele înainte de construirea altor modele.

✅ După ce datele sunt organizate în clustere, le atribuiți un ID de cluster, iar această tehnică poate fi utilă pentru păstrarea confidențialității unui set de date; puteți face referire la un punct de date prin ID-ul clusterului său, în loc să folosiți date de identificare mai revelatoare. Vă puteți gândi la alte motive pentru care ați face referire la un ID de cluster, în locul altor elemente ale clusterului, pentru a-l identifica?

Aprofundați-vă înțelegerea tehnicilor de clusterizare în acest [modul de învățare](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Noțiuni introductive despre clusterizare

[Scikit-learn oferă o gamă largă](https://scikit-learn.org/stable/modules/clustering.html) de metode pentru efectuarea clusterizării. Tipul pe care îl alegeți depinde de cazul dumneavoastră de utilizare. Potrivit documentației, fiecare metodă are diverse avantaje. Iată un tabel simplificat cu metodele acceptate de Scikit-learn și cazurile de utilizare potrivite pentru acestea:

| Numele metodei                  | Caz de utilizare                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | de uz general, inductiv                                             |
| Propagarea afinității         | multe clustere neuniforme, inductiv                                       |
| Mean-shift                   | multe clustere neuniforme, inductiv                                       |
| Clusterizare spectrală          | puține clustere uniforme, transductiv                                       |
| Clusterizare ierarhică Ward | multe clustere cu constrângeri, transductiv                               |
| Clusterizare aglomerativă     | multe clustere cu constrângeri, distanțe non-euclidiene, transductiv               |
| DBSCAN                       | geometrie non-plană, clustere neuniforme, transductiv                       |
| OPTICS                       | geometrie non-plană, clustere neuniforme cu densitate variabilă, transductiv |
| Amestecuri gaussiene            | geometrie plană, inductiv                                               |
| BIRCH                        | set mare de date cu valori aberante, inductiv                                 |

> 🎓 Modul în care creăm clustere are mult de-a face cu modul în care grupăm punctele de date. Să clarificăm câțiva termeni:
>
> 🎓 [„Transductiv” versus „inductiv”](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Inferența transductivă este dedusă din exemple de antrenare observate, care corespund unor exemple de testare specifice. Inferența inductivă este dedusă din exemple de antrenare, din care rezultă reguli generale, aplicate abia apoi exemplelor de testare. 
> 
> Un exemplu: Imaginați-vă că aveți un set de date etichetat doar parțial. Unele elemente sunt „discuri de vinil”, altele „CD-uri”, iar unele nu au etichetă. Treaba dumneavoastră este să atribuiți etichete elementelor neetichetate. Dacă alegeți o abordare inductivă, veți antrena un model care să caute „discuri de vinil” și „CD-uri”, apoi veți aplica aceste etichete datelor neetichetate. Această abordare va avea dificultăți în clasificarea elementelor care sunt, de fapt, „casete”. Pe de altă parte, o abordare transductivă gestionează mai eficient aceste date necunoscute, deoarece grupează elementele similare și apoi atribuie o etichetă grupului. În acest caz, clusterele ar putea reprezenta „obiecte muzicale rotunde” și „obiecte muzicale pătrate”. 
> 
> 🎓 [Geometrie „non-plană” versus „plană”](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Derivați din terminologia matematică, termenii geometrie non-plană și geometrie plană se referă la măsurarea distanțelor dintre puncte folosind metode „plane” ([euclidiene](https://wikipedia.org/wiki/Euclidean_geometry)) sau „non-plane” (neeuclidiene) geometrice. 
>
>„Plană” se referă aici la geometria euclidiană (ale cărei noțiuni sunt predate ca geometrie „plană”), iar non-plană se referă la geometria neeuclidiană. Ce legătură are geometria cu învățarea automată? Ei bine, fiind două domenii cu rădăcini în matematică, trebuie să existe o modalitate comună de a măsura distanțele dintre punctele din clustere, iar aceasta poate fi plană sau non-plană, în funcție de natura datelor. [Distanțele euclidiene](https://wikipedia.org/wiki/Euclidean_distance) se măsoară ca lungimea unui segment de dreaptă dintre două puncte. [Distanțele neeuclidiene](https://wikipedia.org/wiki/Non-Euclidean_geometry) se măsoară de-a lungul unei curbe. Dacă datele dumneavoastră, reprezentate vizual, par să nu se afle pe un plan, poate fi necesar să folosiți un algoritm specializat pentru a le gestiona.
>
![Infografic despre geometria plană și non-plană](../../../../translated_images/ro/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografic realizat de [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [„Distanțe”](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Clusterele sunt definite de matricea distanțelor lor, de exemplu distanțele dintre puncte. Această distanță poate fi măsurată în câteva moduri. Clusterele euclidiene sunt definite de media valorilor punctelor și conțin un „centroid” sau un punct central. Prin urmare, distanțele sunt măsurate față de acel centroid. Distanțele neeuclidiene se referă la „clustroizi”, punctele cele mai apropiate de celelalte puncte. Clustroizii pot fi definiți, la rândul lor, în diverse moduri.
> 
> 🎓 [„Cu constrângeri”](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Clusterizarea cu constrângeri](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) introduce în această metodă nesupravegheată învățarea „semi-supervizată”. Relațiile dintre puncte sunt marcate drept „nu pot fi conectate” sau „trebuie conectate”, astfel încât setului de date i se impun anumite reguli.
>
>Un exemplu: Dacă un algoritm este lăsat să analizeze un lot de date neetichetate sau etichetate parțial, clusterele pe care le produce pot fi de slabă calitate. În exemplul de mai sus, clusterele ar putea grupa „obiecte muzicale rotunde”, „obiecte muzicale pătrate”, „obiecte triunghiulare” și „fursecuri”. Dacă i se impun anumite constrângeri sau reguli de urmat („obiectul trebuie să fie fabricat din plastic”, „obiectul trebuie să poată produce muzică”) acest lucru poate ajuta la „constrângerea” algoritmului, astfel încât să facă alegeri mai bune.
> 
> 🎓 „Densitate”
> 
> Datele „zgomotoase” sunt considerate „dense”. La examinare, distanțele dintre punctele fiecărui cluster se pot dovedi mai mult sau mai puțin dense, adică „aglomerate”, așa că aceste date trebuie analizate cu metoda de clusterizare potrivită. [Acest articol](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) demonstrează diferența dintre utilizarea clusterizării K-Means și a algoritmilor HDBSCAN pentru explorarea unui set de date zgomotos, cu densități neuniforme ale clusterelor.

## Algoritmi de clusterizare

Există peste 100 de algoritmi de clusterizare, iar utilizarea lor depinde de natura datelor disponibile. Să discutăm despre câțiva dintre cei mai importanți:

- **Clusterizare ierarhică**. Dacă un obiect este clasificat în funcție de proximitatea față de un obiect din apropiere, și nu față de unul mai îndepărtat, clusterele se formează pe baza distanței dintre membrii lor și celelalte obiecte. Clusterizarea aglomerativă din Scikit-learn este ierarhică.

   ![Infografic despre clusterizarea ierarhică](../../../../translated_images/ro/hierarchical.bf59403aa43c8c47.webp)
   > Infografic realizat de [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Clusterizare centroidală**. Acest algoritm popular presupune alegerea lui „k”, adică a numărului de clustere care trebuie formate; apoi, algoritmul determină punctul central al unui cluster și grupează datele în jurul acelui punct. [Clusterizarea K-means](https://wikipedia.org/wiki/K-means_clustering) este o variantă populară de clusterizare centroidală. Centrul este determinat de media cea mai apropiată, de unde și numele. Distanța pătratică față de cluster este minimizată.

   ![Infografic despre clusterizarea centroidală](../../../../translated_images/ro/centroid.097fde836cf6c918.webp)
   > Infografic realizat de [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Clusterizare bazată pe distribuție**. Bazată pe modelarea statistică, clusterizarea bazată pe distribuție se concentrează pe determinarea probabilității ca un punct de date să aparțină unui cluster și îl atribuie în consecință. Metodele cu amestecuri gaussiene fac parte din acest tip.

- **Clusterizare bazată pe densitate**. Punctele de date sunt atribuite clusterelor în funcție de densitatea lor sau de gruparea lor în jurul altor puncte. Punctele de date aflate departe de grup sunt considerate valori aberante sau zgomot. DBSCAN, Mean-shift și OPTICS fac parte din acest tip de clusterizare.

- **Clusterizare bazată pe grilă**. Pentru seturile de date multidimensionale, se creează o grilă, iar datele sunt împărțite între celulele grilei, formând astfel clustere.

## Exercițiu — grupați-vă datele

Clusterizarea este o tehnică ce beneficiază mult de o vizualizare adecvată, așa că haideți să începem prin a vizualiza datele noastre muzicale. Acest exercițiu ne va ajuta să decidem care dintre metodele de clusterizare este cea mai potrivită pentru natura acestor date.

1. Deschideți fișierul [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) din acest dosar.

1. Importați pachetul `Seaborn` pentru o vizualizare eficientă a datelor.

    ```python
    !pip install seaborn
    ```

1. Adăugați datele despre melodii din fișierul [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Încărcați un dataframe cu câteva date despre melodii. Pregătiți-vă să explorați aceste date importând bibliotecile și afișând datele:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Verificați primele câteva rânduri de date:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Obțineți câteva informații despre dataframe apelând `info()`:

    ```python
    df.info()
    ```

   Rezultatul arată astfel:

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

1. Verificați din nou dacă există valori nule, apelând `isnull()` și verificând dacă suma este 0:

    ```python
    df.isnull().sum()
    ```

    Arată bine:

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

1. Descrieți datele:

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

> 🤔 Dacă lucrăm cu clustering, o metodă nesupravegheată care nu necesită date etichetate, de ce afișăm aceste date cu etichete? În etapa de explorare a datelor, acestea sunt utile, dar nu sunt necesare pentru ca algoritmii de clustering să funcționeze. La fel de bine, ai putea elimina antetele coloanelor și să te referi la date după numărul coloanei. 

Analizați valorile generale ale datelor. Rețineți că popularitatea poate fi „0”, ceea ce indică melodii care nu au niciun clasament. Le vom elimina în curând.

1. Folosiți o diagramă cu bare pentru a afla care sunt cele mai populare genuri:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![cele mai populare](../../../../translated_images/ro/popular.9c48d84b3386705f.webp)

✅ Dacă doriți să vedeți mai multe valori de top, schimbați valoarea pentru `[:5]` într-una mai mare sau eliminați-o pentru a le vedea pe toate.

Rețineți că, atunci când genul de top este descris ca „Missing”, înseamnă că Spotify nu l-a clasificat, așa că hai să-l eliminăm.

1. Eliminați datele lipsă filtrându-le

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Acum verificați din nou genurile:

    ![most popular](../../../../translated_images/ro/all-genres.1d56ef06cefbfcd6.webp)

1. Primele trei genuri domină de departe acest set de date. Să ne concentrăm asupra genurilor `afro dancehall`, `afropop`și `nigerian pop`și, în plus, să filtrăm setul de date pentru a elimina orice valoare cu popularitatea 0 (ceea ce înseamnă că nu a fost clasificată în funcție de popularitate în setul de date și poate fi considerată zgomot în scopurile noastre):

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

1. Faceți un test rapid pentru a vedea dacă datele sunt corelate într-un mod deosebit de puternic:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![corelații](../../../../translated_images/ro/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Există o convergență în acest set de date în ceea ce privește popularitatea percepută și dansabilitatea unei melodii? Un FacetGrid arată că există cercuri concentrice aliniate indiferent de gen. Oare preferințele nigeriene converg către un anumit nivel de dansabilitate pentru acest gen?  

✅ Încercați alte puncte de date (energy, loudness, speechiness) și alte genuri muzicale sau mai multe genuri. Ce puteți descoperi? Aruncați o privire asupra `df.describe()` tabelului pentru a vedea distribuția generală a punctelor de date.

### Exercițiu - distribuția datelor

Sunt aceste trei genuri semnificativ diferite în ceea ce privește percepția dansabilității lor, în funcție de popularitate?

1. Examinați distribuția popularității și a dansabilității pentru datele celor mai importante trei genuri, de-a lungul unor axe x și y.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Puteți observa cercuri concentrice în jurul unui punct general de convergență, care arată distribuția punctelor.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/ro/distribution.9be11df42356ca95.webp)

1. Creați o diagramă de dispersie:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    O diagramă de dispersie cu aceleași axe arată un tipar de convergență similar

    ![Facetgrid](../../../../translated_images/ro/facetgrid.9b2e65ce707eba1f.webp)

În general, pentru clustering, puteți folosi diagrame de dispersie pentru a afișa grupuri de date, așadar stăpânirea acestui tip de vizualizare este foarte utilă. În următoarea lecție, vom folosi aceste date filtrate și clusteringul k-means pentru a descoperi grupuri care par să se suprapună în moduri interesante.

---

## 🚀 Provocare

În pregătirea pentru următoarea lecție, creați o diagramă despre diferiții algoritmi de clustering pe care i-ați putea descoperi și utiliza într-un mediu de producție. Ce fel de probleme încearcă să rezolve clusteringul?

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Recapitulare și studiu individual

Înainte de a aplica algoritmi de clustering, după cum am învățat, este o idee bună să înțelegeți natura setului de date. Citiți mai multe despre acest subiect [aici](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Acest articol util](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) vă prezintă diferitele moduri în care se comportă diverși algoritmi de clustering, în funcție de formele diferite ale datelor.

## Temă

[Cercetați alte vizualizări pentru clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->