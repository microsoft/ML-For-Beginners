# Introducere în grupare

Gruparea este un tip de [învățare nesupravegheată](https://wikipedia.org/wiki/Unsupervised_learning) care presupune că un set de date nu este etichetat sau că intrările sale nu sunt asociate cu rezultate prestabilite. Folosește diverși algoritmi pentru a parcurge datele neetichetate și a le grupa în funcție de tiparele pe care le identifică în date. 

[![No One Like You de PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Fă clic pe imaginea de mai sus pentru a viziona un videoclip. În timp ce studiezi învățarea automată prin grupare, bucură-te de câteva piese Nigerian Dance Hall — aceasta este o melodie foarte apreciată, lansată în 2014 de PSquare.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Introducere

[Gruparea](https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124) este foarte utilă pentru explorarea datelor. Să vedem dacă ne poate ajuta să descoperim tendințe și tipare în modul în care publicul nigerian consumă muzică.

✅ Gândește-te un minut la utilizările grupării. În viața de zi cu zi, gruparea are loc ori de câte ori ai un morman de rufe și trebuie să sortezi hainele membrilor familiei tale 🧦👕👖🩲. În știința datelor, gruparea este folosită când încerci să analizezi preferințele unui utilizator sau să determini caracteristicile unui set de date neetichetat. Într-un fel, gruparea ajută la înțelegerea haosului, la fel ca un sertar cu șosete.

[![Introducere în ML](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Fă clic pe imaginea de mai sus pentru a viziona un videoclip: John Guttag de la MIT prezintă gruparea

Într-un context profesional, gruparea poate fi folosită pentru a determina lucruri precum segmentarea pieței, de exemplu, ce grupe de vârstă cumpără anumite produse. O altă utilizare ar fi detectarea anomaliilor, poate pentru a identifica fraude într-un set de date cu tranzacții efectuate cu carduri de credit. Sau ai putea folosi gruparea pentru a identifica tumori într-un lot de scanări medicale. 

✅ Gândește-te un minut la situațiile în care ai întâlnit gruparea „în practică”, într-un context bancar, de comerț electronic sau de afaceri.

> 🎓 Este interesant că analiza grupurilor își are originea în domeniile antropologiei și psihologiei, în anii 1930. Îți poți imagina cum ar fi putut fi folosită?

Alternativ, ai putea să o folosești pentru a grupa rezultatele căutării — de exemplu, după linkuri către produse, imagini sau recenzii. Gruparea este utilă când ai un set mare de date pe care vrei să-l reduci și asupra căruia vrei să efectuezi o analiză mai granulară; prin urmare, tehnica poate fi folosită pentru a înțelege datele înainte de construirea altor modele.

✅ După ce datele sunt organizate în grupuri, le atribui un ID de grup. Această tehnică poate fi utilă pentru păstrarea confidențialității unui set de date: în loc să te referi la un punct de date prin informații de identificare mai revelatoare, te poți referi la el prin ID-ul grupului. Te poți gândi la alte motive pentru care ai folosi ID-ul unui grup, în locul altor elemente ale grupului, pentru a-l identifica?

Aprofundează-ți cunoștințele despre tehnicile de grupare în acest [modul de învățare](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Introducere în grupare

[Scikit-learn oferă o gamă largă](https://scikit-learn.org/stable/modules/clustering.html) de metode de grupare. Metoda pe care o alegi depinde de cazul tău de utilizare. Conform documentației, fiecare metodă are diverse avantaje. Iată un tabel simplificat cu metodele acceptate de Scikit-learn și cazurile de utilizare potrivite pentru acestea:

| Numele metodei                  | Caz de utilizare                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | uz general, inductiv                                             |
| Affinity propagation         | multe grupuri inegale, inductiv                                       |
| Mean-shift                   | multe grupuri inegale, inductiv                                       |
| Spectral clustering          | puține grupuri egale, transductiv                                       |
| Ward hierarchical clustering | multe grupuri cu constrângeri, transductiv                               |
| Agglomerative clustering     | multe grupuri cu constrângeri, distanțe neeuclidiene, transductiv               |
| DBSCAN                       | geometrie neplană, grupuri inegale, transductiv                       |
| OPTICS                       | geometrie neplană, grupuri inegale cu densitate variabilă, transductiv |
| Gaussian mixtures            | geometrie plană, inductiv                                               |
| BIRCH                        | set de date mare cu valori aberante, inductiv                                 |

> 🎓 Modul în care creăm grupuri are mult de-a face cu felul în care reunim punctele de date. Să clarificăm câțiva termeni:
>
> 🎓 [„Transductiv” vs. „inductiv”](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Inferența transductivă este dedusă din exemple de antrenare observate, care corespund unor exemple de test specifice. Inferența inductivă este dedusă din exemple de antrenare care conduc la reguli generale, aplicate abia apoi exemplelor de test. 
> 
> Un exemplu: imaginează-ți că ai un set de date etichetat doar parțial. Unele elemente sunt „discuri de vinil”, altele „CD-uri”, iar unele nu au etichetă. Trebuie să atribui etichete celor neetichetate. Dacă alegi o abordare inductivă, vei antrena un model să recunoască „discuri de vinil” și „CD-uri”, apoi vei aplica aceste etichete datelor neetichetate. Această abordare va avea dificultăți în clasificarea elementelor care sunt, de fapt, „casete”. În schimb, o abordare transductivă gestionează mai eficient aceste date necunoscute, deoarece grupează elementele similare și apoi atribuie o etichetă grupului. În acest caz, grupurile ar putea reprezenta „obiecte muzicale rotunde” și „obiecte muzicale pătrate”. 
> 
> 🎓 [Geometrie „neplană” vs. „plană”](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Derivați din terminologia matematică, termenii „geometrie neplană” și „geometrie plană” se referă la măsurarea distanțelor dintre puncte folosind fie metode ([euclidiene](https://wikipedia.org/wiki/Euclidean_geometry)) fie metode „neplane” (neeuclidiene) de măsurare geometrică. 
>
>În acest context, „plană” se referă la geometria euclidiană (ale cărei noțiuni sunt predate ca geometrie „plană”), iar „neplană” se referă la geometria neeuclidiană. Ce legătură are geometria cu învățarea automată? Ei bine, fiind două domenii înrădăcinate în matematică, trebuie să existe o modalitate comună de a măsura distanțele dintre punctele din grupuri, iar aceasta poate fi „plană” sau „neplană”, în funcție de natura datelor. [Distanțele euclidiene](https://wikipedia.org/wiki/Euclidean_distance) se măsoară ca lungimea unui segment de dreaptă dintre două puncte. [Distanțele neeuclidiene](https://wikipedia.org/wiki/Non-Euclidean_geometry) se măsoară de-a lungul unei curbe. Dacă datele tale, odată reprezentate vizual, par să nu se afle pe un plan, este posibil să fie nevoie de un algoritm specializat pentru a le prelucra.
>
![Infografic despre geometria plană și neplană](../../../../translated_images/ro/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografic realizat de [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [„Distanțe”](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Grupurile sunt definite de matricea distanțelor, de exemplu, de distanțele dintre puncte. Această distanță poate fi măsurată în mai multe moduri. Grupurile euclidiene sunt definite prin media valorilor punctelor și conțin un „centroid” sau punct central. Prin urmare, distanțele sunt măsurate față de acel centroid. Distanțele neeuclidiene folosesc „clustroizi”, adică punctul cel mai apropiat de celelalte puncte. La rândul lor, clustroizii pot fi definiți în diverse moduri.
> 
> 🎓 [„Cu constrângeri”](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Gruparea cu constrângeri](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) introduce în această metodă nesupravegheată învățarea „semisupravegheată”. Relațiile dintre puncte sunt marcate ca „nu pot fi conectate” sau „trebuie conectate”, astfel încât anumite reguli să fie impuse setului de date.
>
>Un exemplu: dacă un algoritm este lăsat să analizeze un lot de date neetichetate sau etichetate parțial, grupurile pe care le produce pot fi de slabă calitate. În exemplul de mai sus, grupurile ar putea reuni „obiecte muzicale rotunde”, „obiecte muzicale pătrate”, „obiecte triunghiulare” și „fursecuri”. Dacă i se impun anumite constrângeri sau reguli de urmat („obiectul trebuie să fie din plastic”, „obiectul trebuie să poată produce muzică”) acest lucru poate ajuta la „constrângerea” algoritmului, astfel încât să facă alegeri mai bune.
> 
> 🎓 „Densitate”
> 
> Datele „zgomotoase” sunt considerate „dense”. La examinare, distanțele dintre punctele din fiecare grup se pot dovedi mai mult sau mai puțin dense, adică „aglomerate”; prin urmare, aceste date trebuie analizate cu o metodă de grupare adecvată. [Acest articol](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) prezintă diferența dintre utilizarea grupării K-Means și a algoritmilor HDBSCAN pentru explorarea unui set de date zgomotos, cu grupuri de densități inegale.

## Algoritmi de grupare

Există peste 100 de algoritmi de grupare, iar utilizarea lor depinde de natura datelor disponibile. Să discutăm câțiva dintre cei mai importanți:

- **Grupare ierarhică**. Dacă un obiect este clasificat în funcție de proximitatea față de un obiect apropiat, nu față de unul mai îndepărtat, grupurile se formează pe baza distanței dintre membrii lor și celelalte obiecte. Gruparea aglomerativă din Scikit-learn este ierarhică.

   ![Infografic despre gruparea ierarhică](../../../../translated_images/ro/hierarchical.bf59403aa43c8c47.webp)
   > Infografic realizat de [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Grupare pe baza centroidului**. Acest algoritm popular necesită alegerea lui „k”, adică a numărului de grupuri care vor fi formate; apoi, algoritmul determină punctul central al unui grup și reunește datele în jurul acelui punct. [Gruparea K-means](https://wikipedia.org/wiki/K-means_clustering) este o variantă populară de grupare pe baza centroidului. Centrul este determinat de media cea mai apropiată, de unde și numele. Distanța pătratică față de grup este minimizată.

   ![Infografic despre gruparea pe baza centroidului](../../../../translated_images/ro/centroid.097fde836cf6c918.webp)
   > Infografic realizat de [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Grupare bazată pe distribuție**. Bazată pe modelarea statistică, gruparea bazată pe distribuție se concentrează pe determinarea probabilității ca un punct de date să aparțină unui grup și pe atribuirea acestuia în consecință. Metodele de tip amestec gaussian aparțin acestei categorii.

- **Grupare bazată pe densitate**. Punctele de date sunt atribuite grupurilor în funcție de densitatea lor sau de felul în care sunt grupate unele în jurul altora. Punctele de date îndepărtate de grup sunt considerate valori aberante sau zgomot. DBSCAN, Mean-shift și OPTICS aparțin acestei categorii de grupare.

- **Grupare bazată pe grilă**. Pentru seturile de date multidimensionale se creează o grilă, iar datele sunt împărțite în celulele acesteia, formând astfel grupuri.

## Exercițiu — grupează-ți datele

Gruparea ca tehnică beneficiază foarte mult de o vizualizare adecvată, așa că haide să începem prin a vizualiza datele noastre despre muzică. Acest exercițiu ne va ajuta să decidem care dintre metodele de grupare este cea mai potrivită pentru natura acestor date.

1. Deschide fișierul [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) din acest dosar.

1. Importă `Seaborn` pachetul pentru vizualizarea eficientă a datelor.

    ```python
    !pip install seaborn
    ```

1. Adaugă datele despre melodii din fișierul [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Încarcă într-un dataframe câteva date despre melodii. Pregătește-te să explorezi aceste date importând bibliotecile și afișând datele:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Verifică primele câteva rânduri de date:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Obțineți câteva informații despre dataframe, apelând `info()`:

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

> 🤔 Dacă lucrăm cu gruparea în clustere, o metodă nesupravegheată care nu necesită date etichetate, de ce afișăm aceste date cu etichete? În faza de explorare a datelor, acestea sunt utile, dar nu sunt necesare pentru ca algoritmii de grupare în clustere să funcționeze. La fel de bine ați putea elimina antetele coloanelor și să faceți referire la date după numărul coloanei. 

Uitați-vă la valorile generale ale datelor. Rețineți că popularitatea poate fi „0”, ceea ce indică melodii care nu au niciun clasament. Le vom elimina în curând.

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

✅ Dacă doriți să vedeți mai multe dintre valorile de top, schimbați parametrul `[:5]` cu o valoare mai mare sau eliminați-l pentru a le vedea pe toate.

Rețineți că, atunci când genul de top este descris ca „Missing”, înseamnă că Spotify nu l-a clasificat, așa că haideți să-l eliminăm.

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

1. Cele mai populare trei genuri domină cu mult acest set de date. Să ne concentrăm asupra `afro dancehall`, `afropop`, și `nigerian pop`să filtrăm suplimentar setul de date pentru a elimina toate valorile cu popularitatea 0 (ceea ce înseamnă că nu au fost clasificate în funcție de popularitate în setul de date și pot fi considerate zgomot în scopul nostru):

    ```python
    df = df[(df['artist_top_genre'] == 'afro dancehall') | (df['artist_top_genre'] == 'afropop') | (df['artist_top_genre'] == 'nigerian pop')]
    df = df[(df['popularity'] > 0)]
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

Există o convergență în acest set de date în ceea ce privește popularitatea percepută și caracterul dansant al unei melodii? O diagramă FacetGrid arată cercuri concentrice aliniate indiferent de gen. Oare gusturile nigerienilor converg la un anumit nivel de caracter dansant pentru acest gen?  

✅ Încercați alte puncte de date (energy, loudness, speechiness) și alte genuri muzicale sau genuri diferite. Ce puteți descoperi? Aruncați o privire la `df.describe()` tabel pentru a vedea distribuția generală a punctelor de date.

### Exercițiu - distribuția datelor

Sunt aceste trei genuri semnificativ diferite în ceea ce privește percepția caracterului lor dansant, în funcție de popularitate?

1. Examinați distribuția popularității și a caracterului dansant pentru datele celor mai populare trei genuri, de-a lungul unei axe x și al unei axe y.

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

    O diagramă de dispersie cu aceleași axe arată un tipar similar de convergență

    ![Facetgrid](../../../../translated_images/ro/facetgrid.9b2e65ce707eba1f.webp)

În general, pentru gruparea în clustere, puteți folosi diagramele de dispersie pentru a afișa clustere de date, așa că este foarte util să stăpâniți acest tip de vizualizare. În lecția următoare, vom folosi aceste date filtrate și gruparea k-means pentru a descoperi grupuri de date care par să se suprapună în moduri interesante.

---

## 🚀 Provocare

În pregătirea pentru lecția următoare, creați o diagramă despre diferiții algoritmi de grupare în clustere pe care i-ați putea descoperi și utiliza într-un mediu de producție. Ce fel de probleme încearcă să rezolve gruparea în clustere?

## [Chestionar de după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Recapitulare și studiu individual

Înainte de a aplica algoritmi de grupare în clustere, așa cum am învățat, este bine să înțelegeți natura setului de date. Citiți mai multe despre acest subiect [aici](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Acest articol util](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) vă prezintă diferitele moduri în care se comportă diverși algoritmi de grupare în clustere, în funcție de formele diferite ale datelor.

## Temă

[Cercetați alte vizualizări pentru gruparea în clustere](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->