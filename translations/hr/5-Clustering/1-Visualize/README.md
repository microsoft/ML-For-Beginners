# Uvod u klasteriranje

Klasteriranje je vrsta [nenadziranog učenja](https://wikipedia.org/wiki/Unsupervised_learning) koje pretpostavlja da skup podataka nema oznake ili da njegovi ulazi nisu povezani s unaprijed definiranim izlazima. Koristi se raznim algoritmima za pregled neoznačenih podataka i njihovo grupiranje prema uočenim obrascima u podacima. 

[![No One Like You, PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Kliknite sliku iznad da biste pogledali videozapis. Dok proučavate strojno učenje klasteriranjem, uživajte u nigerijskim dancehall pjesmama – ovo je vrlo popularna pjesma grupe PSquare iz 2014.

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Uvod

[Klasteriranje](https://doi.org/10.1007/978-0-387-30164-8_124) vrlo je korisno za istraživanje podataka. Pogledajmo može li pomoći u otkrivanju trendova i obrazaca u načinu na koji nigerijska publika sluša glazbu.

✅ Odvojite minutu i razmislite o primjeni klasteriranja. U svakodnevnom životu klasteriranje se događa kad imate hrpu rublja i trebate razvrstati odjeću članova svoje obitelji 🧦👕👖🩲. U podatkovnoj znanosti klasteriranje se primjenjuje pri analizi korisnikovih preferencija ili utvrđivanju značajki neoznačenog skupa podataka. Klasteriranje na neki način pomaže unijeti red u kaos, poput ladice s čarapama.

[![Uvod u strojno učenje](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Kliknite sliku iznad da biste pogledali videozapis: John Guttag s MIT-a predstavlja klasteriranje

U profesionalnom okruženju klasteriranje se može upotrijebiti za utvrđivanje tržišnih segmenata, primjerice za određivanje dobnih skupina koje kupuju pojedine proizvode. Može se upotrijebiti i za otkrivanje anomalija, možda radi otkrivanja prijevara u skupu podataka o transakcijama kreditnim karticama. Klasteriranjem biste mogli utvrđivati i tumore u skupini medicinskih snimki. 

✅ Odvojite minutu i razmislite o tome gdje ste se možda susreli s klasteriranjem u praksi, u bankarskom, e-trgovinskom ili poslovnom okruženju.

> 🎓 Zanimljivo je da analiza klastera potječe iz područja antropologije i psihologije 1930-ih. Možete li zamisliti kako se mogla upotrebljavati?

Možete ga upotrijebiti i za grupiranje rezultata pretraživanja, primjerice prema poveznicama za kupnju, slikama ili recenzijama. Klasteriranje je korisno kad imate velik skup podataka koji želite svesti na manju mjeru i zatim podrobnije analizirati, pa se ta tehnika može upotrijebiti za upoznavanje podataka prije izrade drugih modela.

✅ Kad podatke razvrstate u klastere, svakom dodijelite ID klastera. Ta tehnika može biti korisna za očuvanje privatnosti skupa podataka: umjesto da se na podatkovnu točku pozivate otkrivajućim podacima koji omogućuju identifikaciju, možete se pozvati na njezin ID klastera. Možete li se sjetiti još razloga zbog kojih biste za identifikaciju upotrijebili ID klastera, a ne druge elemente klastera?

Produbite svoje razumijevanje tehnika klasteriranja u ovom [modulu za učenje](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Početak rada s klasteriranjem

[Scikit-learn nudi velik izbor](https://scikit-learn.org/stable/modules/clustering.html) metoda za klasteriranje. Metoda koju ćete odabrati ovisi o slučaju primjene. Prema dokumentaciji, svaka metoda ima različite prednosti. U nastavku je pojednostavljena tablica metoda koje podržava Scikit-learn i slučajeva njihove primjene:

| Naziv metode                  | Slučaj primjene                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-sredina                      | opća namjena, induktivno                                             |
| Širenje afiniteta         | mnogo nejednakih klastera, induktivno                                       |
| Pomak srednje vrijednosti                   | mnogo nejednakih klastera, induktivno                                       |
| Spektralno klasteriranje          | nekoliko jednakih klastera, transduktivno                                       |
| Wardovo hijerarhijsko klasteriranje | mnogo ograničenih klastera, transduktivno                               |
| Aglomerativno klasteriranje     | mnogo ograničenih klastera, neeuklidske udaljenosti, transduktivno               |
| DBSCAN                       | neravna geometrija, nejednaki klasteri, transduktivno                       |
| OPTICS                       | neravna geometrija, nejednaki klasteri promjenjive gustoće, transduktivno |
| Gaussove mješavine            | ravna geometrija, induktivno                                               |
| BIRCH                        | velik skup podataka s odstupajućim vrijednostima, induktivno                                 |

> 🎓 Način stvaranja klastera uvelike ovisi o tome kako prikupljamo podatkovne točke u grupe. Objasnimo neke pojmove:
>
> 🎓 ['Transduktivno' i 'induktivno'](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transduktivno zaključivanje izvodi se iz opaženih slučajeva za treniranje koji se preslikavaju na određene testne slučajeve. Induktivno zaključivanje izvodi se iz slučajeva za treniranje koji se preslikavaju na opća pravila, a ta se pravila tek potom primjenjuju na testne slučajeve. 
> 
> Primjer: zamislite da imate djelomično označen skup podataka. Neki zapisi su „ploče”, neki „CD-i”, a neki nisu označeni. Vaš je zadatak dodijeliti oznake neoznačenima. Ako odaberete induktivni pristup, trenirat ćete model da prepoznaje „ploče” i „CD-e” te ćete te oznake primijeniti na neoznačene podatke. Taj će pristup teško klasificirati predmete koji su zapravo „kazete”. Transduktivni pristup, s druge strane, učinkovitije obrađuje te nepoznate podatke jer grupira slične predmete, a zatim grupi dodjeljuje oznaku. U ovom bi slučaju klasteri mogli predstavljati „okrugle glazbene predmete” i „četvrtaste glazbene predmete”. 
> 
> 🎓 ['Neeuklidska' i 'euklidska' geometrija](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Prema matematičkoj terminologiji, pojmovi neeuklidske i euklidske geometrije odnose se na mjerenje udaljenosti između točaka pomoću 'euklidskih' ([euklidskih](https://wikipedia.org/wiki/Euclidean_geometry)) ili 'neeuklidskih' (neeuklidskih) geometrijskih metoda. 
>
>'Ravna' se u ovom kontekstu odnosi na euklidsku geometriju (čiji se dijelovi poučavaju kao 'ravninska' geometrija), a neravna geometrija odnosi se na neeuklidsku geometriju. Kakve veze geometrija ima sa strojnim učenjem? Budući da su oba područja utemeljena na matematici, mora postojati zajednički način mjerenja udaljenosti između točaka u klasterima. To se može učiniti 'ravno' ili 'neravno', ovisno o prirodi podataka. [Euklidske udaljenosti](https://wikipedia.org/wiki/Euclidean_distance) mjere se kao duljina dužine između dviju točaka. [Neeuklidske udaljenosti](https://wikipedia.org/wiki/Non-Euclidean_geometry) mjere se duž krivulje. Ako se čini da vaši vizualizirani podaci ne leže na ravnini, možda ćete morati upotrijebiti specijalizirani algoritam za njihovu obradu.
>
![Infografika o ravnoj i neravnoj geometriji](../../../../translated_images/hr/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografiku izradila [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 ['Udaljenosti'](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Klasteri se definiraju matricom udaljenosti, primjerice udaljenostima između točaka. Ta se udaljenost može mjeriti na nekoliko načina. Euklidski klasteri definiraju se srednjom vrijednošću točaka i sadržavaju 'centroid' ili središnju točku. Udaljenosti se stoga mjere prema tom centroidu. Neeuklidske udaljenosti odnose se na 'klusteroide', točke najbliže ostalim točkama. Klusteroidi se pak mogu definirati na različite načine.
> 
> 🎓 ['Ograničeno'](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Ograničeno klasteriranje](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) uvodi 'polunadzirano' učenje u ovu nenadziranu metodu. Odnosi između točaka označavaju se kao „ne povezivati” ili „povezati”, čime se skupu podataka nameću određena pravila.
>
>Primjer: ako algoritam primijenite na skup neoznačenih ili djelomično označenih podataka bez ikakvih ograničenja, klasteri koje stvori možda neće biti kvalitetni. U gornjem bi primjeru klasteri mogli grupirati „okrugle glazbene predmete”, „četvrtaste glazbene predmete”, „trokutaste predmete” i „kolačiće”. Ako zadate neka ograničenja ili pravila („predmet mora biti izrađen od plastike”, „predmet mora moći proizvoditi glazbu”) to može 'ograničiti' algoritam i pomoći mu da donosi bolje odluke.
> 
> 🎓 'Gustoća'
> 
> Podaci koji su 'šumni' smatraju se 'gustima'. Udaljenosti između točaka u svakom klasteru mogu se nakon provjere pokazati manje ili više gustima, odnosno 'zbijenima', pa ih je potrebno analizirati odgovarajućom metodom klasteriranja. [Ovaj članak](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) pokazuje razliku između klasteriranja metodom K-sredina i algoritmima HDBSCAN pri istraživanju šumnog skupa podataka s nejednakom gustoćom klastera.

## Algoritmi klasteriranja

Postoji više od 100 algoritama za klasteriranje, a njihova primjena ovisi o prirodi podataka. Razgovarajmo o nekim od glavnih algoritama:

- **Hijerarhijsko klasteriranje**. Ako se objekt klasificira prema blizini drugom objektu, a ne prema blizini udaljenijem objektu, klasteri se formiraju na temelju udaljenosti između njihovih članova i drugih objekata. Aglomerativno klasteriranje u Scikit-learnu hijerarhijska je metoda.

   ![Infografika o hijerarhijskom klasteriranju](../../../../translated_images/hr/hierarchical.bf59403aa43c8c47.webp)
   > Infografiku izradila [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Klasteriranje centroidima**. Ovaj popularni algoritam zahtijeva odabir vrijednosti 'k', odnosno broja klastera koje treba formirati. Zatim algoritam određuje središnju točku klastera i okuplja podatke oko nje. [Klasteriranje metodom K-sredina](https://wikipedia.org/wiki/K-means_clustering) popularna je inačica klasteriranja centroidima. Središte se određuje najbližom srednjom vrijednošću, otkud potječe naziv. Kvadrat udaljenosti od klastera svodi se na minimum.

   ![Infografika o klasteriranju centroidima](../../../../translated_images/hr/centroid.097fde836cf6c918.webp)
   > Infografiku izradila [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Klasteriranje na temelju distribucije**. Klasteriranje na temelju distribucije, utemeljeno na statističkom modeliranju, određuje vjerojatnost da podatkovna točka pripada određenom klasteru i dodjeljuje joj ga u skladu s time. Metode Gaussovih mješavina pripadaju toj vrsti klasteriranja.

- **Klasteriranje na temelju gustoće**. Podatkovne točke dodjeljuju se klasterima na temelju njihove gustoće, odnosno grupiranja jednih oko drugih. Podatkovne točke udaljene od skupine smatraju se odstupajućim vrijednostima ili šumom. DBSCAN, Mean-shift i OPTICS pripadaju ovoj vrsti klasteriranja.

- **Klasteriranje na temelju mreže**. Za višedimenzionalne skupove podataka stvara se mreža, a podaci se raspoređuju po njezinim ćelijama, čime se stvaraju klasteri.

## Vježba – klasterirajte svoje podatke

Vizualizacija uvelike pomaže pri klasteriranju, stoga počnimo vizualizirati svoje glazbene podatke. Ova će nam vježba pomoći da odlučimo koje su metode klasteriranja najprikladnije za prirodu tih podataka.

1. Otvorite datoteku [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) u ovoj mapi.

1. Uvezite `Seaborn` paket za kvalitetnu vizualizaciju podataka.

    ```python
    !pip install seaborn
    ```

1. Dodajte podatke o pjesmama iz datoteke [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Učitajte neke podatke o pjesmama u podatkovni okvir. Pripremite se za istraživanje podataka uvozom biblioteka i ispisom podataka:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Provjerite prvih nekoliko redaka podataka:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Dohvatite neke informacije o podatkovnom okviru pozivom `info()`:

    ```python
    df.info()
    ```

   Izlaz izgleda ovako:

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

1. Ponovno provjerite postoje li null vrijednosti pozivom `isnull()` i provjerite je li zbroj 0:

    ```python
    df.isnull().sum()
    ```

    Izgleda dobro:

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

1. Opišite podatke:

    ```python
    df.describe()
    ```

    |       | release_date | duljina      | popularnost | plesnost | akustičnost | energija   | instrumentalnost | živost | glasnoća  | govorljivost | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | broj | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | srednja vrijednost  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | standardna devijacija   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | min   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | maks.   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Ako radimo s grupiranjem, nenadziranim postupkom za koji nisu potrebni označeni podaci, zašto prikazujemo te podatke s oznakama? Tijekom faze istraživanja podataka korisne su, ali nisu nužne za rad algoritama za grupiranje. Jednako tako možete ukloniti zaglavlja stupaca i podatke označavati brojevima stupaca. 

Pogledajte opće vrijednosti podataka. Imajte na umu da popularnost može biti „0”, što označava pjesme koje nemaju rang. Uskoro ćemo ih ukloniti.

1. Upotrijebite stupčasti grafikon da biste saznali koji su žanrovi najpopularniji:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![najpopularniji](../../../../translated_images/hr/popular.9c48d84b3386705f.webp)

✅ Ako želite vidjeti više najčešćih vrijednosti, promijenite vrijednost za top `[:5]` na veću vrijednost ili je uklonite da biste vidjeli sve.

Imajte na umu da oznaka „Missing” za najpopularniji žanr znači da ga Spotify nije klasificirao, pa ga uklonimo.

1. Uklonite podatke koji nedostaju filtriranjem

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Sada ponovno provjerite žanrove:

    ![most popular](../../../../translated_images/hr/all-genres.1d56ef06cefbfcd6.webp)

1. Daleko najzastupljenija tri žanra dominiraju ovim skupom podataka. Usredotočimo se na `afro dancehall`, `afropop`, i `nigerian pop`, a skup podataka dodatno filtrirajmo kako bismo uklonili sve vrijednosti popularnosti koje su 0 (što znači da im u skupu podataka nije dodijeljena vrijednost popularnosti te ih za naše potrebe možemo smatrati šumom):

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

1. Brzo provjerite postoji li u podacima neka izrazito jaka korelacija:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korelacije](../../../../translated_images/hr/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Postoji li u ovom skupu podataka povezanost između percipirane popularnosti pjesme i njezine plesnosti? FacetGrid pokazuje koncentrične krugove koji se podudaraju bez obzira na žanr. Je li moguće da se ukusi Nigerijaca za ovaj žanr podudaraju na određenoj razini plesnosti?  

✅ Isprobajte različite podatkovne točke (energy, loudness, speechiness) te više ili drukčije glazbene žanrove. Što možete otkriti? Pogledajte `df.describe()` tablicu da biste vidjeli opću raspodjelu podatkovnih točaka.

### Vježba – raspodjela podataka

Razlikuju li se ova tri žanra znatno u percepciji plesnosti s obzirom na njihovu popularnost?

1. Istražite raspodjelu popularnosti i plesnosti za naša tri najzastupljenija žanra duž zadanih osi x i y.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Možete uočiti koncentrične krugove oko opće točke podudaranja koji prikazuju raspodjelu točaka.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/hr/distribution.9be11df42356ca95.webp)

1. Izradite dijagram raspršenja:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Dijagram raspršenja s istim osima pokazuje sličan obrazac podudaranja

    ![Facetgrid](../../../../translated_images/hr/facetgrid.9b2e65ce707eba1f.webp)

Općenito, dijagramima raspršenja možete prikazati skupine podataka, stoga je vrlo korisno ovladati ovom vrstom vizualizacije. U sljedećoj ćemo lekciji uzeti ove filtrirane podatke i primijeniti grupiranje metodom k-sredina kako bismo otkrili skupine podataka koje se na zanimljive načine preklapaju.

---

## 🚀Izazov

Pripremajući se za sljedeću lekciju, izradite grafikon različitih algoritama za grupiranje koje biste mogli pronaći i upotrijebiti u produkcijskom okruženju. Koje probleme grupiranje pokušava riješiti?

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Ponavljanje i samostalno učenje

Prije primjene algoritama za grupiranje, kao što smo naučili, dobro je razumjeti prirodu skupa podataka. Više o toj temi pročitajte [ovdje](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Ovaj koristan članak](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) vodi vas kroz različite načine na koje se ponašaju razni algoritmi za grupiranje s obzirom na različite oblike podataka.

## Zadatak

[Istražite druge vizualizacije za grupiranje](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->