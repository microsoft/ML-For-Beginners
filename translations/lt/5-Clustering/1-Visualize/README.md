# Įvadas į klasterizavimą

Klasterizavimas yra tam tikra [neprižiūrimo mokymosi](https://wikipedia.org/wiki/Unsupervised_learning) forma, kai daroma prielaida, kad duomenų rinkinys yra nepažymėtas arba jo įvesties duomenys nesusieti su iš anksto apibrėžtais rezultatais. Įvairiais algoritmais analizuojami nepažymėti duomenys ir, remiantis juose pastebėtais dėsningumais, duomenys suskirstomi į grupes. 

[![„No One Like You“, PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Spustelėkite vaizdą, kad peržiūrėtumėte vaizdo įrašą. Mokydamiesi mašininio mokymosi ir klasterizavimo, pasiklausykite Nigerijos dancehall muzikos – tai 2014 m. labai populiari PSquare daina.

## [Pasirengimo paskaitai testas](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Įvadas

[Klasterizavimas](https://doi.org/10.1007/978-0-387-30164-8_124) labai naudingas tyrinėjant duomenis. Pažiūrėkime, ar jis gali padėti aptikti tendencijas ir dėsningumus, kaip Nigerijos klausytojai vartoja muziką.

✅ Skirkite minutę pamąstyti apie klasterizavimo paskirtį. Kasdieniame gyvenime klasterizavimas vyksta, kai prieš jus guli skalbinių krūva ir reikia surūšiuoti šeimos narių drabužius 🧦👕👖🩲. Duomenų moksle klasterizavimas taikomas analizuojant naudotojų pomėgius arba nustatant bet kurio nepažymėto duomenų rinkinio ypatybes. Klasterizavimas tam tikra prasme padeda įvesti tvarką chaose – tarsi kojinių stalčiuje.

[![Įvadas į mašininį mokymąsi](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Spustelėkite vaizdą, kad peržiūrėtumėte vaizdo įrašą: MIT dėstytojas Johnas Guttagas pristato klasterizavimą

Profesinėje aplinkoje klasterizavimas gali būti naudojamas, pavyzdžiui, rinkos segmentams nustatyti ir amžiaus grupėms, perkančioms tam tikras prekes, išsiaiškinti. Kitas panaudojimo būdas – anomalijų aptikimas, pavyzdžiui, sukčiavimui aptikti kredito kortelių operacijų duomenų rinkinyje. Klasterizavimą taip pat galima naudoti navikams medicininių vaizdų rinkinyje nustatyti. 

✅ Minutėlę pagalvokite, kur galėjote susidurti su klasterizavimu realiame gyvenime – bankininkystės, elektroninės prekybos ar verslo srityje.

> 🎓 Įdomu tai, kad klasterių analizė atsirado antropologijos ir psichologijos srityse XX a. ketvirtajame dešimtmetyje. Ar galite įsivaizduoti, kaip ji galėjo būti naudojama?

Taip pat klasterizavimą galima naudoti paieškos rezultatams grupuoti, pavyzdžiui, pagal apsipirkimo nuorodas, vaizdus ar atsiliepimus. Klasterizavimas naudingas turint didelį duomenų rinkinį, kurį norite sumažinti ir išsamiau išanalizuoti. Todėl šis metodas gali padėti sužinoti apie duomenis prieš kuriant kitus modelius.

✅ Suskirsčius duomenis į klasterius, jiems priskiriamas klasterio ID. Šis metodas gali padėti išsaugoti duomenų rinkinio privatumą: duomenų tašką galima nurodyti pagal jo klasterio ID, o ne pagal labiau atskleidžiančius identifikavimo duomenis. Ar galite sugalvoti kitų priežasčių, kodėl klasteriui identifikuoti rinktumėtės klasterio ID, o ne kitus klasterio elementus?

Išsamiau susipažinkite su klasterizavimo metodais šiame [mokymosi modulyje](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Darbo su klasterizavimu pradžia

[„Scikit-learn“ siūlo daugybę](https://scikit-learn.org/stable/modules/clustering.html) klasterizavimo metodų. Pasirinkimas priklauso nuo jūsų naudojimo atvejo. Remiantis dokumentacija, kiekvienas metodas turi savų privalumų. Toliau pateikiama supaprastinta „Scikit-learn“ palaikomų metodų lentelė ir tinkami jų naudojimo atvejai:

| Metodo pavadinimas                  | Naudojimo atvejis                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K vidurkių                      | bendrosios paskirties, indukcinis                                             |
| Afiniteto sklidimo         | daug nevienodų klasterių, indukcinis                                       |
| Vidurkio poslinkio                   | daug nevienodų klasterių, indukcinis                                       |
| Spektrinis klasterizavimas          | nedaug vienodų klasterių, transdukcinis                                       |
| Ward hierarchinis klasterizavimas | daug apribotų klasterių, transdukcinis                               |
| Agregacinis klasterizavimas     | daug apribotų klasterių, neeuklidiniai atstumai, transdukcinis               |
| DBSCAN                       | neplokščia geometrija, nevienodi klasteriai, transdukcinis                       |
| OPTICS                       | neplokščia geometrija, nevienodo tankio klasteriai, transdukcinis |
| Gauso mišinių modeliai            | plokščia geometrija, indukcinis                                               |
| BIRCH                        | didelis duomenų rinkinys su išskirtimis, indukcinis                                 |

> 🎓 Klasterių sudarymo būdas labai priklauso nuo to, kaip grupuojame duomenų taškus. Aptarkime keletą sąvokų:
>
> 🎓 [„Transdukcinis“ ir „indukcinis“](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transdukcinė išvada daroma remiantis stebėtais mokymo pavyzdžiais, kurie susiejami su konkrečiais testavimo atvejais. Indukcinė išvada daroma remiantis mokymo pavyzdžiais, iš kurių išvedamos bendrosios taisyklės, o jos tik tada taikomos testavimo atvejams. 
> 
> Pavyzdys: įsivaizduokite, kad turite tik iš dalies pažymėtą duomenų rinkinį. Kai kurie elementai yra „plokštelės“, kai kurie – „kompaktiniai diskai“, o kai kurie nepažymėti. Jūsų užduotis – priskirti žymas nepažymėtiems elementams. Pasirinkę indukcinį metodą, išmokytumėte modelį atpažinti „plokšteles“ ir „kompaktinius diskus“, o tada priskirtumėte šias žymas nepažymėtiems duomenims. Taikant šį metodą būtų sunku klasifikuoti elementus, kurie iš tikrųjų yra „kasetės“. Kita vertus, transdukcinis metodas veiksmingiau apdoroja nežinomus duomenis: jis grupuoja panašius elementus, o tada priskiria žymą visai grupei. Šiuo atveju klasteriai galėtų atspindėti „apvalius muzikos objektus“ ir „kvadratinius muzikos objektus“. 
> 
> 🎓 [„Neplokščia“ ir „plokščia“ geometrija](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Matematinėje terminijoje „neplokščia“ ir „plokščia“ geometrija nusako atstumų tarp taškų matavimą „plokščiaisiais“ ([Euklido](https://wikipedia.org/wiki/Euclidean_geometry)) arba „neplokščiaisiais“ (ne Euklido) geometrijos metodais. 
>
>„Plokščia“ geometrija čia reiškia Euklido geometriją (kurios dalis mokoma kaip „plokštumos“ geometrija), o neplokščia – ne Euklido geometriją. Kuo geometrija susijusi su mašininiu mokymusi? Abi sritys pagrįstos matematika, todėl turi būti bendras būdas matuoti atstumus tarp klasterių taškų. Tai galima daryti „plokščiuoju“ arba „neplokščiuoju“ būdu, atsižvelgiant į duomenų pobūdį. [Euklidiniai atstumai](https://wikipedia.org/wiki/Euclidean_distance) matuojami kaip atkarpos tarp dviejų taškų ilgis. [Neeuklidiniai atstumai](https://wikipedia.org/wiki/Non-Euclidean_geometry) matuojami išilgai kreivės. Jei vizualizuoti duomenys, regis, neguli plokštumoje, jiems apdoroti gali prireikti specializuoto algoritmo.
>
![Plokščios ir neplokščios geometrijos infografikas](../../../../translated_images/lt/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografiką sukūrė [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [„Atstumai“](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Klasteriai apibrėžiami pagal atstumų matricą, pavyzdžiui, atstumus tarp taškų. Šį atstumą galima matuoti keliais būdais. Euklidiniai klasteriai apibrėžiami pagal taškų reikšmių vidurkį ir turi „centroidą“, arba centrinį tašką. Taigi atstumai matuojami iki šio centroido. Neeuklidinių atstumų atveju naudojami „klustroidai“ – taškai, esantys arčiausiai kitų taškų. Klustroidus taip pat galima apibrėžti įvairiais būdais.
> 
> 🎓 [„Apriboti“](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Apribotasis klasterizavimas](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) į šį neprižiūrimo mokymosi metodą įtraukia „pusiau prižiūrimą“ mokymąsi. Ryšiai tarp taškų pažymimi kaip „negalima susieti“ arba „būtina susieti“, taip duomenų rinkiniui pritaikant tam tikras taisykles.
>
>Pavyzdys: jei algoritmui leidžiama laisvai analizuoti nepažymėtų arba iš dalies pažymėtų duomenų rinkinį, jo sudaryti klasteriai gali būti nekokybiški. Ankstesniame pavyzdyje klasteriai galėtų grupuoti „apvalius muzikos objektus“, „kvadratinius muzikos objektus“, „trikampius objektus“ ir „sausainius“. Nustačius tam tikrus apribojimus ar taisykles, kurių reikia laikytis („daiktas turi būti pagamintas iš plastiko“, „daiktas turi gebėti skleisti muziką“) algoritmo veiksmus galima „apriboti“, kad jis priimtų geresnius sprendimus.
> 
> 🎓 „Tankis“
> 
> „Triukšmingi“ duomenys laikomi „tankiais“. Išnagrinėjus, atstumai tarp taškų kiekviename klasteryje gali pasirodyti esą didesnio arba mažesnio tankio, arba „susigrūdę“, todėl šiuos duomenis reikia analizuoti tinkamu klasterizavimo metodu. [Šiame straipsnyje](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) parodomas skirtumas tarp K vidurkių klasterizavimo ir HDBSCAN algoritmų taikymo tiriant triukšmingą duomenų rinkinį, kuriame klasterių tankis nevienodas.

## Klasterizavimo algoritmai

Yra daugiau nei 100 klasterizavimo algoritmų, o jų naudojimas priklauso nuo turimų duomenų pobūdžio. Aptarkime keletą pagrindinių:

- **Hierarchinis klasterizavimas**. Jei objektas priskiriamas pagal artumą greta esančiam objektui, o ne tolimesniam, klasteriai sudaromi atsižvelgiant į atstumus tarp jų narių ir kitų objektų. „Scikit-learn“ agregacinis klasterizavimas yra hierarchinis.

   ![Hierarchinio klasterizavimo infografikas](../../../../translated_images/lt/hierarchical.bf59403aa43c8c47.webp)
   > Infografiką sukūrė [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Centroidų klasterizavimas**. Taikant šį populiarų algoritmą reikia pasirinkti „k“, arba sudaromų klasterių skaičių. Tada algoritmas nustato klasterio centrinį tašką ir aplink jį surenka duomenis. [K vidurkių klasterizavimas](https://wikipedia.org/wiki/K-means_clustering) yra populiarus centroidų klasterizavimo variantas. Centras nustatomas pagal artimiausią vidurkį, todėl metodas taip ir vadinamas. Minimizuojamas kvadratinis atstumas nuo klasterio.

   ![Centroidų klasterizavimo infografikas](../../../../translated_images/lt/centroid.097fde836cf6c918.webp)
   > Infografiką sukūrė [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Pasiskirstymu pagrįstas klasterizavimas**. Pasiskirstymu pagrįstas klasterizavimas remiasi statistiniu modeliavimu: nustatoma tikimybė, kad duomenų taškas priklauso klasteriui, ir atitinkamai jam priskiriamas klasteris. Šiam tipui priskiriami Gauso mišinių metodai.

- **Tankiu pagrįstas klasterizavimas**. Duomenų taškai priskiriami klasteriams pagal jų tankį, arba susitelkimą vieniems aplink kitus. Toliau nuo grupės esantys taškai laikomi išskirtimis arba triukšmu. DBSCAN, „Mean-shift“ ir OPTICS yra šio tipo klasterizavimo metodai.

- **Tinkleliu pagrįstas klasterizavimas**. Daugiamačiams duomenų rinkiniams sudaromas tinklelis, o duomenys paskirstomi jo langeliuose – taip sukuriami klasteriai.

## Pratimas – klasterizuokite savo duomenis

Klasterizavimo metodui labai padeda tinkama vizualizacija, tad pradėkime nuo savo muzikos duomenų vizualizavimo. Šis pratimas padės nuspręsti, kurį klasterizavimo metodą geriausia pasirinkti atsižvelgiant į šių duomenų pobūdį.

1. Atidarykite [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) failą šiame aplanke.

1. Importuokite `Seaborn` paketą, skirtą kokybiškai duomenų vizualizacijai.

    ```python
    !pip install seaborn
    ```

1. Pridėkite dainų duomenis iš failo [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Įkelkite duomenų rėmelį su informacija apie dainas. Pasiruoškite tyrinėti šiuos duomenis – importuokite bibliotekas ir išveskite duomenis:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Peržiūrėkite kelias pirmąsias duomenų eilutes:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Gaukite informacijos apie duomenų kadrą, iškviesdami `info()`:

    ```python
    df.info()
    ```

   Išvestis atrodo taip:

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

1. Dar kartą patikrinkite, ar nėra nulinių reikšmių, iškviesdami `isnull()` ir įsitikindami, kad suma lygi 0:

    ```python
    df.isnull().sum()
    ```

    Viskas gerai:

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

1. Aprašykite duomenis:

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

> 🤔 Jei dirbame su klasterizavimu – neprižiūrimu metodu, kuriam nereikia pažymėtų duomenų, – kodėl rodome šiuos duomenis su žymomis? Duomenų tyrinėjimo etape jos praverčia, tačiau klasterizavimo algoritmams veikti nėra būtinos. Taip pat galėtumėte pašalinti stulpelių antraštes ir duomenis nurodyti pagal stulpelių numerius. 

Peržiūrėkite bendrąsias duomenų reikšmes. Atkreipkite dėmesį, kad populiarumas gali būti „0“ – tai reiškia, kad dainos neturi reitingo. Netrukus tokias reikšmes pašalinsime.

1. Naudokite stulpelinę diagramą, kad sužinotumėte populiariausius žanrus:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![populiariausi](../../../../translated_images/lt/popular.9c48d84b3386705f.webp)

✅ Jei norite pamatyti daugiau didžiausių reikšmių, pakeiskite `[:5]` į didesnę reikšmę arba pašalinkite, kad pamatytumėte visus duomenis.

Atkreipkite dėmesį: jei populiariausias žanras nurodytas kaip „Missing“, tai reiškia, kad Spotify jo nepriskyrė, todėl pašalinkime tokias reikšmes.

1. Pašalinkite trūkstamus duomenis juos išfiltruodami

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Dabar dar kartą patikrinkite žanrus:

    ![most popular](../../../../translated_images/lt/all-genres.1d56ef06cefbfcd6.webp)

1. Šiame duomenų rinkinyje aiškiai dominuoja trys populiariausi žanrai. Susitelkime į `afro dancehall`, `afropop`, ir `nigerian pop`, be to, išfiltruokime duomenų rinkinį, kad pašalintume viską, kurio populiarumo reikšmė lygi 0 (tai reiškia, kad duomenų rinkinyje šiems įrašams nebuvo priskirtas populiarumo įvertinimas, todėl mūsų tikslams juos galima laikyti triukšmu):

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

1. Greitai patikrinkite, ar duomenys kaip nors ypač stipriai koreliuoja:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![koreliacijos](../../../../translated_images/lt/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Ar šiame duomenų rinkinyje matyti dainų suvokiamo populiarumo ir šokamumo konvergencija? FacetGrid rodo koncentrinius apskritimus, kurie išsidėsto vienodai, nepaisant žanro. Galbūt šio žanro Nigerijos klausytojų skonis susitelkia ties tam tikru šokamumo lygiu?  

✅ Išbandykite skirtingus duomenų taškus (energy, loudness, speechiness) ir daugiau arba kitokių muzikos žanrų. Ką galite atrasti? Peržiūrėkite `df.describe()` lentelę, kad pamatytumėte bendrą duomenų taškų pasiskirstymą.

### Praktinė užduotis – duomenų pasiskirstymas

Ar šie trys žanrai reikšmingai skiriasi tuo, kaip suvokiamas jų šokamumas, atsižvelgiant į populiarumą?

1. Išnagrinėkite trijų populiariausių žanrų populiarumo ir šokamumo duomenų pasiskirstymą pagal nurodytas x ir y ašis.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Galite pastebėti koncentrinius apskritimus aplink bendrą konvergencijos tašką, rodančius taškų pasiskirstymą.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/lt/distribution.9be11df42356ca95.webp)

1. Sukurkite sklaidos diagramą:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Sklaidos diagrama su tomis pačiomis ašimis rodo panašų konvergencijos modelį

    ![Facetgrid](../../../../translated_images/lt/facetgrid.9b2e65ce707eba1f.webp)

Paprastai klasterizavimui galima naudoti sklaidos diagramas duomenų klasteriams vaizduoti, todėl labai naudinga išmokti tokio tipo vizualizaciją. Kitoje pamokoje paimsime šiuos išfiltruotus duomenis ir pritaikysime k-means klasterizavimą, kad aptiktume duomenų grupes, kurios įdomiai persidengia.

---

## 🚀Iššūkis

Ruošdamiesi kitai pamokai, sudarykite diagramą apie įvairius klasterizavimo algoritmus, kuriuos galėtumėte atrasti ir naudoti gamybinėje aplinkoje. Kokias problemas siekiama spręsti klasterizuojant?

## [Testas po paskaitos](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Apžvalga ir savarankiškas mokymasis

Kaip sužinojome, prieš taikant klasterizavimo algoritmus verta suprasti savo duomenų rinkinio pobūdį. Daugiau apie tai skaitykite [čia](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Šiame naudingame straipsnyje](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) paaiškinama, kaip įvairūs klasterizavimo algoritmai veikia esant skirtingų formų duomenims.

## Užduotis

[Išnagrinėkite kitas klasterizavimo vizualizacijas](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->