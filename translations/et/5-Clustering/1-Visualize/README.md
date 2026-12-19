# Sissejuhatus klasterdamisse

Klasterdamine on [juhendamata õppe](https://wikipedia.org/wiki/Unsupervised_learning) tüüp, mille puhul eeldatakse, et andmestik on märgendamata või selle sisendid pole seotud etteantud väljunditega. See kasutab märgendamata andmete sortimiseks mitmesuguseid algoritme ning rühmitab andmed nendes leiduvate mustrite põhjal. 

[![PSquare’i „No One Like You“](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Video vaatamiseks klõpsake ülaloleval pildil. Kui õpite masinõppe klasterdamist, nautige mõnda Nigeeria dancehall’i lugu – see on PSquare’i 2014. aasta kõrgelt hinnatud laul.

## [Loengueelne test](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Sissejuhatus

[Klasterdamine](https://doi.org/10.1007/978-0-387-30164-8_124) on andmete uurimisel väga kasulik. Vaatame, kas see aitab avastada suundumusi ja mustreid selles, kuidas Nigeeria kuulajad muusikat tarbivad.

✅ Mõelge hetkeks klasterdamise kasutusvõimalustele. Igapäevaelus toimub klasterdamine näiteks siis, kui teil on hunnik pesu ja peate pereliikmete riided sorteerima 🧦👕👖🩲. Andmeteaduses kasutatakse klasterdamist näiteks kasutaja eelistuste analüüsimiseks või märgendamata andmestiku omaduste kindlakstegemiseks. Klasterdamine aitab omal moel kaosest aru saada, nagu sokisahtelgi.

[![Sissejuhatus masinõppesse](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Video vaatamiseks klõpsake ülaloleval pildil: MIT-i John Guttag tutvustab klasterdamist

Töökeskkonnas saab klasterdamise abil näiteks turgu segmentida ja kindlaks teha, milliseid tooteid eri vanuserühmad ostavad. Teine kasutusvõimalus on anomaaliate tuvastamine, näiteks krediitkaarditehingute andmestikust pettuste leidmiseks. Samuti võib klasterdamist kasutada kasvajate tuvastamiseks meditsiiniliste ülesvõtete kogumis. 

✅ Mõelge hetkeks, kus olete võinud klasterdamisega „päriselus“ kokku puutuda, näiteks panganduses, e-kaubanduses või ettevõtluses.

> 🎓 Huvitaval kombel sai klasteranalüüs alguse antropoloogia ja psühholoogia valdkonnas 1930. aastatel. Kas oskate ette kujutada, kuidas seda võidi kasutada?

Teise võimalusena võite klasterdamist kasutada otsingutulemuste rühmitamiseks, näiteks ostulinkide, piltide või arvustuste järgi. Klasterdamine on kasulik suure andmestiku puhul, mida soovite vähendada ja mille põhjal soovite teha üksikasjalikumat analüüsi. Seega saab seda tehnikat kasutada andmete tundmaõppimiseks enne teiste mudelite loomist.

✅ Kui olete andmed klastritesse jaotanud, määrate neile klastri ID. See tehnika võib olla kasulik andmestiku privaatsuse säilitamisel: andmepunktile saab viidata selle klastri ID, mitte paljastavama tuvastamist võimaldava teabe abil. Kas oskate nimetada veel põhjuseid, miks viidata klastri ID-le, mitte klastri muudele elementidele, et seda tuvastada?

Süvendage oma teadmisi klasterdamistehnikatest selles [õppemoodulis](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Klasterdamise alustamine

[Scikit-learn pakub laia valikut](https://scikit-learn.org/stable/modules/clustering.html) klasterdamismeetodeid. Valitav meetod sõltub teie kasutusjuhtumist. Dokumentatsiooni järgi on igal meetodil mitmesuguseid eeliseid. Siin on lihtsustatud tabel Scikit-learni toetatud meetoditest ja nende sobivatest kasutusjuhtudest:

| Meetodi nimi                  | Kasutusjuht                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-keskmiste meetod                      | üldotstarbeline, induktiivne                                             |
| Sarnasuste levitamine         | palju ebaühtlase suurusega klastreid, induktiivne                                       |
| Keskmise nihke meetod                   | palju ebaühtlase suurusega klastreid, induktiivne                                       |
| Spektraalklasterdamine          | vähe ühesuuruseid klastreid, transduktiivne                                       |
| Wardi hierarhiline klasterdamine | palju piirangutega klastreid, transduktiivne                               |
| Aglomeratiivne klasterdamine     | palju piirangutega klastreid, mitte-Eukleidilised kaugused, transduktiivne               |
| DBSCAN                       | mittetasane geomeetria, ebaühtlase suurusega klastrid, transduktiivne                       |
| OPTICS                       | mittetasane geomeetria, muutuva tihedusega ebaühtlase suurusega klastrid, transduktiivne |
| Gaussi segumudelid            | tasane geomeetria, induktiivne                                               |
| BIRCH                        | suur andmestik erinditega, induktiivne                                 |

> 🎓 Klasterdamise loomisel on palju tähtsust sellel, kuidas andmepunktid rühmadesse koondame. Selgitame mõned terminid:
>
> 🎓 [„Transduktiivne“ ja „induktiivne“](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transduktiivne järeldamine tuletatakse vaadeldud treeningnäidetest, mis seotakse konkreetsete testnäidetega. Induktiivne järeldamine tuletatakse treeningnäidetest, mille põhjal leitakse üldised reeglid, mida alles seejärel testnäidetele rakendatakse. 
> 
> Näiteks kujutlege, et teil on osaliselt märgendatud andmestik. Osa kirjeid on „vinüülplaadid“, osa „CD-d“ ja osa on tühjad. Teie ülesanne on tühjad kirjed märgendada. Kui valite induktiivse lähenemise, treenite mudeli leidma „vinüülplaate“ ja „CD-sid“ ning rakendate neid märgendeid märgendamata andmetele. Selle lähenemisega on keeruline klassifitseerida asju, mis on tegelikult „kassetid“. Transduktiivne lähenemine saab seevastu nende tundmatute andmetega tõhusamalt hakkama, kuna rühmitab sarnased üksused ja määrab seejärel rühmale märgendi. Sel juhul võivad klastrid tähistada „ümmargusi muusikaasju“ ja „kandilisi muusikaasju“. 
> 
> 🎓 [„Mittetasane“ ja „tasane“ geomeetria](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Matemaatilisest terminoloogiast pärinevad mõisted „mittetasane“ ja „tasane“ geomeetria viitavad punktidevaheliste kauguste mõõtmisele kas „tasaste“ ([Eukleidiliste](https://wikipedia.org/wiki/Euclidean_geometry)) või „mittetasaste“ (mitte-Eukleidiliste) geomeetriliste meetoditega. 
>
>„Tasane“ tähendab siin Eukleidilist geomeetriat (mille osi õpetatakse „tasandigeomeetria“ nime all), ja mittetasane viitab mitte-Eukleidilisele geomeetriale. Mida on geomeetrial masinõppega pistmist? Mõlemad valdkonnad põhinevad matemaatikal, seega peab olema ühine viis klastrites punktidevaheliste kauguste mõõtmiseks. Andmete olemusest olenevalt saab seda teha „tasasel“ või „mittetasasel“ viisil. [Eukleidilisi kaugusi](https://wikipedia.org/wiki/Euclidean_distance) mõõdetakse kahe punkti vahelise sirglõigu pikkusena. [Mitte-Eukleidilisi kaugusi](https://wikipedia.org/wiki/Non-Euclidean_geometry) mõõdetakse mööda kõverat. Kui teie visualiseeritud andmed ei paista paiknevat tasandil, võib nende käsitlemiseks vaja minna spetsiaalset algoritmi.
>
![Tasase ja mittetasase geomeetria infograafik](../../../../translated_images/et/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infograafiku autor [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [„Kaugused“](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Klastrid määratletakse nende kaugusmaatriksi ehk punktidevaheliste kauguste põhjal. Seda kaugust saab mõõta mitmel viisil. Eukleidilised klastrid määratletakse punktiväärtuste keskmise järgi ning neil on „tsentroid“ ehk keskpunkt. Seega mõõdetakse kaugusi tsentroidini. Mitte-Eukleidiliste kauguste puhul kasutatakse „klustroide“ ehk teistele punktidele kõige lähemal asuvaid punkte. Klustroide saab omakorda määratleda mitmel viisil.
> 
> 🎓 [„Piirangutega“](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Piirangutega klasterdamine](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) toob sellesse juhendamata meetodisse „pooljuhendatud“ õppe. Punktidevahelised seosed märgitakse kui „ei tohi siduda“ või „tuleb siduda“, nii et andmestikule kehtestatakse mõned reeglid.
>
>Näiteks kui algoritm jäetakse märgendamata või osaliselt märgendatud andmete kogumi puhul omapäi, võivad selle loodud klastrid olla kehva kvaliteediga. Eespool toodud näites võiksid klastrid rühmitada „ümmargused muusikaasjad“, „kandilised muusikaasjad“, „kolmnurksed asjad“ ja „küpsised“. Kui aga antakse ette mõned piirangud või reeglid, mida järgida („ese peab olema plastist“, „ese peab suutma muusikat esitada“) saab algoritmi valikuvabadust piirata ja aidata tal paremaid valikuid teha.
> 
> 🎓 „Tihedus“
> 
> „Mürarikkaid“ andmeid peetakse „tihedaks“. Iga klastri punktidevahelised kaugused võivad osutuda lähemal uurimisel rohkem või vähem tihedaks ehk „kokkusurutuks“. Seetõttu tuleb neid andmeid analüüsida sobiva klasterdamismeetodiga. [See artikkel](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) näitab, mis vahe on K-Meansi klasterdamise ja HDBSCAN-algoritmide kasutamisel ebaühtlase klastritihedusega mürarikka andmestiku uurimiseks.

## Klasterdamisalgoritmid

Klasterdamisalgoritme on üle 100 ning nende kasutamine sõltub käsitletavate andmete olemusest. Vaatame mõnda peamist algoritmi:

- **Hierarhiline klasterdamine**. Kui objekt liigitatakse läheduse põhjal lähemal asuva objektiga, mitte kaugemal asuva objektiga, moodustatakse klastrid selle järgi, kui kaugel nende liikmed teistest objektidest on. Scikit-learni aglomeratiivne klasterdamine on hierarhiline.

   ![Hierarhilise klasterdamise infograafik](../../../../translated_images/et/hierarchical.bf59403aa43c8c47.webp)
   > Infograafiku autor [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Tsentroidklasterdamine**. See populaarne algoritm nõuab väärtuse „k“ ehk moodustatavate klastrite arvu valimist. Seejärel määrab algoritm klastri keskpunkti ja koondab selle ümber andmed. [K-keskmiste klasterdamine](https://wikipedia.org/wiki/K-means_clustering) on populaarne tsentroidklasterdamise meetod. Keskpunkt määratakse lähima keskmise järgi, millest tuleb ka meetodi nimi. Klastri ruutkaugus minimeeritakse.

   ![Tsentroidklasterdamise infograafik](../../../../translated_images/et/centroid.097fde836cf6c918.webp)
   > Infograafiku autor [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Jaotuspõhine klasterdamine**. Statistilisel modelleerimisel põhineva jaotuspõhise klasterdamise korral määratakse tõenäosus, et andmepunkt kuulub konkreetsesse klastrisse, ja paigutatakse see vastavalt sellesse klastrisse. Gaussi segumudelid kuuluvad sellesse tüüpi.

- **Tiheduspõhine klasterdamine**. Andmepunktid määratakse klastritesse nende tiheduse ehk üksteise ümber koondumise põhjal. Rühmast kaugel olevaid andmepunkte peetakse erinditeks või müraks. DBSCAN, keskmise nihke meetod ja OPTICS kuuluvad seda tüüpi klasterdamise alla.

- **Ruudustikupõhine klasterdamine**. Mitmemõõtmeliste andmestike jaoks luuakse ruudustik ja andmed jaotatakse selle lahtritesse, moodustades nii klastrid.

## Harjutus – klasterdage oma andmed

Klasterdamist kui tehnikat aitab oluliselt kaasa andmete sobiv visualiseerimine, seega alustame oma muusikaandmete visualiseerimisest. See harjutus aitab meil otsustada, millised klasterdamismeetodid sobivad nende andmete olemusega kõige paremini.

1. Avage [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) fail sellest kaustast.

1. Importige `Seaborn` pakett andmete tõhusaks visualiseerimiseks.

    ```python
    !pip install seaborn
    ```

1. Lisage laulude andmed failist [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Laadige andmeraamistikku osa laulude andmetest. Valmistuge nende andmete uurimiseks, importides teegid ja kuvades andmed:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Vaadake andmete esimesi ridu:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Hangi andmeraami kohta teavet, kutsudes välja `info()`:

    ```python
    df.info()
    ```

   Väljund näeb välja nii:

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

1. Kontrolli nullväärtusi veel kord, kutsudes välja `isnull()` ja veendudes, et summa on 0:

    ```python
    df.isnull().sum()
    ```

    Näeb hea välja:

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

1. Kirjelda andmeid:

    ```python
    df.describe()
    ```

    |       | release_date | pikkus      | populaarsus | tantsitavus | akustilisus | energia   | instrumentaalsus | elavus | helitugevus  | kõnelisus | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | arv | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | keskmine  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | standardhälve   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | min   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | max   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Kui töötame klasterdamisega, mis on juhendamata meetod ega vaja märgendatud andmeid, miks näitame neid andmeid siltidega? Andmete uurimise etapis on neist abi, kuid klasterdamisalgoritmide toimimiseks pole need vajalikud. Võid sama hästi veerupäised eemaldada ja viidata andmetele veerunumbrite järgi. 

Vaata andmete üldväärtusi. Pane tähele, et populaarsus võib olla „0”, mis tähistab edetabelisse mittekuuluvaid laule. Eemaldame need peagi.

1. Kasuta tulpdiagrammi, et leida kõige populaarsemad žanrid:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![kõige populaarsemad](../../../../translated_images/et/popular.9c48d84b3386705f.webp)

✅ Kui soovid näha rohkem populaarsemaid väärtusi, muuda parameetri top `[:5]` suuremaks väärtuseks või eemalda see, et näha kõiki.

Pane tähele, et kui kõige populaarsema žanrina kuvatakse „Missing”, tähendab see, et Spotify pole seda klassifitseerinud. Eemaldame selle.

1. Eemalda puuduvad andmed, filtreerides need välja

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Kontrolli nüüd žanre uuesti:

    ![most popular](../../../../translated_images/et/all-genres.1d56ef06cefbfcd6.webp)

1. Kolm kõige populaarsemat žanri domineerivad seda andmestikku ülekaalukalt. Keskendume `afro dancehall`, `afropop`, ja `nigerian pop`, ning filtreerime lisaks andmestikust välja kõik read, mille populaarsusväärtus on 0 (mis tähendab, et andmestikus pole sellele populaarsust omistatud ja meie eesmärkidel võib seda pidada müraks):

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

1. Tee kiire test, et näha, kas andmete vahel on mõni eriti tugev korrelatsioon:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korrelatsioonid](../../../../translated_images/et/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Kas selles andmestikus koonduvad laulud hinnatud populaarsuse ja tantsitavuse poolest? FacetGrid näitab kontsentrilisi ringe, mis joonduvad žanrist olenemata. Kas võib olla, et Nigeeria kuulajate eelistused koonduvad selle žanri puhul kindla tantsitavuse taseme ümber?  

✅ Proovi erinevaid andmepunkte (energia, helitugevus, kõnelisus) ja ka muid või erinevaid muusikažanre. Mida avastad? Vaata `df.describe()` tabelit, et näha andmepunktide üldist jaotust.

### Harjutus – andmete jaotus

Kas need kolm žanri erinevad populaarsuse põhjal hinnatud tantsitavuse poolest märkimisväärselt?

1. Uuri meie kolme kõige populaarsema žanri populaarsuse ja tantsitavuse andmejaotust etteantud x- ja y-telje põhjal.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Üldise koondumispunkti ümber võib näha kontsentrilisi ringe, mis kujutavad punktide jaotust.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/et/distribution.9be11df42356ca95.webp)

1. Loo hajuvusdiagramm:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Samade telgedega hajuvusdiagramm näitab sarnast koondumismustrit

    ![Facetgrid](../../../../translated_images/et/facetgrid.9b2e65ce707eba1f.webp)

Üldiselt saab klasterdamisel kasutada hajuvusdiagramme andmeklastrite kuvamiseks, seega on seda tüüpi visualiseerimise valdamine väga kasulik. Järgmises õppetunnis kasutame seda filtreeritud andmestikku k-keskmiste klasterdamiseks, et leida andmetest rühmi, mis näivad huvitaval viisil kattuvat.

---

## 🚀 Väljakutse

Valmistudes järgmiseks õppetunniks, koosta ülevaade erinevatest klasterdamisalgoritmidest, mida võiksid tootmiskeskkonnas kohata ja kasutada. Milliseid probleeme klasterdamisega lahendada püütakse?

## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Kordamine ja iseseisev õpe

Nagu oleme õppinud, on enne klasterdamisalgoritmide rakendamist hea mõista oma andmestiku olemust. Loe selle teema kohta lähemalt [siit](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[See kasulik artikkel](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) tutvustab erinevaid viise, kuidas klasterdamisalgoritmid eri kujuga andmete korral käituvad.

## Ülesanne

[Uuri teisi klasterdamise visualiseerimisviise](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->