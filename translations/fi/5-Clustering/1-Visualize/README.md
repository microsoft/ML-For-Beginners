# Johdanto klusterointiin

Klusterointi on eräs [ohjaamattoman oppimisen](https://wikipedia.org/wiki/Unsupervised_learning) muoto, jossa oletetaan, että aineistoa ei ole luokiteltu tai että sen syötteitä ei ole yhdistetty ennalta määritettyihin tuloksiin. Se käyttää erilaisia algoritmeja luokitellun aineiston läpikäymiseen ja ryhmittelyyn aineistosta havaitsemiensa mallien perusteella. 

[![No One Like You, esittäjänä PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Katso video napsauttamalla yllä olevaa kuvaa. Kun opiskelet koneoppimisen klusterointia, nauti samalla nigerialaisista dancehall-kappaleista – tämä on PSquaren vuonna 2014 julkaistu erittäin suosittu kappale.

## [Luentoa edeltävä tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Johdanto

[Klusterointi](https://doi.org/10.1007/978-0-387-30164-8_124) on erittäin hyödyllistä aineiston tutkimisessa. Katsotaan, auttaako se löytämään trendejä ja malleja siinä, miten nigerialaiset kuuntelevat musiikkia.

✅ Mieti hetki klusteroinnin käyttötarkoituksia. Tosielämässä klusterointia tapahtuu aina, kun sinulla on kasa pyykkiä ja sinun täytyy lajitella perheenjäsentesi vaatteet 🧦👕👖🩲. Datatieteessä klusterointia käytetään esimerkiksi analysoitaessa käyttäjän mieltymyksiä tai määritettäessä luokittelemattoman aineiston ominaisuuksia. Klusterointi auttaa tavallaan löytämään järjestystä kaaoksesta, kuten sukkalaatikosta.

[![Johdanto koneoppimiseen](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Katso video napsauttamalla yllä olevaa kuvaa: MIT:n John Guttag esittelee klusterointia

Ammatillisessa yhteydessä klusterointia voidaan käyttää esimerkiksi markkinoiden segmentointiin ja sen määrittämiseen, mitä tuotteita minkäkin ikäryhmän edustajat ostavat. Toinen käyttötarkoitus on poikkeamien havaitseminen, esimerkiksi petosten tunnistaminen luottokorttitapahtumien aineistosta. Klusteroinnilla voi myös etsiä kasvaimia lääketieteellisten kuvausten joukosta. 

✅ Mieti hetki, missä olet voinut kohdata klusterointia tosielämässä esimerkiksi pankki-, verkkokauppa- tai yritysympäristössä.

> 🎓 Mielenkiintoista kyllä, klusterianalyysi sai alkunsa antropologian ja psykologian aloilla 1930-luvulla. Voitko kuvitella, mihin sitä on voitu käyttää?

Sitä voisi käyttää myös hakutulosten ryhmittelyyn esimerkiksi ostoslinkkien, kuvien tai arvostelujen mukaan. Klusterointi on hyödyllistä, kun sinulla on suuri aineisto, jota haluat supistaa ja analysoida tarkemmin. Tekniikan avulla voidaan siis oppia aineistosta ennen muiden mallien rakentamista.

✅ Kun aineistosi on järjestetty klustereihin, määrität sille klusteritunnuksen. Tämä tekniikka voi olla hyödyllinen aineiston yksityisyyden säilyttämisessä: voit viitata datapisteeseen sen klusteritunnuksella paljastavampien tunnistetietojen sijaan. Keksitkö muita syitä, miksi viittaisit klusterin tunnukseen etkä muihin klusterin ominaisuuksiin sen tunnistamiseksi?

Syvennä ymmärrystäsi klusterointitekniikoista tässä [oppimismoduulissa](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Klusteroinnin aloittaminen

[Scikit-learn tarjoaa laajan valikoiman](https://scikit-learn.org/stable/modules/clustering.html) klusterointimenetelmiä. Valitsemasi menetelmä riippuu käyttötapauksestasi. Dokumentaation mukaan kullakin menetelmällä on erilaisia etuja. Tässä on yksinkertaistettu taulukko Scikit-learnin tukemista menetelmistä ja niiden sopivista käyttötapauksista:

| Menetelmän nimi                  | Käyttötapaus                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | yleiskäyttöinen, induktiivinen                                             |
| Affinity propagation         | useita epätasaisia klustereita, induktiivinen                                       |
| Mean-shift                   | useita epätasaisia klustereita, induktiivinen                                       |
| Spectral clustering          | muutama tasainen klusteri, transduktiivinen                                       |
| Ward hierarchical clustering | useita rajoitettuja klustereita, transduktiivinen                               |
| Agglomerative clustering     | useita rajoitettuja klustereita, ei-euklidiset etäisyydet, transduktiivinen               |
| DBSCAN                       | ei-tasomainen geometria, epätasaiset klusterit, transduktiivinen                       |
| OPTICS                       | ei-tasomainen geometria, epätasaiset klusterit, joiden tiheys vaihtelee, transduktiivinen |
| Gaussian mixtures            | tasomainen geometria, induktiivinen                                               |
| BIRCH                        | suuri aineisto, jossa on poikkeavia havaintoja, induktiivinen                                 |

> 🎓 Klustereiden muodostamistapa liittyy vahvasti siihen, miten keräämme datapisteitä ryhmiksi. Tutustutaanpa muutamiin käsitteisiin:
>
> 🎓 ['Transduktiivinen' ja 'induktiivinen'](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transduktiivinen päättely johdetaan havaituista harjoitustapauksista, jotka vastaavat tiettyjä testitapauksia. Induktiivinen päättely johdetaan harjoitustapauksista, joiden perusteella luodaan yleisiä sääntöjä, joita vasta sitten sovelletaan testitapauksiin. 
> 
> Esimerkki: Kuvittele, että sinulla on aineisto, josta vain osa on luokiteltu. Osa on 'vinyylilevyjä', osa 'CD-levyjä' ja osa tyhjiä. Tehtäväsi on antaa luokitukset tyhjille. Jos valitset induktiivisen lähestymistavan, koulutat mallin etsimään 'vinyylilevyjä' ja 'CD-levyjä' ja sovellat näitä luokituksia luokittelemattomaan aineistoosi. Tällä lähestymistavalla on vaikeuksia luokitella kohteita, jotka ovatkin kasetteja. Transduktiivinen lähestymistapa puolestaan käsittelee tätä tuntematonta aineistoa tehokkaammin, sillä se ryhmittelee samankaltaiset kohteet yhteen ja antaa sitten ryhmälle luokituksen. Tässä tapauksessa klusterit voisivat vastata 'pyöreitä musiikkiesineitä' ja 'nelikulmaisia musiikkiesineitä'. 
> 
> 🎓 ['Ei-tasomainen' ja 'tasomainen' geometria](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Matemaattisesta terminologiasta johdettu ilmaus ei-tasomainen ja tasomainen geometria viittaa siihen, miten pisteiden väliset etäisyydet mitataan joko 'tasomaisilla' ([euklidisilla](https://wikipedia.org/wiki/Euclidean_geometry)) tai 'ei-tasomaisilla' (ei-euklidisilla) geometrisilla menetelmillä. 
>
>'Tasomainen' viittaa tässä yhteydessä euklidiseen geometriaan, (josta osaa opetetaan 'tasogeometriana'), ja ei-tasomainen viittaa ei-euklidiseen geometriaan. Miten geometria liittyy koneoppimiseen? Koska molemmat alat pohjautuvat matematiikkaan, klusterien pisteiden välisten etäisyyksien mittaamiseen täytyy olla yhteinen tapa. Mittaaminen voidaan tehdä 'tasomaisesti' tai 'ei-tasomaisesti' aineiston luonteen mukaan. [Euklidiset etäisyydet](https://wikipedia.org/wiki/Euclidean_distance) mitataan kahden pisteen välisen janan pituutena. [Ei-euklidiset etäisyydet](https://wikipedia.org/wiki/Non-Euclidean_geometry) mitataan käyrää pitkin. Jos aineistosi visualisointi näyttää siltä, ettei se sijaitse tasossa, saatat tarvita erikoistuneen algoritmin sen käsittelyyn.
>
![Infografiikka tasomaisesta ja ei-tasomaisesta geometriasta](../../../../translated_images/fi/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografiikan tekijä: [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 ['Etäisyydet'](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Klusterit määritellään etäisyysmatriisin eli esimerkiksi pisteiden välisten etäisyyksien perusteella. Etäisyyttä voidaan mitata muutamalla tavalla. Euklidiset klusterit määritellään pistearvojen keskiarvon perusteella, ja niihin kuuluu 'sentroidi' eli keskipiste. Etäisyydet mitataan siis etäisyytenä tähän sentroidiin. Ei-euklidisissa etäisyyksissä puhutaan 'klustroideista', jotka ovat muita pisteitä lähimpänä olevia pisteitä. Klustroidit voidaan puolestaan määritellä monella tavalla.
> 
> 🎓 ['Rajoitteet'](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Rajoitteita hyödyntävä klusterointi](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) tuo 'puoliohjatun' oppimisen osaksi tätä ohjaamatonta menetelmää. Pisteiden väliset suhteet merkitään joko 'ei saa yhdistää' tai 'täytyy yhdistää', jolloin aineistolle asetetaan sääntöjä.
>
>Esimerkki: Jos algoritmin annetaan käsitellä vapaasti luokittelematonta tai osittain luokiteltua aineistoa, sen tuottamat klusterit voivat olla heikkolaatuisia. Yllä olevassa esimerkissä klusterit saattaisivat ryhmitellä yhteen 'pyöreitä musiikkiesineitä', 'nelikulmaisia musiikkiesineitä', 'kolmiomaisia esineitä' ja 'keksejä'. Jos aineistolle annetaan joitakin rajoitteita eli noudatettavia sääntöjä, kuten ("esineen on oltava muovia", "esineen on pystyttävä tuottamaan musiikkia") algoritmia voidaan näin 'rajoittaa' tekemään parempia valintoja.
> 
> 🎓 'Tiheys'
> 
> 'Kohinainen' aineisto katsotaan 'tiheäksi'. Sen klustereiden pisteiden väliset etäisyydet voivat tarkasteltaessa osoittautua tiheydeltään vaihteleviksi eli enemmän tai vähemmän 'ahtaiksi'. Tällainen aineisto on siksi analysoitava sopivalla klusterointimenetelmällä. [Tässä artikkelissa](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) havainnollistetaan K-Means-klusteroinnin ja HDBSCAN-algoritmien käytön eroa kohinaisen aineiston tutkimisessa, kun klustereiden tiheydet vaihtelevat.

## Klusterointialgoritmit

Klusterointialgoritmeja on yli 100, ja niiden käyttö riippuu käsiteltävän aineiston luonteesta. Tutustutaanpa joihinkin tärkeimpiin:

- **Hierarkkinen klusterointi**. Jos kohde luokitellaan sen perusteella, kuinka lähellä se on toista kohdetta, eikä kauempana olevaa kohdetta, klusterit muodostetaan niiden jäsenten etäisyyksien perusteella muihin kohteisiin. Scikit-learnin agglomeratiivinen klusterointi on hierarkkinen menetelmä.

   ![Infografiikka hierarkkisesta klusteroinnista](../../../../translated_images/fi/hierarchical.bf59403aa43c8c47.webp)
   > Infografiikan tekijä: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Sentroidiklusterointi**. Tässä suositussa algoritmissa valitaan ensin 'k' eli muodostettavien klustereiden määrä. Sen jälkeen algoritmi määrittää klusterin keskipisteen ja kokoaa datapisteitä sen ympärille. [K-means-klusterointi](https://wikipedia.org/wiki/K-means_clustering) on suosittu sentroidiklusteroinnin muoto. Keskipiste määritetään lähimmän keskiarvon perusteella, mistä menetelmän nimi tulee. Klusterin neliöetäisyys minimoidaan.

   ![Infografiikka sentroidiklusteroinnista](../../../../translated_images/fi/centroid.097fde836cf6c918.webp)
   > Infografiikan tekijä: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Jakaumapohjainen klusterointi**. Tilastolliseen mallinnukseen perustuvassa jakaumapohjaisessa klusteroinnissa määritetään todennäköisyys, jolla datapiste kuuluu klusteriin, ja piste sijoitetaan sen mukaisesti. Gaussiset sekoitusmallit kuuluvat tähän tyyppiin.

- **Tiheyspohjainen klusterointi**. Datapisteet sijoitetaan klustereihin niiden tiheyden eli toistensa ympärille ryhmittymisen perusteella. Ryhmästä kaukana olevia datapisteitä pidetään poikkeavina havaintoina tai kohinana. DBSCAN, Mean-shift ja OPTICS ovat tämän tyyppisiä klusterointimenetelmiä.

- **Ruudukkopohjainen klusterointi**. Moniulotteisia aineistoja varten luodaan ruudukko, ja aineisto jaetaan ruudukon soluihin, jolloin muodostuu klustereita.

## Harjoitus – klusteroi aineistosi

Klusterointitekniikka hyötyy suuresti asianmukaisesta visualisoinnista, joten aloitetaan visualisoimalla musiikkiaineistomme. Tämän harjoituksen avulla päätämme, mitkä klusterointimenetelmät sopivat parhaiten tämän aineiston luonteeseen.

1. Avaa [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) tiedosto tästä kansiosta.

1. Tuo `Seaborn` paketti laadukasta aineiston visualisointia varten.

    ```python
    !pip install seaborn
    ```

1. Lisää kappaleiden tiedot tiedostosta [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Lataa dataframe, jossa on kappaleita koskevia tietoja. Valmistaudu tutkimaan aineistoa tuomalla kirjastot ja tulostamalla aineiston sisältö:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Tarkista aineiston muutama ensimmäinen rivi:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Hanki tietoja dataframesta kutsumalla `info()`:

    ```python
    df.info()
    ```

   Tuloste näyttää tältä:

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

1. Tarkista vielä puuttuvien arvojen määrä kutsumalla `isnull()` ja varmistamalla, että summa on 0:

    ```python
    df.isnull().sum()
    ```

    Näyttää hyvältä:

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

1. Kuvaile dataa:

    ```python
    df.describe()
    ```

    |       | release_date | pituus      | suosio | tanssittavuus | akustisuus | energia   | instrumentaalisuus | elävän esityksen vaikutelma | äänekkyys  | puheenomaisuus | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | määrä | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | keskiarvo  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | keskihajonta   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | min   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | maks   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Jos käytämme klusterointia, ohjaamatonta menetelmää, joka ei edellytä nimettyä dataa, miksi esitämme tämän datan nimikkeiden kanssa? Niistä on hyötyä datan tutkimisvaiheessa, mutta klusterointialgoritmit eivät tarvitse niitä. Voit yhtä hyvin poistaa sarakeotsikot ja viitata dataan sarakenumeron perusteella. 

Tarkastele datan yleisiä arvoja. Huomaa, että suosio voi olla ”0”, mikä tarkoittaa kappaleita, joilla ei ole sijoitusta. Poistetaan ne pian.

1. Selvitä suosituimmat genret pylväskaavion avulla:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![suosituimmat](../../../../translated_images/fi/popular.9c48d84b3386705f.webp)

✅ Jos haluat nähdä lisää kärkisijoja, muuta top-parametrin arvo `[:5]` suuremmaksi tai poista se nähdäksesi kaikki.

Huomaa, että jos kärkigenreksi on merkitty ”Missing”, Spotify ei ole luokitellut sitä. Poistetaan siis se.

1. Poista puuttuvat tiedot suodattamalla ne pois

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Tarkista nyt genret uudelleen:

    ![most popular](../../../../translated_images/fi/all-genres.1d56ef06cefbfcd6.webp)

1. Kolme suosituinta genreä hallitsevat tätä tietojoukkoa selvästi. Keskitytään genreihin `afro dancehall`, `afropop`, ja `nigerian pop`, ja suodatetaan lisäksi tietojoukosta pois kaikki, joiden suosion arvo on 0 ((eli niitä ei ole luokiteltu suosion perusteella, joten ne voidaan tässä yhteydessä katsoa kohinaksi)):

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

1. Tee nopea testi selvittääksesi, korreloiko data erityisen vahvasti jollakin tavalla:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korrelaatiot](../../../../translated_images/fi/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Onko tässä tietojoukossa havaittavissa yhtenevyyttä kappaleen koetun suosion ja tanssittavuuden välillä? FacetGrid-kaavio näyttää samankeskisiä ympyröitä, jotka asettuvat kohdakkain genrestä riippumatta. Voisiko olla, että nigerialaisten musiikkimieltymykset yhtenevät tämän genren tietyn tanssittavuustason kohdalla?  

✅ Kokeile eri datapisteitä (energia, äänekkyys, puheenomaisuus) ja muita tai erilaisia musiikkigenrejä. Mitä voit selvittää? Katso `df.describe()` taulukosta, miten datapisteet jakautuvat yleisesti.

### Harjoitus – datan jakauma

Eroavatko nämä kolme genreä merkittävästi siinä, miten niiden tanssittavuus koetaan suosion perusteella?

1. Tarkastele kolmen suosituimman genren datan jakaumaa suosion ja tanssittavuuden suhteen valittujen x- ja y-akselien avulla.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Voit havaita samankeskisiä ympyröitä yleisen yhtymäkohdan ympärillä, mikä havainnollistaa pisteiden jakaumaa.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/fi/distribution.9be11df42356ca95.webp)

1. Luo hajontakaavio:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Samoilla akseleilla piirretty hajontakaavio näyttää samankaltaisen yhtenevyyden

    ![Facetgrid](../../../../translated_images/fi/facetgrid.9b2e65ce707eba1f.webp)

Klusteroinnissa hajontakaavioilla voidaan yleisesti havainnollistaa datan klustereita, joten tämän visualisointityypin hallitseminen on erittäin hyödyllistä. Seuraavassa oppitunnissa käytämme tätä suodatettua dataa k-means-klusterointiin löytääksemme datasta ryhmiä, jotka vaikuttavat menevän päällekkäin kiinnostavilla tavoilla.

---

## 🚀Haaste

Valmistele seuraavaa oppituntia varten kaavio erilaisista klusterointialgoritmeista, joita voit löytää ja käyttää tuotantoympäristössä. Millaisia ongelmia klusteroinnilla pyritään ratkaisemaan?

## [Oppitunnin jälkeinen tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Kertaus ja itseopiskelu

Kuten olemme oppineet, ennen klusterointialgoritmien käyttöä kannattaa ymmärtää tietojoukon luonne. Lue lisää aiheesta [täältä](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Tässä hyödyllisessä artikkelissa](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) käydään läpi, miten erilaiset klusterointialgoritmit käyttäytyvät erimuotoisten datan jakaumien yhteydessä.

## Tehtävä

[Tutustu muihin klusteroinnin visualisointitapoihin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->