# Panimula sa pag-cluster

Ang pag-cluster ay isang uri ng [Unsupervised Learning](https://wikipedia.org/wiki/Unsupervised_learning) na ipinapalagay na walang label ang isang dataset o hindi itinutugma ang mga input nito sa mga paunang itinakdang output. Gumagamit ito ng iba't ibang algorithm upang suriin ang walang-label na data at magbigay ng mga pagpapangkat batay sa mga padron na natutukoy nito sa data. 

[![No One Like You ng PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 I-click ang larawan sa itaas para manood ng video. Habang nag-aaral ka ng machine learning gamit ang pag-cluster, masiyahan sa ilang Nigerian Dance Hall na tugtugin—isa ito sa mga kantang mataas ang rating noong 2014 mula sa PSquare.

## [Pagsusulit bago ang leksiyon](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Panimula

[Pag-cluster](https://doi.org/10.1007/978-0-387-30164-8_124) ay lubhang kapaki-pakinabang sa paggalugad ng data. Tingnan natin kung makatutulong ito sa pagtuklas ng mga trend at padron sa paraan ng pakikinig ng mga Nigerian sa musika.

✅ Maglaan ng isang minuto para pag-isipan ang mga gamit ng pag-cluster. Sa totoong buhay, nangyayari ang pag-cluster kapag mayroon kang bunton ng labada at kailangan mong pagbukud-bukurin ang mga damit ng mga miyembro ng pamilya mo 🧦👕👖🩲. Sa data science, nagaganap ang pag-cluster kapag sinusubukang suriin ang mga kagustuhan ng isang user, o tukuyin ang mga katangian ng anumang dataset na walang label. Sa isang paraan, nakatutulong ang pag-cluster na bigyang-kahulugan ang kaguluhan, gaya ng isang kahon ng mga medyas.

[![Panimula sa ML](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 I-click ang larawan sa itaas para sa isang video: ipinapakilala ni John Guttag ng MIT ang pag-cluster

Sa isang propesyonal na kapaligiran, maaaring gamitin ang pag-cluster upang tukuyin ang mga bagay gaya ng paghahati-hati ng merkado, halimbawa, kung anong mga pangkat ng edad ang bumibili ng anong mga produkto. Maaari rin itong gamitin sa pagtukoy ng anomalya, halimbawa, upang matukoy ang pandaraya mula sa dataset ng mga transaksiyon sa credit card. O maaari mong gamitin ang pag-cluster upang matukoy ang mga tumor sa isang pangkat ng mga medical scan. 

✅ Pag-isipan sandali kung saan mo maaaring naranasan ang pag-cluster sa aktuwal na sitwasyon, sa isang bangko, e-commerce, o negosyo.

> 🎓 Kapansin-pansin na nagmula ang cluster analysis sa mga larangan ng Anthropology at Psychology noong dekada 1930. Naiisip mo ba kung paano ito maaaring ginamit?

Maaari mo rin itong gamitin sa pagpapangkat ng mga resulta ng paghahanap—halimbawa, ayon sa mga link sa pamimili, larawan, o review. Kapaki-pakinabang ang pag-cluster kapag malaki ang dataset na gusto mong paliitin at suriin nang mas detalyado, kaya magagamit ang paraang ito upang matuto tungkol sa data bago bumuo ng iba pang modelo.

✅ Kapag naayos na ang data mo sa mga cluster, bibigyan mo ito ng cluster Id. Kapaki-pakinabang ang paraang ito kapag pinangangalagaan ang privacy ng isang dataset; maaari mong tukuyin ang isang punto ng data gamit ang cluster id nito sa halip na gumamit ng mas madaling makakilalang impormasyon. May naiisip ka pa bang ibang dahilan kung bakit cluster Id ang gagamitin mo sa pagtukoy rito sa halip na ibang elemento ng cluster?

Palalimin ang iyong pag-unawa sa mga teknik ng pag-cluster sa [modyul na ito](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Pagsisimula sa pag-cluster

[Nag-aalok ang Scikit-learn ng malawak na hanay](https://scikit-learn.org/stable/modules/clustering.html) ng mga paraang magagamit sa pag-cluster. Nakadepende sa iyong gamit ang uri ng paraang pipiliin mo. Ayon sa dokumentasyon, may iba't ibang pakinabang ang bawat paraan. Narito ang pinasimpleng talahanayan ng mga paraang sinusuportahan ng Scikit-learn at ng mga angkop na gamit ng mga ito:

| Pangalan ng paraan                  | Gamit                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | pangkalahatang gamit, induktibo                                             |
| Affinity propagation         | maraming cluster na hindi magkakapantay, induktibo                                       |
| Mean-shift                   | maraming cluster na hindi magkakapantay, induktibo                                       |
| Spectral clustering          | kaunting cluster na magkakapantay, transduktibo                                       |
| Ward hierarchical clustering | maraming cluster na may mga limitasyon, transduktibo                               |
| Agglomerative clustering     | maraming cluster na may mga limitasyon, hindi Euclidean na mga distansiya, transduktibo               |
| DBSCAN                       | hindi patag na heometriya, hindi magkakapantay na mga cluster, transduktibo                       |
| OPTICS                       | hindi patag na heometriya, hindi magkakapantay na mga cluster na may pabagu-bagong densidad, transduktibo |
| Gaussian mixtures            | patag na heometriya, induktibo                                               |
| BIRCH                        | malaking dataset na may mga outlier, induktibo                                 |

> 🎓 Malaki ang kinalaman ng paraan ng pagbuo natin ng mga cluster sa kung paano natin pinagsasama-sama ang mga punto ng data. Talakayin natin ang ilang termino:
>
> 🎓 ['Transduktibo' at 'induktibo'](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Hinango ang transduktibong panghihinuha mula sa mga naobserbahang kaso sa pagsasanay na tumutugma sa mga partikular na kaso sa pagsubok. Hinango naman ang induktibong panghihinuha mula sa mga kaso sa pagsasanay na tumutugma sa mga pangkalahatang tuntunin, na saka lamang inilalapat sa mga kaso sa pagsubok. 
> 
> Halimbawa: Isipin mong mayroon kang dataset na bahagya lamang ang mga label. May ilang 'plaka', ilang 'CD', at may ilang walang label. Trabaho mong lagyan ng label ang mga walang label. Kung pipili ka ng induktibong paraan, sasanayin mo ang isang modelo upang maghanap ng mga 'plaka' at 'CD', at ilalapat ang mga label na iyon sa data mong walang label. Mahihirapan ang paraang ito sa pag-uuri ng mga bagay na 'cassette' pala. Sa kabilang banda, mas mahusay na napangangasiwaan ng transduktibong paraan ang hindi pamilyar na data dahil pinagsasama-sama nito ang magkakatulad na item at saka nilalagyan ng label ang isang pangkat. Sa kasong ito, maaaring katawanin ng mga cluster ang 'mga bilog na bagay na may kinalaman sa musika' at 'mga parisukat na bagay na may kinalaman sa musika'. 
> 
> 🎓 ['Hindi patag' at 'patag' na heometriya](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Nagmula sa terminolohiyang matematikal ang mga katagang hindi patag at patag na heometriya. Tumutukoy ang mga ito sa pagsukat ng mga distansiya sa pagitan ng mga punto gamit ang paraang 'patag' ([Euclidean](https://wikipedia.org/wiki/Euclidean_geometry)) o 'hindi patag' (hindi Euclidean) na mga pamamaraang heometriko. 
>
>Sa kontekstong ito, ang 'patag' ay tumutukoy sa Euclidean geometry (na ang ilang bahagi ay itinuturo bilang 'plane' geometry), samantalang ang hindi patag ay tumutukoy sa hindi Euclidean geometry. Ano ang kinalaman ng heometriya sa machine learning? Buweno, dahil parehong nakaugat sa matematika ang dalawang larangang ito, tiyak na may iisang paraan ng pagsukat ng mga distansiya sa pagitan ng mga punto sa mga cluster. Magagawa ito sa paraang 'patag' o 'hindi patag', depende sa katangian ng data. [Mga distansiyang Euclidean](https://wikipedia.org/wiki/Euclidean_distance) ay sinusukat bilang haba ng isang tuwid na segment ng linya sa pagitan ng dalawang punto. [Mga distansiyang hindi Euclidean](https://wikipedia.org/wiki/Non-Euclidean_geometry) ay sinusukat sa kahabaan ng isang kurba. Kung kapag inilalarawan sa larawan ay tila wala sa isang patag na ibabaw ang data mo, maaaring kailanganin mong gumamit ng espesyalisadong algorithm upang mapangasiwaan ito.
>
![Infograpiko ng Patag at Hindi Patag na Heometriya](../../../../translated_images/tl/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infograpiko ni [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 ['Mga distansiya'](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Tinutukoy ang mga cluster batay sa kanilang distance matrix, halimbawa, sa mga distansiya sa pagitan ng mga punto. May ilang paraan para sukatin ang distansiyang ito. Tinutukoy ang mga Euclidean cluster batay sa average ng mga halaga ng punto, at naglalaman ang mga ito ng 'centroid' o gitnang punto. Kaya sinusukat ang mga distansiya batay sa layo mula sa centroid na iyon. Tumutukoy naman ang mga distansiyang hindi Euclidean sa mga 'clustroid'—ang puntong pinakamalapit sa iba pang mga punto. May iba't ibang paraan ng pagtukoy sa mga clustroid.
> 
> 🎓 ['May mga limitasyon'](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Ipinapasok ng constrained clustering](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) ang 'semi-supervised' na pagkatuto sa paraang ito na walang superbisyon. Nilalagyan ng markang 'hindi maaaring iugnay' o 'dapat iugnay' ang mga ugnayan sa pagitan ng mga punto upang maipatupad ang ilang tuntunin sa dataset.
>
>Halimbawa: Kung hahayaang magpatakbo ang isang algorithm sa isang pangkat ng data na walang label o may bahagyang label, maaaring hindi maganda ang kalidad ng mga cluster na mabubuo nito. Sa halimbawang nasa itaas, maaaring pagsama-samahin ng mga cluster ang 'mga bilog na bagay na may kinalaman sa musika', 'mga parisukat na bagay na may kinalaman sa musika', 'mga tatsulok na bagay' at 'mga biskwit'. Kung bibigyan ito ng ilang limitasyon o tuntuning susundin ("dapat gawa sa plastik ang item", "dapat nakakalikha ng musika ang item") makatutulong ito na 'limitahan' ang algorithm upang makagawa ito ng mas mahuhusay na pagpili.
> 
> 🎓 'Densidad'
> 
> Itinuturing na 'siksik' ang data na 'maingay'. Kapag sinuri, maaaring mas siksik o mas maluwag ang pagitan ng mga punto sa bawat cluster nito. Kaya kailangang suriin ang data na ito gamit ang angkop na paraan ng pag-cluster. [Ipinakikita ng artikulong ito](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) ang pagkakaiba ng paggamit ng K-Means clustering at mga HDBSCAN algorithm sa paggalugad ng maingay na dataset na hindi magkakapantay ang densidad ng mga cluster.

## Mga algorithm sa pag-cluster

May mahigit 100 algorithm sa pag-cluster, at nakadepende sa katangian ng data na mayroon ka kung paano gagamitin ang mga ito. Talakayin natin ang ilan sa mga pangunahing algorithm:

- **Hierarchical clustering**. Kung inuuri ang isang bagay batay sa kalapitan nito sa isang bagay na malapit, sa halip na sa isang mas malayong bagay, nabubuo ang mga cluster batay sa distansiya ng mga miyembro nito mula sa iba pang mga bagay. Hierarchical ang agglomerative clustering ng Scikit-learn.

   ![Infograpiko ng Hierarchical clustering](../../../../translated_images/tl/hierarchical.bf59403aa43c8c47.webp)
   > Infograpiko ni [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Centroid clustering**. Kailangang piliin sa sikat na algorithm na ito ang 'k', o ang bilang ng mga cluster na bubuuin. Pagkatapos, tutukuyin ng algorithm ang gitnang punto ng isang cluster at titipunin ang data sa paligid ng puntong iyon. [K-means clustering](https://wikipedia.org/wiki/K-means_clustering) ay isang popular na uri ng centroid clustering. Tinutukoy ang gitna batay sa pinakamalapit na mean, kaya iyon ang pinagmulan ng pangalan nito. Pinaliliit nito ang squared distance mula sa cluster.

   ![Infograpiko ng Centroid clustering](../../../../translated_images/tl/centroid.097fde836cf6c918.webp)
   > Infograpiko ni [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Distribution-based clustering**. Batay sa estadistikal na pagmomodelo, nakatuon ang distribution-based clustering sa pagtukoy sa posibilidad na kabilang sa isang cluster ang isang punto ng data, at itinatalaga ito nang naaayon. Kabilang sa uring ito ang mga Gaussian mixture method.

- **Density-based clustering**. Itinatalaga ang mga punto ng data sa mga cluster batay sa densidad ng mga ito, o sa pagpapangkat-pangkat ng mga ito sa isa't isa. Itinuturing na mga outlier o ingay ang mga puntong malayo sa pangkat. Kabilang sa uring ito ng pag-cluster ang DBSCAN, Mean-shift at OPTICS.

- **Grid-based clustering**. Para sa mga multidimensiyonal na dataset, gumagawa ng grid at hinahati ang data sa mga cell nito, at sa gayon ay nabubuo ang mga cluster.

## Ehersisyo - i-cluster ang iyong data

Malaki ang naitutulong ng wastong pagsasalarawan sa pag-cluster bilang isang teknik, kaya simulan na nating ilarawan sa graph ang data natin tungkol sa musika. Tutulungan tayo ng ehersisyong ito na magpasya kung aling mga paraan ng pag-cluster ang pinakaangkop sa katangian ng data na ito.

1. Buksan ang [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) file sa folder na ito.

1. I-import ang `Seaborn` package para sa mahusay na pagsasalarawan ng data.

    ```python
    !pip install seaborn
    ```

1. Idagdag ang data ng mga kanta mula sa [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Mag-load ng dataframe na may ilang impormasyon tungkol sa mga kanta. Ihanda ang sarili sa paggalugad sa data na ito sa pamamagitan ng pag-import ng mga library at pagpapakita ng data:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Tingnan ang unang ilang linya ng data:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Kumuha ng ilang impormasyon tungkol sa dataframe sa pamamagitan ng pagtawag sa `info()`:

    ```python
    df.info()
    ```

   Ganito ang magiging hitsura ng output:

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

1. Suriin kung may mga null na value sa pamamagitan ng pagtawag sa `isnull()` at tiyaking 0 ang kabuuan:

    ```python
    df.isnull().sum()
    ```

    Mukhang maayos:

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

1. Ilarawan ang datos:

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

> 🤔 Kung clustering ang ginagawa natin—isang unsupervised na paraan na hindi nangangailangan ng may label na datos—bakit natin ipinapakita ang datos na ito na may mga label? Kapaki-pakinabang ang mga ito sa yugto ng paggalugad sa datos, pero hindi naman kailangan para gumana ang mga clustering algorithm. Maaari mo ring alisin ang mga header ng column at tukuyin ang datos gamit ang numero ng column. 

Tingnan ang mga pangkalahatang value ng datos. Tandaan na maaaring '0' ang popularity, na nagpapakita ng mga kantang walang ranggo. Alisin natin ang mga iyon maya-maya.

1. Gumamit ng barplot para malaman kung alin ang mga pinakasikat na genre:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![pinakasikat](../../../../translated_images/tl/popular.9c48d84b3386705f.webp)

✅ Kung gusto mong makita ang higit pang nangungunang value, baguhin ang top `[:5]` sa mas malaking value, o alisin ito para makita ang lahat.

Tandaan, kapag 'Missing' ang nakasaad na nangungunang genre, nangangahulugan itong hindi ito inuri ng Spotify, kaya alisin natin ito.

1. Alisin ang nawawalang datos sa pamamagitan ng pag-filter dito

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Suriin muli ang mga genre:

    ![most popular](../../../../translated_images/tl/all-genres.1d56ef06cefbfcd6.webp)

1. Malaki ang lamang ng tatlong nangungunang genre, na siyang nangingibabaw sa dataset na ito. Ituon natin ang pansin sa `afro dancehall`, `afropop`at `nigerian pop`at i-filter din ang dataset para alisin ang anumang may 0 na value ng popularity (na nangangahulugang hindi ito inuri batay sa popularity sa dataset at maituturing itong ingay para sa mga layunin natin):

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

1. Magsagawa ng mabilisang pagsusuri para malaman kung may partikular na malakas na ugnayan sa datos:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![mga ugnayan](../../../../translated_images/tl/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

May pagkakatugma ba sa dataset na ito sa pagitan ng pinaniniwalaang popularity ng isang kanta at ng danceability nito? Ipinapakita ng FacetGrid na may magkakabilog na bilog na magkakahanay, anuman ang genre. Posible kayang nagkakatugma ang panlasa ng mga Nigerian sa isang partikular na antas ng danceability para sa genre na ito?  

✅ Subukan ang iba't ibang punto ng datos (energy, loudness, speechiness) at iba pa, o kaya'y ibang mga genre ng musika. Ano ang matutuklasan mo? Tingnan ang `df.describe()` talahanayan para makita ang pangkalahatang pagkakakalat ng mga punto ng datos.

### Ehersisyo - distribusyon ng datos

Malaki ba ang pagkakaiba ng tatlong genre na ito sa pananaw sa danceability, batay sa popularity ng mga ito?

1. Suriin ang distribusyon ng datos ng tatlong nangungunang genre natin para sa popularity at danceability sa itinakdang x at y axis.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Makikita mo ang magkakabilog na bilog sa paligid ng pangkalahatang punto ng pagkakatagpo, na nagpapakita ng distribusyon ng mga punto.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/tl/distribution.9be11df42356ca95.webp)

1. Gumawa ng scatter plot:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Nagpapakita ang scatterplot na may parehong mga axis ng katulad na padron ng pagkakatagpo

    ![Facetgrid](../../../../translated_images/tl/facetgrid.9b2e65ce707eba1f.webp)

Sa pangkalahatan, maaari kang gumamit ng mga scatterplot para ipakita ang mga kumpol ng datos sa clustering, kaya lubhang kapaki-pakinabang na matutuhan ang ganitong uri ng visualization. Sa susunod na aralin, gagamitin natin ang na-filter na datos na ito at ang k-means clustering para tuklasin ang mga pangkat ng datos na tila nagsasapawan sa mga kawili-wiling paraan.

---

## 🚀 Hamon

Bilang paghahanda para sa susunod na aralin, gumawa ng tsart tungkol sa iba't ibang clustering algorithm na maaari mong matuklasan at gamitin sa isang production environment. Anong mga uri ng problema ang nilalayong tugunan ng clustering?

## [Pagsusulit pagkatapos ng lektura](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Pagbabalik-aral at Sariling Pag-aaral

Gaya ng natutuhan natin, magandang unawain muna ang katangian ng iyong dataset bago maglapat ng mga clustering algorithm. Magbasa pa tungkol sa paksang ito [dito](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Ipinapaliwanag sa kapaki-pakinabang na artikulong ito](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) ang iba't ibang paraan ng pagkilos ng iba't ibang clustering algorithm batay sa iba't ibang hugis ng datos.

## Takdang-aralin

[Magsaliksik ng iba pang visualization para sa clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->