# Johdanto luokitteluun

Näillä neljällä oppitunnilla tutustut klassisen koneoppimisen keskeiseen osa-alueeseen – _luokitteluun_. Käymme läpi erilaisten luokittelualgoritmien käyttöä aineistolla, joka käsittelee kaikkia Aasian ja Intian loistavia keittiöitä. Toivottavasti sinulla on nälkä!

![vain ripaus!](../../../../translated_images/fi/pinch.1b035ec9ba7e0d40.webp)

> Juhlista näillä oppitunneilla yleisaasialaisia keittiöitä! Kuva: [Jen Looper](https://twitter.com/jenlooper)

Luokittelu on eräs [ohjatun oppimisen](https://wikipedia.org/wiki/Supervised_learning) muoto, jolla on paljon yhteistä regressiomenetelmien kanssa. Jos koneoppimisessa on kyse arvojen tai nimien ennustamisesta asioille aineistojen avulla, luokittelu jakautuu yleensä kahteen ryhmään: _binääriluokittelu_ ja _moniluokkaluokittelu_.

[![Johdanto luokitteluun](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Napsauta yllä olevaa kuvaa katsoaksesi videon: MIT:n John Guttag esittelee luokittelua

Muista:

- **Lineaarinen regressio** auttoi ennustamaan muuttujien välisiä suhteita ja tekemään tarkkoja ennusteita siitä, mihin uusi datapiste sijoittuisi suhteessa kyseiseen suoraan. Voit siis esimerkiksi ennustaa, _mikä kurpitsan hinta olisi syyskuussa verrattuna joulukuuhun_, esimerkiksi.
- **Logistinen regressio** auttoi löytämään ”binääriluokkia”: tässä hintapisteessä, _onko tämä kurpitsa oranssi vai ei-oranssi_?

Luokittelussa käytetään erilaisia algoritmeja datapisteen tunnisteen tai luokan määrittämiseen. Tarkastellaan tätä keittiöaineistoa ja selvitetään, voimmeko ainesosaryhmää havainnoimalla päätellä, mistä keittiöstä se on peräisin.

## [Ennakkotesti](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Tämä oppitunti on saatavilla R-kielellä!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Johdanto

Luokittelu on yksi koneoppimistutkijan ja datatieteilijän perustehtävistä. Yksinkertaisesta binääriarvon luokittelusta (”Onko tämä sähköposti roskapostia vai ei?”)aina monimutkaiseen kuvien luokitteluun ja segmentointiin konenäön avulla, datan lajittelu luokkiin ja sitä koskevien kysymysten esittäminen on aina hyödyllistä.

Tieteellisemmin ilmaistuna luokittelumenetelmäsi luo ennustavan mallin, jonka avulla voit kuvata syötemuuttujien ja tulosmuuttujien välisen suhteen.

![binääri- ja moniluokkaluokittelu](../../../../translated_images/fi/binary-multiclass.b56d0c86c81105a6.webp)

> Binääri- ja moniluokkaongelmat, joita luokittelualgoritmien on käsiteltävä. Infografiikan tekijä [Jen Looper](https://twitter.com/jenlooper)

Ennen kuin aloitamme datan puhdistamisen, visualisoinnin ja valmistelun koneoppimistehtäviä varten, tutustutaan hieman eri tapoihin, joilla koneoppimista voidaan hyödyntää datan luokittelussa.

Perustuu [tilastotieteeseen](https://wikipedia.org/wiki/Statistical_classification)klassisessa koneoppimisessa tehtävässä luokittelussa käytetään piirteitä, kuten `smoker`, `weight`ja `age` määrittämään _todennäköisyyttä sairastua X-tautiin_. Ohjatun oppimisen tekniikkana, samoin kuin aiemmin tekemissäsi regressioharjoituksissa, tässä datasi on merkitty luokilla ja koneoppimisalgoritmit käyttävät näitä merkintöjä luokkien luokitteluun ja ennustamiseen (eli ”piirteet”) aineistosta ja niiden osoittamiseksi ryhmään tai tulokseen.

✅ Kuvittele hetki keittiöitä käsittelevää aineistoa. Mihin kysymyksiin moniluokkamalli voisi vastata? Entä binäärimalli? Entä jos haluaisit selvittää, käytetäänkö tietyssä keittiössä todennäköisesti sarviapilaa? Entä jos haluaisit selvittää, voisitko valmistaa tyypillisen intialaisen ruoan, jos saisit lahjaksi ruokakassin, joka on täynnä tähtianista, artisokkia, kukkakaalia ja piparjuurta?

[![Hulluja yllätyskoreja](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Napsauta yllä olevaa kuvaa katsoaksesi videon. Chopped-ohjelman koko idea perustuu ”yllätyskoriin”, jossa kokkien on valmistettava ruoka satunnaisesti valituista ainesosista. Koneoppimismalli olisi varmasti auttanut!

## Hei, luokitin

Tähän keittiöaineistoon liittyvä kysymys on itse asiassa **moniluokkainen kysymys**, sillä käsiteltävänä on useita mahdollisia kansallisia keittiöitä. Mihin näistä monista luokista ainesoserä sopii?

Scikit-learn tarjoaa useita erilaisia algoritmeja datan luokitteluun ongelman tyypin mukaan. Seuraavilla kahdella oppitunnilla opit useista näistä algoritmeista.

## Harjoitus – datan puhdistaminen ja tasapainottaminen

Ensimmäinen tehtävä ennen projektin aloittamista on puhdistaa data ja selvittää, miten sitä voi **tasapainottaa** . Aloita tämän kansion juurihakemistossa olevasta tyhjästä _notebook.ipynb_ tiedostosta.

Asenna ensin [imblearn](https://imbalanced-learn.org/stable/). Tämä on Scikit-learn-paketti, jonka avulla voit tasapainottaa dataa paremmin (opit tästä tehtävästä lisää hetken kuluttua).

1. Asenna `imblearn`suorittamalla `pip install`esimerkiksi näin:

    ```python
    pip install imblearn
    ```

1. Tuo paketit, joita tarvitset datan tuomiseen ja visualisointiin. Tuo myös `SMOTE` from `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Nyt olet valmis lukemaan datan seuraavaksi.

1. Seuraavaksi tuodaan data:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Käyttämällä `read_csv()` luet csv-tiedoston sisällön _cusines.csv_ ja sijoitat sen muuttujaan `df`.

1. Tarkista datan muoto:

    ```python
    df.head()
    ```

   Ensimmäiset viisi riviä näyttävät tältä:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Hae tietoja tästä datasta kutsumalla `info()`:

    ```python
    df.info()
    ```

    Tuloste näyttää tältä:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Harjoitus – keittiöaineistoon tutustuminen

Nyt työ alkaa muuttua kiinnostavammaksi. Selvitetään datan jakautuminen keittiöittäin 

1. Piirrä data pylväinä kutsumalla `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![keittiöaineiston jakauma](../../../../translated_images/fi/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Selvitä, kuinka paljon dataa kustakin keittiöstä on saatavilla, ja tulosta tiedot:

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

    tuloste näyttää tältä:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Ainesosien selvittäminen

Nyt voit tutkia dataa syvemmin ja selvittää, mitkä ovat kunkin keittiön tyypillisiä ainesosia. Siivoa pois toistuva data, joka aiheuttaa sekaannusta keittiöiden välillä, joten tutustutaan tähän ongelmaan.

1. Luo funktio `create_ingredient()` Pythonissa ainesosien DataFrame-taulukon luomiseksi. Funktio aloittaa pudottamalla pois hyödyttömän sarakkeen ja järjestää ainesosat niiden lukumäärän mukaan:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Nyt voit käyttää tätä funktiota saadaksesi käsityksen kunkin keittiön kymmenestä suosituimmasta ainesosasta.

1. Kutsu funktiota `create_ingredient()` ja piirrä kuvaaja kutsumalla `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thaimaalainen](../../../../translated_images/fi/thai.0269dbab2e78bd38.webp)

1. Tee sama japanilaiselle datalle:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japanilainen](../../../../translated_images/fi/japanese.30260486f2a05c46.webp)

1. Seuraavaksi kiinalaiset ainesosat:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![kiinalainen](../../../../translated_images/fi/chinese.e62cafa5309f111a.webp)

1. Piirrä kuvaaja intialaisista ainesosista:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![intialainen](../../../../translated_images/fi/indian.2c4292002af1a1f9.webp)

1. Piirrä lopuksi kuvaaja korealaisista ainesosista:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![korealainen](../../../../translated_images/fi/korean.4a4f0274f3d9805a.webp)

1. Poista nyt yleisimmät ainesosat, jotka sekoittavat eri keittiöt keskenään, kutsumalla `drop()`: 

   Kaikki rakastavat riisiä, valkosipulia ja inkivääriä!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Tasapainota aineisto

Nyt kun olet puhdistanut datan, käytä [SMOTEa](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) – ”Synthetic Minority Over-sampling Technique” – tasapainottaaksesi sen.

Tämä on vain havainnollistus: tallennamme puhdistetun alkuperäisen datan, emme näitä synteettisiä näytteitä. Seuraavilla oppitunneilla jaa data ensin osiin ja käytä SMOTEa vain opetusjoukkoon. Uudelleenotanta ennen jakoa vuotaa tietoa opetus- ja testinäytteiden välillä ja voi paisuttaa arviointituloksia. Testijoukossa tulisi olla vain alkuperäisiä näytteitä niiden luonnollisessa luokkajakaumassa. Ristiinvalidoinnissa käytä `imblearn` pipelinea, jotta SMOTE suoritetaan vain kunkin opetusjaon sisällä.

1. Kutsu `fit_resample()`, tämä strategia luo uusia näytteitä interpoloimalla.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Datan tasapainottaminen parantaa luokittelun tuloksia. Mieti binääriluokittelua. Jos suurin osa datastasi kuuluu yhteen luokkaan, koneoppimismalli ennustaa tätä luokkaa useammin vain siksi, että siitä on enemmän dataa. Datan tasapainottaminen korjaa vinoutunutta dataa ja auttaa poistamaan tämän epätasapainon. 

1. Nyt voit tarkistaa tunnisteiden määrät ainesosittain:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Tuloste näyttää tältä:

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

    Data on siistiä ja puhdasta, tasapainossa ja erittäin herkullista! 

1. Viimeinen vaihe on yhdistää alkuperäiset tunnisteet ja puhdistetut piirteet säilyttäen epätasapainoinen data tulevia oppitunteja varten:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Voit vielä tarkastella dataa käyttämällä `cleaned_df.head()` ja `cleaned_df.info()`. Tallenna tästä datasta kopio tulevia oppitunteja varten:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Tämä uusi CSV-tiedosto löytyy nyt datakansion juurihakemistosta.

---

## 🚀Haaste

Tämä opetussuunnitelma sisältää useita kiinnostavia aineistoja. Tutki `data` kansioita ja katso, sisältääkö jokin niistä binääri- tai moniluokkaluokitteluun sopivia aineistoja. Millaisia kysymyksiä esittäisit tästä aineistosta?

## [Jälkitesti](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Kertaus ja itsenäinen opiskelu

Tutustu SMOTEn ohjelmointirajapintaan. Mihin käyttötapauksiin se sopii parhaiten? Mitä ongelmia se ratkaisee?

## Tehtävä 

[Tutustu luokittelumenetelmiin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->