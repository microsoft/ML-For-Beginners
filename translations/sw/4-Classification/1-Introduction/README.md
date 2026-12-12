# Utangulizi wa uainishaji

Katika masomo haya manne, utachunguza lengo kuu la ujifunzaji wa mashine wa kawaida - _uainishaji_. Tutapitia matumizi ya algoriti mbalimbali za uainishaji kwa kutumia seti ya data kuhusu vyakula vyote bora vya Asia na India. Tunatumaini una njaa!

![chumvi kidogo!](../../../../translated_images/sw/pinch.1b035ec9ba7e0d40.webp)

> Sherehekea vyakula vya Asia nzima katika masomo haya! Picha na [Jen Looper](https://twitter.com/jenlooper)

Uainishaji ni aina ya [ujifunzaji unaosimamiwa](https://wikipedia.org/wiki/Supervised_learning) ambayo inafanana sana na mbinu za urejeshi. Ikiwa ujifunzaji wa mashine unahusu kutabiri thamani au majina ya vitu kwa kutumia seti za data, basi uainishaji kwa ujumla huangukia katika makundi mawili: _uainishaji wa jozi_ na _uainishaji wa madarasa mengi_.

[![Utangulizi wa uainishaji](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Bofya picha hapo juu kwa video: John Guttag wa MIT anatanguliza uainishaji

Kumbuka:

- **Urejeshi wa mstari** ulikusaidia kutabiri uhusiano kati ya vigeu na kufanya utabiri sahihi kuhusu mahali ambapo nukta mpya ya data ingeangukia ikilinganishwa na mstari huo. Kwa mfano, ungeweza kutabiri _bei ya boga mwezi Septemba ikilinganishwa na Desemba_, kwa mfano.
- **Urejeshi wa lojistiki** ulikusaidia kugundua "makundi ya jozi": kwa bei hii, _boga hili lina rangi ya chungwa au halina_?

Uainishaji hutumia algoriti mbalimbali kubaini njia nyingine za kutambua lebo au darasa la nukta ya data. Tufanye kazi na data hii ya vyakula ili kuona kama, kwa kuchunguza kundi la viungo, tunaweza kubaini asili ya vyakula hivyo.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Somo hili linapatikana katika R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Utangulizi

Uainishaji ni mojawapo ya shughuli kuu za mtafiti wa ujifunzaji wa mashine na mwanasayansi wa data. Kuanzia uainishaji rahisi wa thamani ya jozi ("je, barua pepe hii ni taka au si taka?"), hadi uainishaji na ugawaji wa picha changamano kwa kutumia maono ya kompyuta, daima ni muhimu kuweza kupanga data katika madarasa na kuuliza maswali kuihusu.

Kwa kueleza mchakato huu kwa njia ya kisayansi zaidi, mbinu yako ya uainishaji huunda modeli ya utabiri inayokuwezesha kuchora uhusiano kati ya vigeu vya ingizo na vigeu vya matokeo.

![uainishaji wa jozi dhidi ya madarasa mengi](../../../../translated_images/sw/binary-multiclass.b56d0c86c81105a6.webp)

> Matatizo ya jozi dhidi ya madarasa mengi ambayo algoriti za uainishaji hushughulikia. Infografia na [Jen Looper](https://twitter.com/jenlooper)

Kabla ya kuanza kusafisha data yetu, kuichora kwa taswira, na kuitayarisha kwa kazi zetu za ML, tujifunze kidogo kuhusu njia mbalimbali ambazo ujifunzaji wa mashine unaweza kutumiwa kuainisha data.

Imetokana na [takwimu](https://wikipedia.org/wiki/Statistical_classification), uainishaji kwa kutumia ujifunzaji wa mashine wa kawaida hutumia vipengele, kama vile `smoker`, `weight`, na `age` ili kubaini _uwezekano wa kupata ugonjwa X_. Kama mbinu ya ujifunzaji unaosimamiwa inayofanana na mazoezi ya urejeshi uliyofanya awali, data yako ina lebo na algoriti za ML hutumia lebo hizo kuainisha na kutabiri madarasa (au 'vipengele') vya seti ya data na kuvikabidhi kwa kundi au matokeo.

✅ Chukua muda kufikiria seti ya data kuhusu vyakula. Modeli ya madarasa mengi ingeweza kujibu nini? Modeli ya jozi ingeweza kujibu nini? Vipi kama ungetaka kubaini iwapo kuna uwezekano wa chakula fulani kutumia fenugreek? Vipi kama ungetaka kuona kama, ukipewa mfuko wa mboga uliojaa anise ya nyota, artichoke, koliflawa na horseradish, ungeweza kutengeneza mlo wa kawaida wa Kihindi?

[![Vikapu vya ajabu vya fumbo](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Bofya picha hapo juu kwa video. Kiini kizima cha kipindi cha 'Chopped' ni 'kikapu cha fumbo' ambamo wapishi hulazimika kutengeneza chakula kutokana na chaguo la nasibu la viungo. Hakika modeli ya ML ingesaidia!

## Hujambo, 'kiainishaji'

Swali tunalotaka kuuliza kuhusu seti hii ya data ya vyakula kwa kweli ni **swali la madarasa mengi**, kwa kuwa tuna vyakula kadhaa vya kitaifa vinavyowezekana vya kuchunguza. Kwa kupewa kundi la viungo, data italingana na darasa lipi kati ya haya mengi?

Scikit-learn hutoa algoriti mbalimbali za kutumia kuainisha data, kutegemea aina ya tatizo unalotaka kutatua. Katika masomo mawili yanayofuata, utajifunza kuhusu baadhi ya algoriti hizi.

## Zoezi - safisha na sawazisha data yako

Kazi ya kwanza, kabla ya kuanza mradi huu, ni kusafisha data yako na kuchunguza jinsi ya **kusawazisha** data hiyo. Anza na faili tupu ya _notebook.ipynb_ iliyo kwenye mzizi wa folda hii.

Kitu cha kwanza kusakinisha ni [imblearn](https://imbalanced-learn.org/stable/). Hiki ni kifurushi cha Scikit-learn kitakachokuwezesha kusawazisha data vizuri zaidi (utajifunza zaidi kuhusu kazi hii baada ya muda mfupi).

1. Ili kusakinisha `imblearn`, endesha `pip install`, kama hivi:

    ```python
    pip install imblearn
    ```

1. Leta vifurushi unavyohitaji ili kuleta data yako na kuichora kwa taswira; pia leta `SMOTE` kutoka `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Sasa uko tayari kusoma na kuleta data katika hatua inayofuata.

1. Kazi inayofuata ni kuleta data:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Kwa kutumia `read_csv()` utasoma maudhui ya faili ya csv _cusines.csv_ na kuiweka kwenye kigezo `df`.

1. Angalia umbo la data:

    ```python
    df.head()
    ```

   Safu tano za kwanza zinaonekana hivi:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Pata taarifa kuhusu data hii kwa kuita `info()`:

    ```python
    df.info()
    ```

    Matokeo yako yanafanana na:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Zoezi - kujifunza kuhusu vyakula

Sasa kazi inaanza kuvutia zaidi. Hebu tugundue usambazaji wa data, kwa kila aina ya chakula 

1. Chora data kama pau kwa kuita `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![usambazaji wa data ya vyakula](../../../../translated_images/sw/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Jua kiasi cha data kinachopatikana kwa kila aina ya chakula na ukichapishe:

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

    matokeo yanaonekana hivi:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Kugundua viungo

Sasa unaweza kuchunguza data kwa kina zaidi na kujifunza viungo vya kawaida kwa kila aina ya chakula. Unapaswa kuondoa data inayojirudia na kusababisha mkanganyiko kati ya vyakula, kwa hiyo tujifunze kuhusu tatizo hili.

1. Unda chaguo la kukokotoa `create_ingredient()` katika Python ili kuunda dataframe ya viungo. Chaguo hili la kukokotoa litaanza kwa kuondoa safu wima isiyofaa na kupanga viungo kulingana na idadi yake:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Sasa unaweza kutumia chaguo hilo la kukokotoa kupata wazo la viungo kumi vinavyopendwa zaidi kwa kila aina ya chakula.

1. Ita `create_ingredient()` na uichore kwa kuita `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thai](../../../../translated_images/sw/thai.0269dbab2e78bd38.webp)

1. Fanya vivyo hivyo kwa data ya Kijapani:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japanese](../../../../translated_images/sw/japanese.30260486f2a05c46.webp)

1. Sasa viungo vya Kichina:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![chinese](../../../../translated_images/sw/chinese.e62cafa5309f111a.webp)

1. Chora viungo vya Kihindi:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indian](../../../../translated_images/sw/indian.2c4292002af1a1f9.webp)

1. Mwishowe, chora viungo vya Kikorea:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![korean](../../../../translated_images/sw/korean.4a4f0274f3d9805a.webp)

1. Sasa ondoa viungo vinavyotumika sana na kusababisha mkanganyiko kati ya vyakula tofauti, kwa kuita `drop()`: 

   Kila mtu anapenda wali, kitunguu saumu na tangawizi!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Sawazisha seti ya data

Sasa kwa kuwa umesafisha data, tumia [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) - "Mbinu ya Kuzidisha Sampuli za Darasa Lililo Chache kwa Kutengeneza Data Sintetiki" - ili kuisawazisha.

Hili ni onyesho tu: tutahifadhi data asilia iliyosafishwa, si sampuli hizi sintetiki. Katika masomo yanayofuata, gawanya data kwanza na utumie SMOTE kwenye seti ya mafunzo pekee. Kuchukua sampuli upya kabla ya kugawanya huvuja taarifa kati ya sampuli za mafunzo na za majaribio na kunaweza kuongeza alama za tathmini. Seti ya majaribio inapaswa kuwa na sampuli asilia pekee zenye usambazaji wao wa kawaida wa madarasa. Kwa uthibitishaji mtambuka, tumia `imblearn` pipeline ili SMOTE iendeshwe ndani ya kila sehemu ya mafunzo pekee.

1. Ita `fit_resample()`, mkakati huu huzalisha sampuli mpya kwa kutumia uinterpolishaji.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Kwa kusawazisha data yako, utapata matokeo bora zaidi unapoiainisha. Fikiria kuhusu uainishaji wa jozi. Ikiwa data yako nyingi ni ya darasa moja, modeli ya ML itatabiri darasa hilo mara nyingi zaidi, kwa sababu tu kuna data nyingi zaidi kwa darasa hilo. Kusawazisha data hurekebisha data iliyopendelea upande mmoja na kusaidia kuondoa hali hii ya kutosawazika. 

1. Sasa unaweza kuangalia idadi ya lebo kwa kila kiungo:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Matokeo yako yanafanana na hivi:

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

    Data ni safi, imesawazishwa na tamu sana! 

1. Hatua ya mwisho ni kuunganisha lebo asilia na vipengele vilivyosafishwa, huku ukihifadhi data isiyosawazishwa kwa masomo yajayo:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Unaweza kuiangalia data tena kwa kutumia `cleaned_df.head()` na `cleaned_df.info()`. Hifadhi nakala ya data hii kwa matumizi katika masomo yajayo:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Faili hii mpya ya CSV sasa inaweza kupatikana kwenye folda kuu ya data.

---

## 🚀Changamoto

Mtaala huu una seti kadhaa za data zinazovutia. Chunguza `data` folda na uone kama mojawapo ina seti za data zinazofaa kwa uainishaji wa jozi au wa madarasa mengi? Ungeuliza maswali gani kuhusu seti hii ya data?

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Mapitio na kujisomea

Chunguza API ya SMOTE. Inafaa zaidi kutumika katika hali gani? Inatatua matatizo gani?

## Kazi ya nyumbani 

[Chunguza mbinu za uainishaji](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->