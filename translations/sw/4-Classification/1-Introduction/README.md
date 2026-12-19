# Utangulizi wa uainishaji

Katika masomo haya manne, utachunguza mojawapo ya maeneo muhimu ya ujifunzaji wa mashine wa jadi - _uainishaji_. Tutapitia matumizi ya algoriti mbalimbali za uainishaji kwa kutumia seti ya data kuhusu vyakula vyote vya kupendeza vya Asia na India. Tunatumaini una njaa!

![kiasi kidogo tu!](../../../../translated_images/sw/pinch.1b035ec9ba7e0d40.webp)

> Sherehekea vyakula vya pan-Asia katika masomo haya! Picha na [Jen Looper](https://twitter.com/jenlooper)

Uainishaji ni aina ya [ujifunzaji unaosimamiwa](https://wikipedia.org/wiki/Supervised_learning) unaofanana kwa mambo mengi na mbinu za urejeshi. Ikiwa ujifunzaji wa mashine unahusu kutabiri thamani au majina ya vitu kwa kutumia seti za data, basi uainishaji kwa jumla hugawanyika katika makundi mawili: _uainishaji wa kibinari_ na _uainishaji wa madarasa mengi_.

[![Utangulizi wa uainishaji](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Bofya picha iliyo hapo juu kutazama video: John Guttag wa MIT anatanguliza uainishaji

Kumbuka:

- **Urejeshi wa mstari** ulikusaidia kutabiri uhusiano kati ya vigeu na kutoa utabiri sahihi kuhusu mahali ambapo kipengee kipya cha data kingeangukia kulingana na mstari huo. Kwa hivyo, kwa mfano, ungeweza kutabiri _bei ya malenge ingekuwa kiasi gani mwezi Septemba ikilinganishwa na Desemba_, kwa mfano.
- **Urejeshi wa lojistiki** ulikusaidia kugundua "makundi ya kibinari": kwa bei hii, _je, malenge haya ni ya rangi ya chungwa au si ya rangi ya chungwa_?

Uainishaji hutumia algoriti mbalimbali kubaini njia nyingine za kuweka lebo au darasa kwenye kipengee cha data. Tufanye kazi na data hii ya vyakula ili kuona kama, kwa kuchunguza kundi la viambato, tunaweza kubaini vyakula hivyo vinatoka wapi.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Somo hili linapatikana katika R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Utangulizi

Uainishaji ni mojawapo ya shughuli za msingi za watafiti wa ujifunzaji wa mashine na wanasayansi wa data. Kuanzia uainishaji rahisi wa thamani ya kibinari ("je, barua pepe hii ni taka au si taka?"), hadi uainishaji na ugawaji wa picha changamano kwa kutumia maono ya kompyuta, daima ni muhimu kuweza kupanga data katika madarasa na kuiuliza maswali.

Tukieleza mchakato huu kwa njia ya kisayansi zaidi, mbinu yako ya uainishaji huunda modeli ya utabiri inayokuwezesha kuoanisha uhusiano kati ya vigeu vya ingizo na vigeu vya matokeo.

![uainishaji wa kibinari dhidi ya uainishaji wa madarasa mengi](../../../../translated_images/sw/binary-multiclass.b56d0c86c81105a6.webp)

> Matatizo ya kibinari dhidi ya yale ya madarasa mengi ambayo algoriti za uainishaji hushughulikia. Infografia na [Jen Looper](https://twitter.com/jenlooper)

Kabla ya kuanza kusafisha data yetu, kuionyesha kwa vielelezo na kuitayarisha kwa kazi zetu za ML, hebu tujifunze kuhusu baadhi ya njia mbalimbali ambazo ujifunzaji wa mashine unaweza kutumiwa kuainisha data.

Imetokana na [takwimu](https://wikipedia.org/wiki/Statistical_classification), uainishaji kwa kutumia ujifunzaji wa mashine wa jadi hutumia vipengele, kama vile `smoker`, `weight`, na `age` kubaini _uwezekano wa kupata ugonjwa X_. Kama mbinu ya ujifunzaji unaosimamiwa inayofanana na mazoezi ya urejeshi uliyofanya awali, data yako imewekewa lebo na algoriti za ML hutumia lebo hizo kuainisha na kutabiri madarasa (au 'vipengele') vya seti ya data na kuvipangia kundi au matokeo.

✅ Chukua muda kufikiria kuhusu seti ya data ya vyakula. Modeli ya madarasa mengi ingeweza kujibu swali gani? Modeli ya kibinari ingeweza kujibu swali gani? Vipi kama ungetaka kubaini kama kuna uwezekano kwamba chakula fulani kinatumia fenugreek? Vipi kama ungetaka kuona kama, ukipewa mfuko wa mboga wenye star anise, artichoke, cauliflower na horseradish, ungeweza kutengeneza chakula cha kawaida cha Kihindi?

[![Vikapu vya ajabu vyenye mafumbo](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Bofya picha iliyo hapo juu kutazama video. Wazo kuu la kipindi cha 'Chopped' ni 'kikapu cha fumbo', ambamo wapishi hulazimika kutengeneza chakula kutokana na uteuzi wa nasibu wa viambato. Bila shaka modeli ya ML ingewasaidia!

## Habari, 'kiainishaji'

Swali tunalotaka kuuliza kuhusu seti hii ya data ya vyakula kwa hakika ni **swali la madarasa mengi**, kwa kuwa tuna vyakula kadhaa vya kitaifa vinavyowezekana kufanyia kazi. Tukipewa kundi la viambato, data italingana na lipi kati ya madarasa haya mengi?

Scikit-learn hutoa algoriti mbalimbali za kuainisha data, kutegemea aina ya tatizo unalotaka kutatua. Katika masomo mawili yajayo, utajifunza kuhusu baadhi ya algoriti hizi.

## Zoezi - safisha na sawazisha data yako

Kazi ya kwanza, kabla ya kuanza mradi huu, ni kusafisha data yako na kuchunguza jinsi ya **kusawazisha** data hiyo. Anza na faili tupu ya _notebook.ipynb_ iliyo kwenye mzizi wa folda hii.

Kitu cha kwanza cha kusakinisha ni [imblearn](https://imbalanced-learn.org/stable/). Hiki ni kifurushi cha Scikit-learn kitakachokuwezesha kusawazisha data vizuri zaidi (utajifunza zaidi kuhusu kazi hii baada ya muda mfupi).

1. Ili kusakinisha `imblearn`, endesha `pip install`, kama hivi:

    ```python
    pip install imblearn
    ```

1. Ingiza vifurushi unavyohitaji kuleta data yako na kuionyesha kwa vielelezo; pia ingiza `SMOTE` kutoka `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Sasa umejiandaa kusoma na kuleta data katika hatua inayofuata.

1. Kazi inayofuata ni kuleta data:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Kwa kutumia `read_csv()` utasoma yaliyomo kwenye faili ya csv _cusines.csv_ na kuyaweka kwenye kigeu `df`.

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

1. Pata maelezo kuhusu data hii kwa kuita `info()`:

    ```python
    df.info()
    ```

    Matokeo yako yanafanana na haya:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Zoezi - kujifunza kuhusu vyakula

Sasa kazi inaanza kuvutia zaidi. Hebu tugundue mgawanyo wa data kwa kila aina ya chakula 

1. Chora data kama pau kwa kuita `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![mgawanyo wa data ya vyakula](../../../../translated_images/sw/cuisine-dist.d0cc2d551abe5c25.webp)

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

## Kugundua viambato

Sasa unaweza kuchunguza data kwa undani zaidi na kujifunza viambato vya kawaida katika kila aina ya chakula. Unapaswa kuondoa data inayojirudia na kusababisha mkanganyiko kati ya aina za vyakula, kwa hivyo hebu tujifunze kuhusu tatizo hili.

1. Unda chaguo za kukokotoa `create_ingredient()` katika Python ili kuunda fremu ya data ya viambato. Chaguo hili la kukokotoa litaanza kwa kuondoa safu wima isiyofaa na kupanga viambato kulingana na idadi yake:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Sasa unaweza kutumia chaguo hilo la kukokotoa ili kupata wazo la viambato kumi maarufu zaidi kwa kila aina ya chakula.

1. Ita `create_ingredient()` na uchore grafu kwa kuita `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![Kithai](../../../../translated_images/sw/thai.0269dbab2e78bd38.webp)

1. Fanya vivyo hivyo kwa data ya Kijapani:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![Kijapani](../../../../translated_images/sw/japanese.30260486f2a05c46.webp)

1. Sasa tuangalie viambato vya Kichina:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![Kichina](../../../../translated_images/sw/chinese.e62cafa5309f111a.webp)

1. Chora grafu ya viambato vya Kihindi:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![Kihindi](../../../../translated_images/sw/indian.2c4292002af1a1f9.webp)

1. Hatimaye, chora grafu ya viambato vya Kikorea:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![Kikorea](../../../../translated_images/sw/korean.4a4f0274f3d9805a.webp)

1. Sasa, ondoa viambato vya kawaida zaidi vinavyosababisha mkanganyiko kati ya aina mbalimbali za vyakula kwa kuita `drop()`: 

   Kila mtu hupenda wali, kitunguu saumu na tangawizi!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Sawazisha seti ya data

Sasa kwa kuwa umesafisha data, tumia [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) - "Mbinu ya Kuongeza Sampuli za Darasa Lililowakilishwa Kidogo kwa Kutengeneza Sintetiki" - ili kuisawazisha.

Huu ni mfano wa maonyesho pekee: tutahifadhi data iliyosafishwa ya awali, wala si sampuli hizi sintetiki. Katika masomo yajayo, gawanya data kwanza kisha utumie SMOTE kwenye seti ya mafunzo pekee. Kuchukua sampuli upya kabla ya kugawanya data husababisha taarifa kutoka kwenye sampuli za mafunzo kuvuja hadi kwenye sampuli za majaribio, na kunaweza kuongeza alama za tathmini. Seti ya majaribio inapaswa kuwa na sampuli za awali pekee, zikiwa na mgawanyo wao wa kawaida wa madarasa. Kwa uthibitishaji mtambuka, tumia `imblearn` ili SMOTE iendeshwe ndani ya kila sehemu ya mafunzo pekee.

1. Ita `fit_resample()`, mkakati huu huzalisha sampuli mpya kwa kutumia uingiliaji wa kati.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Kwa kusawazisha data yako, utapata matokeo bora zaidi unapoiainisha. Fikiria kuhusu uainishaji wa kibinari. Ikiwa sehemu kubwa ya data yako ni ya darasa moja, modeli ya ML itatabiri darasa hilo mara nyingi zaidi, kwa sababu tu kuna data nyingi zaidi ya darasa hilo. Kusawazisha data hurekebisha data iliyopindukia upande mmoja na kusaidia kuondoa ukosefu huo wa uwiano. 

1. Sasa unaweza kuangalia idadi ya lebo kwa kila kiambato:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Matokeo yako yanaonekana hivi:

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

    Data ni safi kabisa, imesawazishwa na inapendeza sana! 

1. Hatua ya mwisho ni kuunganisha lebo za awali na vipengele vilivyosafishwa, huku ukihifadhi data isiyosawazishwa kwa ajili ya masomo yajayo:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Unaweza kuiangalia data kwa mara nyingine ukitumia `cleaned_df.head()` na `cleaned_df.info()`. Hifadhi nakala ya data hii kwa ajili ya matumizi katika masomo yajayo:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Faili hii mpya ya CSV sasa inaweza kupatikana katika folda kuu ya data.

---

## 🚀Changamoto

Mtaala huu una seti kadhaa za data zinazovutia. Chunguza `data` folda na uone kama kuna zilizo na seti za data zinazofaa kwa uainishaji wa kibinari au wa madarasa mengi. Ungeuliza maswali gani kuhusu seti hii ya data?

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Marudio na kujisomea

Chunguza API ya SMOTE. Inafaa zaidi kutumika katika hali zipi? Inatatua matatizo gani?

## Kazi ya nyumbani 

[Chunguza mbinu za uainishaji](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->