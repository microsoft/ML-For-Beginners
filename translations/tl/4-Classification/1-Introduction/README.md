# Panimula sa klasipikasyon

Sa apat na araling ito, susuriin mo ang isang pangunahing pokus ng klasikong machine learning — _klasipikasyon_. Tatalakayin natin kung paano gamitin ang iba’t ibang algorithm ng klasipikasyon sa isang dataset tungkol sa napakasasarap na putahe ng Asya at India. Sana ay magutom ka!

![kaunting kurot lang!](../../../../translated_images/tl/pinch.1b035ec9ba7e0d40.webp)

> Ipagdiwang ang mga putahe ng buong Asya sa mga araling ito! Larawan ni [Jen Looper](https://twitter.com/jenlooper)

Ang klasipikasyon ay isang anyo ng [pinangangasiwaang pagkatuto](https://wikipedia.org/wiki/Supervised_learning) na maraming pagkakatulad sa mga teknik ng regression. Kung ang machine learning ay tungkol sa paghula ng mga value o pangalan ng mga bagay gamit ang mga dataset, karaniwang nahahati ang klasipikasyon sa dalawang grupo: _binaryong klasipikasyon_ at _multiklas na klasipikasyon_.

[![Panimula sa klasipikasyon](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 I-click ang larawan sa itaas para sa video: Ipinapakilala ni John Guttag ng MIT ang klasipikasyon

Tandaan:

- **Linear regression** ay tumulong sa iyong hulaan ang mga ugnayan sa pagitan ng mga variable at gumawa ng mga tumpak na hula kung saan mahuhulog ang isang bagong data point kaugnay ng linyang iyon. Kaya, maaari mong hulaan _kung magkano ang presyo ng kalabasa sa Setyembre kumpara sa Disyembre_, halimbawa.
- **Logistic regression** ay tumulong sa iyong tuklasin ang “mga binaryong kategorya”: sa ganitong antas ng presyo, _kulay kahel ba ang kalabasang ito o hindi_?

Gumagamit ang klasipikasyon ng iba’t ibang algorithm upang matukoy ang iba pang paraan ng pagtukoy sa label o klase ng isang data point. Gamitin natin ang data tungkol sa mga putahe upang alamin kung matutukoy natin ang pinagmulan ng isang putahe sa pamamagitan ng pagsusuri sa pangkat ng mga sangkap nito.

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Available ang araling ito sa R!!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Panimula

Isa ang klasipikasyon sa mga pangunahing gawain ng mga mananaliksik sa machine learning at mga data scientist. Mula sa payak na klasipikasyon ng binaryong value (“spam ba ang email na ito o hindi?”), hanggang sa masalimuot na klasipikasyon at pagse-segment ng mga larawan gamit ang computer vision, kapaki-pakinabang ang kakayahang pagbukud-bukurin ang data sa mga klase at magtanong tungkol dito.

Sa mas siyentipikong paglalarawan, lumilikha ang iyong paraan ng klasipikasyon ng predictive model na nagbibigay-daan sa iyong imapa ang ugnayan ng mga input variable sa mga output variable.

![binaryo kumpara sa multiklas na klasipikasyon](../../../../translated_images/tl/binary-multiclass.b56d0c86c81105a6.webp)

> Mga binaryo at multiklas na problemang hinaharap ng mga algorithm ng klasipikasyon. Infographic ni [Jen Looper](https://twitter.com/jenlooper)

Bago simulan ang paglilinis, pag-visualize, at paghahanda ng data para sa mga gawain natin sa ML, alamin muna natin ang ilan sa iba’t ibang paraan kung paano magagamit ang machine learning sa pagkaklasipika ng data.

Hango sa [estadistika](https://wikipedia.org/wiki/Statistical_classification), gumagamit ang klasipikasyon sa klasikong machine learning ng mga feature, gaya ng `smoker`, `weight`, at `age` upang matukoy ang _posibilidad na magkaroon ng sakit na X_. Bilang isang teknik ng pinangangasiwaang pagkatuto na katulad ng mga pagsasanay sa regression na ginawa mo kanina, nilalagyan ng label ang iyong data at ginagamit ng mga algorithm ng ML ang mga label na iyon upang magkaklase at makahula ng mga klase (o mga “feature”) ng isang dataset at italaga ang mga ito sa isang grupo o resulta.

✅ Maglaan ng sandali para isipin ang isang dataset tungkol sa mga putahe. Anong mga tanong ang masasagot ng isang multiklas na modelo? Anong mga tanong naman ang masasagot ng binaryong modelo? Paano kung gusto mong tukuyin kung malamang na gumagamit ng fenugreek ang isang partikular na putahe? Paano kung gusto mong malaman kung makakagawa ka ng karaniwang pagkaing Indian mula sa isang supot ng mga pamiling laman ang star anise, artichoke, cauliflower, at malunggay?

[![Mga nakatutuwang basket ng misteryo](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 I-click ang larawan sa itaas para sa video. Ang buong konsepto ng palabas na “Chopped” ay ang “mystery basket,” kung saan kailangang gumawa ng mga chef ng putahe gamit ang mga sangkap na pinili nang sapalaran. Tiyak na nakatulong sana ang isang modelo ng ML!

## Kilalanin ang “classifier”

Ang tanong na gusto nating itanong tungkol sa dataset ng mga putahe ay isang **tanong na multiklas**, dahil marami tayong posibleng pambansang putahe na mapagpipilian. Kapag binigyan ng pangkat ng mga sangkap, saang klase kabilang ang data?

Nag-aalok ang Scikit-learn ng iba’t ibang algorithm na magagamit sa pagkaklasipika ng data, depende sa uri ng problemang gusto mong lutasin. Sa susunod na dalawang aralin, malalaman mo ang ilan sa mga algorithm na ito.

## Pagsasanay — linisin at balansehin ang iyong data

Ang unang dapat gawin bago simulan ang proyektong ito ay linisin ang iyong data at alamin kung paano ito **balansehin** ito. Magsimula sa blangkong file na _notebook.ipynb_ nasa ugat ng folder na ito.

Ang unang kailangang i-install ay [imblearn](https://imbalanced-learn.org/stable/). Isa itong pakete ng Scikit-learn na tutulong sa iyong mas mahusay na balansehin ang data (malalaman mo pa ang tungkol sa gawaing ito maya-maya).

1. Para i-install `imblearn`, patakbuhin ang `pip install`, gaya nito:

    ```python
    pip install imblearn
    ```

1. I-import ang mga paketeng kailangan mo para i-import at i-visualize ang iyong data; i-import din ang `SMOTE` mula sa `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Handa ka na ngayong basahin at i-import ang data.

1. Ang susunod na gawain ay i-import ang data:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Gamit ang `read_csv()` mababasa ang laman ng CSV file na _cusines.csv_ at mailalagay ito sa variable na `df`.

1. Suriin ang hugis ng data:

    ```python
    df.head()
    ```

   Ganito ang hitsura ng unang limang row:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Kumuha ng impormasyon tungkol sa data na ito sa pamamagitan ng pagtawag sa `info()`:

    ```python
    df.info()
    ```

    Ganito ang magiging hitsura ng output:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Pagsasanay — pag-aralan ang mga putahe

Dito nagsisimulang maging mas kawili-wili ang gawain. Tuklasin natin ang distribusyon ng data sa bawat putahe 

1. I-plot ang data bilang mga bar sa pamamagitan ng pagtawag sa `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![distribusyon ng data ayon sa putahe](../../../../translated_images/tl/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Alamin kung gaano karaming data ang mayroon para sa bawat putahe at i-print ito:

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

    ganito ang hitsura ng output:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Pagtuklas sa mga sangkap

Ngayon ay maaari mong suriin nang mas malalim ang data at alamin ang mga karaniwang sangkap sa bawat putahe. Dapat mong alisin ang paulit-ulit na data na nagdudulot ng kalituhan sa pagitan ng mga putahe, kaya alamin natin ang problemang ito.

1. Gumawa ng isang function `create_ingredient()` sa Python upang lumikha ng dataframe ng mga sangkap. Magsisimula ang function na ito sa pag-aalis ng column na hindi nakatutulong at pagbubukod-bukod ng mga sangkap ayon sa bilang ng mga ito:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Ngayon ay magagamit mo ang function na iyon upang malaman ang sampung pinakasikat na sangkap sa bawat putahe.

1. Tawagin ang `create_ingredient()` at i-plot ito sa pamamagitan ng pagtawag sa `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![Thai](../../../../translated_images/tl/thai.0269dbab2e78bd38.webp)

1. Gawin din ito para sa data ng mga pagkaing Hapones:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![Hapones](../../../../translated_images/tl/japanese.30260486f2a05c46.webp)

1. Ngayon naman, ang mga sangkap sa mga pagkaing Tsino:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![Tsino](../../../../translated_images/tl/chinese.e62cafa5309f111a.webp)

1. I-plot ang mga sangkap sa mga pagkaing Indian:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![Indian](../../../../translated_images/tl/indian.2c4292002af1a1f9.webp)

1. Panghuli, i-plot ang mga sangkap sa mga pagkaing Koreano:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![Koreano](../../../../translated_images/tl/korean.4a4f0274f3d9805a.webp)

1. Ngayon, alisin ang mga pinakakaraniwang sangkap na nagdudulot ng kalituhan sa pagitan ng magkakaibang putahe sa pamamagitan ng pagtawag sa `drop()`: 

   Gustung-gusto ng lahat ang kanin, bawang, at luya!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Balansehin ang dataset

Ngayong nalinis mo na ang data, gamitin ang [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) — “Synthetic Minority Over-sampling Technique” — upang balansehin ito.

Demonstrasyon lamang ito: ise-save natin ang nilinis at orihinal na data, hindi ang mga sintetikong sample na ito. Sa mga susunod na aralin, hatiin muna ang data at ilapat ang SMOTE sa training set lamang. Kapag nag-resample bago hatiin ang data, may impormasyong tumatagas mula sa mga training sample papunta sa mga test sample, kaya maaaring tumaas nang hindi makatotohanan ang mga score sa pagsusuri. Mga orihinal na sample lamang na may likas na distribusyon ng klase ang dapat mapunta sa test set. Para sa cross-validation, gumamit ng `imblearn` pipeline upang tumakbo lang ang SMOTE sa loob ng bawat training fold.

1. Tawagin ang `fit_resample()`, bubuo ang paraang ito ng mga bagong sample sa pamamagitan ng interpolation.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Kapag binabalanse mo ang data, makakakuha ka ng mas magagandang resulta sa pagkaklasipika nito. Isipin ang binaryong klasipikasyon. Kung iisang klase ang bumubuo sa karamihan ng data mo, mas madalas huhulaan ng modelo ng ML ang klaseng iyon dahil mas marami ang data para rito. Tinutulungan ng pagbabalanse ng data na maitama ang tabingi nitong distribusyon at mabawasan ang kawalan ng balanse. 

1. Ngayon ay maaari mo nang suriin ang bilang ng mga label para sa bawat sangkap:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Ganito ang hitsura ng output:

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

    Malinis na, balanse, at napakasarap ang data! 

1. Ang huling hakbang ay pagsamahin ang mga orihinal na label at nilinis na feature, habang pinananatili ang hindi balanseng data para sa mga susunod na aralin:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Maaari mong tingnan muli ang data gamit ang `cleaned_df.head()` at `cleaned_df.info()`. Mag-save ng kopya ng data na ito para magamit sa mga susunod na aralin:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Makikita na ngayon ang bagong CSV na ito sa ugat ng data folder.

---

## 🚀Hamon

Naglalaman ang kurikulum na ito ng ilang kawili-wiling dataset. Suriin ang mga `data` folder at tingnan kung may mga dataset na angkop para sa binaryo o multiklas na klasipikasyon. Anong mga tanong ang itatanong mo tungkol sa dataset na ito?

## [Pagsusulit pagkatapos ng aralin](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Pagbabalik-aral at sariling pag-aaral

Suriin ang API ng SMOTE. Para sa anong mga gamit ito pinakaangkop? Anong mga problema ang nilulutas nito?

## Takdang-aralin 

[Suriin ang mga paraan ng klasipikasyon](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->