# Sissejuhatus klassifitseerimisse

Nendes neljas õppetükis tutvud masinõppe ühe põhiteemaga – _klassifitseerimisega_. Vaatame läbi mitmesuguste klassifitseerimisalgoritmide kasutamise Aasia ja India suurepäraste köökide andmestikuga. Loodetavasti läheb kõht tühjaks!

![ainult näpuotsatäis!](../../../../translated_images/et/pinch.1b035ec9ba7e0d40.webp)

> Tähistame neis õppetükkides Aasia köökide mitmekesisust! Pildi autor [Jen Looper](https://twitter.com/jenlooper)

Klassifitseerimine on üks [juhendatud õppe](https://wikipedia.org/wiki/Supervised_learning) vorm, millel on regressioonimeetoditega palju ühist. Kui masinõppe eesmärk on andmestike abil väärtusi või objektide nimetusi ennustada, jaguneb klassifitseerimine üldjuhul kahte rühma: _binaarne klassifitseerimine_ ja _mitmeklassiline klassifitseerimine_.

[![Sissejuhatus klassifitseerimisse](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Video vaatamiseks klõpsa ülaloleval pildil: MIT-i John Guttag tutvustab klassifitseerimist

Tuleta meelde:

- **Lineaarne regressioon** aitas sul ennustada muutujatevahelisi seoseid ja määrata täpselt, kuhu uus andmepunkt selle joone suhtes paikneb. Nii said näiteks ennustada, _mis hinnaga võiks kõrvits olla septembris ja mis hinnaga detsembris_, näiteks.
- **Logistiline regressioon** aitas sul leida „binaarseid kategooriaid”: kas selle hinna juures _on see kõrvits oranž või mitteoranž_?

Klassifitseerimine kasutab mitmesuguseid algoritme, et määrata andmepunkti märgend või klass. Uurime seda köögiandmestikku ja vaatame, kas saame koostisosade kogumi põhjal kindlaks teha, millise köögi juurde see kuulub.

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [See õppetund on saadaval R-is!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Sissejuhatus

Klassifitseerimine on masinõppe uurijate ja andmeteadlaste üks põhitegevusi. Alates binaarse väärtuse lihtsast klassifitseerimisest („kas see meil on rämpspost või mitte?”)kuni keeruka piltide klassifitseerimise ja segmenteerimiseni arvutinägemise abil on andmete klassidesse sortimise ja nende kohta küsimuste esitamise oskus alati kasulik.

Teaduslikumalt sõnastades loob sinu klassifitseerimismeetod ennustusmudeli, mis võimaldab kaardistada sisendmuutujate ja väljundmuutujate vahelisi seoseid.

![binaarne ja mitmeklassiline klassifitseerimine](../../../../translated_images/et/binary-multiclass.b56d0c86c81105a6.webp)

> Binaarsed ja mitmeklassilised probleemid, millega klassifitseerimisalgoritmid tegelevad. Infograafika autor [Jen Looper](https://twitter.com/jenlooper)

Enne andmete puhastamist, visualiseerimist ja masinõppeülesanneteks ettevalmistamist tutvume veidi lähemalt eri viisidega, kuidas masinõpet andmete klassifitseerimiseks kasutada saab.

Tuletatud [statistikast](https://wikipedia.org/wiki/Statistical_classification), klassikalises masinõppes kasutatakse klassifitseerimiseks tunnuseid, näiteks `smoker`, `weight`, ja `age` et määrata _tõenäosust haigestuda X-i_. Sarnaselt varem tehtud regressiooniharjutustele on see juhendatud õppe meetod: andmed on märgendatud ning masinõppe algoritmid kasutavad neid märgendeid klasside määramiseks ja ennustamiseks (ehk andmestiku „tunnuseid”) ning nende rühma või tulemusega seostamiseks.

✅ Mõtle korraks köökide andmestikule. Millistele küsimustele saaks mitmeklassiline mudel vastata? Millistele küsimustele saaks vastata binaarne mudel? Mis siis, kui sooviksid kindlaks teha, kas mõnes köögis kasutatakse tõenäoliselt lambaläätse? Mis siis, kui tahaksid teada, kas tähtaniisi, artišokkide, lillkapsa ja mädarõikaga toidukotist saaks valmistada tüüpilise India roa?

[![Hullud salapärased korvid](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Video vaatamiseks klõpsa ülaloleval pildil. Saate „Chopped” kogu idee keerleb „salapärase korvi” ümber, milles olevatest juhuslikest koostisosadest peavad kokad mõne roa valmistama. Kindlasti oleks masinõppemudel abiks olnud!

## Tere, „klassifitseerija”!

Küsimus, mida selle köökide andmestiku kohta esitada tahame, on tegelikult **mitmeklassiline küsimus**, sest meil on mitu võimalikku rahvuskööki, millega töötada. Millisesse neist klassidest kuulub koostisosade kogum?

Scikit-learn pakub andmete klassifitseerimiseks mitut eri algoritmi, mille valik sõltub lahendatavast probleemist. Järgmises kahes õppetükis tutvud neist algoritmidest mitmega.

## Harjutus – andmete puhastamine ja tasakaalustamine

Enne projektiga alustamist tuleb kõigepealt andmed puhastada ja uurida, kuidas neid **tasakaalustada** Alusta selle kausta juurkaustas olevast tühjast failist _notebook.ipynb_ .

Kõigepealt tuleb paigaldada [imblearn](https://imbalanced-learn.org/stable/). See on Scikit-learni pakett, mis aitab sul andmeid paremini tasakaalustada (saad selle ülesande kohta veidi aja pärast rohkem teada).

1. Paigaldamiseks `imblearn`käivita `pip install`, näiteks nii:

    ```python
    pip install imblearn
    ```

1. Impordi andmete importimiseks ja visualiseerimiseks vajalikud paketid ning impordi ka `SMOTE` paketist `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Nüüd saad andmeid lugema asuda.

1. Järgmisena impordime andmed:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Kasutades `read_csv()` loetakse CSV-faili sisu _cusines.csv_ ja salvestatakse see muutujasse `df`.

1. Kontrolli andmete kuju:

    ```python
    df.head()
    ```

   Esimesed viis rida näevad välja nii:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Selle andmestiku kohta teabe saamiseks kutsu välja `info()`:

    ```python
    df.info()
    ```

    Väljund näeb välja nii:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Harjutus – köökide tundmaõppimine

Nüüd läheb töö huvitavamaks. Uurime andmete jaotust köökide kaupa 

1. Joonista andmed tulpdiagrammina, kutsudes välja `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![köögiandmete jaotus](../../../../translated_images/et/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Vaata, kui palju andmeid on iga köögi kohta, ja kuva tulemus:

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

    väljund näeb välja nii:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Koostisosade uurimine

Nüüd saad andmeid põhjalikumalt uurida ja leida, millised koostisosad on igale köögile tüüpilised. Puhasta andmed korduvatest koostisosadest, mis tekitavad köökide vahel segadust. Tutvume selle probleemiga.

1. Loo funktsioon `create_ingredient()` Pythonis koostisosade andmeraami loomiseks. Funktsioon eemaldab esmalt kasutu veeru ja järjestab seejärel koostisosad nende esinemissageduse järgi:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Nüüd saad selle funktsiooni abil välja selgitada iga köögi kümme kõige populaarsemat koostisosa.

1. Kutsu välja `create_ingredient()` ja joonista tulemus, kutsudes välja `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![tai](../../../../translated_images/et/thai.0269dbab2e78bd38.webp)

1. Tee sama Jaapani andmetega:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![jaapani](../../../../translated_images/et/japanese.30260486f2a05c46.webp)

1. Järgmisena Hiina koostisosad:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![hiina](../../../../translated_images/et/chinese.e62cafa5309f111a.webp)

1. Joonista India koostisosad:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![india](../../../../translated_images/et/indian.2c4292002af1a1f9.webp)

1. Lõpuks joonista Korea koostisosad:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![korea](../../../../translated_images/et/korean.4a4f0274f3d9805a.webp)

1. Nüüd eemalda kõige tavalisemad koostisosad, mis tekitavad eri köökide vahel segadust, kutsudes välja `drop()`: 

   Kõigile meeldivad riis, küüslauk ja ingver!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Andmestiku tasakaalustamine

Nüüd, kui oled andmed puhastanud, kasuta [SMOTE-t](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) – „Synthetic Minority Over-sampling Technique” ehk sünteetilist vähemusklassi ülevalimitamist –, et andmestik tasakaalustada.

See on vaid demonstratsioon: salvestame puhastatud algandmed, mitte need sünteetilised näited. Järgmistes õppetükkides jaga andmed kõigepealt osadeks ja rakenda SMOTE-t ainult treeningandmestikule. Ülevalim enne andmete jagamist lekib teavet treening- ja testandmete vahel ning võib hindamistulemusi kunstlikult suurendada. Testandmestik peaks sisaldama ainult algseid näiteid nende loomuliku klassijaotusega. Ristvalideerimiseks kasuta `imblearn` konveierit, et SMOTE töötaks ainult igas treeningjaotises.

1. Kutsu välja `fit_resample()`, see strateegia loob interpoleerimise teel uusi näiteid.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Andmete tasakaalustamine annab klassifitseerimisel parema tulemuse. Mõtle binaarsele klassifitseerimisele. Kui suurem osa sinu andmetest kuulub ühte klassi, ennustab masinõppemudel seda klassi sagedamini lihtsalt seetõttu, et selle kohta on rohkem andmeid. Tasakaalustamine parandab andmete viltust jaotust ning aitab seda ebavõrdsust vähendada. 

1. Nüüd saad kontrollida koostisosade kaupa märgendite arvu:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Väljund näeb välja nii:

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

    Andmed on kenasti puhastatud ja tasakaalustatud ning näevad väga isuäratavad välja! 

1. Viimase sammuna ühenda algsed märgendid ja puhastatud tunnused, jättes tasakaalustamata andmed hilisemate õppetükkide jaoks alles:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Andmeid saad veel kord vaadata, kasutades `cleaned_df.head()` ja `cleaned_df.info()`. Salvesta neist koopia hilisemates õppetükkides kasutamiseks:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Selle värske CSV-faili leiad nüüd andmekausta juurkaustast.

---

## 🚀 Väljakutse

Selles õppekavas on mitu huvitavat andmestikku. Uuri `data` kaustu ja vaata, kas neis leidub binaarseks või mitmeklassiliseks klassifitseerimiseks sobivaid andmestikke. Milliseid küsimusi sa nende andmete kohta esitaksid?

## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Kordamine ja iseseisev õppimine

Tutvu SMOTE API-ga. Millisteks kasutusjuhtudeks see kõige paremini sobib? Milliseid probleeme see lahendab?

## Ülesanne 

[Tutvu klassifitseerimismeetoditega](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->