# Logistiline regressioon kategooriate ennustamiseks

![Logistilise ja lineaarse regressiooni infograafik](../../../../translated_images/et/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Eeltunni viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [See õppetund on saadaval R-is!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Sissejuhatus

Selle regressiooniteemalise viimase õppetunni käigus vaatleme üht põhilist _klassikalist_ ML-tehnikat: logistilist regressiooni. Seda tehnikat saab kasutada mustrite leidmiseks, et ennustada binaarseid kategooriaid. Kas see komm on šokolaad või mitte? Kas see haigus on nakkav või mitte? Kas see klient valib selle toote või mitte? 

Selles õppetunnis õpid järgmist:

- Uus andmete visualiseerimise teek
- Logistilise regressiooni tehnikad

✅ Süvenda oma arusaamist seda tüüpi regressiooni kasutamisest selles [õppemoodulis](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Eeldused

Olles kõrvitsate andmetega töötanud, tunneme neid nüüd piisavalt hästi, et mõista, et on üks binaarne kategooria, millega saame töötada: `Color`.

Koostame logistilise regressiooni mudeli, et ennustada, _mis värvi kõrvits tõenäoliselt on_ (oranž 🎃 või valge 👻).

> Miks räägime regressiooniteemalises õpperühmas binaarsest klassifitseerimisest? Ainult keelelise mugavuse huvides, sest logistiline regressioon on [tegelikult klassifitseerimismeetod](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), ehkki lineaarne. Teiste andmete klassifitseerimise viiside kohta saad teada järgmises õpperühmas.

## Sõnasta küsimus

Meie eesmärgil väljendame seda binaarselt: „Valge” või „Mitte valge”. Meie andmestikus on ka kategooria „triibuline”, kuid selle juhtumeid on vähe, seega me seda ei kasuta. Pealegi kaob see andmestikust nullväärtuste eemaldamisel.

> 🎃 Huvitav fakt: valgeid kõrvitsaid nimetatakse mõnikord „kummituskõrvitsateks”. Neid pole kuigi lihtne õõnestada, mistõttu pole need nii populaarsed kui oranžid kõrvitsad, aga näevad lahedad välja! Seega võiksime küsimuse sõnastada ka nii: „Kummitus” või „Mitte kummitus”. 👻

## Logistilisest regressioonist

Logistiline regressioon erineb varem õpitud lineaarsest regressioonist mõne olulise omaduse poolest.

[![ML algajatele – logistilise regressiooni mõistmine masinõppe klassifitseerimiseks](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Logistilise regressiooni lühikese ülevaatevideo vaatamiseks klõpsa ülaloleval pildil.

### Binaarne klassifitseerimine

Logistiline regressioon ei paku samu võimalusi nagu lineaarne regressioon. Esimene ennustab binaarset kategooriat („valge või mittevalge”) samal ajal kui teisega saab ennustada pidevaid väärtusi, näiteks kõrvitsa päritolu ja saagikoristuse aja põhjal _kui palju selle hind tõuseb_.

![Kõrvitsate klassifitseerimise mudel](../../../../translated_images/et/pumpkin-classifier.562771f104ad5436.webp)
> Infograafika autor [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Muud klassifikatsioonid

Logistilist regressiooni on ka teist tüüpi, näiteks multinomiaalne ja ordinaalne regressioon:

- **Multinomiaalne**, hõlmab rohkem kui üht kategooriat – „oranž, valge ja triibuline”.
- **Ordinaalne**, hõlmab järjestatud kategooriaid ja on kasulik siis, kui soovime tulemused loogiliselt järjestada, näiteks piiratud arvu suuruskategooriatesse jagatud kõrvitsad (mini, väike, keskmine, suur, eriti suur, eriti eriti suur).

![Multinomiaalne ja ordinaalne regressioon](../../../../translated_images/et/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Muutujad EI PEA olema korrelatsioonis

Mäletad, kuidas lineaarne regressioon toimis paremini korrelatsioonis muutujatega? Logistilise regressiooni puhul on vastupidi – muutujad ei pea omavahel seostuma. See sobib meie andmetega, mille korrelatsioonid on üsna nõrgad.

### Vaja on palju puhtaid andmeid

Logistilise regressiooni tulemused on täpsemad, kui kasutad rohkem andmeid. Meie väike andmestik pole selle ülesande jaoks optimaalne, seega pea seda meeles.

[![ML algajatele – andmete analüüs ja ettevalmistamine logistilise regressiooni jaoks](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Lineaarse regressiooni jaoks andmete ettevalmistamise lühikese ülevaatevideo vaatamiseks klõpsa ülaloleval pildil

✅ Mõtle, millist tüüpi andmed sobiksid logistilise regressiooni jaoks hästi

## Harjutus – korrasta andmed

Esmalt puhasta andmeid veidi, eemaldades nullväärtused ja valides välja ainult mõned veerud:

1. Lisa järgmine kood:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Võid alati oma uut andmeraami vaadata:

    ```python
    pumpkins.info
    ```

### Visualiseerimine – kategooriapõhine graafik

Nüüdseks oled taas laadinud [alustaja märkmiku](./notebook.ipynb) kõrvitsate andmetega ja puhastanud need nii, et alles jääks mõne muutujaga andmestik, sealhulgas `Color`. Visualiseerime märkmikus andmeraami teise teegi abil: [Seaborn](https://seaborn.pydata.org/index.html), mis põhineb Matplotlibil, mida kasutasime varem. 

Seaborn pakub häid võimalusi andmete visualiseerimiseks. Näiteks saad võrrelda andmete jaotusi iga `Variety` ja `Color` kohta kategooriapõhisel graafikul.

1. Loo selline graafik, kasutades funktsiooni `catplot` ning meie kõrvitsate andmeid `pumpkins`ja määrates igale kõrvitsakategooriale värvikaardi (oranž või valge):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![Visualiseeritud andmete graafik](../../../../translated_images/et/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Andmete eeltöötlus: tunnuste ja siltide kodeerimine
Meie kõrvitsate andmestiku kõigi veergude väärtused on stringid. Kategooriliste andmetega töötamine on inimestele intuitiivne, kuid masinatele mitte. Masinõppe algoritmid toimivad hästi arvudega. Seetõttu on kodeerimine andmete eeltöötluse etapis väga oluline: see võimaldab kategoorilised andmed arvandmeteks teisendada ilma teavet kaotamata. Hea kodeering aitab luua hea mudeli.

Tunnuste kodeerimiseks on kaks peamist kodeerija tüüpi:

1. Ordinaalne kodeerija: sobib hästi ordinaalsete muutujate jaoks, st kategooriliste muutujate jaoks, mille andmed järgivad loogilist järjestust, näiteks meie andmestiku `Item Size` veerg. See loob vastenduse, kus iga kategooria tähistatakse arvuga, mis näitab kategooria järjekorranumbrit veerus.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategooriline kodeerija: sobib hästi nominaalsete muutujate jaoks, st kategooriliste muutujate jaoks, mille andmed ei järgi loogilist järjestust, näiteks kõik tunnused peale meie andmestiku `Item Size` muutuja. See on one-hot-kodeering, mis tähendab, et iga kategooriat tähistab binaarne veerg: kodeeritud muutuja väärtus on 1, kui kõrvits kuulub sellesse sordikategooriasse, ja muul juhul 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Seejärel `ColumnTransformer` kasutatakse mitme kodeerija ühendamiseks üheks etapiks ja nende rakendamiseks sobivatele veergudele.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Sildi kodeerimiseks kasutame seevastu scikit-learn'i `LabelEncoder` klassi, mis on abiklass siltide normaliseerimiseks nii, et nende väärtused jääksid vahemikku 0 kuni n_classes-1 (siin 0 ja 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Kui oleme tunnused ja sildi kodeerinud, saame need ühendada uude andmeraami `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Millised eelised on ordinaalse kodeerija kasutamisel `Item Size` veeru puhul?

### Analüüsi muutujatevahelisi seoseid

Nüüd, kui oleme andmed eeltöödelnud, saame analüüsida tunnuste ja sildi vahelisi seoseid, et hinnata, kui hästi suudab mudel tunnuste põhjal silti ennustada.
Seda tüüpi analüüsi on kõige parem teha andmeid graafikule kandes. Kasutame taas Seaborni funktsiooni `catplot` andmete visualiseerimiseks, et näha seoseid muutujate `Item Size`,  `Variety` ja `Color` vahel kategooriapõhisel graafikul. Andmete paremaks kuvamiseks kasutame kodeeritud `Item Size` veergu ja kodeerimata `Variety` veergu.

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Visualiseeritud andmete catplot-graafik](../../../../translated_images/et/pumpkins_catplot_2.87a354447880b388.webp)

### Kasuta sülemgraafikut

Kuna Color on binaarne kategooria (valge või mitte), vajab see „ [spetsiaalset lähenemist](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) visualiseerimisele”. Selle kategooria ja muude muutujate vahelise seose visualiseerimiseks on teisigi võimalusi. 

Muutujaid saad Seaborni graafikutel kõrvuti visualiseerida.

1. Proovi väärtuste jaotuse näitamiseks sülemgraafikut:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Visualiseeritud andmete sülemgraafik](../../../../translated_images/et/swarm_2.efeacfca536c2b57.webp)

**Tähelepanu**: Ülalolev kood võib anda hoiatuse, sest seaborn ei suuda nii palju andmepunkte sülemgraafikul kujutada. Üks võimalik lahendus on vähendada markeri suurust, kasutades parameetrit 'size'. Arvesta aga, et see mõjutab graafiku loetavust.


> **🧮 Näita matemaatikat**
>
> Logistiline regressioon tugineb „maksimaalse tõepära” mõistele, kasutades [sigmoidfunktsioone](https://wikipedia.org/wiki/Sigmoid_function). Graafikul näeb sigmoidfunktsioon välja nagu S-täht. See võtab väärtuse ja teisendab selle väärtuseks vahemikus 0 kuni 1. Selle kõverat nimetatakse ka logistiliseks kõveraks. Selle valem on järgmine:
>
> ![logistiline funktsioon](../../../../translated_images/et/sigmoid.8b7ba9d095c789cf.webp)
>
> Sigmoidfunktsiooni keskpunkt asub x-telje nullpunktis, L on kõvera maksimumväärtus ja k kirjeldab kõvera järskust. Kui funktsiooni tulemus on suurem kui 0,5, määratakse vastava sildi klassiks binaarses valikus „1”. Vastasel juhul liigitatakse see väärtuseks „0”.

## Koosta oma mudel

Sellise binaarse klassifitseerimise jaoks mudeli koostamine on Scikit-learnis üllatavalt lihtne.

[![ML algajatele – logistiline regressioon andmete klassifitseerimiseks](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Lineaarse regressiooni mudeli koostamise lühikese ülevaatevideo vaatamiseks klõpsa ülaloleval pildil

1. Vali klassifitseerimismudelis kasutatavad muutujad ning jaga andmed treening- ja testandmestikuks, kutsudes välja `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Nüüd saad mudelit treenida, kutsudes välja `fit()` koos treeningandmetega, ja kuvada selle tulemuse:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Vaata oma mudeli tulemustabelit. Pole paha, arvestades, et sul on ainult umbes 1000 andmerida:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Parem arusaamine segadusmaatriksi abil

Tulemuste aruande saad välja printida [tingimused](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) ülaltoodud elemente printides, kuid mudelist arusaamine võib olla lihtsam, kui kasutad [segadusmaatriksit](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) mudeli toimivuse mõistmiseks.

> 🎓 „[Segadusmaatriks](https://wikipedia.org/wiki/Confusion_matrix)' (ehk „veamaatriks”) on tabel, mis näitab mudeli õigeid ja valesid positiivseid ning negatiivseid ennustusi, aidates seega hinnata ennustuste täpsust.

1. Segadusmaatriksi kasutamiseks kutsu välja `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Vaata oma mudeli segadusmaatriksit:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

Scikit-learnis näitavad segadusmaatriksi read (teljel 0) tegelikke silte ja veerud (teljel 1) ennustatud silte.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Mis siin toimub? Oletame, et mudelil palutakse kõrvitsad jagada kahte binaarsesse kategooriasse: „valge” ja „mittevalge”.

- Kui mudel ennustab, et kõrvits ei ole valge, ja tegelikult kuulub see kategooriasse „mittevalge”, nimetame seda õigeks negatiivseks ennustuseks, mida näitab ülemine vasak arv.
- Kui mudel ennustab, et kõrvits on valge, kuid tegelikult kuulub see kategooriasse „mittevalge”, nimetame seda valeks negatiivseks ennustuseks, mida näitab alumine vasak arv. 
- Kui mudel ennustab, et kõrvits ei ole valge, kuid tegelikult kuulub see kategooriasse „valge”, nimetame seda valeks positiivseks ennustuseks, mida näitab ülemine parem arv. 
- Kui mudel ennustab, et kõrvits on valge, ja tegelikult kuulub see kategooriasse „valge”, nimetame seda õigeks positiivseks ennustuseks, mida näitab alumine parem arv.

Nagu arvata võis, on parem, kui õigete positiivsete ja negatiivsete ennustuste arv on suurem ning valede positiivsete ja negatiivsete ennustuste arv väiksem. See tähendab, et mudel toimib paremini.

Kuidas on segadusmaatriks seotud täpsuse ja saagisega? Mäletad, et ülal trükitud klassifitseerimisaruandes oli täpsus (0.85) ja saagis (0.67).

Täpsus = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Saagis = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ K: Kuidas mudel segadusmaatriksi põhjal toimis? V: Pole paha; tõelisi negatiivseid on palju, kuid ka mõned valenegatiivsed. 

Vaatame segadusmaatriksi abil uuesti üle varem käsitletud terminid TP/TN ja FP/FN:

🎓 Täpsus (precision): TP/(TP + FP) Asjakohaste näidete osakaal leitud näidete hulgas (nt millised sildid olid õigesti märgistatud)

🎓 Saagis (recall): TP/(TP + FN) Leitud asjakohaste näidete osakaal, olenemata sellest, kas need olid õigesti märgistatud või mitte

🎓 F1-skoor: (2 * täpsus * saagis)/(täpsus + saagis) Täpsuse ja saagise kaalutud keskmine; parim tulemus on 1 ja halvim 0

🎓 Tugi (support): iga leitud sildi esinemiste arv

🎓 Täpsus (accuracy): (TP + TN)/(TP + TN + FP + FN) Valimil õigesti ennustatud siltide protsent.

🎓 Makrokeskmine: iga sildi mõõdikute kaalumata keskmine, mis ei arvesta siltide tasakaalustamatusega.

🎓 Kaalutud keskmine: iga sildi mõõdikute keskmine, mis arvestab siltide tasakaalustamatusega, kaaludes neid toe järgi (tõeliste näidete arv iga sildi kohta).

✅ Kas oskad arvata, millist mõõdikut peaksid jälgima, kui soovid, et mudel vähendaks valenegatiivsete arvu?

## Visualiseeri selle mudeli ROC-kõver

[![Masinõpe algajatele – logistilise regressiooni toimivuse analüüs ROC-kõverate abil](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 ROC-kõverate lühikese ülevaate saamiseks klõpsa ülaloleval pildil

Teeme veel ühe visualiseeringu, et näha niinimetatud ROC-kõverat:

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

Joonista Matplotlibi abil mudeli [vastuvõtja töökarakteristik](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) ehk ROC-kõver. ROC-kõveraid kasutatakse sageli klassifikaatori väljundi hindamiseks tõeliste ja valepositiivsete näitajate alusel. „ROC-kõveratel kujutatakse tavaliselt tõeliste positiivsete määra Y-teljel ja valepositiivsete määra X-teljel.“ Seega on olulised nii kõvera järskus kui ka keskjoone ja kõvera vahele jääv ala: soovid kõverat, mis tõuseb kiiresti ja liigub keskjoonest kõrgemale. Meie puhul esineb alguses valepositiivseid, seejärel tõuseb joon kenasti keskjoonest kõrgemale:

![ROC](../../../../translated_images/et/ROC_2.777f20cdfc4988ca.webp)

Lõpuks kasuta Scikit-learn’i [`roc_auc_score` API-t](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) tegeliku „kõvera aluse pindala“ arvutamiseks (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Tulemuseks on `0.9749908725812341`. Kuna AUC väärtus jääb vahemikku 0–1, soovid võimalikult suurt skoori: mudeli AUC, mis ennustab 100% juhtudest õigesti, on 1; antud juhul on mudel _päris hea_. 

Järgnevates klassifitseerimise õppetundides õpid mudeli skooride parandamiseks kordama ja täiustama. Aga praegu õnnitlused! Oled need regressiooniõppetunnid läbinud!

---
## 🚀 Väljakutse

Logistilise regressiooni kohta on veel palju avastada! Kuid parim viis õppimiseks on katsetada. Leia andmestik, mis sobib seda tüüpi analüüsiks, ja loo selle põhjal mudel. Mida sa teada saad? Vihje: proovi [Kaggle’it](https://www.kaggle.com/search?q=logistic+regression+datasets) huvitavate andmestike leidmiseks.

## [Loengu järeltest](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Kordamine ja iseseisev õppimine

Loe läbi esimesed leheküljed sellest [Stanfordi artiklist](https://web.stanford.edu/~jurafsky/slp3/5.pdf) logistilise regressiooni praktiliste kasutusvõimaluste kohta. Mõtle, millised ülesanded sobivad paremini üht või teist tüüpi regressiooniga, mida oleme seni õppinud. Milline neist toimiks kõige paremini?

## Ülesanne 

[Selle regressiooni uuesti proovimine](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->