# Logistic regression upang mahulaan ang mga kategorya

![Infographic tungkol sa logistic at linear regression](../../../../translated_images/tl/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Pagsusulit bago ang leksiyon](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Available ang araling ito sa R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Panimula

Sa huling araling ito tungkol sa Regression, titingnan natin ang isa sa mga batayang _klasikong_ pamamaraan ng ML: Logistic Regression. Gagamitin mo ang pamamaraang ito upang tumuklas ng mga pattern at makahula ng mga binary na kategorya. Tsokolate ba ang kendi na ito o hindi? Nakakahawa ba ang sakit na ito o hindi? Pipiliin ba ng kostumer na ito ang produktong ito o hindi? 

Sa araling ito, matututuhan mo ang:

- Isang bagong library para sa visualization ng data
- Mga pamamaraan para sa logistic regression

✅ Palalimin ang iyong pag-unawa sa paggamit ng ganitong uri ng regression sa [module ng pagkatuto](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Kinakailangan

Matapos nating pag-aralan ang pumpkin data, sapat na ang alam natin dito upang matukoy na may isang binary na kategoryang maaari nating gamitin: `Color`.

Bumuo tayo ng logistic regression model upang mahulaan, batay sa ilang variable, _kung anong kulay malamang ang isang partikular na kalabasa_ (kahel 🎃 o puti 👻).

> Bakit natin pinag-uusapan ang binary classification sa isang pangkat ng mga aralin tungkol sa regression? Para lamang sa kaginhawahan sa pananalita, dahil ang logistic regression ay [talagang isang paraan ng classification](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), bagama't nakabatay ito sa linear regression. Alamin ang iba pang paraan ng pag-classify ng data sa susunod na pangkat ng mga aralin.

## Tukuyin ang tanong

Para sa ating layunin, ilalarawan natin ito bilang binary: 'Puti' o 'Hindi Puti'. Mayroon ding kategoryang 'may guhit' sa ating dataset, pero kakaunti lang ang mga halimbawa nito kaya hindi natin ito gagamitin. Mawawala rin ito kapag inalis natin ang mga null value sa dataset.

> 🎃 Nakakatuwang katotohanan: kung minsan, tinatawag nating 'multo' na kalabasa ang mga puting kalabasa. Hindi madaling ukitan ang mga ito kaya hindi sila kasing popular ng mga kulay kahel, pero maganda silang tingnan! Kaya maaari rin nating baguhin ang tanong bilang: 'Multo' o 'Hindi Multo'. 👻

## Tungkol sa logistic regression

May ilang mahahalagang pagkakaiba ang logistic regression sa linear regression na natutuhan mo dati.

[![ML para sa mga nagsisimula - Pag-unawa sa Logistic Regression para sa Machine Learning Classification](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 I-click ang larawan sa itaas para manood ng maikling pangkalahatang video tungkol sa logistic regression.

### Binary classification

Hindi nag-aalok ang logistic regression ng mga kaparehong feature ng linear regression. Nagbibigay ang una ng prediksyon tungkol sa isang binary na kategorya ("puti o hindi puti") samantalang kayang manghula ng huli ng mga tuloy-tuloy na value, halimbawa, batay sa pinagmulan ng kalabasa at panahon ng pag-aani, _kung gaano tataas ang presyo nito_.

![Modelo ng pag-uuri ng kalabasa](../../../../translated_images/tl/pumpkin-classifier.562771f104ad5436.webp)
> Infographic ni [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Iba pang uri ng classification

May iba pang uri ng logistic regression, kabilang ang multinomial at ordinal:

- **Multinomial**, na kinabibilangan ng mahigit sa isang kategorya - "Kahel, Puti, at May Guhit".
- **Ordinal**, na kinabibilangan ng mga kategoryang may pagkakasunod-sunod; kapaki-pakinabang ito kung gusto nating lohikal na ayusin ang mga resulta, gaya ng mga kalabasang inayos ayon sa takdang bilang ng mga laki (mini,sm,med,lg,xl,xxl).

![Multinomial kumpara sa ordinal regression](../../../../translated_images/tl/multinomial-vs-ordinal.36701b4850e37d86.webp)

### HINDI kailangang magkaugnay ang mga variable

Naalala mo ba kung paanong mas gumagana ang linear regression kapag mas magkakaugnay ang mga variable? Kabaligtaran nito ang logistic regression: hindi kailangang magkatugma ang mga variable. Angkop ito sa data na ito, na medyo mahina ang mga ugnayan.

### Kailangan mo ng maraming malinis na data

Magbibigay ng mas tumpak na resulta ang logistic regression kung mas marami kang gagamiting data; hindi pinakamainam ang maliit nating dataset para sa gawaing ito, kaya tandaan iyan.

[![ML para sa mga nagsisimula - Pagsusuri at paghahanda ng data para sa Logistic Regression](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 I-click ang larawan sa itaas para manood ng maikling pangkalahatang video tungkol sa paghahanda ng data para sa linear regression

✅ Pag-isipan kung anong mga uri ng data ang angkop gamitin sa logistic regression

## Ehersisyo - ayusin ang data

Una, linisin nang kaunti ang data sa pamamagitan ng pag-aalis ng mga null value at pagpili lamang ng ilan sa mga column:

1. Idagdag ang sumusunod na code:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Maaari mong silipin anumang oras ang bago mong dataframe:

    ```python
    pumpkins.info
    ```

### Visualization - categorical plot

Sa puntong ito, na-load mo na ang [notebook na panimula](./notebook.ipynb) na may pumpkin data, at nilinis mo itong muli upang mapanatili ang isang dataset na naglalaman ng ilang variable, kabilang ang `Color`. I-visualize natin ang dataframe sa notebook gamit ang ibang library: [Seaborn](https://seaborn.pydata.org/index.html), na binuo batay sa Matplotlib na ginamit natin kanina. 

May ilang magagandang paraan ang Seaborn para i-visualize ang iyong data. Halimbawa, maaari mong paghambingin ang mga distribusyon ng data para sa bawat `Variety` at `Color` sa isang categorical plot.

1. Gumawa ng ganitong plot gamit ang `catplot` function, at gamitin ang pumpkin data natin `pumpkins`, saka tumukoy ng color mapping para sa bawat kategorya ng kalabasa (kahel o puti):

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

    ![Isang grid ng na-visualize na data](../../../../translated_images/tl/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Paunang pagproseso ng data: pag-encode ng feature at label
May mga value na string ang lahat ng column sa ating pumpkins dataset. Madaling maunawaan ng mga tao ang categorical data, pero hindi ng mga makina. Mahusay gumana ang mga algorithm ng machine learning sa mga numero. Kaya napakahalagang hakbang ang encoding sa yugto ng paunang pagproseso ng data, dahil nagbibigay-daan ito na gawing numerikal na data ang categorical data nang walang nawawalang impormasyon. Nakatutulong ang mahusay na encoding sa pagbuo ng mahusay na modelo.

May dalawang pangunahing uri ng encoder para sa pag-encode ng feature:

1. Ordinal encoder: angkop ito sa mga ordinal na variable, na mga categorical variable kung saan sumusunod sa lohikal na pagkakasunod-sunod ang data, gaya ng `Item Size` column sa dataset natin. Gumagawa ito ng mapping kung saan kinakatawan ang bawat kategorya ng isang numero, na nagpapakita ng pagkakasunod-sunod ng kategorya sa column.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Categorical encoder: angkop ito sa mga nominal na variable, na mga categorical variable kung saan walang lohikal na pagkakasunod-sunod ang data, gaya ng lahat ng feature maliban sa `Item Size` sa dataset natin. One-hot encoding ito, ibig sabihin, kinakatawan ang bawat kategorya ng binary column: katumbas ng 1 ang naka-encode na variable kung kabilang ang kalabasa sa Variety na iyon, at 0 naman kung hindi.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Pagkatapos, `ColumnTransformer` ang ginagamit para pagsamahin ang maraming encoder sa iisang hakbang at ilapat ang mga ito sa naaangkop na mga column.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Sa kabilang banda, para i-encode ang label, ginagamit natin ang scikit-learn `LabelEncoder` class, isang utility class na tumutulong sa pag-normalize ng mga label upang mga value lamang sa pagitan ng 0 at n_classes-1 (dito, 0 at 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Kapag na-encode na natin ang mga feature at label, maaari natin silang pagsamahin sa isang bagong dataframe `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Ano ang mga pakinabang ng paggamit ng ordinal encoder para sa `Item Size` column?

### Suriin ang mga ugnayan sa pagitan ng mga variable

Ngayong nauna na nating naproseso ang data, masusuri na natin ang mga ugnayan sa pagitan ng mga feature at label upang magkaroon ng ideya kung gaano kahusay mahuhulaan ng modelo ang label batay sa mga feature.
Pinakamainam na paraan para gawin ang ganitong pagsusuri ang pag-plot ng data. Gagamitin nating muli ang Seaborn `catplot` function upang i-visualize ang mga ugnayan sa pagitan ng `Item Size`,  `Variety` at `Color` sa isang categorical plot. Para mas maayos na ma-plot ang data, gagamitin natin ang naka-encode na `Item Size` column at ang hindi naka-encode na `Variety` column.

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
![Catplot ng na-visualize na data](../../../../translated_images/tl/pumpkins_catplot_2.87a354447880b388.webp)

### Gumamit ng swarm plot

Dahil binary na kategorya ang Color (Puti o Hindi), kailangan nito ng ' [espesyalisadong paraan](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) ng visualization'. May iba pang paraan para i-visualize ang ugnayan ng kategoryang ito sa iba pang variable. 

Maaari mong i-visualize ang mga variable nang magkakatabi gamit ang mga Seaborn plot.

1. Subukan ang 'swarm' plot upang ipakita ang distribusyon ng mga value:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Isang pangkat ng na-visualize na data](../../../../translated_images/tl/swarm_2.efeacfca536c2b57.webp)

**Babala**: maaaring maglabas ng babala ang code sa itaas dahil hindi kayang katawanin ng seaborn sa swarm plot ang napakaraming datapoint. Ang isang posibleng solusyon ay paliitin ang marker gamit ang parameter na 'size'. Gayunman, tandaan na maaapektuhan nito ang pagiging madaling basahin ng plot.


> **🧮 Ipakita sa Akin ang Matematika**
>
> Nakabatay ang logistic regression sa konsepto ng 'maximum likelihood' gamit ang [mga sigmoid function](https://wikipedia.org/wiki/Sigmoid_function). Mukhang 'S' ang hugis ng 'Sigmoid Function' sa isang plot. Kumuha ito ng value at iniaayon iyon sa isang value sa pagitan ng 0 at 1. Tinatawag ding 'logistic curve' ang kurba nito. Ganito ang pormula nito:
>
> ![logistic function](../../../../translated_images/tl/sigmoid.8b7ba9d095c789cf.webp)
>
> kung saan nasa x=0 ang midpoint ng sigmoid, ang L ang pinakamataas na value ng kurba, at ang k ang tarik ng kurba. Kung higit sa 0.5 ang kinalabasan ng function, itatalaga ang label na pinag-uusapan sa class na '1' ng binary na pagpipilian. Kung hindi, ikaklasipika ito bilang '0'.

## Buuin ang iyong modelo

Nakakagulat na simple ang pagbuo ng modelo para hanapin ang mga binary classification na ito sa Scikit-learn.

[![ML para sa mga nagsisimula - Logistic Regression para sa classification ng data](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 I-click ang larawan sa itaas para manood ng maikling pangkalahatang video tungkol sa pagbuo ng linear regression model

1. Piliin ang mga variable na gusto mong gamitin sa classification model at hatiin ang training at test set sa pamamagitan ng pagtawag sa `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Ngayon ay maaari mo nang sanayin ang iyong modelo sa pamamagitan ng pagtawag sa `fit()` gamit ang iyong training data, at ilabas ang resulta nito:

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

    Tingnan ang talaan ng resulta ng iyong modelo. Hindi ito masama, kung isasaalang-alang na mga 1000 row lang ng data ang mayroon ka:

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

## Mas madaling makaunawa gamit ang confusion matrix

Bagama't maaari kang makakuha ng ulat ng talaan ng resulta [terms](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) sa pamamagitan ng pag-print sa mga item sa itaas, maaaring mas madali mong maunawaan ang modelo mo gamit ang [confusion matrix](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) upang matulungan tayong maunawaan kung kumusta ang performance ng modelo.

> 🎓 Ang isang '[confusion matrix](https://wikipedia.org/wiki/Confusion_matrix)' (o 'error matrix') ay isang talahanayang nagpapakita ng mga true at false positive at negative ng iyong modelo, at sa gayon ay nasusukat ang katumpakan ng mga prediksyon.

1. Para gumamit ng confusion metrics, tawagin ang `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Tingnan ang confusion matrix ng iyong modelo:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

Sa Scikit-learn, ang mga row sa (axis 0) ay mga aktuwal na label at ang mga column sa (axis 1) ay mga hinulaang label.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Ano ang nangyayari rito? Ipagpalagay nating hinihiling sa ating modelo na uriin ang mga kalabasa sa dalawang binary na kategorya: 'puti' at 'hindi puti'.

- Kung hinulaan ng modelo mo na hindi puti ang kalabasa at kabilang talaga ito sa kategoryang 'hindi puti', tinatawag natin itong true negative, na ipinapakita ng numero sa kaliwang itaas.
- Kung hinulaan ng modelo mo na puti ang kalabasa pero kabilang talaga ito sa kategoryang 'hindi puti', tinatawag natin itong false negative, na ipinapakita ng numero sa kaliwang ibaba. 
- Kung hinulaan ng modelo mo na hindi puti ang kalabasa pero kabilang talaga ito sa kategoryang 'puti', tinatawag natin itong false positive, na ipinapakita ng numero sa kanang itaas. 
- Kung hinulaan ng modelo mo na puti ang kalabasa at kabilang talaga ito sa kategoryang 'puti', tinatawag natin itong true positive, na ipinapakita ng numero sa kanang ibaba.

Gaya ng nahulaan mo, mas mainam kung mas marami ang true positive at true negative at mas kaunti ang false positive at false negative, na nagpapahiwatig na mas mahusay ang performance ng modelo.

Paano nauugnay ang confusion matrix sa precision at recall? Tandaan na ipinakita ng classification report na inilabas sa itaas ang precision (0.85) at recall (0.67).

Precision = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Recall = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ T: Batay sa confusion matrix, kumusta ang naging resulta ng modelo? S: Hindi naman masama; maraming true negative pero mayroon ding ilang false negative. 

Balikan natin ang mga terminong nakita natin kanina sa tulong ng pagtutumbas ng confusion matrix ng TP/TN at FP/FN:

🎓 Precision: TP/(TP + FP) Ang bahagi ng mga kaugnay na instance sa mga nakuha na instance (hal., kung aling mga label ang nalagyan ng tamang label)

🎓 Recall: TP/(TP + FN) Ang bahagi ng mga kaugnay na instance na nakuha, nalagyan man ng tamang label o hindi

🎓 f1-score: (2 * precision * recall)/(precision + recall) Isang weighted average ng precision at recall; pinakamaganda ang 1 at pinakamahina ang 0

🎓 Support: Ang bilang ng paglitaw ng bawat nakuhang label

🎓 Accuracy: (TP + TN)/(TP + TN + FP + FN) Ang porsiyento ng mga label sa isang sample na naihula nang tama.

🎓 Macro Avg: Pagkuwenta ng hindi naka-weight na mean ng mga metric para sa bawat label, nang hindi isinasaalang-alang ang hindi pagkakapantay-pantay ng mga label.

🎓 Weighted Avg: Pagkuwenta ng mean ng mga metric para sa bawat label, na isinasaalang-alang ang hindi pagkakapantay-pantay ng mga label sa pamamagitan ng pag-weight sa mga ito ayon sa support ng mga ito (ang bilang ng mga tunay na instance para sa bawat label).

✅ Naiisip mo ba kung aling metric ang dapat mong bantayan kung gusto mong mabawasan ng iyong modelo ang bilang ng mga false negative?

## I-visualize ang ROC curve ng modelong ito

[![ML para sa mga nagsisimula - Pagsusuri sa Performance ng Logistic Regression gamit ang ROC Curves](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 I-click ang larawan sa itaas para sa maikling pangkalahatang-ideya ng mga ROC curve sa video

Gumawa pa tayo ng isang visualization para makita ang tinatawag na 'ROC' curve:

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

Gamit ang Matplotlib, iguhit ang [Katangiang Pang-operasyon ng Pagtanggap](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) ng modelo, o ROC. Madalas gamitin ang mga ROC curve upang makita ang output ng isang classifier batay sa mga true positive at false positive nito. “Karaniwang ipinapakita sa mga ROC curve ang true positive rate sa Y axis at ang false positive rate sa X axis.” Kaya mahalaga ang tarik ng curve at ang pagitan nito at ng gitnang linya: gusto mo ng curve na mabilis na pataas at lumampas sa linya. Sa kaso natin, may mga false positive sa simula, at pagkatapos ay maayos na pataas at lumampas sa linya:

![ROC](../../../../translated_images/tl/ROC_2.777f20cdfc4988ca.webp)

Panghuli, gamitin ang [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) ng Scikit-learn upang kalkulahin ang aktuwal na 'Area Under the Curve' (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Ang resulta ay `0.9749908725812341`. Dahil nasa pagitan ng 0 at 1 ang AUC, gusto mo ng mataas na score, dahil magkakaroon ng AUC na 1 ang modelong 100% tama sa mga hula nito; sa kasong ito, ang modelo ay _medyo mahusay_. 

Sa mga susunod na aralin tungkol sa classification, matututuhan mo kung paano paulit-ulit na pagbutihin ang mga score ng iyong modelo. Pero sa ngayon, binabati kita! Natapos mo na ang mga araling ito tungkol sa regression!

---
## 🚀Hamon

Marami pang dapat talakayin tungkol sa logistic regression! Pero pinakamainam matuto sa pamamagitan ng pag-eeksperimento. Humanap ng dataset na angkop sa ganitong uri ng pagsusuri at bumuo ng modelo gamit ito. Ano ang matututuhan mo? Pahiwatig: subukan ang [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) para sa mga kawili-wiling dataset.

## [Pagsusulit pagkatapos ng lektura](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Pagbabalik-aral at Sariling Pag-aaral

Basahin ang unang ilang pahina ng [papel na ito mula sa Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) tungkol sa ilang praktikal na gamit ng logistic regression. Pag-isipan kung aling mga gawain ang mas angkop sa isa o sa iba pang uri ng regression task na napag-aralan natin hanggang ngayon. Alin ang pinakamainam gamitin?

## Takdang-aralin 

[Ulitin ang regression na ito](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->