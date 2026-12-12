# Regression ya logistiki ya kutabiri kategoria

![Infografia ya regression ya logistiki dhidi ya regression ya mstari](../../../../translated_images/sw/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Somo hili linapatikana katika R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Utangulizi

Katika somo hili la mwisho kuhusu regression, mojawapo ya _ya kawaida_ mbinu za ML, tutaangalia Regression ya Logistiki. Ungetumia mbinu hii kugundua ruwaza za kutabiri kategoria za aina mbili. Je, peremende hii ni ya chokoleti au la? Je, ugonjwa huu unaambukiza au la? Je, mteja huyu atachagua bidhaa hii au la? 

Katika somo hili, utajifunza:

- Maktaba mpya ya taswira ya data
- Mbinu za regression ya logistiki

✅ Boresha uelewa wako wa kufanya kazi na aina hii ya regression katika [Moduli ya kujifunza](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Sharti la awali

Baada ya kufanya kazi na data ya maboga, sasa tunaifahamu vya kutosha kutambua kwamba kuna kategoria moja ya aina mbili tunayoweza kutumia: `Color`.

Hebu tujenge modeli ya regression ya logistiki ili kutabiri, kwa kuzingatia baadhi ya vigezo, _rangi ambayo boga fulani huenda likawa nayo_ (la chungwa 🎃 au jeupe 👻).

> Kwa nini tunazungumzia uainishaji wa aina mbili katika kundi la masomo kuhusu regression? Ni kwa urahisi wa lugha tu, kwani regression ya logistiki ni [mbinu ya uainishaji hasa](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), ingawa inategemea mstari. Jifunze kuhusu njia nyingine za kuainisha data katika kundi la masomo linalofuata.

## Fafanua swali

Kwa madhumuni yetu, tutaiwakilisha kama chaguo la aina mbili: 'Jeupe' au 'Si Jeupe'. Pia kuna kategoria ya 'milia' katika seti yetu ya data, lakini ina matukio machache, kwa hiyo hatutaitumia. Hata hivyo, hupotea tunapoondoa thamani tupu kwenye seti ya data.

> 🎃 Jambo la kufurahisha: wakati mwingine tunayaita maboga meupe maboga ya 'mizimu'. Si rahisi sana kuyachonga, kwa hiyo hayapendwi sana kama yale ya chungwa, lakini yana mwonekano wa kuvutia! Kwa hiyo tunaweza pia kulibadilisha swali letu kuwa: 'Mzimu' au 'Si Mzimu'. 👻

## Kuhusu regression ya logistiki

Regression ya logistiki inatofautiana na regression ya mstari, uliyojifunza awali, kwa njia chache muhimu.

[![ML kwa wanaoanza - Kuelewa Regression ya Logistiki kwa Uainishaji wa Machine Learning](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Bofya picha hapo juu kutazama muhtasari mfupi wa video kuhusu regression ya logistiki.

### Uainishaji wa aina mbili

Regression ya logistiki haina vipengele sawa na regression ya mstari. Ya kwanza hutabiri kategoria ya aina mbili ("jeupe au si jeupe") ilhali ya pili inaweza kutabiri thamani endelevu; kwa mfano, kwa kuzingatia asili ya boga na wakati wa mavuno, _bei yake itapanda kiasi gani_.

![Modeli ya Uainishaji wa Maboga](../../../../translated_images/sw/pumpkin-classifier.562771f104ad5436.webp)
> Infografia imetengenezwa na [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Aina nyingine za uainishaji

Kuna aina nyingine za regression ya logistiki, zikiwemo ya multinomial na ya ordinal:

- **Multinomial**, inayohusisha kuwa na zaidi ya kategoria moja - "Chungwa, Jeupe na Yenye Milia".
- **Ordinal**, inayohusisha kategoria zilizopangwa kwa mpangilio; ni muhimu ikiwa tunataka kupanga matokeo yetu kimantiki, kama maboga yetu yanavyopangwa kwa idadi maalumu ya ukubwa (mini,sm,med,lg,xl,xxl).

![Regression ya multinomial dhidi ya ordinal](../../../../translated_images/sw/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Vigezo SI LAZIMA vihusiane

Unakumbuka jinsi regression ya mstari ilivyofanya kazi vizuri zaidi kwa vigezo vyenye uhusiano mkubwa? Regression ya logistiki ni kinyume chake - si lazima vigezo vilingane. Hilo linafaa kwa data hii, ambayo ina uhusiano dhaifu kwa kiasi fulani.

### Unahitaji data nyingi safi

Regression ya logistiki itatoa matokeo sahihi zaidi ukitumia data nyingi zaidi; seti yetu ndogo ya data haifai kikamilifu kwa kazi hii, kwa hiyo kumbuka hilo.

[![ML kwa wanaoanza - Uchambuzi na Maandalizi ya Data kwa Regression ya Logistiki](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Bofya picha hapo juu kutazama muhtasari mfupi wa video kuhusu kuandaa data kwa regression ya mstari

✅ Fikiria aina za data zinazofaa kutumika katika regression ya logistiki

## Zoezi - panga data vizuri

Kwanza, safisha data kidogo kwa kuondoa thamani tupu na kuchagua baadhi tu ya safu wima:

1. Ongeza msimbo ufuatao:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins.dropna(inplace=True)
    ```

    Unaweza kutazama dataframe yako mpya wakati wowote:

    ```python
    pumpkins.info
    ```

### Taswira - mchoro wa kategoria

Kufikia sasa umepakia [daftari la mwanzo](./notebook.ipynb) lenye data ya maboga tena na kuisafisha ili kuhifadhi seti ya data yenye vigezo vichache, ikiwemo `Color`. Hebu tuoneshe dataframe kwenye daftari kwa kutumia maktaba tofauti: [Seaborn](https://seaborn.pydata.org/index.html), ambayo imejengwa juu ya Matplotlib tuliyotumia awali. 

Seaborn hutoa njia kadhaa nzuri za kuonesha data yako. Kwa mfano, unaweza kulinganisha mgawanyo wa data kwa kila `Variety` na `Color` katika mchoro wa kategoria.

1. Tengeneza mchoro kama huo kwa kutumia `catplot` kazi, ukitumia data yetu ya maboga `pumpkins`, na kubainisha ramani ya rangi kwa kila kategoria ya boga (chungwa au jeupe):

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

    ![Gridi ya data iliyooneshwa kwa taswira](../../../../translated_images/sw/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Uchakataji wa awali wa data: usimbaji wa vipengele na lebo
Seti yetu ya data ya maboga ina thamani za maandishi katika safu wima zake zote. Kufanya kazi na data ya kategoria ni rahisi kueleweka kwa binadamu, lakini si kwa mashine. Algoriti za machine learning hufanya kazi vizuri kwa nambari. Ndiyo maana usimbaji ni hatua muhimu sana katika awamu ya uchakataji wa awali wa data, kwani hutuwezesha kubadilisha data ya kategoria kuwa data ya nambari bila kupoteza taarifa yoyote. Usimbaji mzuri husaidia kujenga modeli nzuri.

Kuna aina kuu mbili za visimbaji vya usimbaji wa vipengele:

1. Kisimbaji cha ordinal: kinafaa kwa vigezo vya ordinal, ambavyo ni vigezo vya kategoria ambavyo data yake hufuata mpangilio wa kimantiki, kama safu wima ya `Item Size` katika seti yetu ya data. Huunda ulinganifu ambapo kila kategoria inawakilishwa na nambari, ambayo ni nafasi ya kategoria katika safu wima.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kisimbaji cha kategoria: kinafaa kwa vigezo vya nominal, ambavyo ni vigezo vya kategoria ambavyo data yake haifuati mpangilio wa kimantiki, kama vipengele vyote tofauti na `Item Size` katika seti yetu ya data. Huu ni usimbaji wa one-hot, yaani kila kategoria inawakilishwa na safu wima ya aina mbili: kigezo kilichosimbwa huwa 1 ikiwa boga ni la aina hiyo ya Variety na 0 vinginevyo.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Kisha, `ColumnTransformer` hutumika kuunganisha visimbaji vingi katika hatua moja na kuvitumia kwenye safu wima zinazofaa.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Kwa upande mwingine, ili kusimba lebo, tunatumia darasa la scikit-learn `LabelEncoder` , ambalo ni darasa saidizi la kusaidia kusawazisha lebo ili ziwe na thamani kati ya 0 na n_classes-1 (hapa, 0 na 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Baada ya kusimba vipengele na lebo, tunaweza kuviunganisha katika dataframe mpya `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Kuna faida gani za kutumia kisimbaji cha ordinal kwa `Item Size` safu wima?

### Changanua uhusiano kati ya vigezo

Sasa kwa kuwa tumefanyia data yetu uchakataji wa awali, tunaweza kuchanganua uhusiano kati ya vipengele na lebo ili kupata wazo la jinsi modeli itakavyoweza kutabiri lebo kwa kutumia vipengele.
Njia bora ya kufanya uchanganuzi wa aina hii ni kuchora data. Tutatumia tena kazi ya Seaborn ya `catplot` , ili kuonesha uhusiano kati ya `Item Size`,  `Variety` na `Color` katika mchoro wa kategoria. Ili kuchora data vizuri zaidi, tutatumia safu wima iliyosimbwa ya `Item Size` na safu wima ambayo haijasimbwa ya `Variety` safu wima.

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
![Catplot ya data iliyooneshwa kwa taswira](../../../../translated_images/sw/pumpkins_catplot_2.87a354447880b388.webp)

### Tumia mchoro wa swarm

Kwa kuwa Color ni kategoria ya aina mbili (Jeupe au Si Jeupe), inahitaji 'mbinu [maalumu](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) ya kuonesha kwa taswira'. Kuna njia nyingine za kuonesha uhusiano wa kategoria hii na vigezo vingine. 

Unaweza kuonesha vigezo kando kando kwa kutumia michoro ya Seaborn.

1. Jaribu mchoro wa 'swarm' kuonesha mgawanyo wa thamani:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Swarm ya data iliyooneshwa kwa taswira](../../../../translated_images/sw/swarm_2.efeacfca536c2b57.webp)

**Tahadhari**: msimbo ulio hapo juu unaweza kutoa onyo, kwani seaborn haiwezi kuwakilisha idadi kubwa kiasi hiki ya pointi za data katika mchoro wa swarm. Suluhisho moja linalowezekana ni kupunguza ukubwa wa alama kwa kutumia kigezo cha 'size'. Hata hivyo, fahamu kwamba hili huathiri urahisi wa kusoma mchoro.


> **🧮 Nioneshe Hisabati**
>
> Regression ya logistiki hutegemea dhana ya 'uwezekano wa juu zaidi' kwa kutumia [vitendaji vya sigmoid](https://wikipedia.org/wiki/Sigmoid_function). 'Kitendaji cha Sigmoid' kinapooneshwa kwenye mchoro huwa na umbo la 'S'. Huchukua thamani na kuibadilisha kuwa thamani iliyo kati ya 0 na 1. Mkondo wake pia huitwa 'mkondo wa logistiki'. Fomula yake ni kama ifuatavyo:
>
> ![kitendaji cha logistiki](../../../../translated_images/sw/sigmoid.8b7ba9d095c789cf.webp)
>
> ambapo sehemu ya katikati ya sigmoid iko kwenye nukta ya x yenye thamani ya 0, L ni thamani ya juu zaidi ya mkondo, na k ni ukali wa mwinuko wa mkondo. Ikiwa matokeo ya kitendaji ni zaidi ya 0.5, lebo husika itapewa darasa la '1' katika chaguo la aina mbili. La sivyo, itaainishwa kama '0'.

## Jenga modeli yako

Kujenga modeli ya kutafuta uainishaji huu wa aina mbili ni rahisi ajabu katika Scikit-learn.

[![ML kwa wanaoanza - Regression ya Logistiki kwa uainishaji wa data](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Bofya picha hapo juu kutazama muhtasari mfupi wa video kuhusu kujenga modeli ya regression ya mstari

1. Chagua vigezo unavyotaka kutumia katika modeli yako ya uainishaji na ugawanye seti za mafunzo na majaribio kwa kuita `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Sasa unaweza kuifundisha modeli yako kwa kuita `fit()` kwa kutumia data yako ya mafunzo, kisha uchapishe matokeo yake:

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

    Angalia ubao wa matokeo wa modeli yako. Si mbaya, ukizingatia una takribani mistari 1000 tu ya data:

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

## Uelewa bora kupitia matriksi ya mkanganyiko

Ingawa unaweza kupata ripoti ya ubao wa matokeo [ya istilahi](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) kwa kuchapisha vipengee vilivyo hapo juu, unaweza kuelewa modeli yako kwa urahisi zaidi ukitumia [matriksi ya mkanganyiko](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) ili kutusaidia kuelewa utendaji wa modeli.

> 🎓 '[matriksi ya mkanganyiko](https://wikipedia.org/wiki/Confusion_matrix)' (au 'matriksi ya makosa') ' ni jedwali linaloonesha chanya na hasi za kweli dhidi ya zile za uongo za modeli yako, na hivyo kupima usahihi wa utabiri.

1. Ili kutumia vipimo vya mkanganyiko, ita `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Angalia matriksi ya mkanganyiko ya modeli yako:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

Katika Scikit-learn, safu za matriksi ya mkanganyiko (mhimili 0) ni lebo halisi na safu wima ni (mhimili 1) lebo zilizotabiriwa.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  Hasi ya kweli   |  Chanya ya uongo   |
|   1   |  Hasi ya uongo   |  Chanya ya kweli   |

Nini kinaendelea hapa? Tuseme modeli yetu imeombwa kuainisha maboga katika kategoria mbili: 'nyeupe' na 'si nyeupe'.

- Ikiwa modeli yako inatabiri boga kuwa si jeupe na kwa hakika liko katika kategoria ya 'si jeupe', tunaita hilo hasi ya kweli, inayooneshwa na nambari iliyo juu kushoto.
- Ikiwa modeli yako inatabiri boga kuwa jeupe na kwa hakika liko katika kategoria ya 'si jeupe', tunaita hilo hasi ya uongo, inayooneshwa na nambari iliyo chini kushoto. 
- Ikiwa modeli yako inatabiri boga kuwa si jeupe na kwa hakika liko katika kategoria ya 'jeupe', tunaita hilo chanya ya uongo, inayooneshwa na nambari iliyo juu kulia. 
- Ikiwa modeli yako inatabiri boga kuwa jeupe na kwa hakika liko katika kategoria ya 'jeupe', tunaita hilo chanya ya kweli, inayooneshwa na nambari iliyo chini kulia.

Kama ulivyoweza kukisia, ni vyema kuwa na idadi kubwa zaidi ya chanya na hasi za kweli na idadi ndogo zaidi ya chanya na hasi za uongo; hilo linaashiria kuwa modeli inafanya kazi vizuri zaidi.

Matriksi ya mkanganyiko inahusianaje na precision na recall? Kumbuka, ripoti ya uainishaji iliyochapishwa hapo juu ilionesha precision (0.85) na recall (0.67).

Precision = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Recall = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ S: Kulingana na matriksi ya mkanganyiko, modeli ilifanya kazi vipi? J: Si vibaya; kuna idadi nzuri ya hasi za kweli, lakini pia kuna chache za hasi za uongo. 

Hebu tukague tena istilahi tulizoona awali kwa kutumia ulinganifu wa matriksi ya mkanganyiko wa TP/TN na FP/FN:

🎓 Usahihi: TP/(TP + FP) Sehemu ya mifano husika miongoni mwa mifano iliyopatikana (kwa mfano, ni lebo zipi zilizopewa lebo sahihi)

🎓 Urejeshaji: TP/(TP + FN) Sehemu ya mifano husika iliyopatikana, iwe imepewa lebo sahihi au la

🎓 Alama ya f1: (2 * usahihi * urejeshaji)/(usahihi + urejeshaji) Wastani wenye uzito wa usahihi na urejeshaji; bora zaidi ni 1 na mbaya zaidi ni 0

🎓 Usaidizi: Idadi ya matukio ya kila lebo yaliyopatikana

🎓 Usahihi wa jumla: (TP + TN)/(TP + TN + FP + FN) Asilimia ya lebo zilizotabiriwa kwa usahihi katika sampuli.

🎓 Wastani wa jumla: Kukokotoa wastani usio na uzito wa vipimo kwa kila lebo, bila kuzingatia kutokulingana kwa idadi ya lebo.

🎓 Wastani wenye uzito: Kukokotoa wastani wa vipimo kwa kila lebo, huku kutokulingana kwa idadi ya lebo kukizingatiwa kwa kuzipa uzito kulingana na usaidizi wake (idadi ya mifano halisi kwa kila lebo).

✅ Je, unaweza kufikiria ni kipimo gani unapaswa kufuatilia ikiwa unataka modeli yako ipunguze idadi ya hasi za uongo?

## Onyesha kwa mchoro mkunjo wa ROC wa modeli hii

[![ML kwa wanaoanza - Kuchanganua Utendaji wa Regression ya Logistic kwa kutumia Mikunjo ya ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Bofya picha iliyo hapo juu ili kutazama muhtasari mfupi wa video kuhusu mikunjo ya ROC

Hebu tufanye mchoro mmoja zaidi ili kuona mkunjo unaoitwa 'ROC':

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

Kwa kutumia Matplotlib, chora [Sifa ya Uendeshaji wa Mpokeaji](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) ya modeli, au ROC. Mikunjo ya ROC hutumiwa mara nyingi kupata picha ya matokeo ya kiainishaji kwa kulinganisha chanya zake za kweli na za uongo. "Mikunjo ya ROC kwa kawaida huonyesha kiwango cha chanya za kweli kwenye mhimili wa Y, na kiwango cha chanya za uongo kwenye mhimili wa X." Kwa hiyo, mwinuko wa mkunjo na nafasi kati ya mstari wa katikati na mkunjo ni muhimu: unataka mkunjo unaopanda juu haraka na kuvuka mstari. Katika hali yetu, kuna chanya za uongo mwanzoni, kisha mstari unapanda juu na kuvuka ipasavyo:

![ROC](../../../../translated_images/sw/ROC_2.777f20cdfc4988ca.webp)

Hatimaye, tumia [`roc_auc_score` API ya](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) Scikit-learn ili kukokotoa 'Eneo Halisi Chini ya Mkunjo' (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Matokeo ni `0.9749908725812341`. Kwa kuwa AUC huwa kati ya 0 na 1, unataka alama kubwa, kwa sababu modeli inayotabiri kwa usahihi kwa asilimia 100 itakuwa na AUC ya 1; katika hali hii, modeli ni _nzuri sana_. 

Katika masomo yajayo kuhusu uainishaji, utajifunza jinsi ya kufanya marekebisho hatua kwa hatua ili kuboresha alama za modeli yako. Lakini kwa sasa, hongera! Umekamilisha masomo haya ya regression!

---
## 🚀Changamoto

Kuna mengi zaidi ya kuchunguza kuhusu regression ya logistic! Lakini njia bora zaidi ya kujifunza ni kufanya majaribio. Tafuta seti ya data inayofaa kwa aina hii ya uchanganuzi na ujenge modeli nayo. Unajifunza nini? Dokezo: jaribu [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) ili kupata seti za data zinazovutia.

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Mapitio na Kujisomea

Soma kurasa chache za mwanzo za [makala hii kutoka Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) kuhusu baadhi ya matumizi ya vitendo ya regression ya logistic. Fikiria kuhusu kazi zinazofaa zaidi kwa aina moja au nyingine ya regression tulizosoma hadi sasa. Ni ipi itakayofanya kazi vizuri zaidi?

## Kazi ya nyumbani 

[Jaribu tena somo hili la regression](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->