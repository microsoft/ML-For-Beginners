# Urejeshaji wa logistiki wa kutabiri kategoria

![Infografia ya urejeshaji wa logistiki dhidi ya urejeshaji wa mstari](../../../../translated_images/sw/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Somo hili linapatikana katika R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Utangulizi

Katika somo hili la mwisho kuhusu urejeshaji, mojawapo ya _ya kale_ mbinu za ML, tutaangalia urejeshaji wa logistiki. Ungetumia mbinu hii kugundua mifumo ya kutabiri kategoria za jozi. Je, peremende hii ni ya chokoleti au la? Je, ugonjwa huu unaambukiza au la? Je, mteja huyu atachagua bidhaa hii au la? 

Katika somo hili, utajifunza:

- Maktaba mpya ya kuonyesha data kwa taswira
- Mbinu za urejeshaji wa logistiki

✅ Panua uelewa wako wa kutumia aina hii ya urejeshaji katika [Moduli ya kujifunza](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Masharti ya awali

Baada ya kufanya kazi na data ya maboga, sasa tunaifahamu vya kutosha kutambua kwamba kuna kategoria moja ya jozi tunayoweza kutumia: `Color`.

Hebu tujenge modeli ya urejeshaji wa logistiki ili kutabiri, kutokana na vigezo fulani, _boga fulani lina uwezekano gani wa kuwa na rangi gani_ (machungwa 🎃 au meupe 👻).

> Kwa nini tunazungumzia uainishaji wa jozi katika kundi la masomo kuhusu urejeshaji? Ni kwa sababu tu ya urahisi wa lugha, kwani urejeshaji wa logistiki [kwa kweli ni mbinu ya uainishaji](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), ingawa inategemea mstari. Jifunze kuhusu njia nyingine za kuainisha data katika kundi lijalo la masomo.

## Fafanua swali

Kwa madhumuni yetu, tutalieleza hili kama jozi: 'Jeupe' au 'Si Jeupe'. Pia kuna kategoria ya 'milia' katika mkusanyiko wetu wa data, lakini ina mifano michache, kwa hiyo hatutaitumia. Hata hivyo, hutoweka tunapoondoa thamani tupu kwenye mkusanyiko wa data.

> 🎃 Ukweli wa kufurahisha: wakati mwingine maboga meupe huitwa maboga ya 'mzimu'. Si rahisi sana kuyachonga, kwa hiyo hayapendwi sana kama yale ya machungwa, lakini yanaonekana ya kuvutia! Kwa hiyo tunaweza pia kulibadili swali letu kuwa: 'Mzimu' au 'Si Mzimu'. 👻

## Kuhusu urejeshaji wa logistiki

Urejeshaji wa logistiki unatofautiana na urejeshaji wa mstari, uliojifunza hapo awali, kwa njia chache muhimu.

[![ML kwa wanaoanza - Kuelewa Urejeshaji wa Logistiki kwa Uainishaji wa Kujifunza kwa Mashine](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Bofya picha iliyo hapo juu ili kutazama muhtasari mfupi wa video kuhusu urejeshaji wa logistiki.

### Uainishaji wa jozi

Urejeshaji wa logistiki hauna vipengele sawa na urejeshaji wa mstari. Wa kwanza hutabiri kategoria ya jozi ("jeupe au si jeupe") ilhali wa pili unaweza kutabiri thamani zinazoendelea, kwa mfano, kutokana na asili ya boga na wakati wa kuvuna, _bei yake itaongezeka kwa kiasi gani_.

![Modeli ya Uainishaji wa Maboga](../../../../translated_images/sw/pumpkin-classifier.562771f104ad5436.webp)
> Infografia ya [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Aina nyingine za uainishaji

Kuna aina nyingine za urejeshaji wa logistiki, zikiwemo za kategoria nyingi na za mpangilio:

- **Kategoria nyingi**, ambayo inahusisha kuwa na zaidi ya kategoria moja - "Machungwa, Meupe na Yenye Milia".
- **Ya mpangilio**, ambayo inahusisha kategoria zilizopangwa, muhimu ikiwa tunataka kupanga matokeo yetu kimantiki, kama maboga yetu yaliyopangwa kwa idadi finiti ya ukubwa (mini,sm,med,lg,xl,xxl).

![Urejeshaji wa kategoria nyingi dhidi ya urejeshaji wa mpangilio](../../../../translated_images/sw/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Vigezo SI LAZIMA viwe na uhusiano

Je, unakumbuka kuwa urejeshaji wa mstari ulifanya kazi vizuri zaidi kukiwa na vigezo vyenye uhusiano mkubwa? Urejeshaji wa logistiki ni kinyume chake - si lazima vigezo vilingane. Hilo linafaa kwa data hii, ambayo ina uhusiano dhaifu kwa kiasi fulani.

### Unahitaji data nyingi safi

Urejeshaji wa logistiki utatoa matokeo sahihi zaidi ukitumia data nyingi zaidi; mkusanyiko wetu mdogo wa data si bora kwa kazi hii, kwa hiyo kumbuka hilo.

[![ML kwa wanaoanza - Uchambuzi na Utayarishaji wa Data kwa Urejeshaji wa Logistiki](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Bofya picha iliyo hapo juu ili kutazama muhtasari mfupi wa video kuhusu utayarishaji wa data kwa urejeshaji wa mstari

✅ Fikiria aina za data zinazofaa kutumiwa katika urejeshaji wa logistiki

## Zoezi - panga data

Kwanza, safisha data kidogo kwa kuondoa thamani tupu na kuchagua baadhi tu ya safu wima:

1. Ongeza msimbo ufuatao:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Unaweza kutazama kwa haraka data frame yako mpya wakati wowote:

    ```python
    pumpkins.info
    ```

### Uonyeshaji wa taswira - grafu ya kategoria

Kufikia sasa umepakia [notebook ya kuanzia](./notebook.ipynb) yenye data ya maboga tena na kuisafisha ili kuhifadhi mkusanyiko wa data wenye vigezo vichache, vikiwemo `Color`. Hebu tuonyeshe data frame kwa taswira kwenye notebook kwa kutumia maktaba tofauti: [Seaborn](https://seaborn.pydata.org/index.html), ambayo imejengwa juu ya Matplotlib tuliyotumia awali. 

Seaborn inatoa njia nzuri za kuonyesha data yako kwa taswira. Kwa mfano, unaweza kulinganisha usambazaji wa data kwa kila `Variety` na `Color` katika grafu ya kategoria.

1. Unda grafu kama hiyo kwa kutumia `catplot` function, tukitumia data yetu ya maboga `pumpkins`, na kubainisha ulinganifu wa rangi kwa kila kategoria ya boga (machungwa au meupe):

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

    ![Gridi ya data iliyoonyeshwa kwa taswira](../../../../translated_images/sw/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Uchakataji wa awali wa data: usimbaji wa vipengele na lebo
Mkusanyiko wetu wa data ya maboga una thamani za mfuatano wa herufi katika safu wima zake zote. Kufanya kazi na data ya kategoria ni rahisi kueleweka kwa binadamu lakini si kwa mashine. Algoriti za kujifunza kwa mashine hufanya kazi vizuri kwa nambari. Ndiyo maana usimbaji ni hatua muhimu sana katika awamu ya uchakataji wa awali wa data, kwani hutuwezesha kubadilisha data ya kategoria kuwa data ya nambari bila kupoteza taarifa yoyote. Usimbaji mzuri husaidia kujenga modeli nzuri.

Kuna aina kuu mbili za visimbaji vya usimbaji wa vipengele:

1. Kisimbaji cha mpangilio: kinafaa kwa vigezo vya mpangilio, ambavyo ni vigezo vya kategoria ambavyo data yake hufuata mpangilio wa kimantiki, kama `Item Size` safu wima katika mkusanyiko wetu wa data. Hutengeneza ulinganifu ambapo kila kategoria huwakilishwa na nambari, ambayo ni mpangilio wa kategoria hiyo katika safu wima.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kisimbaji cha kategoria: kinafaa kwa vigezo vya jina, ambavyo ni vigezo vya kategoria ambavyo data yake haifuati mpangilio wa kimantiki, kama vipengele vyote tofauti na `Item Size` katika mkusanyiko wetu wa data. Ni usimbaji wa one-hot, yaani kila kategoria huwakilishwa na safu wima ya jozi: kigezo kilichosimbwa huwa sawa na 1 ikiwa boga ni la Variety hiyo, na 0 vinginevyo.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Kisha, `ColumnTransformer` hutumiwa kuunganisha visimbaji vingi katika hatua moja na kuvitumia kwenye safu wima zinazofaa.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Kwa upande mwingine, ili kusimba lebo, tunatumia darasa la scikit-learn `LabelEncoder` class, ambalo ni darasa la zana la kusaidia kusawazisha lebo ili ziwe na thamani kati ya 0 na n_classes-1 (hapa, 0 na 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Baada ya kusimba vipengele na lebo, tunaweza kuviunganisha katika data frame mpya `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Kuna faida gani za kutumia kisimbaji cha mpangilio kwa `Item Size` safu wima?

### Changanua uhusiano kati ya vigezo

Sasa kwa kuwa tumechakata data yetu awali, tunaweza kuchanganua uhusiano kati ya vipengele na lebo ili kuelewa kwa kiasi fulani jinsi modeli itakavyoweza kutabiri lebo kutokana na vipengele.
Njia bora ya kufanya aina hii ya uchanganuzi ni kuchora grafu ya data. Tutatumia tena function ya Seaborn `catplot` ili kuonyesha kwa taswira uhusiano kati ya `Item Size`,  `Variety` na `Color` katika grafu ya kategoria. Ili kuchora data vizuri zaidi, tutatumia safu wima iliyosimbwa ya `Item Size` na safu wima isiyosimbwa ya `Variety` safu wima.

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
![Catplot ya data iliyoonyeshwa kwa taswira](../../../../translated_images/sw/pumpkins_catplot_2.87a354447880b388.webp)

### Tumia grafu ya swarm

Kwa kuwa Color ni kategoria ya jozi (Jeupe au Siyo), inahitaji ' [mbinu maalumu](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) ya uonyeshaji wa taswira'. Kuna njia nyingine za kuonyesha uhusiano wa kategoria hii na vigezo vingine. 

Unaweza kuonyesha vigezo kando kando kwa kutumia grafu za Seaborn.

1. Jaribu grafu ya 'swarm' ili kuonyesha usambazaji wa thamani:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Mkusanyiko wa data iliyoonyeshwa kwa taswira](../../../../translated_images/sw/swarm_2.efeacfca536c2b57.webp)

**Tahadhari**: msimbo ulio hapo juu unaweza kutoa onyo, kwa sababu seaborn haiwezi kuwakilisha idadi hiyo ya pointi za data kwenye grafu ya swarm. Suluhisho moja linalowezekana ni kupunguza ukubwa wa alama kwa kutumia kigezo cha 'size'. Hata hivyo, fahamu kwamba hili huathiri usomaji wa grafu.


> **🧮 Nionyeshe Hisabati**
>
> Urejeshaji wa logistiki hutegemea dhana ya 'uwezekano mkubwa zaidi' kwa kutumia [vitendakazi vya sigmoid](https://wikipedia.org/wiki/Sigmoid_function). 'Kitendakazi cha Sigmoid' kwenye grafu hufanana na umbo la 'S'. Huchukua thamani na kuiweka mahali fulani kati ya 0 na 1. Mkondo wake pia huitwa 'mkondo wa logistiki'. Fomula yake ni kama ifuatavyo:
>
> ![kitendakazi cha logistiki](../../../../translated_images/sw/sigmoid.8b7ba9d095c789cf.webp)
>
> ambapo sehemu ya katikati ya sigmoid iko kwenye nukta 0 ya x, L ni thamani ya juu zaidi ya mkondo, na k ni mwinuko wa mkondo. Ikiwa matokeo ya kitendakazi ni zaidi ya 0.5, lebo husika itapewa darasa la '1' katika chaguo la jozi. La sivyo, itaainishwa kama '0'.

## Jenga modeli yako

Kujenga modeli ya kupata uainishaji huu wa jozi ni rahisi ajabu katika Scikit-learn.

[![ML kwa wanaoanza - Urejeshaji wa Logistiki kwa Uainishaji wa Data](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Bofya picha iliyo hapo juu ili kutazama muhtasari mfupi wa video kuhusu kujenga modeli ya urejeshaji wa mstari

1. Chagua vigezo unavyotaka kutumia katika modeli yako ya uainishaji na ugawanye seti za mafunzo na majaribio kwa kuita `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Sasa unaweza kufundisha modeli yako kwa kuita `fit()` pamoja na data yako ya mafunzo, kisha uchapishe matokeo yake:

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

    Angalia ubao wa matokeo wa modeli yako. Si mbaya, ukizingatia kuwa una takriban safu 1000 tu za data:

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

## Uelewa bora zaidi kupitia matriksi ya mkanganyiko

Ingawa unaweza kupata ripoti ya ubao wa matokeo [maneno](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) kwa kuchapisha vipengee vilivyo hapo juu, unaweza kuielewa modeli yako kwa urahisi zaidi ukitumia [matriksi ya mkanganyiko](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) ili kutusaidia kuelewa jinsi modeli inavyofanya kazi.

> 🎓 '[matriksi ya mkanganyiko](https://wikipedia.org/wiki/Confusion_matrix)' (au 'matriksi ya makosa') ni jedwali linaloonyesha chanya na hasi za kweli dhidi ya za uongo za modeli yako, hivyo kutathmini usahihi wa utabiri.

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

Katika Scikit-learn, safu za matriksi ya mkanganyiko (mhimili wa 0) ni lebo halisi, na safu wima (mhimili wa 1) ni lebo zilizotabiriwa.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Nini kinaendelea hapa? Tuseme modeli yetu imeombwa kuainisha maboga katika kategoria mbili za jozi: kategoria ya 'jeupe' na ya 'si jeupe'.

- Ikiwa modeli yako inatabiri kuwa boga si jeupe na kwa uhalisia liko katika kategoria ya 'si jeupe', tunaliita hasi ya kweli, inayoonyeshwa na nambari ya juu kushoto.
- Ikiwa modeli yako inatabiri kuwa boga ni jeupe na kwa uhalisia liko katika kategoria ya 'si jeupe', tunaliita hasi ya uongo, inayoonyeshwa na nambari ya chini kushoto. 
- Ikiwa modeli yako inatabiri kuwa boga si jeupe na kwa uhalisia liko katika kategoria ya 'jeupe', tunaliita chanya ya uongo, inayoonyeshwa na nambari ya juu kulia. 
- Ikiwa modeli yako inatabiri kuwa boga ni jeupe na kwa uhalisia liko katika kategoria ya 'jeupe', tunaliita chanya ya kweli, inayoonyeshwa na nambari ya chini kulia.

Kama unavyoweza kuwa umekisia, ni vyema kuwa na idadi kubwa zaidi ya chanya na hasi za kweli, na idadi ndogo zaidi ya chanya na hasi za uongo. Hii ina maana kwamba modeli hufanya kazi vizuri zaidi.

Matriksi ya mkanganyiko inahusianaje na usahihi na urejeshaji? Kumbuka, ripoti ya uainishaji iliyochapishwa hapo juu ilionyesha usahihi (0.85) na urejeshaji (0.67).

Usahihi = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Urejeshaji = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ S: Kulingana na jedwali la mkanganyiko, modeli ilifanya vipi? J: Si vibaya; kuna idadi nzuri ya hasi za kweli lakini pia kuna chanya za uongo chache. 

Hebu tukague tena istilahi tulizoona awali kwa kutumia ulinganifu wa jedwali la mkanganyiko wa TP/TN na FP/FN:

🎓 Usahihi: TP/(TP + FP) Sehemu ya matukio husika miongoni mwa matukio yaliyopatikana (kwa mfano, lebo zilizowekwa lebo kwa usahihi)

🎓 Urejeshaji: TP/(TP + FN) Sehemu ya matukio husika yaliyopatikana, yawe yamewekewa lebo kwa usahihi au la

🎓 Alama ya f1: (2 * usahihi * urejeshaji)/(usahihi + urejeshaji) Wastani wenye uzani wa usahihi na urejeshaji, ambapo thamani bora ni 1 na mbaya zaidi ni 0

🎓 Usaidizi: Idadi ya matukio ya kila lebo yaliyopatikana

🎓 Usahihi wa jumla: (TP + TN)/(TP + TN + FP + FN) Asilimia ya lebo zilizotabiriwa kwa usahihi katika sampuli.

🎓 Wastani wa jumla: Hesabu ya wastani usio na uzani wa vipimo vya kila lebo, bila kuzingatia kutosawazika kwa lebo.

🎓 Wastani wenye uzani: Hesabu ya wastani wa vipimo vya kila lebo, ikizingatia kutosawazika kwa lebo kwa kuzipa uzani kulingana na usaidizi wake (idadi ya matukio halisi kwa kila lebo).

✅ Je, unaweza kufikiria ni kipimo gani unapaswa kufuatilia ikiwa unataka modeli yako ipunguze idadi ya hasi za uongo?

## Onyesha mkunjo wa ROC wa modeli hii kwa mchoro

[![ML kwa wanaoanza - Kuchanganua Utendaji wa Urejeshaji wa Logistiki kwa kutumia Mikunjo ya ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Bofya picha iliyo hapo juu kutazama muhtasari mfupi wa video kuhusu mikunjo ya ROC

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

Kwa kutumia Matplotlib, chora [Sifa ya Uendeshaji wa Mpokeaji](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) au ROC. Mikunjo ya ROC hutumiwa mara nyingi kupata mtazamo wa matokeo ya kiainishaji kulingana na chanya zake za kweli dhidi ya chanya za uongo. "Mikunjo ya ROC kwa kawaida huonyesha kiwango cha chanya za kweli kwenye mhimili wa Y, na kiwango cha chanya za uongo kwenye mhimili wa X." Kwa hiyo, mwinuko wa mkunjo na nafasi kati ya mstari wa katikati na mkunjo ni muhimu: unataka mkunjo unaopanda haraka na kuvuka mstari. Katika hali yetu, kuna chanya za uongo mwanzoni, kisha mstari unapanda na kuvuka ipasavyo:

![ROC](../../../../translated_images/sw/ROC_2.777f20cdfc4988ca.webp)

Hatimaye, tumia [`roc_auc_score` API ya](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) Scikit-learn kukokotoa 'Eneo Chini ya Mkunjo' halisi (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Matokeo ni `0.9749908725812341`. Kwa kuwa AUC huwa kati ya 0 na 1, unataka alama kubwa, kwa kuwa modeli yenye utabiri sahihi kwa 100% itakuwa na AUC ya 1; katika hali hii, modeli ni _nzuri kabisa_. 

Katika masomo yajayo kuhusu uainishaji, utajifunza jinsi ya kurudia mchakato ili kuboresha alama za modeli yako. Lakini kwa sasa, hongera! Umekamilisha masomo haya ya urejeshaji!

---
## 🚀Changamoto

Kuna mengi zaidi ya kuchunguza kuhusu urejeshaji wa logistiki! Lakini njia bora ya kujifunza ni kufanya majaribio. Tafuta seti ya data inayofaa kwa aina hii ya uchanganuzi na utengeneze modeli ukitumia seti hiyo. Unajifunza nini? Kidokezo: jaribu [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) kupata seti za data zinazovutia.

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Mapitio na Kujisomea

Soma kurasa chache za mwanzo za [makala hii kutoka Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) kuhusu baadhi ya matumizi ya vitendo ya urejeshaji wa logistiki. Fikiria kuhusu kazi zinazofaa zaidi kwa mojawapo ya aina za urejeshaji tulizojifunza kufikia sasa. Ni ipi itakayofanya kazi vizuri zaidi?

## Kazi ya nyumbani 

[Jaribu tena urejeshaji huu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->