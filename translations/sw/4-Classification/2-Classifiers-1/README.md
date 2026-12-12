# Viainishaji vya vyakula 1

Katika somo hili, utatumia mkusanyiko wa data uliohifadhi kutoka somo lililopita, uliojaa data safi na isiyosawazishwa kuhusu vyakula.

Utatumia mkusanyiko huu wa data pamoja na aina mbalimbali za viainishaji ili _kutabiri vyakula vya taifa fulani kutokana na kundi la viambato_. Unapofanya hivyo, utajifunza zaidi kuhusu baadhi ya njia ambazo algoriti zinaweza kutumiwa kwa kazi za uainishaji.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Maandalizi

Tukichukulia kuwa umekamilisha [Somo la 1](../1-Introduction/README.md), hakikisha kwamba faili ya _iliyosafishwa_cuisines.csv_ ipo kwenye folda kuu `/data` ya masomo haya manne.

## Zoezi - tabiri vyakula vya taifa

1. Ukifanya kazi kwenye folda ya _notebook.ipynb_ , leta faili hiyo pamoja na maktaba ya Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Data inaonekana hivi:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Sasa, leta maktaba nyingine kadhaa:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Gawanya viwianishi vya X na y katika dataframes mbili kwa ajili ya mafunzo. `cuisine` inaweza kuwa dataframe ya lebo:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Data itaonekana hivi:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Ondoa safu wima ya `Unnamed: 0` na safu wima ya `cuisine` ukiita `drop()`. Hifadhi data iliyobaki kama vipengele vya kufundishia:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Vipengele vyako vinaonekana hivi:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Sasa uko tayari kufundisha modeli yako!

## Kuchagua kiainishaji chako

Sasa kwa kuwa data yako ni safi na iko tayari kwa mafunzo, unahitaji kuamua ni algoriti gani utumie kwa kazi hiyo. 

Scikit-learn huweka uainishaji chini ya Mafunzo Yanayosimamiwa, na katika kundi hilo utapata njia nyingi za kufanya uainishaji. [Aina mbalimbali](https://scikit-learn.org/stable/supervised_learning.html) zinaweza kutatanisha sana unapoziona mara ya kwanza. Mbinu zifuatazo zote zinajumuisha mbinu za uainishaji:

- Miundo ya Mstari
- Mashine za Vekta Tegemezi
- Kushuka kwa Gradient kwa Stokastiki
- Majirani wa Karibu Zaidi
- Michakato ya Gaussian
- Miti ya Maamuzi
- Mbinu za Ensemble (Kiainishaji cha upigaji kura)
- Algoriti za madarasa mengi na matokeo mengi (uainishaji wa madarasa mengi na lebo nyingi, uainishaji wa matokeo mengi ya madarasa mengi)

> Unaweza pia kutumia [mitandao ya neva kuainisha data](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), lakini hilo halimo katika upeo wa somo hili.

### Ni kiainishaji kipi cha kutumia?

Basi, unapaswa kuchagua kiainishaji kipi? Mara nyingi, kujaribu kadhaa na kutafuta matokeo mazuri ni njia mojawapo ya kufanya majaribio. Scikit-learn inatoa [ulinganisho wa ubavu kwa ubavu](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) kwenye mkusanyiko wa data ulioundwa, ukilinganisha KNeighbors, SVC kwa njia mbili, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB na QuadraticDiscrinationAnalysis, huku matokeo yakionyeshwa kwa taswira: 

![ulinganisho wa viainishaji](../../../../translated_images/sw/comparison.edfab56193a85e7f.webp)
> Chati zilizotengenezwa kwenye nyaraka za Scikit-learn

> AutoML hutatua tatizo hili kwa urahisi kwa kufanya ulinganisho huu kwenye wingu, na kukuwezesha kuchagua algoriti bora zaidi kwa data yako. Ijaribu [hapa](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Mbinu bora zaidi

Hata hivyo, njia bora kuliko kubahatisha ovyo ni kufuata mawazo yaliyo kwenye hii [Karatasi ya Muhtasari ya ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Hapa, tunagundua kuwa kwa tatizo letu la madarasa mengi, tuna chaguo kadhaa:

![karatasi ya muhtasari wa matatizo ya madarasa mengi](../../../../translated_images/sw/cheatsheet.07a475ea444d2223.webp)
> Sehemu ya Karatasi ya Muhtasari wa Algoriti ya Microsoft, inayoeleza chaguo za uainishaji wa madarasa mengi

✅ Pakua karatasi hii ya muhtasari, ichapishe na uibandike ukutani!

### Kutafakari

Hebu tuone kama tunaweza kutafakari kuhusu mbinu mbalimbali tukizingatia vikwazo tulivyo navyo:

- **Mitandao ya neva ina uzito mkubwa mno**. Kwa kuwa mkusanyiko wetu wa data ni safi lakini mdogo, na tunafanya mafunzo ndani ya kompyuta kupitia notebook, mitandao ya neva ni mizito mno kwa kazi hii.
- **Kiainishaji cha madarasa mawili kinahitaji mkakati wa madarasa mengi**. Tunaweza kutumia njia ya one-vs-rest kufundisha kiainishaji cha jozi kwa kila aina ya vyakula dhidi ya aina nyingine zote.
- **Mti wa maamuzi au regression ya logistic inaweza kufanya kazi**. Mti wa maamuzi unaweza kufanya kazi, au regression ya logistic kwa data ya madarasa mengi. 
- **Miti ya Maamuzi Iliyoimarishwa ya Madarasa Mengi hutatua tatizo tofauti**. Mti wa maamuzi ulioimarishwa wa madarasa mengi unafaa zaidi kwa kazi zisizo na vigezo, kwa mfano kazi zinazolenga kujenga viwango vya orodha, kwa hiyo hautufai.

### Kutumia Scikit-learn 

Tutatumia Scikit-learn kuchanganua data yetu. Hata hivyo, kuna njia nyingi za kutumia regression ya logistic katika Scikit-learn. Tazama [vigezo vya kupitisha](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Tunahitaji kuchagua mkakati wa madarasa mengi na `solver` tunapoomba Scikit-learn ifanye regression ya logistic. Solver huamua algoriti itakayotumika kutosheleza modeli. Kigezo cha `multi_class` kiliondolewa katika Scikit-learn 1.5, kwa hiyo tunatumia `OneVsRestClassifier` ili kuchagua waziwazi mkakati wa one-vs-rest.

Kulingana na nyaraka, katika hali ya madarasa mengi, algoriti ya mafunzo:

- **Hutumia mpangilio wa one-vs-rest (OvR) wakati** wakati `LogisticRegression` imefungwa ndani ya [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Hii hufunza kiainishaji kimoja cha jozi kwa kila darasa na kutuwezesha kutumia `liblinear` solver, ambayo hutumia uainishaji wa madarasa mawili pekee.
- **Hutumia hasara ya cross-entropy ya multinomial** wakati `LogisticRegression` inatumiwa moja kwa moja na solver inayotumia uainishaji wa madarasa mengi, kama vile `lbfgs`, `sag`, `saga`, au `newton-cg`.

> 🎓 'Mpangilio' hapa unaweza kuwa 'ovr' (one-vs-rest) au 'multinomial'. Kwa kuwa regression ya logistic imeundwa hasa kwa ajili ya uainishaji wa madarasa mawili, mipangilio hii huisaidia kushughulikia vyema kazi za uainishaji wa madarasa mengi. [chanzo](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'Solver' hufafanuliwa kama "algoriti ya kutumia katika tatizo la uboreshaji". [chanzo](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn inatoa jedwali hili kueleza jinsi solver zinavyoshughulikia changamoto mbalimbali zinazoletwa na aina tofauti za miundo ya data:

![solver](../../../../translated_images/sw/solvers.5fc648618529e627.webp)

## Zoezi - gawanya data

Tunaweza kuanza na regression ya logistic kwa jaribio letu la kwanza la mafunzo, kwa kuwa ulijifunza kuhusu hilo hivi majuzi katika somo lililotangulia.
Gawanya data yako katika makundi ya mafunzo na majaribio kwa kuita `train_test_split()`, huku ukihifadhi uwiano wa madarasa kwa kutumia `stratify`. Kisha tumia SMOTE kwenye data ya mafunzo pekee:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Usifanye usampulishaji upya wa seti ya majaribio: inapaswa kuwa na mapishi ya awali pekee yenye mgawanyo wake wa kawaida wa madarasa. Kutumia SMOTE kabla ya kugawanya husababisha taarifa kuvuja kati ya seti za mafunzo na majaribio, na kunaweza kuongeza alama za tathmini kupita kiasi.

## Zoezi - tumia regression ya logistic

Kwa kuwa unatumia hali ya madarasa mengi, unahitaji kuchagua _mpangilio_ utakaotumia na _solver_ utakayoweka. Funga LogisticRegression ndani ya OneVsRestClassifier na utumie solver ya **liblinear** ili kufundisha.

1. Unda regression ya logistic ya one-vs-rest huku solver ikiwa imewekwa kuwa `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Jaribu solver tofauti kama vile `lbfgs`, ambayo mara nyingi huwekwa kama chaguomsingi

    > Note, use Pandas [`ravel`](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Unaweza kuona modeli hii ikifanya kazi kwa kujaribu safu mlalo moja ya data (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Matokeo yamechapishwa:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Jaribu nambari tofauti ya safu mlalo na uangalie matokeo

1. Ukitaka kuchunguza zaidi, unaweza kuangalia usahihi wa utabiri huu:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Matokeo yamechapishwa - vyakula vya Kikorea ndilo chaguo lake bora zaidi, kwa uwezekano mkubwa:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Pata maelezo zaidi kwa kuchapisha ripoti ya uainishaji, kama ulivyofanya katika masomo ya urejeshaji:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | usahihi | ukumbukaji | alama ya f1 | idadi ya mifano |
    | ------------ | --------- | ------ | -------- | ------- |
    | Kichina      | 0.72      | 0.71   | 0.72     | 133     |
    | Kihindi       | 0.92      | 0.95   | 0.94     | 179     |
    | Kijapani     | 0.62      | 0.68   | 0.65     | 96      |
    | Kikorea       | 0.85      | 0.77   | 0.81     | 240     |
    | Kithai         | 0.70      | 0.77   | 0.73     | 87      |
    | usahihi     |           |        | 0.79     | 735     |
    | wastani wa jumla    | 0.76      | 0.78   | 0.77     | 735     |
    | wastani wenye uzani | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Changamoto

Katika somo hili, ulitumia data yako iliyosafishwa kuunda modeli ya ujifunzaji wa mashine inayoweza kutabiri vyakula vya taifa fulani kulingana na orodha ya viambato. Tumia muda kusoma chaguo nyingi ambazo Scikit-learn hutoa za kuainisha data. Chunguza zaidi dhana ya 'solver' ili kuelewa kinachoendelea nyuma ya pazia.

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Mapitio na Kujisomea

Chunguza zaidi hesabu zilizo nyuma ya urejeshaji wa lojistiki katika [somo hili](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Kazi ya nyumbani 

[Jifunze kuhusu visuluhishi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->