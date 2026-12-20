# Viainishaji vya vyakula 1

Katika somo hili, utatumia seti ya data uliyohifadhi kutoka somo lililopita, iliyojaa data safi na isiyosawazishwa kuhusu vyakula.

Utatumia seti hii ya data pamoja na viainishaji mbalimbali ili _kutabiri vyakula vya taifa fulani kutokana na kundi la viambato_. Unapofanya hivyo, utajifunza zaidi kuhusu baadhi ya njia ambazo algoriti zinaweza kutumika katika kazi za uainishaji.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Maandalizi

Kwa kudhani umekamilisha [Somo la 1](../1-Introduction/README.md), hakikisha kuwa faili _iliyosafishwa ya_cuisines.csv_ ipo katika folda kuu `/data` ya masomo haya manne.

## Zoezi - tabiri vyakula vya taifa

1. Ukitumia folda ya _notebook.ipynb_ ya somo hili, leta faili hiyo pamoja na maktaba ya Pandas:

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

1. Gawa viwianishi vya X na y katika fremu mbili za data kwa ajili ya mafunzo. `cuisine` inaweza kuwa fremu ya data ya lebo:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Itakuwa hivi:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Ondoa `Unnamed: 0` safu wima hiyo na `cuisine` safu wima ya `drop()`, kisha uiite. Hifadhi data iliyosalia kama vipengele vya mafunzo:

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

Sasa uko tayari kufunza modeli yako!

## Kuchagua kiainishaji chako

Kwa kuwa sasa data yako ni safi na iko tayari kwa mafunzo, unahitaji kuamua algoriti utakayotumia kwa kazi hii. 

Scikit-learn inaweka uainishaji chini ya Mafunzo Yanayosimamiwa, na katika kategoria hiyo utapata njia nyingi za kufanya uainishaji. [Utofauti huo](https://scikit-learn.org/stable/supervised_learning.html) unashangaza sana mwanzoni. Mbinu zifuatazo zote zinajumuisha mbinu za uainishaji:

- Miundo ya mstari
- Mashine za vekta tegemezi
- Mteremko wa gradient wa kistokasi
- Majirani wa karibu zaidi
- Michakato ya Gaussian
- Miti ya uamuzi
- Mbinu za mkusanyiko (Kiainishaji cha upigaji kura)
- Algoriti za madarasa mengi na matokeo mengi (uainishaji wa madarasa mengi na lebo nyingi, uainishaji wa matokeo mengi ya madarasa mengi)

> Unaweza pia kutumia [mitandao ya neva kuainisha data](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), lakini hilo halimo katika upeo wa somo hili.

### Utachagua kiainishaji kipi?

Kwa hiyo, unapaswa kuchagua kiainishaji kipi? Mara nyingi, kujaribu kadhaa na kutafuta matokeo mazuri ni njia ya kufanya majaribio. Scikit-learn inatoa [ulinganisho wa kando kwa kando](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) kwenye seti ya data iliyoundwa, ukilinganisha KNeighbors, SVC kwa njia mbili, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB na QuadraticDiscrinationAnalysis, na kuonyesha matokeo kwa taswira: 

![ulinganisho wa viainishaji](../../../../translated_images/sw/comparison.edfab56193a85e7f.webp)
> Michoro iliyotengenezwa kutoka kwenye nyaraka za Scikit-learn

> AutoML hutatua tatizo hili kwa urahisi kwa kufanya ulinganisho huu katika wingu, na kukuwezesha kuchagua algoriti bora zaidi kwa data yako. Ijaribu [hapa](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Mbinu bora zaidi

Hata hivyo, njia bora kuliko kubahatisha kiholela ni kufuata mawazo yaliyo katika [karatasi ya vidokezo vya ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)hii inayoweza kupakuliwa. Hapa, tunaona kwamba kwa tatizo letu la madarasa mengi, tuna chaguo kadhaa:

![karatasi ya vidokezo kwa matatizo ya madarasa mengi](../../../../translated_images/sw/cheatsheet.07a475ea444d2223.webp)
> Sehemu ya Karatasi ya Vidokezo vya Algoriti ya Microsoft, inayoeleza chaguo za uainishaji wa madarasa mengi

✅ Pakua karatasi hii ya vidokezo, ichapishe na uitundike ukutani!

### Hoja

Hebu tuone kama tunaweza kufikiri kuhusu mbinu mbalimbali kwa kuzingatia vikwazo tulivyo navyo:

- **Mitandao ya neva ni mizito mno**. Kwa kuwa seti yetu ya data ni safi lakini ndogo, na mafunzo tunayafanya hapa kwenye kompyuta kwa kutumia notebook, mitandao ya neva ni mizito mno kwa kazi hii.
- **Kiainishaji cha madarasa mawili kinahitaji mkakati wa madarasa mengi**. Tunaweza kutumia one-vs-rest kufunza kiainishaji cha jozi kwa kila aina ya vyakula dhidi ya aina nyingine zote.
- **Mti wa uamuzi au urejeshi wa logistiki unaweza kufanya kazi**. Mti wa uamuzi unaweza kufanya kazi, au urejeshi wa logistiki kwa data ya madarasa mengi. 
- **Miti ya uamuzi iliyoboreshwa kwa madarasa mengi hutatua tatizo tofauti**. Mti wa uamuzi ulioimarishwa wa madarasa mengi unafaa zaidi kwa kazi zisizo za kigezo, kwa mfano, kazi zilizoundwa ili kuunda viwango; kwa hiyo hautufai.

### Kutumia Scikit-learn 

Tutatumia Scikit-learn kuchanganua data yetu. Hata hivyo, kuna njia nyingi za kutumia urejeshi wa logistiki katika Scikit-learn. Angalia [vigezo vya kupitisha](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Tunahitaji kuchagua mkakati wa madarasa mengi na `solver` tunapoiomba Scikit-learn itekeleze urejeshi wa logistiki. Solver huamua ni algoriti gani itakayotumika kutosheleza modeli. Kigezo cha `multi_class` kiliondolewa matumizi katika Scikit-learn 1.5 na tangu wakati huo kimeondolewa kabisa, kwa hiyo tunatumia `OneVsRestClassifier` ili kuchagua wazi mkakati wa one-vs-rest.

Kulingana na nyaraka, katika hali ya madarasa mengi, algoriti ya mafunzo:

- **Hutumia mpango wa one-vs-rest (OvR) wakati** inapofungwa ndani ya `LogisticRegression` Hii hufunza kiainishaji kimoja cha jozi kwa kila darasa na hutuwezesha kutumia [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)solver, ambayo hutumia uainishaji wa madarasa mawili pekee. `liblinear` Hutumia hasara ya cross-entropy ya multinomial
- **wakati** inatumiwa moja kwa moja pamoja na solver inayotumia uainishaji wa madarasa mengi, kama vile `LogisticRegression` , au `lbfgs`, `sag`, `saga`🎓 ‘Mpango’ hapa unaweza kuwa ‘ovr’ `newton-cg`.

> one-vs-rest (au ‘multinomial’. Kwa kuwa urejeshi wa logistiki umeundwa hasa kusaidia uainishaji wa madarasa mawili, mipango hii huuwezesha kushughulikia vyema zaidi kazi za uainishaji wa madarasa mengi.) chanzo [🎓 ‘Solver’ hufafanuliwa kama “algoriti ya kutumia katika tatizo la uboreshaji wa hesabu”.](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> chanzo [Scikit-learn inatoa jedwali hili kueleza jinsi solver hushughulikia changamoto mbalimbali zinazoletwa na aina tofauti za miundo ya data:](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

solvers

![Zoezi - gawanya data](../../../../translated_images/sw/solvers.5fc648618529e627.webp)

## Tunaweza kuanza kwa kutumia urejeshi wa logistiki katika jaribio letu la kwanza la mafunzo, kwa kuwa ulijifunza kuhusu mbinu hiyo katika somo lililopita.

Gawa data yako katika makundi ya mafunzo na majaribio kwa kuita
, ukihifadhi uwiano wa madarasa kwa kutumia `train_test_split()`. Kisha tumia SMOTE kwenye data ya mafunzo pekee: `stratify`Usiwahi kusawazisha upya seti ya majaribio: inapaswa kuwa na mapishi asilia pekee, yakiwa na mgawanyo wake wa kawaida wa madarasa. Kutumia SMOTE kabla ya kugawa data huvuja taarifa kati ya seti za mafunzo na majaribio na kunaweza kuongeza alama za tathmini kupita kiasi.

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Zoezi - tumia urejeshi wa logistiki

## Kwa kuwa unatumia hali ya madarasa mengi, unahitaji kuchagua

mpango _utakaotumia na_ solver _utakaoweka. Funga LogisticRegression ndani ya OneVsRestClassifier na utumie solver ya_ liblinear **ili kufunza.** Unda urejeshi wa logistiki wa one-vs-rest huku solver ikiwekwa kuwa

1. ✅ Jaribu solver tofauti kama `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    , ambayo mara nyingi huwekwa kama chaguomsingi `lbfgs`.

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Unaweza kuona modeli hii ikifanya kazi kwa kujaribu safu moja ya data (#50):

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

   ✅ Jaribu nambari nyingine ya safu na ukague matokeo

1. Ukitaka kuchunguza kwa undani zaidi, unaweza kuangalia usahihi wa utabiri huu:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Matokeo yamechapishwa — modeli inakisia kuwa vyakula vya Kikorea ndivyo vinavyowezekana zaidi, kwa uwezekano mkubwa:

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

    |              | usahihi | ukumbukaji | alama ya f1 | idadi |
    | ------------ | --------- | ------ | -------- | ------- |
    | Kichina      | 0.72      | 0.71   | 0.72     | 133     |
    | Kihindi       | 0.92      | 0.95   | 0.94     | 179     |
    | Kijapani     | 0.62      | 0.68   | 0.65     | 96      |
    | Kikorea       | 0.85      | 0.77   | 0.81     | 240     |
    | Kithai         | 0.70      | 0.77   | 0.73     | 87      |
    | usahihi     |           |        | 0.79     | 735     |
    | wastani wa jumla    | 0.76      | 0.78   | 0.77     | 735     |
    | wastani uliopimwa | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 Changamoto

Katika somo hili, ulitumia data yako iliyosafishwa kuunda modeli ya mashine inayoweza kutabiri aina ya vyakula vya taifa kutokana na mfululizo wa viambato. Tumia muda kusoma chaguo nyingi ambazo Scikit-learn hutoa za kuainisha data. Chunguza zaidi dhana ya 'solver' ili kuelewa kinachoendelea kwa ndani.

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Marudio na kujisomea

Jifunze zaidi kuhusu hisabati iliyo msingi wa urejeshaji wa lojistiki katika [somo hili](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Kazi ya nyumbani 

[Jifunze kuhusu solver](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->