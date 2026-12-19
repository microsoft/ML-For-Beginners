# Mga classifier ng lutuin 1

Sa araling ito, gagamitin mo ang dataset na na-save mo mula sa nakaraang aralin, na puno ng malinis at hindi balanseng datos tungkol sa mga lutuin.

Gagamitin mo ang dataset na ito kasama ng iba't ibang classifier upang _mahulaan ang isang pambansang lutuin batay sa pangkat ng mga sangkap_. Habang ginagawa ito, matututuhan mo pa ang ilan sa mga paraan kung paano magagamit ang mga algorithm para sa mga gawain sa pag-uuri.

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Paghahanda

Ipagpalagay na natapos mo ang [Aralin 1](../1-Introduction/README.md), tiyaking may _nilinis na_cuisines.csv_ file sa root `/data` folder para sa apat na araling ito.

## Ehersisyo - hulaan ang pambansang lutuin

1. Habang nagtatrabaho sa _notebook.ipynb_ folder ng araling ito, i-import ang file na iyon kasama ng library ng Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Ganito ang hitsura ng datos:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Ngayon, mag-import pa ng ilang library:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Hatiin ang mga coordinate na X at y sa dalawang dataframe para sa pagsasanay. `cuisine` ay maaaring maging dataframe ng mga label:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Ganito ang magiging hitsura nito:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Alisin ang column na iyon na `Unnamed: 0` at ang `cuisine` column, at pangalanan ang mga ito `drop()`. I-save ang natitirang datos bilang mga feature na magagamit sa pagsasanay:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Ganito ang hitsura ng iyong mga feature:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Handa ka na ngayong sanayin ang iyong modelo!

## Pagpili ng iyong classifier

Ngayong malinis na at handa nang gamitin sa pagsasanay ang iyong datos, kailangan mong magpasya kung aling algorithm ang gagamitin sa gawaing ito. 

Inilalagay ng Scikit-learn ang pag-uuri sa ilalim ng Supervised Learning, at maraming paraan ng pag-uuri ang makikita mo sa kategoryang iyon. [Napakarami ng](https://scikit-learn.org/stable/supervised_learning.html) iba't ibang pagpipilian kaya nakalilito ito sa unang tingin. Kasama sa mga sumusunod na pamamaraan ang mga teknik sa pag-uuri:

- Mga linear na modelo
- Mga support vector machine
- Stochastic Gradient Descent
- Mga pinakamalapit na kapitbahay
- Mga Gaussian process
- Mga puno ng pagpapasya
- Mga paraang ensemble (voting Classifier)
- Mga algorithm na multiclass at multioutput (pag-uuring multiclass at multilabel, pag-uuring multiclass-multioutput)

> Maaari ka ring gumamit ng [mga neural network para uriin ang datos](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), pero hindi saklaw ng araling ito ang paksang iyon.

### Aling classifier ang dapat piliin?

Kung gayon, aling classifier ang dapat mong piliin? Kadalasan, isang paraan ng pagsubok ang patakbuhin ang ilan sa mga ito at hanapin ang magandang resulta. Nag-aalok ang Scikit-learn ng [paghahambing nang magkatabi](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) sa isang ginawang dataset, kung saan inihahambing ang KNeighbors, SVC sa dalawang paraan, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB at QuadraticDiscrinationAnalysis, at ipinakikita nang biswal ang mga resulta: 

![paghahambing ng mga classifier](../../../../translated_images/tl/comparison.edfab56193a85e7f.webp)
> Mga plot na ginawa mula sa dokumentasyon ng Scikit-learn

> Maayos na nilulutas ng AutoML ang problemang ito sa pamamagitan ng pagpapatakbo ng mga paghahambing na ito sa cloud, at hinahayaan kang piliin ang pinakamahusay na algorithm para sa iyong datos. Subukan ito [dito](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Isang mas mahusay na paraan

Gayunman, sa halip na basta manghula, mas mabuting sundin ang mga ideya sa nada-download na [ML Cheat sheet](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Dito, makikita natin na para sa ating problemang multiclass, mayroon tayong ilang mapagpipilian:

![cheat sheet para sa mga problemang multiclass](../../../../translated_images/tl/cheatsheet.07a475ea444d2223.webp)
> Isang bahagi ng Algorithm Cheat Sheet ng Microsoft na nagdedetalye sa mga opsyon sa pag-uuring multiclass

✅ I-download ang cheat sheet na ito, i-print at isabit sa dingding!

### Pangangatwiran

Tingnan natin kung mapangangatuwiranan natin ang iba't ibang paraan batay sa mga limitasyong kinakaharap natin:

- **Masyadong mabibigat ang mga neural network**. Dahil malinis ngunit kakaunti ang ating datos, at lokal nating pinapatakbo ang pagsasanay gamit ang mga notebook, masyadong mabigat para sa gawaing ito ang mga neural network.
- **Nangangailangan ng estratehiyang multiclass ang classifier na may dalawang klase**. Maaari tayong gumamit ng one-vs-rest upang magsanay ng binary classifier para sa bawat lutuin laban sa lahat ng iba pa.
- **Maaaring gumana ang decision tree o logistic regression**. Maaaring gumana ang isang decision tree, o kaya ay logistic regression para sa datos na multiclass. 
- **Iba ang problemang nilulutas ng mga multiclass boosted decision tree**. Pinakaangkop ang multiclass boosted decision tree sa mga di-parametrikong gawain, halimbawa, mga gawaing idinisenyo upang bumuo ng mga ranggo, kaya hindi ito kapaki-pakinabang para sa atin.

### Paggamit ng Scikit-learn 

Gagamitin natin ang Scikit-learn upang suriin ang ating datos. Gayunman, maraming paraan para gamitin ang logistic regression sa Scikit-learn. Tingnan ang [mga parameter na ipapasa](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Kailangan nating pumili ng estratehiyang multiclass at isang `solver` kapag hiniling natin sa Scikit-learn na magsagawa ng logistic regression. Tinutukoy ng solver kung aling algorithm ang gagamitin sa pag-aakma ng modelo. Hindi na ginagamit ang parameter na `multi_class` sa Scikit-learn 1.5 at inalis na ito mula noon, kaya ginagamit natin ang `OneVsRestClassifier` upang tahasang piliin ang estratehiyang one-vs-rest.

Ayon sa dokumentasyon, sa kasong multiclass, ang algorithm ng pagsasanay ay:

- **Gumagamit ng iskema na one-vs-rest (OvR) kapag** binalot sa `LogisticRegression` ito. Nagsasanay ito ng isang binary classifier para sa bawat klase at nagbibigay-daan sa atin na gamitin ang [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)solver, na sumusuporta lamang sa binary classification. `liblinear` Gumagamit ng multinomial cross-entropy loss
- **kapag** ginagamit ito nang direkta kasama ng solver na sumusuporta sa pag-uuring multiclass, gaya ng `LogisticRegression` , o `lbfgs`, `sag`, `saga`🎓 Ang 'scheme' dito ay maaaring 'ovr' `newton-cg`.

> one-vs-rest (o 'multinomial'. Dahil talagang idinisenyo ang logistic regression upang suportahan ang binary classification, nakatutulong ang mga iskema na ito para mas mahusay nitong mapangasiwaan ang mga gawain sa pag-uuring multiclass.) pinagmulan [🎓 Itinatakda ang 'solver' bilang "ang algorithm na gagamitin sa problema sa pag-optimize".](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> pinagmulan [Inilalahad ng Scikit-learn ang talahanayang ito upang ipaliwanag kung paano hinaharap ng mga solver ang iba't ibang hamong dulot ng iba't ibang uri ng istruktura ng datos:](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

mga solver

![Ehersisyo - hatiin ang datos](../../../../translated_images/tl/solvers.5fc648618529e627.webp)

## Maaari tayong tumuon sa logistic regression para sa unang pagsubok natin sa pagsasanay, dahil kamakailan mo lang natutuhan ang paksang ito sa nakaraang aralin.

Hatiin ang iyong datos sa mga pangkat ng pagsasanay at pagsubok sa pamamagitan ng pagtawag sa
, habang pinananatili ang mga proporsyon ng mga klase gamit ang `train_test_split()`. Pagkatapos, ilapat ang SMOTE sa datos ng pagsasanay lamang: `stratify`Huwag kailanman mag-resample ng set ng pagsubok: dapat itong maglaman lamang ng mga orihinal na recipe na may natural na distribusyon ng mga klase. Kapag inilapat ang SMOTE bago hatiin ang datos, tumatagas ang impormasyon sa pagitan ng mga set ng pagsasanay at pagsubok at maaaring tumaas nang artipisyal ang mga marka ng pagsusuri.

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Ehersisyo - ilapat ang logistic regression

## Dahil ginagamit mo ang kasong multiclass, kailangan mong piliin kung aling

iskema _ang gagamitin at kung aling_ solver _ang itatakda. Ibalot ang LogisticRegression sa OneVsRestClassifier at gamitin ang_ liblinear **solver upang magsanay.** Gumawa ng one-vs-rest logistic regression na nakatakda ang solver sa

1. ✅ Subukan ang ibang solver gaya ng `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    , na kadalasang nakatakda bilang default `lbfgs`.

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Makikita mo ang modelong ito sa pagkilos sa pamamagitan ng pagsubok sa isang hilera ng datos (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Ipinapakita ang resulta:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Subukan ang ibang numero ng hilera at tingnan ang mga resulta

1. Para mas masuri pa ito, maaari mong tingnan ang katumpakan ng prediksiyong ito:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Ipinapakita ang resulta—pagkaing Koreano ang pinakamahusay nitong hula, na may mataas na posibilidad:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Kumuha ng mas maraming detalye sa pamamagitan ng pag-print ng ulat ng klasipikasyon, gaya ng ginawa mo sa mga aralin tungkol sa regression:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | presisyon | recall | f1-score | suporta |
    | ------------ | --------- | ------ | -------- | ------- |
    | Intsik      | 0.72      | 0.71   | 0.72     | 133     |
    | Indian       | 0.92      | 0.95   | 0.94     | 179     |
    | Hapones     | 0.62      | 0.68   | 0.65     | 96      |
    | Koreano       | 0.85      | 0.77   | 0.81     | 240     |
    | Thai         | 0.70      | 0.77   | 0.73     | 87      |
    | katumpakan     |           |        | 0.79     | 735     |
    | karaniwang average    | 0.76      | 0.78   | 0.77     | 735     |
    | weighted average | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Hamunin ang sarili

Sa araling ito, ginamit mo ang nilinis mong datos para bumuo ng modelo ng machine learning na makapaghuhula ng pambansang uri ng lutuin batay sa isang serye ng mga sangkap. Maglaan ng oras upang basahin ang maraming opsyong ibinibigay ng Scikit-learn para sa pagkaklasipika ng datos. Suriin pa nang mabuti ang konsepto ng 'solver' upang maunawaan kung ano ang nangyayari sa likod ng mga eksena.

## [Pagsusulit pagkatapos ng lektura](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Pagrepaso at sariling pag-aaral

Suriin pa nang kaunti ang matematikang nasa likod ng logistic regression sa [araling ito](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Takdang-aralin 

[Pag-aralan ang mga solver](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->