# खानाका वर्गीकरणकर्ता १

यस पाठमा, तपाईंले अघिल्लो पाठबाट सुरक्षित गर्नुभएको स्वच्छ र असन्तुलित खानाका प्रकारसम्बन्धी डेटासेट प्रयोग गर्नुहुनेछ।

तपाईंले यो डेटासेटलाई विभिन्न प्रकारका वर्गीकरणकर्ताहरूसँग प्रयोग गरेर _सामग्रीहरूको समूहका आधारमा दिइएको राष्ट्रिय खानाको प्रकार अनुमान गर्न_. यस क्रममा, वर्गीकरणसम्बन्धी कामका लागि एल्गोरिदमहरू प्रयोग गर्ने केही तरिकाबारे थप जान्नुहुनेछ।

## [पाठअघिको प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# तयारी

तपाईंले पूरा गर्नुभएको छ भनी मानेर [पाठ १](../1-Introduction/README.md), एउटा _सफा गरिएको_cuisines.csv_ फाइल मूल `/data` यी चार पाठका फोल्डरमा छ भन्ने सुनिश्चित गर्नुहोस्।

## अभ्यास - राष्ट्रिय खानाको प्रकार अनुमान गर्नुहोस्

1. यस पाठको _notebook.ipynb_ फोल्डरमा काम गर्दै, उक्त फाइललाई Pandas लाइब्रेरीसँगै आयात गर्नुहोस्:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    डेटा यस्तो देखिन्छ:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. अब अरू केही लाइब्रेरीहरू आयात गर्नुहोस्:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. प्रशिक्षणका लागि X र y निर्देशाङ्कलाई दुईवटा dataframe मा विभाजन गर्नुहोस्। `cuisine` लेबलहरूको dataframe हुन सक्छ:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    यो यस्तो देखिनेछ:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. त्यो `Unnamed: 0` स्तम्भ र `cuisine` स्तम्भ हटाएर, नाम दिनुहोस् `drop()`। बाँकी डेटालाई प्रशिक्षणयोग्य विशेषताका रूपमा सुरक्षित गर्नुहोस्:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    तपाईंका विशेषताहरू यस्तो देखिन्छन्:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

अब तपाईं आफ्नो मोडेललाई प्रशिक्षण दिन तयार हुनुहुन्छ!

## आफ्नो वर्गीकरणकर्ता छनोट गर्दै

अब तपाईंको डेटा सफा र प्रशिक्षणका लागि तयार भएकाले, यस कामका लागि कुन एल्गोरिदम प्रयोग गर्ने भनेर निर्णय गर्नुपर्छ। 

Scikit-learn ले वर्गीकरणलाई सुपरभाइज्ड लर्निङअन्तर्गत राख्छ, र त्यस श्रेणीमा वर्गीकरण गर्ने धेरै तरिकाहरू भेट्नुहुनेछ। [विकल्पहरूको विविधता](https://scikit-learn.org/stable/supervised_learning.html) सुरुमा निकै अलमललाग्दो हुन सक्छ। निम्न विधिहरूमा वर्गीकरणका प्रविधिहरू समावेश छन्:

- रेखीय मोडेलहरू
- सपोर्ट भेक्टर मेसिनहरू
- स्टोकास्टिक ग्रेडियन्ट डिसेन्ट
- निकटतम छिमेकीहरू
- गाउसियन प्रक्रियाहरू
- निर्णय वृक्षहरू
- एन्सेम्बल विधिहरू (मतदान वर्गीकरणकर्ता)
- बहु-वर्गीय र बहु-आउटपुट एल्गोरिदमहरू (बहु-वर्गीय र बहु-लेबल वर्गीकरण, बहु-वर्गीय-बहु-आउटपुट वर्गीकरण)

> तपाईंले [डेटा वर्गीकरण गर्न न्युरल नेटवर्कहरू](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification)पनि प्रयोग गर्न सक्नुहुन्छ, तर यो पाठको दायराभन्दा बाहिरको विषय हो।

### कुन वर्गीकरणकर्ता रोज्ने?

त्यसो भए, तपाईंले कुन वर्गीकरणकर्ता छनोट गर्नुपर्छ? प्रायः धेरैवटा चलाएर राम्रो नतिजा खोज्नु परीक्षण गर्ने एउटा उपाय हो। Scikit-learn ले बनाइएको डेटासेटमा KNeighbors, SVC का दुई तरिका, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB र QuadraticDiscrinationAnalysis तुलना गरी नतिजालाई दृश्य रूपमा देखाउने [सँगसँगैको तुलना](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) प्रस्तुत गर्छ: 

![वर्गीकरणकर्ताहरूको तुलना](../../../../translated_images/ne/comparison.edfab56193a85e7f.webp)
> Scikit-learn को दस्तावेजबाट तयार गरिएका प्लटहरू

> AutoML ले क्लाउडमा यी तुलनाहरू चलाएर, तपाईंलाई आफ्नो डेटाका लागि उत्तम एल्गोरिदम छनोट गर्न दिँदै यो समस्या सजिलै समाधान गर्छ। यसलाई [यहाँ](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### अझ राम्रो उपाय

यद्यपि, जथाभावी अनुमान गर्नुभन्दा यो डाउनलोड गर्न सकिने [ML चिटसिट](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)मा भएका विचारहरू अपनाउनु राम्रो हुन्छ। यसबाट हामीले हाम्रो बहु-वर्गीय समस्याका लागि केही विकल्पहरू रहेको थाहा पाउँछौँ:

![बहु-वर्गीय समस्याहरूका लागि चिटसिट](../../../../translated_images/ne/cheatsheet.07a475ea444d2223.webp)
> बहु-वर्गीय वर्गीकरणका विकल्पहरू देखाइएको Microsoft को Algorithm Cheat Sheet को एउटा खण्ड

✅ यो चिटसिट डाउनलोड गरेर छाप्नुहोस् र भित्तामा टाँग्नुहोस्!

### तर्क-विचार

हामीसँग भएका सीमितताहरूलाई ध्यानमा राखेर विभिन्न उपायहरूबारे तर्क गर्न सकिन्छ कि हेरौँ:

- **न्युरल नेटवर्कहरू अत्यधिक भारी हुन्छन्**. हाम्रो डेटासेट सफा भए पनि सानो छ, र हामी नोटबुकहरूमार्फत स्थानीय रूपमा प्रशिक्षण चलाइरहेका छौँ; त्यसैले यो कामका लागि न्युरल नेटवर्कहरू निकै भारी हुन्छन्।
- **दुई-वर्गीय वर्गीकरणकर्तालाई बहु-वर्गीय रणनीति चाहिन्छ**. हामी one-vs-rest प्रयोग गरेर प्रत्येक खानाको प्रकारका लागि बाँकी सबै प्रकारविरुद्ध बाइनरी वर्गीकरणकर्ता प्रशिक्षण दिन सक्छौँ।
- **निर्णय वृक्ष वा लॉजिस्टिक रिग्रेसनले काम गर्न सक्छ**. बहु-वर्गीय डेटाका लागि निर्णय वृक्ष वा लॉजिस्टिक रिग्रेसनले काम गर्न सक्छ। 
- **बहु-वर्गीय बुस्टेड निर्णय वृक्षले फरक समस्या समाधान गर्छ**. बहु-वर्गीय बुस्टेड निर्णय वृक्ष ननप्यारामेट्रिक कामका लागि बढी उपयुक्त हुन्छ; उदाहरणका लागि, क्रमाङ्कन बनाउन तयार गरिएका कामहरू। त्यसैले यो हाम्रो लागि उपयोगी छैन।

### Scikit-learn प्रयोग गर्दै 

हामी आफ्नो डेटाको विश्लेषण गर्न Scikit-learn प्रयोग गर्नेछौँ। तर Scikit-learn मा लॉजिस्टिक रिग्रेसन प्रयोग गर्ने धेरै तरिकाहरू छन्। हेर्नुहोस्, पास गर्नुपर्ने [प्यारामिटरहरू](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

हामीले बहु-वर्गीय रणनीति र एउटा `solver` छनोट गर्नुपर्छ, जब हामी Scikit-learn लाई लॉजिस्टिक रिग्रेसन गर्न भन्छौँ। solver ले मोडेल फिट गर्न प्रयोग गरिने एल्गोरिदम निर्धारण गर्छ। `multi_class` प्यारामिटर Scikit-learn 1.5 मा हटाइने निर्णय भएको थियो र पछि हटाइयो, त्यसैले हामी `OneVsRestClassifier` लाई स्पष्ट रूपमा छनोट गरेर one-vs-rest रणनीति प्रयोग गर्छौँ।

दस्तावेजअनुसार, बहु-वर्गीय अवस्थामा प्रशिक्षण एल्गोरिदमले:

- **one-vs-rest (OvR) योजना प्रयोग गर्छ** जब `LogisticRegression` लाई यसमा बेरिन्छ [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)। यसले प्रत्येक वर्गका लागि एउटा बाइनरी वर्गीकरणकर्ता प्रशिक्षण दिन्छ र हामीलाई `liblinear` solver प्रयोग गर्न दिन्छ, जसले बाइनरी वर्गीकरण मात्र समर्थन गर्छ।
- **बहु-वर्गीय क्रस-एन्ट्रोपी हानि प्रयोग गर्छ** जब `LogisticRegression` लाई बहु-वर्गीय वर्गीकरण समर्थन गर्ने solver सँग सिधै प्रयोग गरिन्छ, जस्तै `lbfgs`, `sag`, `saga`वा `newton-cg`.

> 🎓 यहाँको 'योजना' 'ovr' (one-vs-rest) वा 'multinomial' हुन सक्छ। लॉजिस्टिक रिग्रेसन वास्तवमा बाइनरी वर्गीकरणलाई समर्थन गर्न बनाइएको हुनाले, यी योजनाहरूले यसलाई बहु-वर्गीय वर्गीकरणका कामहरू राम्रोसँग सम्हाल्न मद्दत गर्छन्। [स्रोत](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'solver' लाई "अप्टिमाइजेसन समस्यामा प्रयोग गरिने एल्गोरिदम" भनेर परिभाषित गरिएको छ। [स्रोत](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

विभिन्न प्रकारका डेटा संरचनाबाट आउने चुनौतीहरूलाई solver ले कसरी सम्हाल्छ भन्ने कुरा बुझाउन Scikit-learn ले यो तालिका प्रस्तुत गर्छ:

![solver हरू](../../../../translated_images/ne/solvers.5fc648618529e627.webp)

## अभ्यास - डेटा विभाजन गर्नुहोस्

तपाईंले अघिल्लो पाठमा भर्खरै लॉजिस्टिक रिग्रेसनबारे सिकेकाले, पहिलो प्रशिक्षण परीक्षणका लागि हामी त्यसमा ध्यान दिन सक्छौँ।
कल गरेर आफ्नो डेटालाई प्रशिक्षण र परीक्षण समूहमा विभाजन गर्नुहोस् `train_test_split()`, र वर्गहरूको अनुपात जस्ताको तस्तै राख्नुहोस् `stratify`। त्यसपछि SMOTE प्रशिक्षण डेटामा मात्र लागू गर्नुहोस्:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

परीक्षण सेटलाई कहिल्यै पुनःनमूना नगर्नुहोस्: यसमा प्राकृतिक वर्ग-वितरण भएका मूल रेसिपीहरू मात्र हुनुपर्छ। विभाजन गर्नुअघि SMOTE लागू गर्दा प्रशिक्षण र परीक्षण सेटबीच जानकारी चुहिन्छ र मूल्याङ्कनका स्कोर बढ्न सक्छन्।

## अभ्यास - लॉजिस्टिक रिग्रेसन लागू गर्नुहोस्

तपाईंले बहु-वर्गीय अवस्था प्रयोग गरिरहनुभएको हुनाले, कुन _योजना_ प्रयोग गर्ने र कुन _solver_ सेट गर्ने भन्ने छनोट गर्नुपर्छ। LogisticRegression लाई OneVsRestClassifier भित्र राख्नुहोस् र **liblinear** solver प्रयोग गरेर प्रशिक्षण दिनुहोस्।

1. solver लाई निम्नमा सेट गरेर one-vs-rest लॉजिस्टिक रिग्रेसन बनाउनुहोस् `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ यस्तो फरक solver प्रयास गर्नुहोस्, जस्तै `lbfgs`, जुन प्रायः पूर्वनिर्धारित रूपमा सेट हुन्छ

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. डेटाको एउटा पङ्क्ति परीक्षण गरेर तपाईं यो मोडेललाई काम गरिरहेको देख्न सक्नुहुन्छ (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    नतिजा छापिन्छ:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ फरक पङ्क्ति नम्बर प्रयोग गरेर हेर्नुहोस् र नतिजा जाँच्नुहोस्

1. अझ गहिराइमा गएर, तपाईं यो भविष्यवाणीको शुद्धता जाँच्न सक्नुहुन्छ:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    नतिजा छापिन्छ — कोरियाली परिकार यसको सबैभन्दा राम्रो अनुमान हो, र यसको सम्भाव्यता राम्रो छ:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. प्रतिगमनका पाठहरूमा गरेजस्तै, वर्गीकरण प्रतिवेदन छापेर थप विवरण प्राप्त गर्नुहोस्:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | परिशुद्धता | रिकल | F1-स्कोर | समर्थन |
    | ------------ | --------- | ------ | -------- | ------- |
    | चिनियाँ      | 0.72      | 0.71   | 0.72     | 133     |
    | भारतीय       | 0.92      | 0.95   | 0.94     | 179     |
    | जापानी     | 0.62      | 0.68   | 0.65     | 96      |
    | कोरियाली       | 0.85      | 0.77   | 0.81     | 240     |
    | थाई         | 0.70      | 0.77   | 0.73     | 87      |
    | शुद्धता     |           |        | 0.79     | 735     |
    | म्याक्रो औसत    | 0.76      | 0.78   | 0.77     | 735     |
    | भारित औसत | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 चुनौती

यस पाठमा, तपाईंले सामग्रीहरूको शृङ्खलाका आधारमा राष्ट्रिय परिकारको अनुमान गर्न सक्ने मेसिन लर्निङ मोडेल बनाउन सफा गरिएको आफ्नो डेटा प्रयोग गर्नुभयो। डेटा वर्गीकरण गर्न Scikit-learn ले उपलब्ध गराएका धेरै विकल्पहरू पढ्न केही समय निकाल्नुहोस्। पर्दापछाडि के हुन्छ भन्ने बुझ्न ‘solver’ को अवधारणालाई अझ गहिराइमा अध्ययन गर्नुहोस्।

## [व्याख्यानपछिको क्विज](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## पुनरावलोकन र स्व-अध्ययन

लजिस्टिक रिग्रेसनको पछाडिको गणितबारे अझै केही जान्नुहोस् [यस पाठमा](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## असाइनमेन्ट 

[solvers को अध्ययन गर्नुहोस्](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
यो दस्तावेज़ AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) प्रयोग गरेर अनुवाद गरिएको हो। हामी सही हुन प्रयास गर्छौं, तर कृपया जानकार हुनुस् कि स्वचालित अनुवादमा त्रुटिहरू वा अशुद्धताहरू हुन सक्छन्। मूल दस्तावेज़ यसको मूल भाषामा आधिकारिक स्रोत मानिनुपर्छ। महत्वपूर्ण जानकारीका लागि व्यावसायिक मानव अनुवाद सिफारिस गरिन्छ। यस अनुवादको प्रयोगबाट उत्पन्न कुनै पनि गलत बुझाइ वा त्रुटिको लागि हामी जिम्मेवार छैनौं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->