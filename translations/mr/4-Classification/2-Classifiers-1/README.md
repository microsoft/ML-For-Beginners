# पाककृती वर्गीकारक 1

या धड्यात, पाककृतींविषयी स्वच्छ आणि असंतुलित डेटाने भरलेला, मागील धड्यात जतन केलेला डेटासेट तुम्ही वापराल.

हा डेटासेट विविध वर्गीकारकांसह वापरून तुम्ही _घटकांच्या समूहावरून एखाद्या देशाची पाककृती भाकीत कराल_. हे करताना, वर्गीकरणाच्या कामांसाठी अल्गोरिदमचा उपयोग करण्याच्या काही पद्धतींबद्दल तुम्हाला अधिक माहिती मिळेल.

## [धड्यापूर्वीची प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# तयारी

तुम्ही पूर्ण केले असे गृहीत धरून [धडा 1](../1-Introduction/README.md), याची खात्री करा की _स्वच्छ केलेली_cuisines.csv_ फाइल या चार धड्यांच्या मूळ `/data` फोल्डरमध्ये आहे.

## व्यायाम - देशाची पाककृती भाकीत करा

1. या धड्याच्या _notebook.ipynb_ फोल्डरमध्ये काम करताना, Pandas लायब्ररीसह ती फाइल आयात करा:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    डेटा असा दिसतो:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. आता आणखी काही लायब्ररी आयात करा:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. प्रशिक्षणासाठी X आणि y निर्देशांक दोन डेटा फ्रेममध्ये विभागा. `cuisine` लेबल्सचा डेटा फ्रेम असू शकतो:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    तो असा दिसेल:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. ते `Unnamed: 0` स्तंभ आणि `cuisine` स्तंभ वगळा आणि त्यांना नावे द्या `drop()`. उर्वरित डेटा प्रशिक्षणयोग्य वैशिष्ट्ये म्हणून जतन करा:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    तुमची वैशिष्ट्ये अशी दिसतात:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

आता तुम्ही तुमचे मॉडेल प्रशिक्षित करण्यास तयार आहात!

## तुमचा वर्गीकारक निवडणे

आता तुमचा डेटा स्वच्छ आणि प्रशिक्षणासाठी तयार आहे, त्यामुळे या कामासाठी कोणता अल्गोरिदम वापरायचा हे तुम्हाला ठरवावे लागेल. 

Scikit-learn मध्ये वर्गीकरण हे पर्यवेक्षित शिक्षणांतर्गत येते आणि त्या वर्गात वर्गीकरणाच्या अनेक पद्धती तुम्हाला आढळतील. [या विविधतेमुळे](https://scikit-learn.org/stable/supervised_learning.html) सुरुवातीला गोंधळल्यासारखे वाटू शकते. खालील सर्व पद्धतींमध्ये वर्गीकरण तंत्रांचा समावेश आहे:

- रेषीय मॉडेल्स
- सपोर्ट व्हेक्टर मशीन्स
- स्टोकॅस्टिक ग्रेडियंट डिसेंट
- निकटतम शेजारी
- गॉसियन प्रक्रिया
- निर्णय वृक्ष
- समुच्चय पद्धती (मतदान वर्गीकारक)
- बहुवर्गीय आणि बहु-आउटपुट अल्गोरिदम (बहुवर्गीय आणि बहु-लेबल वर्गीकरण, बहुवर्गीय-बहु-आउटपुट वर्गीकरण)

> तुम्ही [डेटाचे वर्गीकरण करण्यासाठी न्यूरल नेटवर्क्सही वापरू शकता](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), पण ते या धड्याच्या व्याप्तीबाहेर आहे.

### कोणता वर्गीकारक निवडावा?

तर, तुम्ही कोणता वर्गीकारक निवडावा? अनेक वर्गीकारक वापरून पाहणे आणि चांगला परिणाम शोधणे हा अनेकदा चाचणी करण्याचा एक मार्ग असतो. Scikit-learn मध्ये तयार केलेल्या डेटासेटवर [बाजूबाजूने तुलना](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) उपलब्ध आहे. यात KNeighbors, SVC चे दोन प्रकार, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB आणि QuadraticDiscrinationAnalysis यांची तुलना करून परिणाम दृश्य स्वरूपात दाखवले आहेत: 

![वर्गीकारकांची तुलना](../../../../translated_images/mr/comparison.edfab56193a85e7f.webp)
> Scikit-learn च्या दस्तऐवजीकरणातून तयार केलेले आलेख

> AutoML क्लाउडमध्ये या तुलना करून ही समस्या सहज सोडवते आणि तुमच्या डेटासाठी सर्वोत्तम अल्गोरिदम निवडण्याची सुविधा देते. येथे [प्रयत्न करून पाहा](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### अधिक चांगला दृष्टिकोन

मात्र अंदाजपंचे निवडण्यापेक्षा, डाउनलोड करता येणाऱ्या या [ML मार्गदर्शक पत्रकातील](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)कल्पनांचे अनुसरण करणे हा अधिक चांगला मार्ग आहे. येथे आपल्याला आढळते की, आपल्या बहुवर्गीय समस्येसाठी काही पर्याय उपलब्ध आहेत:

![बहुवर्गीय समस्यांसाठी मार्गदर्शक पत्रक](../../../../translated_images/mr/cheatsheet.07a475ea444d2223.webp)
> बहुवर्गीय वर्गीकरणाचे पर्याय दाखवणारा Microsoft च्या अल्गोरिदम मार्गदर्शक पत्रकाचा एक भाग

✅ हे मार्गदर्शक पत्रक डाउनलोड करा, त्याची छापील प्रत काढा आणि भिंतीवर लावा!

### विचारप्रक्रिया

आपल्यावर असलेल्या मर्यादा लक्षात घेऊन, वेगवेगळ्या दृष्टिकोनांमागील तर्क समजून घेता येतो का ते पाहूया:

- **न्यूरल नेटवर्क्स खूप अवजड आहेत**. आपला डेटासेट स्वच्छ असला तरी मर्यादित आहे आणि आपण नोटबुक्सद्वारे स्थानिक पातळीवर प्रशिक्षण चालवत आहोत, त्यामुळे या कामासाठी न्यूरल नेटवर्क्स खूपच अवजड ठरतील.
- **द्विवर्गीय वर्गीकारकाला बहुवर्गीय रणनीतीची आवश्यकता असते**. प्रत्येक पाककृतीसाठी ती इतर सर्व पाककृतींपेक्षा वेगळी आहे हे शिकवणारा बायनरी वर्गीकारक प्रशिक्षित करण्यासाठी आपण one-vs-rest वापरू शकतो.
- **निर्णय वृक्ष किंवा लॉजिस्टिक रिग्रेशन उपयुक्त ठरू शकते**. निर्णय वृक्ष उपयोगी ठरू शकतो; किंवा बहुवर्गीय डेटासाठी लॉजिस्टिक रिग्रेशन वापरता येईल. 
- **बहुवर्गीय बूस्टेड निर्णय वृक्ष वेगळी समस्या सोडवतात**. बहुवर्गीय बूस्टेड निर्णय वृक्ष नॉनपॅरामेट्रिक कामांसाठी सर्वाधिक योग्य आहे; उदाहरणार्थ, क्रमवारी तयार करण्यासाठी आखलेल्या कामांसाठी. त्यामुळे तो आपल्यासाठी उपयोगी नाही.

### Scikit-learn वापरणे 

आपल्या डेटाचे विश्लेषण करण्यासाठी आपण Scikit-learn वापरणार आहोत. तथापि, Scikit-learn मध्ये लॉजिस्टिक रिग्रेशन वापरण्याचे अनेक मार्ग आहेत. पुढील [देण्यासाठीचे पॅरामीटर्स](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

आपल्याला बहुवर्गीय रणनीती आणि एक `solver` निवडावी लागेल, जेव्हा आपण Scikit-learn ला लॉजिस्टिक रिग्रेशन करण्यास सांगतो. सॉल्व्हरमुळे मॉडेल फिट करण्यासाठी कोणता अल्गोरिदम वापरला जाईल हे ठरते. हा `multi_class` पॅरामीटर Scikit-learn 1.5 मध्ये अवमूल्यित करण्यात आला आणि त्यानंतर काढून टाकण्यात आला, म्हणून आपण `OneVsRestClassifier` one-vs-rest रणनीती स्पष्टपणे निवडण्यासाठी वापरतो.

दस्तऐवजांनुसार, बहुवर्गीय प्रकरणात प्रशिक्षण अल्गोरिदम:

- **one-vs-rest (OvR) योजना वापरतो** जेव्हा `LogisticRegression` याला गुंडाळले जाते [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). यामुळे प्रत्येक वर्गासाठी एक बायनरी वर्गीकारक प्रशिक्षित होतो आणि आपण `liblinear` सॉल्व्हर वापरू शकतो, जो फक्त द्विवर्गीय वर्गीकरणाला समर्थन देतो.
- **बहुपदी क्रॉस-एंट्रॉपी लॉस वापरतो** जेव्हा `LogisticRegression` बहुवर्गीय वर्गीकरणाला समर्थन देणाऱ्या सॉल्व्हरसह थेट वापरले जाते, उदाहरणार्थ `lbfgs`, `sag`, `saga`, किंवा `newton-cg`.

> 🎓 येथे 'योजना' म्हणजे 'ovr' (one-vs-rest) किंवा 'multinomial' असू शकते. लॉजिस्टिक रिग्रेशनची रचना मुळात द्विवर्गीय वर्गीकरणाला समर्थन देण्यासाठी केलेली असल्याने, या योजनांमुळे बहुवर्गीय वर्गीकरणाची कामे अधिक चांगल्या प्रकारे हाताळता येतात. [स्रोत](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'सॉल्व्हर'ची व्याख्या "ऑप्टिमायझेशन समस्येत वापरायचा अल्गोरिदम" अशी केली जाते. [स्रोत](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

वेगवेगळ्या प्रकारच्या डेटा संरचनांमुळे उद्भवणारी आव्हाने सॉल्व्हर्स कशी हाताळतात हे स्पष्ट करण्यासाठी Scikit-learn हा तक्ता देते:

![सॉल्व्हर्स](../../../../translated_images/mr/solvers.5fc648618529e627.webp)

## व्यायाम - डेटा विभाजित करा

पहिल्या प्रशिक्षण चाचणीसाठी आपण लॉजिस्टिक रिग्रेशनवर लक्ष केंद्रित करू शकतो, कारण मागील धड्यात तुम्ही अलीकडेच त्याबद्दल शिकलात.
तुमचा डेटा प्रशिक्षण आणि चाचणी गटांमध्ये विभागण्यासाठी हे वापरा `train_test_split()`, वर्गांचे प्रमाण जतन करून `stratify`. त्यानंतर SMOTE फक्त प्रशिक्षण डेटावर लागू करा:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

चाचणी संचाचे पुनर्नमुनीकरण कधीही करू नका: त्यात नैसर्गिक वर्ग-वितरण असलेल्या केवळ मूळ पाककृती असायला हव्यात. विभाजन करण्यापूर्वी SMOTE लागू केल्यास प्रशिक्षण आणि चाचणी संचांमध्ये माहितीची गळती होते आणि मूल्यमापनाचे गुण फुगू शकतात.

## व्यायाम - लॉजिस्टिक रिग्रेशन लागू करा

तुम्ही बहुवर्गीय प्रकरण वापरत असल्यामुळे, कोणती _योजना_ वापरायची आणि कोणता _सॉल्व्हर_ निश्चित करायचा हे निवडणे आवश्यक आहे. LogisticRegression ला OneVsRestClassifier मध्ये गुंडाळा आणि **liblinear** सॉल्व्हर वापरून प्रशिक्षण द्या.

1. सॉल्व्हर असे निश्चित करून one-vs-rest लॉजिस्टिक रिग्रेशन तयार करा `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ यासारखा वेगळा सॉल्व्हर वापरून पाहा `lbfgs`, जो अनेकदा डीफॉल्ट म्हणून निश्चित केलेला असतो

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. डेटाच्या एका ओळीची चाचणी करून तुम्ही हे मॉडेल प्रत्यक्ष काम करताना पाहू शकता (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    निकाल छापला जातो:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ वेगळा ओळी क्रमांक वापरून पाहा आणि निकाल तपासा

1. अधिक खोलात जाऊन, तुम्ही या अंदाजाची अचूकता तपासू शकता:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    निकाल छापला जातो — कोरियन पाककृती हा त्याचा सर्वोत्तम अंदाज आहे आणि त्याची संभाव्यता चांगली आहे:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. प्रतिगमनाच्या धड्यांमध्ये केल्याप्रमाणे, वर्गीकरण अहवाल छापून अधिक तपशील मिळवा:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | अचूकता | पुनर्प्राप्ती | एफ१-गुण | समर्थन |
    | ------------ | --------- | ------ | -------- | ------- |
    | चिनी      | 0.72      | 0.71   | 0.72     | 133     |
    | भारतीय       | 0.92      | 0.95   | 0.94     | 179     |
    | जपानी     | 0.62      | 0.68   | 0.65     | 96      |
    | कोरियन       | 0.85      | 0.77   | 0.81     | 240     |
    | थाई         | 0.70      | 0.77   | 0.73     | 87      |
    | अचूकता     |           |        | 0.79     | 735     |
    | स्थूल सरासरी    | 0.76      | 0.78   | 0.77     | 735     |
    | भारित सरासरी | 0.80      | 0.79   | 0.79     | 735     |

## 🚀आव्हान

या धड्यात, राष्ट्रीय पाककृतीतील घटकांच्या संचावरून तिचा अंदाज लावू शकणारे मशीन लर्निंग मॉडेल तयार करण्यासाठी तुम्ही स्वच्छ केलेला डेटा वापरला. डेटाचे वर्गीकरण करण्यासाठी Scikit-learn देत असलेल्या अनेक पर्यायांचा अभ्यास करण्यासाठी थोडा वेळ घ्या. पडद्यामागे काय घडते हे समजून घेण्यासाठी ‘solver’ या संकल्पनेचा अधिक सखोल अभ्यास करा.

## [व्याख्यानानंतरची प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## पुनरावलोकन आणि स्व-अभ्यास

लॉजिस्टिक रिग्रेशनमागील गणिताचा थोडा अधिक अभ्यास करा [या धड्यात](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## असाइनमेंट 

[सॉल्व्हर्सचा अभ्यास करा](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
हा दस्तऐवज AI भाषांतर सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) चा वापर करून अनुवादित केला आहे. जरी आम्ही अचूकतेसाठी प्रयत्न करतो, तरी कृपया लक्षात घ्या की स्वयंचलित भाषांतरांमध्ये त्रुटी किंवा अचूकतेची कमतरता असू शकते. मूळ दस्तऐवज त्याच्या मूळ भाषेत अधिकृत स्रोत मानला पाहिजे. महत्त्वाची माहिती असल्यास, व्यावसायिक मानवी भाषांतराची शिफारस केली जाते. या भाषांतराच्या वापरामुळे उद्भवणाऱ्या कोणत्याही गैरसमज किंवा चुकीच्या अर्थलावणीसाठी आम्ही जबाबदार नाही.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->