# व्यंजन वर्गीकारक 1

इस पाठ में, आप पिछले पाठ में सहेजे गए डेटासेट का उपयोग करेंगे, जिसमें व्यंजनों से संबंधित साफ़-सुथरा, असंतुलित डेटा है।

आप इस डेटासेट का उपयोग कई वर्गीकारकों के साथ _सामग्री के समूह के आधार पर किसी दिए गए राष्ट्रीय व्यंजन की भविष्यवाणी करने के लिए_. ऐसा करते हुए, आप वर्गीकरण कार्यों के लिए एल्गोरिदम का उपयोग करने के कुछ तरीकों के बारे में अधिक जानेंगे।

## [पाठ-पूर्व प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# तैयारी

यह मानते हुए कि आपने पूरा कर लिया है [पाठ 1](../1-Introduction/README.md), सुनिश्चित करें कि एक _साफ़ की गई_cuisines.csv_ फ़ाइल इन चार पाठों के `/data` मुख्य फ़ोल्डर में मौजूद है।

## अभ्यास - राष्ट्रीय व्यंजन की भविष्यवाणी करें

1. इस पाठ के _notebook.ipynb_ फ़ोल्डर में काम करते हुए, उस फ़ाइल को Pandas लाइब्रेरी के साथ आयात करें:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    डेटा इस तरह दिखता है:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. अब, कुछ और लाइब्रेरी आयात करें:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. प्रशिक्षण के लिए X और y निर्देशांकों को दो डेटा फ़्रेम में बाँटें। `cuisine` लेबल डेटा फ़्रेम हो सकता है:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    यह इस तरह दिखेगा:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. उस `Unnamed: 0` कॉलम और `cuisine` कॉलम को हटाएँ, और इसे `drop()`नाम दें। बाकी डेटा को प्रशिक्षित किए जा सकने वाले फ़ीचर के रूप में सहेजें:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    आपके फ़ीचर इस तरह दिखते हैं:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

अब आप अपने मॉडल को प्रशिक्षित करने के लिए तैयार हैं!

## अपना वर्गीकारक चुनना

अब जबकि आपका डेटा साफ़ है और प्रशिक्षण के लिए तैयार है, आपको तय करना होगा कि इस काम के लिए कौन-सा एल्गोरिदम इस्तेमाल करना है। 

Scikit-learn वर्गीकरण को पर्यवेक्षित अधिगम के अंतर्गत रखता है, और उस श्रेणी में आपको वर्गीकरण के कई तरीके मिलेंगे। [इनकी विविधता](https://scikit-learn.org/stable/supervised_learning.html) पहली नज़र में काफ़ी चकरा देने वाली है। निम्नलिखित सभी विधियों में वर्गीकरण तकनीकें शामिल हैं:

- रैखिक मॉडल
- सपोर्ट वेक्टर मशीनें
- स्टोकेस्टिक ग्रेडिएंट डिसेंट
- निकटतम पड़ोसी
- गॉसियन प्रक्रियाएँ
- निर्णय वृक्ष
- एन्सेंबल विधियाँ (वोटिंग वर्गीकारक)
- बहु-वर्गीय और बहु-आउटपुट एल्गोरिदम (बहु-वर्गीय और बहु-लेबल वर्गीकरण, बहु-वर्गीय-बहु-आउटपुट वर्गीकरण)

> आप [डेटा के वर्गीकरण के लिए न्यूरल नेटवर्क का भी उपयोग कर सकते हैं](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), लेकिन यह इस पाठ के दायरे से बाहर है।

### कौन-सा वर्गीकारक चुनें?

तो, आपको कौन-सा वर्गीकारक चुनना चाहिए? अक्सर, कई वर्गीकारकों को आज़माकर और अच्छे परिणाम की तलाश करना परीक्षण का एक तरीका है। Scikit-learn एक निर्मित डेटासेट पर [साथ-साथ तुलना](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) प्रदान करता है। इसमें KNeighbors, दो प्रकार के SVC, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB और QuadraticDiscrinationAnalysis की तुलना की जाती है और परिणामों को दृश्य रूप में दिखाया जाता है: 

![वर्गीकारकों की तुलना](../../../../translated_images/hi/comparison.edfab56193a85e7f.webp)
> Scikit-learn के दस्तावेज़ों से तैयार किए गए आलेख

> AutoML क्लाउड में ये तुलनाएँ चलाकर इस समस्या को आसानी से हल करता है, जिससे आप अपने डेटा के लिए सबसे अच्छा एल्गोरिदम चुन सकते हैं। इसे आज़माएँ [यहाँ](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### एक बेहतर तरीका

हालाँकि, मनमाने ढंग से अनुमान लगाने के बजाय एक बेहतर तरीका यह है कि इस डाउनलोड की जा सकने वाली [ML चीट शीट](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)में दिए विचारों का पालन करें। यहाँ हम देखते हैं कि हमारी बहु-वर्गीय समस्या के लिए हमारे पास कुछ विकल्प हैं:

![बहु-वर्गीय समस्याओं के लिए चीट शीट](../../../../translated_images/hi/cheatsheet.07a475ea444d2223.webp)
> Microsoft की Algorithm Cheat Sheet का एक अनुभाग, जिसमें बहु-वर्गीय वर्गीकरण के विकल्पों का विवरण है

✅ इस चीट शीट को डाउनलोड करें, प्रिंट करें और अपनी दीवार पर टाँग दें!

### तर्क-विचार

आइए देखें कि क्या हम अपनी सीमाओं को ध्यान में रखते हुए अलग-अलग तरीकों पर तर्क-विचार कर सकते हैं:

- **न्यूरल नेटवर्क बहुत भारी होते हैं**. हमारे साफ़, लेकिन छोटे डेटासेट को देखते हुए, और इस तथ्य को ध्यान में रखते हुए कि हम नोटबुक के ज़रिए स्थानीय रूप से प्रशिक्षण चला रहे हैं, इस काम के लिए न्यूरल नेटवर्क बहुत भारी हैं।
- **दो-वर्गीय वर्गीकारक के लिए बहु-वर्गीय रणनीति चाहिए**. हम हर व्यंजन को बाकी सभी व्यंजनों के मुकाबले रखकर एक बाइनरी वर्गीकारक को प्रशिक्षित करने के लिए वन-वर्सस-रेस्ट का उपयोग कर सकते हैं।
- **निर्णय वृक्ष या लॉजिस्टिक रिग्रेशन काम कर सकते हैं**. बहु-वर्गीय डेटा के लिए निर्णय वृक्ष या लॉजिस्टिक रिग्रेशन काम कर सकता है। 
- **बहु-वर्गीय बूस्टेड निर्णय वृक्ष अलग समस्या हल करते हैं**. बहु-वर्गीय बूस्टेड निर्णय वृक्ष गैर-पैरामीट्रिक कार्यों के लिए सबसे उपयुक्त है, जैसे रैंकिंग बनाने के लिए तैयार किए गए कार्य, इसलिए यह हमारे लिए उपयोगी नहीं है।

### Scikit-learn का उपयोग करना 

हम अपने डेटा का विश्लेषण करने के लिए Scikit-learn का उपयोग करेंगे। हालाँकि, Scikit-learn में लॉजिस्टिक रिग्रेशन का उपयोग करने के कई तरीके हैं। इन पर एक नज़र डालें [पास किए जाने वाले पैरामीटर](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

हमें एक बहु-वर्गीय रणनीति और एक `solver` चुनना होगा, जब हम Scikit-learn से लॉजिस्टिक रिग्रेशन करने के लिए कहते हैं। सॉल्वर यह निर्धारित करता है कि मॉडल को फ़िट करने के लिए कौन-सा एल्गोरिदम इस्तेमाल किया जाएगा। `multi_class` पैरामीटर को Scikit-learn 1.5 में अप्रचलित घोषित कर दिया गया था और तब से हटा दिया गया है, इसलिए हम `OneVsRestClassifier` वन-वर्सस-रेस्ट रणनीति को स्पष्ट रूप से चुनने के लिए इसका उपयोग करते हैं।

दस्तावेज़ों के अनुसार, बहु-वर्गीय स्थिति में प्रशिक्षण एल्गोरिदम:

- **वन-वर्सस-रेस्ट (OvR) योजना का उपयोग करता है** जब `LogisticRegression` को इसके आवरण के रूप में इस्तेमाल किया जाता है [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)। इससे हर वर्ग के लिए एक बाइनरी वर्गीकारक प्रशिक्षित होता है और हम `liblinear` सॉल्वर का उपयोग कर पाते हैं, जो केवल बाइनरी वर्गीकरण का समर्थन करता है।
- **बहुपद क्रॉस-एंट्रॉपी लॉस का उपयोग करता है** जब `LogisticRegression` का उपयोग सीधे ऐसे सॉल्वर के साथ किया जाता है जो बहु-वर्गीय वर्गीकरण का समर्थन करता है, जैसे कि `lbfgs`, `sag`, `saga`या `newton-cg`.

> 🎓 यहाँ 'योजना' या तो 'ovr' हो सकती है, (वन-वर्सस-रेस्ट,) या 'multinomial'। चूँकि लॉजिस्टिक रिग्रेशन वास्तव में बाइनरी वर्गीकरण के समर्थन के लिए बनाया गया है, ये योजनाएँ इसे बहु-वर्गीय वर्गीकरण कार्यों को बेहतर ढंग से संभालने में सक्षम बनाती हैं। [स्रोत](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'सॉल्वर' को "अनुकूलन समस्या में इस्तेमाल किया जाने वाला एल्गोरिदम" के रूप में परिभाषित किया गया है। [स्रोत](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn यह तालिका उपलब्ध कराता है, जो बताती है कि सॉल्वर विभिन्न प्रकार की डेटा संरचनाओं से उत्पन्न अलग-अलग चुनौतियों को कैसे संभालते हैं:

![सॉल्वर](../../../../translated_images/hi/solvers.5fc648618529e627.webp)

## अभ्यास - डेटा को बाँटें

हम अपने पहले प्रशिक्षण परीक्षण के लिए लॉजिस्टिक रिग्रेशन पर ध्यान दे सकते हैं, क्योंकि आपने पिछले पाठ में इसके बारे में हाल ही में सीखा है।
कॉल करके अपने डेटा को प्रशिक्षण और परीक्षण समूहों में बाँटें `train_test_split()`, और वर्गों के अनुपात को बनाए रखें `stratify`। फिर SMOTE को केवल प्रशिक्षण डेटा पर लागू करें:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

परीक्षण सेट को कभी भी री-सैंपल न करें: इसमें केवल प्राकृतिक वर्ग-वितरण वाली मूल रेसिपी होनी चाहिए। बाँटने से पहले SMOTE लागू करने पर प्रशिक्षण और परीक्षण सेट के बीच जानकारी लीक होती है और मूल्यांकन स्कोर बढ़ा-चढ़ाकर दिख सकते हैं।

## अभ्यास - लॉजिस्टिक रिग्रेशन लागू करें

चूँकि आप बहु-वर्गीय स्थिति का उपयोग कर रहे हैं, आपको यह चुनना होगा कि कौन-सी _योजना_ इस्तेमाल करनी है और कौन-सा _सॉल्वर_ सेट करना है। LogisticRegression को OneVsRestClassifier में लपेटें और **liblinear** सॉल्वर का उपयोग करके प्रशिक्षण दें।

1. सॉल्वर को इस पर सेट करके वन-वर्सस-रेस्ट लॉजिस्टिक रिग्रेशन बनाएँ `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ कोई दूसरा सॉल्वर आज़माएँ, जैसे `lbfgs`, जिसे अक्सर डिफ़ॉल्ट के रूप में सेट किया जाता है

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. आप डेटा की एक पंक्ति का परीक्षण करके इस मॉडल को काम करते हुए देख सकते हैं (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    परिणाम प्रिंट किया गया है:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ पंक्ति का कोई दूसरा नंबर आज़माएँ और परिणाम देखें

1. गहराई से जानने के लिए, आप इस पूर्वानुमान की सटीकता जाँच सकते हैं:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    परिणाम प्रिंट किया गया है—कोरियाई व्यंजन इसका सबसे अच्छा अनुमान है, जिसकी प्रायिकता अच्छी है:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. वर्गीकरण रिपोर्ट प्रिंट करके अधिक विवरण पाएँ, जैसा आपने प्रतिगमन के पाठों में किया था:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | precision | recall | f1-score | support |
    | ------------ | --------- | ------ | -------- | ------- |
    | चीनी      | 0.72      | 0.71   | 0.72     | 133     |
    | भारतीय       | 0.92      | 0.95   | 0.94     | 179     |
    | जापानी     | 0.62      | 0.68   | 0.65     | 96      |
    | कोरियाई       | 0.85      | 0.77   | 0.81     | 240     |
    | थाई         | 0.70      | 0.77   | 0.73     | 87      |
    | accuracy     |           |        | 0.79     | 735     |
    | macro avg    | 0.76      | 0.78   | 0.77     | 735     |
    | weighted avg | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 चुनौती

इस पाठ में, आपने अपने साफ़ किए गए डेटा का उपयोग करके एक ऐसा मशीन लर्निंग मॉडल बनाया, जो सामग्री की एक श्रृंखला के आधार पर किसी देश के व्यंजनों का पूर्वानुमान लगा सकता है। डेटा का वर्गीकरण करने के लिए Scikit-learn द्वारा दिए गए अनेक विकल्पों को पढ़ने के लिए कुछ समय निकालें। पर्दे के पीछे क्या होता है, यह समझने के लिए 'solver' की अवधारणा को और गहराई से जानें।

## [व्याख्यान के बाद की प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## समीक्षा और स्व-अध्ययन

लॉजिस्टिक रिग्रेशन के पीछे के गणित को थोड़ा और जानें [इस पाठ में](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## असाइनमेंट 

[solvers का अध्ययन करें](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->