# सपोर्ट वेक्टर रिग्रेसर के साथ टाइम सीरीज़ पूर्वानुमान

पिछले पाठ में आपने सीखा कि टाइम सीरीज़ के पूर्वानुमान बनाने के लिए ARIMA मॉडल का उपयोग कैसे किया जाता है। अब आप सपोर्ट वेक्टर रिग्रेसर मॉडल देखेंगे, जो सतत डेटा का पूर्वानुमान करने के लिए इस्तेमाल किया जाने वाला रिग्रेसर मॉडल है।

## [पाठ-पूर्व प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## परिचय

इस पाठ में, आप इनके साथ मॉडल बनाने का एक विशेष तरीका जानेंगे [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) रिग्रेशन के लिए, या **SVR: सपोर्ट वेक्टर रिग्रेसर**. 

### टाइम सीरीज़ के संदर्भ में SVR [^1]

टाइम सीरीज़ के पूर्वानुमान में SVR का महत्व समझने से पहले, यहाँ कुछ महत्वपूर्ण अवधारणाएँ दी गई हैं जिन्हें आपको जानना चाहिए:

- **रिग्रेशन:** दिए गए इनपुट के समूह से सतत मानों का पूर्वानुमान करने की सुपरवाइज़्ड लर्निंग तकनीक। इसका उद्देश्य एक ऐसा वक्र फिट करना (या रेखा) है, जिसमें फ़ीचर स्पेस में डेटा बिंदुओं की अधिकतम संख्या हो। [यहाँ क्लिक करें](https://en.wikipedia.org/wiki/Regression_analysis) अधिक जानकारी के लिए।
- **सपोर्ट वेक्टर मशीन (SVM):** वर्गीकरण, रिग्रेशन और आउटलायर का पता लगाने के लिए इस्तेमाल किया जाने वाला एक प्रकार का सुपरवाइज़्ड मशीन लर्निंग मॉडल। यह मॉडल फ़ीचर स्पेस में एक हाइपरप्लेन होता है, जो वर्गीकरण के मामले में सीमा और रिग्रेशन के मामले में सर्वोत्तम-फिट रेखा के रूप में काम करता है। SVM में, डेटासेट को अधिक आयामों वाले स्पेस में रूपांतरित करने के लिए आम तौर पर कर्नेल फ़ंक्शन का उपयोग किया जाता है, ताकि उन्हें आसानी से अलग किया जा सके। [यहाँ क्लिक करें](https://en.wikipedia.org/wiki/Support-vector_machine) SVM के बारे में अधिक जानकारी के लिए।
- **सपोर्ट वेक्टर रिग्रेसर (SVR):** SVM का एक प्रकार, जो सर्वोत्तम-फिट रेखा खोजता है (जो SVM के मामले में एक हाइपरप्लेन होती है) और जिसमें डेटा बिंदुओं की अधिकतम संख्या होती है।

### SVR क्यों? [^1]

पिछले पाठ में आपने ARIMA के बारे में सीखा, जो टाइम सीरीज़ डेटा का पूर्वानुमान करने की एक बहुत सफल सांख्यिकीय रैखिक विधि है। हालाँकि, कई मामलों में, टाइम सीरीज़ डेटा में *अरैखिकता*, होती है, जिसे रैखिक मॉडल द्वारा दर्शाया नहीं जा सकता। ऐसे मामलों में, रिग्रेशन कार्यों के लिए डेटा की अरैखिकता पर विचार करने की SVM की क्षमता, SVR को टाइम सीरीज़ पूर्वानुमान के लिए सफल बनाती है।

## अभ्यास - SVR मॉडल बनाएँ

डेटा तैयार करने के शुरुआती कुछ चरण, पिछले पाठ [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

के समान हैं। इस पाठ के [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) फ़ोल्डर को खोलें और [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) फ़ाइल ढूँढ़ें।[^2]

1. नोटबुक चलाएँ और आवश्यक लाइब्रेरी इंपोर्ट करें:  [^2]

   ```python
   import sys
   sys.path.append('../../')
   ```

   ```python
   import os
   import warnings
   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd
   import datetime as dt
   import math
   
   from sklearn.svm import SVR
   from sklearn.preprocessing import MinMaxScaler
   from common.utils import load_data, mape
   ```

2. से डेटा लोड करें `/data/energy.csv` फ़ाइल को Pandas dataframe में लोड करें और उसका निरीक्षण करें:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. जनवरी 2012 से दिसंबर 2014 तक उपलब्ध सभी ऊर्जा डेटा का प्लॉट बनाएँ: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![पूरा डेटा](../../../../translated_images/hi/full-data.a82ec9957e580e97.webp)

   अब, आइए अपना SVR मॉडल बनाएँ।

### ट्रेनिंग और टेस्टिंग डेटासेट बनाएँ

इनपुट विंडो बनाने से पहले, प्रति घंटे की रीडिंग को समय के अनुसार बाँटें। पहले की रीडिंग पर ट्रेन करें और बाद की रीडिंग पर टेस्ट करें। बाँटने से पहले रीडिंग को शफ़ल करने से मॉडल उन तारीखों से सीख सकता है जो पूर्वानुमान किए जाने के समय भविष्य में थीं। [^2]

1. ट्रेनिंग के लिए 1 नवंबर से 29 दिसंबर 2014 तक के डेटा का उपयोग करें। अंतिम 48 घंटे, यानी 30 और 31 दिसंबर, टेस्टिंग के लिए रखें: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. अंतर को विज़ुअलाइज़ करें: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![ट्रेनिंग और टेस्टिंग डेटा](../../../../translated_images/hi/train-test.ead0cecbfc341921.webp)



### ट्रेनिंग के लिए डेटा तैयार करें

अब, आपको अपने डेटा को फ़िल्टर और स्केल करके ट्रेनिंग के लिए तैयार करना होगा। अपने डेटासेट को केवल आवश्यक समयावधियों और कॉलम तक सीमित करें, और डेटा को 0 से 1 के अंतराल में प्रोजेक्ट करना सुनिश्चित करने के लिए स्केल करें।

1. मूल डेटासेट को फ़िल्टर करके, हर सेट के लिए केवल ऊपर बताई गई समयावधियाँ और आवश्यक 'load' कॉलम के साथ तारीख शामिल करें: [^2]

   ```python
   train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
   test = energy.copy()[energy.index >= test_start_dt][['load']]
   
   print('Training data shape: ', train.shape)
   print('Test data shape: ', test.shape)
   ```

   ```output
   Training data shape:  (1416, 1)
   Test data shape:  (48, 1)
   ```
   
2. ट्रेनिंग डेटा को इस सीमा में स्केल करें (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. अब, टेस्टिंग डेटा को स्केल करें: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### टाइम-स्टेप वाला डेटा बनाएँ [^1]

SVR के लिए, इनपुट डेटा को इस रूप में बदलें `[batch, timesteps]`। इसलिए, मौजूदा `train_data` और `test_data` को इस तरह रीशेप करें कि एक नया आयाम टाइम-स्टेप को दर्शाए। 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

इस उदाहरण के लिए, हम लेते हैं `timesteps = 5`। इसलिए, मॉडल के इनपुट पहले 4 टाइम-स्टेप का डेटा हैं, और आउटपुट 5वें टाइम-स्टेप का डेटा होगा।

```python
timesteps=5
```

नेस्टेड लिस्ट कॉम्प्रिहेंशन का उपयोग करके ट्रेनिंग डेटा को 2D tensor में बदलना:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

टेस्टिंग डेटा को 2D tensor में बदलना:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 ट्रेनिंग और टेस्टिंग डेटा से इनपुट और आउटपुट चुनना:

```python
x_train, y_train = train_data_timesteps[:,:timesteps-1],train_data_timesteps[:,[timesteps-1]]
x_test, y_test = test_data_timesteps[:,:timesteps-1],test_data_timesteps[:,[timesteps-1]]

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)
```

```output
(1412, 4) (1412, 1)
(44, 4) (44, 1)
```

### SVR लागू करें [^1]

अब, SVR लागू करने का समय है। इस कार्यान्वयन के बारे में और पढ़ने के लिए, आप देख सकते हैं [यह दस्तावेज़](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)। अपने कार्यान्वयन के लिए, हम ये चरण अपनाते हैं:

  1. कॉल करके मॉडल परिभाषित करें `SVR()` और मॉडल के हाइपरपैरामीटर पास करें: kernel, gamma, c और epsilon
  2. कॉल करके ट्रेनिंग डेटा के लिए मॉडल तैयार करें `fit()` फ़ंक्शन
  3. कॉल करके पूर्वानुमान करें `predict()` फ़ंक्शन

अब हम एक SVR मॉडल बनाते हैं। यहाँ हम उपयोग करते हैं [RBF kernel](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)और क्रमशः gamma, C और epsilon हाइपरपैरामीटर को 0.5, 10 और 0.05 पर सेट करते हैं।

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### ट्रेनिंग डेटा पर मॉडल फिट करें [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### मॉडल के पूर्वानुमान करें [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` में फिट किए गए मान शामिल हैं: उन्हीं विंडो के लिए पूर्वानुमान जिनसे मॉडल ने सीखा। `y_test_pred` में 44 अलग-अलग, एक घंटे आगे के पूर्वानुमान हैं। हर पूर्वानुमान में इससे पहले के चार **देखे गए** लोड का उपयोग होता है, इसलिए यह एक ही 44 घंटे का पूर्वानुमान नहीं है।

### अपने मॉडल का मूल्यांकन करें [^1]

मूल्यांकन के लिए, पहले हम डेटा को वापस उसके मूल पैमाने पर लाएँगे। फिर, प्रदर्शन जाँचने के लिए, हम मूल और पूर्वानुमानित टाइम सीरीज़ का प्लॉट बनाएँगे और MAPE परिणाम भी प्रिंट करेंगे।

पूर्वानुमानित और मूल आउटपुट को स्केल करें:

```python
# Scaling the predictions
y_train_pred = scaler.inverse_transform(y_train_pred)
y_test_pred = scaler.inverse_transform(y_test_pred)

print(len(y_train_pred), len(y_test_pred))
```

```python
# Scaling the original values
y_train = scaler.inverse_transform(y_train)
y_test = scaler.inverse_transform(y_test)

print(len(y_train), len(y_test))
```

#### ट्रेनिंग और टेस्टिंग डेटा पर मॉडल का प्रदर्शन जाँचें [^1]

अपने प्लॉट के x-अक्ष पर दिखाने के लिए हम डेटासेट से टाइमस्टैम्प निकालते हैं। ध्यान दें कि हम पहले आउटपुट के इनपुट के रूप में शुरुआती ```timesteps-1``` मानों का उपयोग कर रहे हैं, इसलिए आउटपुट के टाइमस्टैम्प इनके बाद से शुरू होंगे।

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

ट्रेनिंग डेटा के पूर्वानुमान प्लॉट करें:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![ट्रेनिंग डेटा का पूर्वानुमान](../../../../translated_images/hi/train-data-predict.3c4ef4e78553104f.webp)

ट्रेनिंग डेटा के लिए MAPE प्रिंट करें

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

टेस्टिंग डेटा के पूर्वानुमान प्लॉट करें

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![टेस्टिंग डेटा का पूर्वानुमान](../../../../translated_images/hi/test-data-predict.8afc47ee7e52874f.webp)

टेस्टिंग डेटा के लिए MAPE प्रिंट करें

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

क्या सबसे हाल के लोड का पूर्वानुमान करना भी उतना ही अच्छा होगा? हर टेस्ट विंडो के लिए, पाँचवें लोड का पूर्वानुमान करने हेतु चौथे लोड का उपयोग करें। मूल लोड इकाइयों में, इसी 44 टेस्ट घंटों पर इस बेसलाइन के MAPE की तुलना SVR के MAPE से करें।

### पूरे डेटासेट पर मॉडल का प्रदर्शन जाँचें [^1]

```python
# Extracting load values as numpy array
data = energy.copy().values

# Scaling
data = scaler.transform(data)

# Transforming to 2D tensor as per model input requirement
data_timesteps=np.array([[j for j in data[i:i+timesteps]] for i in range(0,len(data)-timesteps+1)])[:,:,0]
print("Tensor shape: ", data_timesteps.shape)

# Selecting inputs and outputs from data
X, Y = data_timesteps[:,:timesteps-1],data_timesteps[:,[timesteps-1]]
print("X shape: ", X.shape,"\nY shape: ", Y.shape)
```

```output
Tensor shape:  (26300, 5)
X shape:  (26300, 4) 
Y shape:  (26300, 1)
```

```python
# Make model predictions
Y_pred = model.predict(X).reshape(-1,1)

# Inverse scale and reshape
Y_pred = scaler.inverse_transform(Y_pred)
Y = scaler.inverse_transform(Y)
```

```python
plt.figure(figsize=(30,8))
plt.plot(Y, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(Y_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![पूरे डेटा का पूर्वानुमान](../../../../translated_images/hi/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



पूरी सीरीज़ का प्लॉट आपको उन अवधियों का पता लगाने में मदद करता है जहाँ मॉडल लोड में हुए बदलावों को पकड़ने से चूकता है। इसके MAPE में ट्रेनिंग डेटा शामिल है, इसलिए बाद के घंटों के पूर्वानुमान की गुणवत्ता जाँचने के लिए अलग टेस्ट स्कोर का उपयोग करें।

---

## 🚀चुनौती

- अलग-अलग सेटिंग आज़माने के लिए, ट्रेनिंग अवधि के अंतिम हिस्से को वैलिडेशन के लिए रखें। शुरुआती हिस्से पर फिट करें और gamma, C तथा epsilon चुनने के लिए वैलिडेशन घंटों का उपयोग करें। सेटिंग चुनने के बाद अंतिम जाँच के लिए टेस्ट अवधि सुरक्षित रखें। [इन हाइपरपैरामीटर के बारे में और जानें](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- मॉडल के लिए अलग-अलग kernel functions आज़माएँ और डेटासेट पर उनके प्रदर्शन का विश्लेषण करें। एक उपयोगी दस्तावेज़ यहाँ मिल सकता है [यहाँ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- इसके अलग-अलग मानों का उपयोग करके देखें `timesteps` ताकि मॉडल पूर्वानुमान करने के लिए पीछे की ओर देख सके।

## [पाठ-पश्चात प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## समीक्षा और स्व-अध्ययन

इस पाठ में टाइम सीरीज़ पूर्वानुमान के लिए SVR के अनुप्रयोग का परिचय दिया गया। SVR के बारे में और पढ़ने के लिए, आप देख सकते हैं [यह ब्लॉग](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)। यह [scikit-learn पर दस्तावेज़](https://scikit-learn.org/stable/modules/svm.html) आम तौर पर SVM के बारे में अधिक व्यापक व्याख्या देता है, [SVR के](https://scikit-learn.org/stable/modules/svm.html#regression) और कार्यान्वयन के अन्य विवरणों, जैसे अलग-अलग [kernel functions](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) जिनका उपयोग किया जा सकता है, और उनके पैरामीटरों के बारे में भी।

## असाइनमेंट

[एक नया SVR मॉडल](assignment.md)



## श्रेय


[^1]: इस अनुभाग का पाठ, कोड और आउटपुट इनके योगदान से तैयार किए गए [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: इस अनुभाग का पाठ, कोड और आउटपुट यहाँ से लिए गए [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->