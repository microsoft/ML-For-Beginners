# सपोर्ट भेक्टर रिग्रेसरद्वारा समय शृङ्खला पूर्वानुमान

अघिल्लो पाठमा, तपाईंले समय शृङ्खलाका भविष्यवाणीहरू गर्न ARIMA मोडेल कसरी प्रयोग गर्ने भनेर सिक्नुभयो। अब तपाईंले निरन्तर डेटाको पूर्वानुमान गर्न प्रयोग हुने रिग्रेसर मोडेल, सपोर्ट भेक्टर रिग्रेसर मोडेलबारे सिक्नुहुनेछ।

## [पूर्वपाठ प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## परिचय

यस पाठमा, तपाईंले मोडेलहरू बनाउने एउटा विशेष तरिका पत्ता लगाउनुहुनेछ [**SVM**: **स**मर्थन **भे**क्टर **मे**सिन](https://en.wikipedia.org/wiki/Support-vector_machine) रिग्रेसनका लागि, वा **SVR: सपोर्ट भेक्टर रिग्रेसर**. 

### समय शृङ्खलाको सन्दर्भमा SVR [^1]

समय शृङ्खलाको पूर्वानुमानमा SVR को महत्त्व बुझ्नुअघि, तपाईंले जान्नुपर्ने केही महत्त्वपूर्ण अवधारणाहरू यहाँ छन्:

- **रिग्रेसन:** दिइएको इनपुटहरूको समुच्चयबाट निरन्तर मानहरूको पूर्वानुमान गर्ने सुपरभाइज्ड लर्निङ प्रविधि। यसको उद्देश्य एउटा वक्रलाई मिलाउनु हो (वा रेखा) विशेषता स्पेसमा, जसले अधिकतम सङ्ख्यामा डेटा बिन्दुहरू समेट्छ। [थप जानकारीका लागि यहाँ क्लिक गर्नुहोस्](https://en.wikipedia.org/wiki/Regression_analysis) ।
- **सपोर्ट भेक्टर मेसिन (SVM):** वर्गीकरण, रिग्रेसन र आउटलायर पत्ता लगाउन प्रयोग हुने सुपरभाइज्ड मेसिन लर्निङ मोडेलको एक प्रकार। यो मोडेल विशेषता स्पेसमा रहेको हाइपरप्लेन हो, जसले वर्गीकरणमा सीमा र रिग्रेसनमा सबैभन्दा उपयुक्त रेखाको रूपमा काम गर्छ। SVM मा, डेटासेटलाई बढी आयाम भएको स्पेसमा रूपान्तरण गर्न सामान्यतया कर्नेल प्रकार्य प्रयोग गरिन्छ, ताकि तिनलाई सजिलै छुट्याउन सकियोस्। [यहाँ क्लिक गर्नुहोस्](https://en.wikipedia.org/wiki/Support-vector_machine) SVM बारे थप जानकारीका लागि।
- **सपोर्ट भेक्टर रिग्रेसर (SVR):** सबैभन्दा उपयुक्त रेखा पत्ता लगाउने SVM को एक प्रकार (जुन SVM मा हाइपरप्लेन हुन्छ) र जसले अधिकतम सङ्ख्यामा डेटा बिन्दुहरू समेट्छ।

### SVR किन? [^1]

अघिल्लो पाठमा तपाईंले ARIMA बारे सिक्नुभयो, जुन समय शृङ्खला डेटाको पूर्वानुमान गर्न अत्यन्त सफल सांख्यिकीय रैखिक विधि हो। तथापि, धेरै अवस्थामा समय शृङ्खला डेटामा *अरैखिकता*, हुन्छ, जसलाई रैखिक मोडेलहरूले नक्साङ्कन गर्न सक्दैनन्। यस्तो अवस्थामा, रिग्रेसन कार्यका लागि डेटाको अरैखिकतालाई विचार गर्ने SVM को क्षमताले समय शृङ्खला पूर्वानुमानमा SVR लाई सफल बनाउँछ।

## अभ्यास - SVR मोडेल बनाउनुहोस्

डेटा तयार पार्ने सुरुका केही चरणहरू अघिल्लो पाठमा जस्तै छन् [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

यो पाठको [_/कार्य_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) फोल्डर खोल्नुहोस् र [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) फाइल फेला पार्नुहोस्।[^2]

1. नोटबुक चलाउनुहोस् र आवश्यक लाइब्रेरीहरू इम्पोर्ट गर्नुहोस्:  [^2]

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

2. बाट डेटा लोड गर्नुहोस् `/data/energy.csv` फाइललाई Pandas डेटाफ्रेममा राख्नुहोस् र हेर्नुहोस्:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. जनवरी २०१२ देखि डिसेम्बर २०१४ सम्मका सबै उपलब्ध ऊर्जा डेटाको प्लट बनाउनुहोस्: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![सम्पूर्ण डेटा](../../../../translated_images/ne/full-data.a82ec9957e580e97.webp)

   अब, हाम्रो SVR मोडेल बनाऔँ।

### प्रशिक्षण र परीक्षण डेटासेटहरू बनाउनुहोस्

इनपुट विन्डोहरू बनाउनु अघि समयका आधारमा प्रतिघण्टाका रिडिङहरू विभाजन गर्नुहोस्। अघिल्ला रिडिङहरूमा प्रशिक्षण गर्नुहोस् र पछिल्ला रिडिङहरूमा परीक्षण गर्नुहोस्। विभाजन गर्नुअघि रिडिङहरूलाई सटफट गर्दा पूर्वानुमान गरिएको समयमा भविष्यमा पर्ने मितिहरूबाट मोडेलले सिक्न सक्छ। [^2]

1. प्रशिक्षणका लागि नोभेम्बर १ देखि डिसेम्बर २९, २०१४ सम्मको डेटा प्रयोग गर्नुहोस्। परीक्षणका लागि अन्तिम ४८ घण्टा, डिसेम्बर ३० र ३१, राख्नुहोस्: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. भिन्नताहरूको दृश्यावलोकन गर्नुहोस्: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![प्रशिक्षण र परीक्षण डेटा](../../../../translated_images/ne/train-test.ead0cecbfc341921.webp)



### प्रशिक्षणका लागि डेटा तयार पार्नुहोस्

अब, तपाईंले आफ्नो डेटामा फिल्टरिङ र स्केलिङ गरेर प्रशिक्षणका लागि डेटा तयार पार्नुपर्छ। आवश्यक समयावधि र स्तम्भहरू मात्र समावेश हुने गरी डेटासेट फिल्टर गर्नुहोस्, र डेटा ०,१ को अन्तरालमा पर्ने गरी स्केल गर्नुहोस्।

1. मूल डेटासेटमा माथि उल्लेख गरिएका समयावधि र प्रत्येक सेटका लागि आवश्यक 'load' स्तम्भ तथा मिति मात्र समावेश हुने गरी फिल्टर गर्नुहोस्: [^2]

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
   
2. प्रशिक्षण डेटालाई यो दायरामा हुने गरी स्केल गर्नुहोस् (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. अब, परीक्षण डेटालाई स्केल गर्नुहोस्: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### समय-चरणसहित डेटा बनाउनुहोस् [^1]

SVR का लागि, इनपुट डेटालाई यस्तो स्वरूपमा रूपान्तरण गर्नुहोस् `[batch, timesteps]`। त्यसैले, अवस्थितलाई पुनःआकार दिनुहोस् `train_data` र `test_data` ताकि समय-चरणहरू जनाउने नयाँ आयाम होस्। 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

यस उदाहरणका लागि, हामी लिन्छौँ `timesteps = 5`। त्यसैले, मोडेलका इनपुटहरू पहिलो ४ समय-चरणको डेटा हुन्, र आउटपुट पाँचौँ समय-चरणको डेटा हुनेछ।

```python
timesteps=5
```

नेस्टेड लिस्ट कम्प्रिहेन्सन प्रयोग गरी प्रशिक्षण डेटालाई 2D टेन्सरमा रूपान्तरण गर्दै:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

परीक्षण डेटालाई 2D टेन्सरमा रूपान्तरण गर्दै:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 प्रशिक्षण र परीक्षण डेटाबाट इनपुट र आउटपुट छनोट गर्दै:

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

### SVR कार्यान्वयन गर्नुहोस् [^1]

अब, SVR कार्यान्वयन गर्ने समय भयो। यस कार्यान्वयनबारे थप पढ्न, तपाईंले सन्दर्भ लिन सक्नुहुन्छ [यो दस्तावेज](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)बाट। हाम्रो कार्यान्वयनका लागि, हामी यी चरणहरू पछ्याउँछौँ:

  1. कल गरेर मोडेल परिभाषित गर्नुहोस् `SVR()` र मोडेलका हाइपरप्यारामिटरहरू पास गर्नुहोस्: कर्नेल, गामा, c र एप्सिलन
  2. कल गरेर प्रशिक्षण डेटाका लागि मोडेल तयार पार्नुहोस् `fit()` प्रकार्य
  3. कल गरेर भविष्यवाणीहरू गर्नुहोस् `predict()` प्रकार्य

अब हामी SVR मोडेल बनाउँछौँ। यहाँ हामी प्रयोग गर्छौँ [RBF कर्नेल](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), र क्रमशः गामा, C र एप्सिलन हाइपरप्यारामिटरहरू ०.५, १० र ०.०५ राख्छौँ।

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### प्रशिक्षण डेटामा मोडेल फिट गर्नुहोस् [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### मोडेलका भविष्यवाणीहरू गर्नुहोस् [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` मा फिट गरिएका मानहरू छन्: मोडेलले सिकेका उही विन्डोहरूका भविष्यवाणीहरू। `y_test_pred` मा ४४ वटा अलग-अलग एक-घण्टा-अघिका पूर्वानुमानहरू छन्। प्रत्येकले अघिल्ला चारवटा **अवलोकित** लोडहरू प्रयोग गर्छ, त्यसैले यो एउटै ४४-घण्टे पूर्वानुमान होइन।

### आफ्नो मोडेलको मूल्याङ्कन गर्नुहोस् [^1]

मूल्याङ्कनका लागि, पहिले डेटालाई यसको मूल स्केलमा फर्काउँछौँ। त्यसपछि, कार्यसम्पादन जाँच्न मूल र पूर्वानुमान गरिएका समय शृङ्खलाको प्लट बनाउँछौँ र MAPE नतिजा पनि प्रिन्ट गर्छौँ।

पूर्वानुमान गरिएको र मूल आउटपुटलाई स्केलमा फर्काउनुहोस्:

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

#### प्रशिक्षण र परीक्षण डेटामा मोडेलको कार्यसम्पादन जाँच्नुहोस् [^1]

प्लटको x-अक्षमा देखाउन डेटासेटबाट टाइमस्ट्याम्पहरू निकाल्छौँ। ध्यान दिनुहोस्, पहिलो आउटपुटका इनपुटका रूपमा हामी पहिलो ```timesteps-1``` मानहरू प्रयोग गर्छौँ, त्यसैले आउटपुटका टाइमस्ट्याम्पहरू त्यसपछि सुरु हुनेछन्।

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

प्रशिक्षण डेटाका लागि भविष्यवाणीहरूको प्लट बनाउनुहोस्:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![प्रशिक्षण डेटा भविष्यवाणी](../../../../translated_images/ne/train-data-predict.3c4ef4e78553104f.webp)

प्रशिक्षण डेटाका लागि MAPE प्रिन्ट गर्नुहोस्

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

परीक्षण डेटाका लागि भविष्यवाणीहरूको प्लट बनाउनुहोस्

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![परीक्षण डेटा भविष्यवाणी](../../../../translated_images/ne/test-data-predict.8afc47ee7e52874f.webp)

परीक्षण डेटाका लागि MAPE प्रिन्ट गर्नुहोस्

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

के सबैभन्दा पछिल्लो लोडको मात्र भविष्यवाणी गर्दा पनि उस्तै नतिजा आउँथ्यो? प्रत्येक परीक्षण विन्डोका लागि, चौथो लोड प्रयोग गरेर पाँचौँको भविष्यवाणी गर्नुहोस्। मूल लोड एकाइहरू प्रयोग गरी एउटै ४४ परीक्षण घण्टामा यस आधाररेखाको MAPE लाई SVR को MAPE सँग तुलना गर्नुहोस्।

### सम्पूर्ण डेटासेटमा मोडेलको कार्यसम्पादन जाँच्नुहोस् [^1]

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

![सम्पूर्ण डेटा भविष्यवाणी](../../../../translated_images/ne/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



सम्पूर्ण शृङ्खलाको प्लटले लोडमा भएका परिवर्तनहरू मोडेलले छुटाएका अवधिहरू पहिचान गर्न मद्दत गर्छ। यसको MAPE मा प्रशिक्षण डेटा पनि समावेश हुन्छ, त्यसैले पछिल्ला घण्टाहरूको पूर्वानुमान मोडेलले कति राम्रो गर्‍यो भनेर छुट्टै परीक्षण स्कोरबाट मूल्याङ्कन गर्नुहोस्।

---

## 🚀 चुनौती

- फरक सेटिङहरू प्रयोग गर्न, प्रशिक्षण अवधिको अन्तिम भागलाई प्रमाणीकरणका लागि छुट्याउनुहोस्। अघिल्लो भागमा फिट गर्नुहोस् र गामा, C र एप्सिलन छनोट गर्न प्रमाणीकरण घण्टाहरू प्रयोग गर्नुहोस्। सेटिङहरू छनोट गरेपछि अन्तिम जाँचका लागि परीक्षण अवधि छुट्टै राख्नुहोस्। [यी हाइपरप्यारामिटरहरूबारे थप जान्नुहोस्](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- मोडेलका लागि फरक कर्नेल प्रकार्यहरू प्रयोग गरेर डेटासेटमा तिनको कार्यसम्पादन विश्लेषण गर्नुहोस्। उपयोगी दस्तावेज यहाँ पाउन सकिन्छ [यहाँ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- फरक मानहरू प्रयोग गरेर हेर्नुहोस् `timesteps` भविष्यवाणी गर्न मोडेलले कति पछाडिको डेटा हेर्ने भन्नेका लागि।

## [पाठपछिको प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## पुनरावलोकन र स्वअध्ययन

यो पाठ समय शृङ्खला पूर्वानुमानका लागि SVR को प्रयोगबारे परिचय दिन तयार गरिएको थियो। SVR बारे थप पढ्न, तपाईंले सन्दर्भ लिन सक्नुहुन्छ [यो ब्लग](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)। यो [scikit-learn सम्बन्धी दस्तावेज](https://scikit-learn.org/stable/modules/svm.html) ले सामान्यतया SVM बारे थप विस्तृत व्याख्या दिन्छ, [SVR हरू](https://scikit-learn.org/stable/modules/svm.html#regression) र कार्यान्वयनका अन्य विवरणहरू, जस्तै विभिन्न [कर्नेल प्रकार्यहरू](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) र तिनका प्यारामिटरहरू पनि।

## कार्य

[एउटा नयाँ SVR मोडेल](assignment.md)



## श्रेय


[^1]: यस खण्डको पाठ, कोड र आउटपुट योगदान गरेका हुन् [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: यस खण्डको पाठ, कोड र आउटपुट लिइएका हुन् [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
यो दस्तावेज़ AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) प्रयोग गरेर अनुवाद गरिएको हो। हामी सही हुन प्रयास गर्छौं, तर कृपया जानकार हुनुस् कि स्वचालित अनुवादमा त्रुटिहरू वा अशुद्धताहरू हुन सक्छन्। मूल दस्तावेज़ यसको मूल भाषामा आधिकारिक स्रोत मानिनुपर्छ। महत्वपूर्ण जानकारीका लागि व्यावसायिक मानव अनुवाद सिफारिस गरिन्छ। यस अनुवादको प्रयोगबाट उत्पन्न कुनै पनि गलत बुझाइ वा त्रुटिको लागि हामी जिम्मेवार छैनौं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->