# सपोर्ट व्हेक्टर रिग्रेसरसह टाइम सीरिजचा अंदाज

मागील धड्यात, टाइम सीरिजचे अंदाज बांधण्यासाठी ARIMA मॉडेल कसे वापरायचे हे तुम्ही शिकलात. आता तुम्ही सपोर्ट व्हेक्टर रिग्रेसर मॉडेल पाहणार आहात. हे सतत बदलणाऱ्या डेटाचा अंदाज बांधण्यासाठी वापरले जाणारे रिग्रेसर मॉडेल आहे.

## [पूर्व-व्याख्यान प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## परिचय

या धड्यात, तुम्ही मॉडेल तयार करण्याची एक विशिष्ट पद्धत जाणून घ्याल, ज्यामध्ये [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) रिग्रेशनसाठी वापरले जाते; त्याला **SVR: सपोर्ट व्हेक्टर रिग्रेसर**. 

### टाइम सीरिजच्या संदर्भात SVR [^1]

टाइम सीरिजचा अंदाज बांधताना SVR चे महत्त्व समजून घेण्यापूर्वी, तुम्हाला माहीत असायला हव्यात अशा काही महत्त्वाच्या संकल्पना येथे दिल्या आहेत:

- **रिग्रेशन:** दिलेल्या इनपुटच्या संचावरून सतत मूल्यांचा अंदाज बांधण्याची पर्यवेक्षित शिक्षणाची पद्धत. कमाल संख्येने डेटा पॉइंट्स बसतील अशी वक्ररेषा (किंवा रेषा) वैशिष्ट्य-अवकाशात बसवणे, ही यामागची कल्पना आहे. [येथे क्लिक करा](https://en.wikipedia.org/wiki/Regression_analysis) अधिक माहितीसाठी.
- **सपोर्ट व्हेक्टर मशीन (SVM):** वर्गीकरण, रिग्रेशन आणि आउटलायर शोधण्यासाठी वापरले जाणारे पर्यवेक्षित मशीन लर्निंग मॉडेल. हे मॉडेल वैशिष्ट्य-अवकाशातील हायपरप्लेन असते; वर्गीकरणात ते सीमारेषेचे काम करते, तर रिग्रेशनमध्ये सर्वोत्तम जुळणारी रेषा म्हणून काम करते. SVM मध्ये, डेटासेटला अधिक परिमाण असलेल्या अवकाशात रूपांतरित करण्यासाठी सामान्यतः कर्नल फंक्शन वापरले जाते, जेणेकरून डेटा सहजपणे वेगळा करता येईल. [येथे क्लिक करा](https://en.wikipedia.org/wiki/Support-vector_machine) SVM बद्दल अधिक माहितीसाठी.
- **सपोर्ट व्हेक्टर रिग्रेसर (SVR):** सर्वोत्तम जुळणारी रेषा शोधण्यासाठी वापरला जाणारा SVM चा एक प्रकार (जी SVM च्या बाबतीत हायपरप्लेन असते) आणि ज्यातून जास्तीत जास्त डेटा पॉइंट्स जातात.

### SVR का? [^1]

मागील धड्यात तुम्ही ARIMA बद्दल शिकलात. टाइम सीरिज डेटाचा अंदाज बांधण्यासाठी ही अतिशय यशस्वी सांख्यिकीय रेषीय पद्धत आहे. मात्र, अनेक प्रकरणांमध्ये टाइम सीरिज डेटामध्ये *अरेषीयता*, असते, जी रेषीय मॉडेल्सद्वारे दर्शवता येत नाही. अशा प्रकरणांमध्ये, रिग्रेशनच्या कामांसाठी डेटामधील अरेषीयतेचा विचार करण्याची SVM ची क्षमता SVR ला टाइम सीरिजचा अंदाज बांधण्यासाठी उपयुक्त ठरवते.

## सराव - SVR मॉडेल तयार करा

डेटा तयार करण्याच्या सुरुवातीच्या काही पायऱ्या मागील धड्यातील [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

या धड्यातील [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) फोल्डर उघडा आणि [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) फाइल शोधा.[^2]

1. नोटबुक चालवा आणि आवश्यक लायब्ररी इम्पोर्ट करा:  [^2]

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

2. यामधून डेटा लोड करा `/data/energy.csv` फाइलमधील डेटा Pandas dataframe मध्ये ठेवा आणि तो पाहा:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. जानेवारी 2012 ते डिसेंबर 2014 पर्यंतचा उपलब्ध सर्व ऊर्जा डेटा आलेखात दाखवा: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![संपूर्ण डेटा](../../../../translated_images/mr/full-data.a82ec9957e580e97.webp)

   आता, आपले SVR मॉडेल तयार करूया.

### प्रशिक्षण आणि चाचणी डेटासेट तयार करा

इनपुट विंडो तयार करण्यापूर्वी, तासवार रीडिंग्स वेळेनुसार विभागा. आधीच्या रीडिंग्सवर प्रशिक्षण द्या आणि नंतरच्या रीडिंग्सवर चाचणी घ्या. विभागणीपूर्वी रीडिंग्सची क्रमवारी यादृच्छिक केल्यास, अंदाज बांधण्याच्या वेळी भविष्यातील तारखांचा डेटा मॉडेल शिकू शकते. [^2]

1. प्रशिक्षणासाठी 1 नोव्हेंबर ते 29 डिसेंबर 2014 हा कालावधी वापरा. चाचणीसाठी शेवटचे 48 तास, म्हणजे 30 आणि 31 डिसेंबर, राखून ठेवा: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. फरकांचे दृश्यरूप दाखवा: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![प्रशिक्षण आणि चाचणी डेटा](../../../../translated_images/mr/train-test.ead0cecbfc341921.webp)



### प्रशिक्षणासाठी डेटा तयार करा

आता, डेटाचे फिल्टरिंग आणि स्केलिंग करून प्रशिक्षणासाठी डेटा तयार करा. आवश्यक तेवढेच कालखंड आणि स्तंभ समाविष्ट होतील अशा प्रकारे डेटासेट फिल्टर करा; तसेच डेटा 0 ते 1 या अंतराळात येईल याची खात्री करण्यासाठी त्याचे स्केलिंग करा.

1. मूळ डेटासेटमध्ये वर उल्लेख केलेलेच कालखंड आणि आवश्यक असलेला 'load' स्तंभ व तारीख यांचा समावेश ठेवा: [^2]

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
   
2. प्रशिक्षण डेटा या श्रेणीत येईल असा स्केल करा (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. आता, चाचणी डेटा स्केल करा: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### टाइम-स्टेप्ससह डेटा तयार करा [^1]

SVR साठी, इनपुट डेटाचे रूपांतर या स्वरूपात करा `[batch, timesteps]`. म्हणून, विद्यमान `train_data` आणि `test_data` यांची पुनर्रचना करा, जेणेकरून टाइम-स्टेप्स दर्शवणारा एक नवीन आयाम तयार होईल. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

या उदाहरणासाठी, आपण `timesteps = 5`घेतो. त्यामुळे, मॉडेलला दिलेले इनपुट म्हणजे पहिल्या 4 टाइम-स्टेप्सचा डेटा आणि आउटपुट म्हणजे 5व्या टाइम-स्टेपचा डेटा असेल.

```python
timesteps=5
```

नेस्टेड लिस्ट कॉम्प्रिहेन्शन वापरून प्रशिक्षण डेटाचे 2D टेन्सरमध्ये रूपांतर करणे:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

चाचणी डेटाचे 2D टेन्सरमध्ये रूपांतर करणे:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 प्रशिक्षण आणि चाचणी डेटामधून इनपुट आणि आउटपुट निवडणे:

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

### SVR लागू करा [^1]

आता, SVR लागू करण्याची वेळ आली आहे. या अंमलबजावणीबद्दल अधिक वाचण्यासाठी, तुम्ही [हे दस्तऐवजीकरण](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)पाहू शकता. अंमलबजावणीसाठी, आपण या पायऱ्या वापरतो:

  1. हे कॉल करून मॉडेल परिभाषित करा `SVR()` आणि मॉडेलचे हायपरपॅरामीटर्स द्या: kernel, gamma, c आणि epsilon
  2. हे कॉल करून प्रशिक्षण डेटासाठी मॉडेल तयार करा `fit()` फंक्शन
  3. हे फंक्शन कॉल करून अंदाज बांधा `predict()` फंक्शन

आता आपण SVR मॉडेल तयार करू. येथे आपण [RBF कर्नल](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)वापरतो आणि gamma, C व epsilon हे हायपरपॅरामीटर्स अनुक्रमे 0.5, 10 आणि 0.05 असे सेट करतो.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### प्रशिक्षण डेटावर मॉडेल फिट करा [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### मॉडेलचे अंदाज मिळवा [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` यामध्ये फिट केलेली मूल्ये आहेत: म्हणजे मॉडेलने ज्या विंडोंमधून शिकले, त्याच विंडोंसाठीचे अंदाज. `y_test_pred` यामध्ये एक तास पुढचे 44 स्वतंत्र अंदाज आहेत. प्रत्येक अंदाजासाठी आधीचे चार **निरीक्षित** लोड वापरले जातात; त्यामुळे हा एकच 44-तासांचा अंदाज नाही.

### तुमच्या मॉडेलचे मूल्यमापन करा [^1]

मूल्यमापनासाठी, प्रथम आपण डेटा मूळ स्केलवर परत आणू. त्यानंतर, कामगिरी तपासण्यासाठी मूळ आणि अंदाजित टाइम सीरिजचा आलेख काढू आणि MAPE निकालही छापू.

अंदाजित आणि मूळ आउटपुट स्केल करा:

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

#### प्रशिक्षण आणि चाचणी डेटावर मॉडेलची कामगिरी तपासा [^1]

आलेखाच्या x-अक्षावर दाखवण्यासाठी आपण डेटासेटमधून टाइमस्टॅम्प काढतो. लक्षात घ्या की, पहिल्या आउटपुटसाठी आपण पहिले ```timesteps-1``` मूल्ये इनपुट म्हणून वापरत आहोत, त्यामुळे आउटपुटचे टाइमस्टॅम्प त्यानंतर सुरू होतील.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

प्रशिक्षण डेटासाठीचे अंदाज आलेखात दाखवा:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![प्रशिक्षण डेटाचा अंदाज](../../../../translated_images/mr/train-data-predict.3c4ef4e78553104f.webp)

प्रशिक्षण डेटासाठी MAPE छापा

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

चाचणी डेटासाठीचे अंदाज आलेखात दाखवा

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![चाचणी डेटाचा अंदाज](../../../../translated_images/mr/test-data-predict.8afc47ee7e52874f.webp)

चाचणी डेटासाठी MAPE छापा

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

अगदी अलीकडील लोडचा अंदाज दिला, तरी तितकीच चांगली कामगिरी होईल का? प्रत्येक चाचणी विंडोसाठी, तिचा चौथा लोड वापरून पाचव्या लोडचा अंदाज घ्या. मूळ लोड युनिट्स वापरून, त्याच 44 चाचणी तासांसाठी या बेसलाइनचा MAPE आणि SVR चा MAPE यांची तुलना करा.

### संपूर्ण डेटासेटवरील मॉडेलची कामगिरी तपासा [^1]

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

![संपूर्ण डेटाचा अंदाज](../../../../translated_images/mr/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



संपूर्ण मालिकेचा आलेख पाहिल्यास, लोडमधील बदल मॉडेलच्या लक्षात न आलेले कालखंड ओळखता येतात. याच्या MAPE मध्ये प्रशिक्षण डेटाही समाविष्ट आहे, त्यामुळे नंतरच्या तासांचा अंदाज किती चांगला होता हे ठरवण्यासाठी स्वतंत्र चाचणी गुण वापरा.

---

## 🚀आव्हान

- वेगवेगळ्या सेटिंग्ज वापरून पाहण्यासाठी, प्रशिक्षण कालावधीचा शेवटचा भाग प्रमाणीकरणासाठी राखून ठेवा. आधीच्या भागावर मॉडेल फिट करा आणि gamma, C व epsilon निवडण्यासाठी प्रमाणीकरणाचे तास वापरा. सेटिंग्ज निवडल्यानंतर अंतिम तपासणीसाठी चाचणी कालावधी राखून ठेवा. [या हायपरपॅरामीटर्सबद्दल अधिक जाणून घ्या](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- मॉडेलसाठी वेगवेगळी कर्नल फंक्शन्स वापरून पाहा आणि डेटासेटवरील त्यांच्या कामगिरीचे विश्लेषण करा. उपयुक्त दस्तऐवज [येथे](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- यांची वेगवेगळी मूल्ये वापरून पाहा `timesteps` अंदाज बांधताना मॉडेलने मागे वळून किती वेळेपर्यंतचा डेटा पाहावा यासाठी.

## [व्याख्यानानंतरची प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## पुनरावलोकन आणि स्व-अभ्यास

या धड्यात टाइम सीरिजचा अंदाज बांधण्यासाठी SVR चा उपयोग समजावून सांगितला. SVR बद्दल अधिक वाचण्यासाठी, तुम्ही [हा ब्लॉग](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)वाचू शकता. हे [scikit-learn वरील दस्तऐवजीकरण](https://scikit-learn.org/stable/modules/svm.html) सर्वसाधारणपणे SVM बद्दल अधिक सविस्तर स्पष्टीकरण देते, [SVR बद्दल](https://scikit-learn.org/stable/modules/svm.html#regression) तसेच अंमलबजावणीच्या इतर तपशीलांबद्दल, जसे की विविध [कर्नल फंक्शन्स](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) आणि त्यांची वापरता येणारी पॅरामीटर्स.

## असाइनमेंट

[नवीन SVR मॉडेल](assignment.md)



## श्रेय


[^1]: या विभागातील मजकूर, कोड आणि आउटपुट यांचे योगदान [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: या विभागातील मजकूर, कोड आणि आउटपुट येथून घेतले आहेत: [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
हा दस्तऐवज AI भाषांतर सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) चा वापर करून अनुवादित केला आहे. जरी आम्ही अचूकतेसाठी प्रयत्न करतो, तरी कृपया लक्षात घ्या की स्वयंचलित भाषांतरांमध्ये त्रुटी किंवा अचूकतेची कमतरता असू शकते. मूळ दस्तऐवज त्याच्या मूळ भाषेत अधिकृत स्रोत मानला पाहिजे. महत्त्वाची माहिती असल्यास, व्यावसायिक मानवी भाषांतराची शिफारस केली जाते. या भाषांतराच्या वापरामुळे उद्भवणाऱ्या कोणत्याही गैरसमज किंवा चुकीच्या अर्थलावणीसाठी आम्ही जबाबदार नाही.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->