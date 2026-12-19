# التنبؤ بالسلاسل الزمنية باستخدام Support Vector Regressor

في الدرس السابق، تعلّمت كيفية استخدام نموذج ARIMA لإجراء تنبؤات بالسلاسل الزمنية. ستتعرّف الآن على نموذج Support Vector Regressor، وهو نموذج انحدار يُستخدم للتنبؤ ببيانات مستمرة.

## [اختبار ما قبل المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## مقدمة

في هذا الدرس، ستتعرّف على طريقة محددة لبناء النماذج باستخدام [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) للانحدار، أو **SVR: Support Vector Regressor**. 

### SVR في سياق السلاسل الزمنية [^1]

قبل فهم أهمية SVR في التنبؤ بالسلاسل الزمنية، إليك بعض المفاهيم المهمة التي تحتاج إلى معرفتها:

- **الانحدار:** أسلوب تعلّم خاضع للإشراف للتنبؤ بقيم مستمرة انطلاقًا من مجموعة مدخلات مُعطاة. تتمثل الفكرة في ملاءمة منحنى (أو خط) في فضاء السمات، بحيث يمر بأكبر عدد ممكن من نقاط البيانات. [انقر هنا](https://en.wikipedia.org/wiki/Regression_analysis) للمزيد من المعلومات.
- **آلة متجهات الدعم (SVM):** نوع من نماذج تعلّم الآلة الخاضعة للإشراف، يُستخدم للتصنيف والانحدار واكتشاف القيم الشاذة. يمثّل النموذج مستوىً فائقًا في فضاء السمات، يعمل حدًا فاصلًا في حالة التصنيف، وخطًا أفضل ملاءمة في حالة الانحدار. تُستخدم عادةً دالة Kernel في SVM لتحويل مجموعة البيانات إلى فضاء ذي أبعاد أكثر، بحيث يسهل فصلها. [انقر هنا](https://en.wikipedia.org/wiki/Support-vector_machine) للمزيد من المعلومات حول SVM.
- **Support Vector Regressor (SVR):** نوع من SVM يهدف إلى إيجاد خط أفضل ملاءمة (وهو في حالة SVM مستوى فائق) يمر بأكبر عدد ممكن من نقاط البيانات.

### لماذا SVR؟ [^1]

في الدرس السابق، تعلّمت عن ARIMA، وهي طريقة إحصائية خطية ناجحة جدًا للتنبؤ ببيانات السلاسل الزمنية. لكن بيانات السلاسل الزمنية في كثير من الحالات تتسم *باللاخطية*, التي لا يمكن تمثيلها بالنماذج الخطية. في مثل هذه الحالات، تجعل قدرة SVM على أخذ لاخطية البيانات في الحسبان عند تنفيذ مهام الانحدار من SVR طريقة ناجحة للتنبؤ بالسلاسل الزمنية.

## تمرين - بناء نموذج SVR

الخطوات الأولى لإعداد البيانات هي نفسها المتبعة في الدرس السابق حول [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

افتح [_/مجلد العمل_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) في هذا الدرس وابحث عن الملف [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. شغّل دفتر الملاحظات واستورد المكتبات اللازمة:  [^2]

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

2. حمّل البيانات من `/data/energy.csv` الملف إلى إطار بيانات Pandas وألقِ نظرة عليها:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. ارسم جميع بيانات الطاقة المتاحة من يناير 2012 إلى ديسمبر 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![البيانات الكاملة](../../../../translated_images/ar/full-data.a82ec9957e580e97.webp)

   والآن، لننشئ نموذج SVR.

### إنشاء مجموعتي التدريب والاختبار

قسّم القراءات الساعية حسب الوقت قبل إنشاء نوافذ الإدخال. درّب النموذج على القراءات الأقدم واختبره على القراءات الأحدث. قد يؤدي خلط القراءات قبل التقسيم إلى تعلّم النموذج من تواريخ كانت لا تزال في المستقبل وقت إجراء التنبؤ. [^2]

1. استخدم الفترة من 1 نوفمبر إلى 29 ديسمبر 2014 للتدريب. واحتفظ بالساعات الـ48 الأخيرة، أي 30 و31 ديسمبر، للاختبار: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. اعرض الفروقات بصريًا: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![بيانات التدريب والاختبار](../../../../translated_images/ar/train-test.ead0cecbfc341921.webp)



### إعداد البيانات للتدريب

تحتاج الآن إلى إعداد البيانات للتدريب من خلال تصفيتها وتحجيمها. صفِّ مجموعة البيانات لتتضمن الفترات الزمنية والأعمدة التي تحتاج إليها فقط، ثم حوّل مقياسها لضمان إسقاط البيانات ضمن المجال من 0 إلى 1.

1. صفِّ مجموعة البيانات الأصلية لتشمل الفترات الزمنية المذكورة أعلاه لكل مجموعة، والعمود المطلوب 'load' والتاريخ فقط: [^2]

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
   
2. حوّل مقياس بيانات التدريب لتقع ضمن النطاق (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. والآن، حوّل مقياس بيانات الاختبار: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### إنشاء بيانات ذات خطوات زمنية [^1]

في SVR، تحوّل بيانات الإدخال إلى الشكل `[batch, timesteps]`. لذا، أعد تشكيل `train_data` و `test_data` الموجودتين بحيث يُضاف بُعد جديد يشير إلى الخطوات الزمنية. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

في هذا المثال، نأخذ `timesteps = 5`. وبذلك تكون مدخلات النموذج هي البيانات الخاصة بالخطوات الزمنية الأربع الأولى، ويكون الناتج بيانات الخطوة الزمنية الخامسة.

```python
timesteps=5
```

تحويل بيانات التدريب إلى موتر ثنائي الأبعاد باستخدام فهم القوائم المتداخل:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

تحويل بيانات الاختبار إلى موتر ثنائي الأبعاد:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 اختيار المدخلات والنواتج من بيانات التدريب والاختبار:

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

### تنفيذ SVR [^1]

حان الوقت الآن لتنفيذ SVR. للاطلاع على مزيد من المعلومات حول هذا التنفيذ، يمكنك الرجوع إلى [هذه الوثائق](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). نتبع الخطوات التالية في تنفيذنا:

  1. عرّف النموذج باستدعاء `SVR()` وتمرير المعلمات الفائقة للنموذج: kernel وgamma وc وepsilon
  2. جهّز النموذج لبيانات التدريب باستدعاء `fit()` الدالة
  3. أجرِ التنبؤات باستدعاء `predict()` الدالة

والآن ننشئ نموذج SVR. نستخدم هنا [نواة RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)ونضبط المعلمات الفائقة gamma وC وepsilon على الترتيب على 0.5 و10 و0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### ملاءمة النموذج على بيانات التدريب [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### إجراء تنبؤات النموذج [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` تحتوي على القيم الملائمة: تنبؤات للنوافذ نفسها التي تعلّم منها النموذج. `y_test_pred` تحتوي على 44 تنبؤًا منفصلًا، يتنبأ كل منها بساعة واحدة إلى الأمام. ويستخدم كل تنبؤ الأحمال الأربعة **المرصودة** السابقة، لذا فهذا ليس تنبؤًا واحدًا يمتد 44 ساعة.

### تقييم النموذج [^1]

للتقييم، سنعيد أولًا البيانات إلى مقياسها الأصلي. ثم نرسم السلسلتين الزمنيتين الأصلية والمتوقعة للتحقق من الأداء، ونطبع أيضًا نتيجة MAPE.

أعِد تحجيم الناتج المتوقع والأصلي:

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

#### التحقق من أداء النموذج على بيانات التدريب والاختبار [^1]

نستخرج الطوابع الزمنية من مجموعة البيانات لعرضها على المحور السيني للرسم. لاحظ أننا نستخدم القيم الأولى ```timesteps-1``` بوصفها مدخلات للناتج الأول، لذا ستبدأ الطوابع الزمنية للناتج بعد ذلك.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

ارسم التنبؤات لبيانات التدريب:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![التنبؤ ببيانات التدريب](../../../../translated_images/ar/train-data-predict.3c4ef4e78553104f.webp)

اطبع MAPE لبيانات التدريب

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

ارسم التنبؤات لبيانات الاختبار

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![التنبؤ ببيانات الاختبار](../../../../translated_images/ar/test-data-predict.8afc47ee7e52874f.webp)

اطبع MAPE لبيانات الاختبار

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

هل سيحقق التنبؤ بأحدث قيمة للحمل ببساطة أداءً مماثلًا؟ استخدم الحمل الرابع من كل نافذة اختبار للتنبؤ بالخامس. قارن MAPE لهذا الخط الأساسي مع MAPE الخاص بـSVR للساعات الـ44 نفسها في مجموعة الاختبار، باستخدام وحدات الحمل الأصلية.

### التحقق من أداء النموذج على مجموعة البيانات الكاملة [^1]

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

![التنبؤ بالبيانات الكاملة](../../../../translated_images/ar/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



يساعدك الرسم البياني للسلسلة كاملةً على ملاحظة الفترات التي لا يلتقط فيها النموذج تغيرات الحمل. يتضمن MAPE الخاص به بيانات التدريب، لذا استخدم نتيجة الاختبار المنفصلة لتقييم مدى جودة تنبؤ النموذج بالساعات اللاحقة.

---

## 🚀تحدٍّ

- لتجربة إعدادات مختلفة، خصّص الجزء الأخير من فترة التدريب للتحقق من الصحة. درّب النموذج على الجزء الأقدم واستخدم ساعات التحقق لاختيار gamma وC وepsilon. احتفظ بفترة الاختبار للتحقق النهائي بعد اختيار الإعدادات. [تعرّف على المزيد حول هذه المعلمات الفائقة](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- جرّب استخدام دوال kernel مختلفة للنموذج وحلّل أداءها على مجموعة البيانات. ستجد وثيقة مفيدة [هنا](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- جرّب استخدام قيم مختلفة لـ `timesteps` لتحديد عدد الخطوات السابقة التي يعود إليها النموذج عند التنبؤ.

## [اختبار ما بعد المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## مراجعة ودراسة ذاتية

يهدف هذا الدرس إلى التعريف بتطبيق SVR في التنبؤ بالسلاسل الزمنية. للاطلاع على مزيد من المعلومات حول SVR، يمكنك الرجوع إلى [هذه المدونة](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). وتقدم هذه [الوثائق حول scikit-learn](https://scikit-learn.org/stable/modules/svm.html) شرحًا أشمل عن SVM عمومًا، [وSVR](https://scikit-learn.org/stable/modules/svm.html#regression) بالإضافة إلى تفاصيل تنفيذ أخرى، مثل دوال [kernel](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) المختلفة التي يمكن استخدامها ومعلماتها.

## واجب

[نموذج SVR جديد](assignment.md)



## شكر وتقدير


[^1]: ساهم في نص هذا القسم ورمزه ومخرجاته [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: نُقل نص هذا القسم ورمزه ومخرجاته من [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->