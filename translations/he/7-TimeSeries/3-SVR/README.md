# חיזוי סדרות עתיות באמצעות Support Vector Regressor

בשיעור הקודם למדתם כיצד להשתמש במודל ARIMA כדי לחזות סדרות עתיות. כעת תכירו את מודל Support Vector Regressor, מודל רגרסיה המשמש לחיזוי נתונים רציפים.

## [בוחן לפני השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## מבוא

בשיעור הזה תכירו דרך מסוימת לבנות מודלים באמצעות [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) לרגרסיה, או **SVR: Support Vector Regressor**. 

### SVR בהקשר של סדרות עתיות [^1]

לפני שתבינו את חשיבותו של SVR בחיזוי סדרות עתיות, הנה כמה מושגים חשובים שעליכם להכיר:

- **רגרסיה:** שיטת למידה מונחית לחיזוי ערכים רציפים מתוך קבוצת קלטים נתונה. הרעיון הוא להתאים עקומה (או קו) במרחב התכונות, כך שיעבור דרך מספר מרבי של נקודות נתונים. [לחצו כאן](https://en.wikipedia.org/wiki/Regression_analysis) למידע נוסף.
- **מכונת וקטורים תומכים (SVM):** סוג של מודל למידת מכונה מונחית המשמש לסיווג, לרגרסיה ולאיתור חריגים. המודל הוא היפר־מישור במרחב התכונות, המשמש גבול במקרה של סיווג וקו ההתאמה הטובה ביותר במקרה של רגרסיה. ב-SVM משתמשים בדרך כלל בפונקציית Kernel כדי להמיר את מערך הנתונים למרחב בעל מספר ממדים גדול יותר, כך שניתן יהיה להפריד בין הנתונים בקלות. [לחצו כאן](https://en.wikipedia.org/wiki/Support-vector_machine) למידע נוסף על SVM.
- **רגרסור של וקטורים תומכים (SVR):** סוג של SVM שמטרתו למצוא את קו ההתאמה הטובה ביותר (שהוא היפר־מישור במקרה של SVM) ועובר דרך מספר מרבי של נקודות נתונים.

### למה SVR? [^1]

בשיעור הקודם למדתם על ARIMA, שיטה ליניארית סטטיסטית מוצלחת מאוד לחיזוי נתוני סדרות עתיות. עם זאת, במקרים רבים נתוני סדרות עתיות כוללים *אי־ליניאריות*, שמודלים ליניאריים אינם יכולים לייצג. במקרים כאלה, היכולת של SVM להתחשב באי־ליניאריות בנתונים במשימות רגרסיה הופכת את SVR למוצלח בחיזוי סדרות עתיות.

## תרגיל — בניית מודל SVR

השלבים הראשונים בהכנת הנתונים זהים לאלה שבשיעור הקודם על [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

פתחו את [_/העבודה_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) תיקייה בשיעור הזה ואתרו את הקובץ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. הריצו את המחברת וייבאו את הספריות הדרושות:  [^2]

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

2. טענו את הנתונים מתוך הקובץ `/data/energy.csv` אל תוך מסגרת נתונים של Pandas ועיינו בהם:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. שרטטו את כל נתוני האנרגיה הזמינים מינואר 2012 עד דצמבר 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![נתונים מלאים](../../../../translated_images/he/full-data.a82ec9957e580e97.webp)

   כעת נבנה את מודל ה-SVR שלנו.

### יצירת מערכי אימון ובדיקה

פצלו את הקריאות לפי שעה על בסיס זמן לפני יצירת חלונות הקלט. אמנו על הקריאות המוקדמות יותר ובדקו על המאוחרות יותר. ערבוב הקריאות לפני הפיצול עלול לאפשר למודל ללמוד מתאריכים שעדיין היו בעתיד בזמן שבו התחזית הייתה נוצרת. [^2]

1. השתמשו בנתונים מ-1 בנובמבר עד 29 בדצמבר 2014 לאימון. השאירו את 48 השעות האחרונות, 30 ו-31 בדצמבר, לבדיקה: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. המחישו את ההבדלים: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![נתוני אימון ובדיקה](../../../../translated_images/he/train-test.ead0cecbfc341921.webp)



### הכנת הנתונים לאימון

כעת עליכם להכין את הנתונים לאימון באמצעות סינון ושינוי קנה המידה שלהם. סננו את מערך הנתונים כך שיכלול רק את פרקי הזמן והעמודות הנדרשים, ושנו את קנה המידה כדי לוודא שהנתונים ימופו לטווח 0–1.

1. סננו את מערך הנתונים המקורי כך שיכלול רק את פרקי הזמן שצוינו לעיל עבור כל קבוצה, ורק את העמודה הנדרשת 'load' ואת התאריך: [^2]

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
   
2. שנו את קנה המידה של נתוני האימון כך שיהיו בטווח (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. כעת שנו את קנה המידה של נתוני הבדיקה: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### יצירת נתונים עם צעדי זמן [^1]

עבור SVR, משנים את צורת נתוני הקלט ל `[batch, timesteps]`כך. לכן, משנים את הצורה של הנתונים הקיימים `train_data` ו- `test_data` כך שייווצר ממד חדש המתייחס לצעדי הזמן. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

בדוגמה הזו נשתמש ב `timesteps = 5`כך. לכן, הקלטים למודל הם הנתונים מארבעת צעדי הזמן הראשונים, והפלט יהיה הנתון של צעד הזמן החמישי.

```python
timesteps=5
```

המרת נתוני האימון לטנזור דו־ממדי באמצעות הבנת רשימות מקוננת:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

המרת נתוני הבדיקה לטנזור דו־ממדי:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 בחירת הקלטים והפלטים מתוך נתוני האימון והבדיקה:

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

### מימוש SVR [^1]

כעת הגיע הזמן לממש SVR. למידע נוסף על המימוש הזה, אפשר לעיין ב [תיעוד הזה](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). במימוש שלנו נבצע את השלבים הבאים:

  1. הגדירו את המודל באמצעות קריאה ל- `SVR()` והעבירו את היפר־פרמטרי המודל: kernel, gamma, c ו-epsilon
  2. הכינו את המודל לנתוני האימון באמצעות קריאה לפונקציה `fit()` זו
  3. בצעו תחזיות באמצעות קריאה לפונקציה `predict()` זו

כעת ניצור מודל SVR. כאן נשתמש ב- [גרעין RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)ונגדיר את ההיפר־פרמטרים gamma, C ו-epsilon לערכים 0.5, 10 ו-0.05, בהתאמה.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### התאמת המודל לנתוני האימון [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### הפקת תחזיות של המודל [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` מכיל ערכים מותאמים: תחזיות עבור אותם חלונות שהמודל למד מהם. `y_test_pred` מכיל 44 תחזיות נפרדות, כל אחת שעה אחת קדימה. בכל תחזית נעשה שימוש בארבעת ערכי ה- **עומס שנצפו** הקודמים, ולכן אין מדובר בתחזית יחידה ל-44 שעות.

### הערכת המודל [^1]

לצורך ההערכה, תחילה נחזיר את הנתונים לסולם המקורי שלהם. לאחר מכן, כדי לבדוק את הביצועים, נשרטט את סדרות הזמן המקוריות והחזויות, וגם נדפיס את תוצאת MAPE.

החזירו את התחזיות ואת הפלט המקורי לסולם המקורי:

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

#### בדיקת ביצועי המודל על נתוני האימון והבדיקה [^1]

נחלץ את חותמות הזמן ממערך הנתונים כדי להציג אותן בציר ה-x של התרשים. שימו לב שאנו משתמשים בערכים הראשונים ```timesteps-1``` כקלט עבור הפלט הראשון, ולכן חותמות הזמן של הפלט יתחילו אחריהם.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

שרטטו את התחזיות עבור נתוני האימון:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![תחזית על נתוני האימון](../../../../translated_images/he/train-data-predict.3c4ef4e78553104f.webp)

הדפיסו את MAPE עבור נתוני האימון

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

שרטטו את התחזיות עבור נתוני הבדיקה

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![תחזית על נתוני הבדיקה](../../../../translated_images/he/test-data-predict.8afc47ee7e52874f.webp)

הדפיסו את MAPE עבור נתוני הבדיקה

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

האם חיזוי העומס האחרון שנמדד היה מצליח באותה מידה? עבור כל חלון בדיקה, השתמשו בערך העומס הרביעי כדי לחזות את החמישי. השוו את MAPE של קו הבסיס הזה ל-MAPE של SVR באותן 44 שעות בדיקה, ביחידות העומס המקוריות.

### בדיקת ביצועי המודל על מערך הנתונים המלא [^1]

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

![תחזית על נתונים מלאים](../../../../translated_images/he/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



התרשים של הסדרה המלאה עוזר לזהות תקופות שבהן המודל אינו מצליח לעקוב אחר שינויים בעומס. ה-MAPE שלו כולל גם נתוני אימון, ולכן יש להשתמש בציון הבדיקה הנפרד כדי להעריך עד כמה המודל חזה את השעות המאוחרות יותר.

---

## 🚀אתגר

- כדי לנסות הגדרות שונות, שמרו את החלק האחרון של תקופת האימון לאימות. אמנו על החלק המוקדם יותר והשתמשו בשעות האימות כדי לבחור את gamma, C ו-epsilon. השאירו את תקופת הבדיקה לבדיקה סופית לאחר בחירת ההגדרות. [מידע נוסף על ההיפר־פרמטרים האלה](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- נסו להשתמש בפונקציות kernel שונות עבור המודל ונתחו את הביצועים שלהן על מערך הנתונים. אפשר למצוא מסמך מועיל [כאן](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- נסו להשתמש בערכים שונים של `timesteps` כדי שהמודל יקבע כמה צעדים אחורה להביט לצורך חיזוי.

## [בוחן לאחר השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## חזרה ולימוד עצמי

מטרת השיעור הייתה להציג את השימוש ב-SVR לחיזוי סדרות עתיות. למידע נוסף על SVR, אפשר לעיין ב [בלוג הזה](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). ה [תיעוד של scikit-learn](https://scikit-learn.org/stable/modules/svm.html) מספק הסבר מקיף יותר על SVM באופן כללי, על [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) וכן על פרטי מימוש נוספים, כגון פונקציות ה- [kernel](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) השונות שבהן ניתן להשתמש והפרמטרים שלהן.

## מטלה

[מודל SVR חדש](assignment.md)



## קרדיטים


[^1]: הטקסט, הקוד והפלט שבמקטע הזה נתרמו על ידי [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: הטקסט, הקוד והפלט שבמקטע הזה נלקחו מתוך [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->