# מסווגי מטבחים 2

בשיעור הסיווג השני הזה תכירו דרכים נוספות לסיווג נתונים מספריים. כמו כן, תלמדו על ההשלכות של בחירה במסווג אחד על פני אחר.

## [בוחן לפני השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### דרישות מוקדמות

אנו מניחים שהשלמתם את השיעורים הקודמים ושיש לכם מערך נתונים נקי בתיקייה `data` שלכם בשם _נקי_cuisines.csv_ בשורש התיקייה הזו, הכוללת 4 שיעורים.

### הכנה

טענו את הקובץ _notebook.ipynb_ שלכם עם מערך הנתונים הנקי, וחילקנו אותו למסגרות נתונים X ו-y, המוכנות לתהליך בניית המודל.

## מפת סיווג

בשיעור הקודם למדתם על האפשרויות השונות לסיווג נתונים באמצעות דף העזר של Microsoft. ל-Scikit-learn יש דף עזר דומה, אך מפורט יותר, שיכול לעזור לצמצם עוד יותר את אפשרויות האומדנים שלכם (מונח נוסף למסווגים):

![מפת ML של Scikit-learn](../../../../translated_images/he/map.e963a6a51349425a.webp)
> טיפ: [בקרו במפה הזו באופן מקוון](https://scikit-learn.org/stable/tutorial/machine_learning_map/) ולחצו לאורך המסלול כדי לקרוא את התיעוד.

### התוכנית

המפה הזו מועילה מאוד כשיש לכם הבנה ברורה של הנתונים, שכן תוכלו 'ללכת' לאורך המסלולים שלה כדי להגיע להחלטה:

- יש לנו >50 דגימות
- אנחנו רוצים לחזות קטגוריה
- יש לנו נתונים מתויגים
- יש לנו פחות מ-100K דגימות
- ✨ נוכל לבחור ב-Linear SVC
- אם זה לא יעבוד, מכיוון שיש לנו נתונים מספריים
    - נוכל לנסות מסווג ✨ KNeighbors 
      - אם זה לא יעבוד, נסו את ✨ SVC ואת ✨ מסווגי Ensemble

זהו מסלול מועיל מאוד שאפשר לעקוב אחריו.

## תרגיל — פיצול הנתונים

בהתאם למסלול הזה, כדאי להתחיל בייבוא של כמה ספריות לשימוש.

1. ייבאו את הספריות הנדרשות:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. פצלו את נתוני האימון והבדיקה שלכם:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

השאירו את קבוצת הבדיקה ללא דגימה מחדש, כך שתכלול רק מתכונים מקוריים עם התפלגות המחלקות הטבעית שלהם. יש להריץ את SMOTE לאחר הפיצול, על נתוני האימון בלבד, כדי למנוע דליפת מידע להערכה. התוצאות שלהלן הן דוגמאות; הציונים עשויים להשתנות בהתאם לגרסאות הספריות ולמידת האקראיות של המסווג.

## מסווג Linear SVC

אשכול Support-Vector (SVC) הוא חלק ממשפחת טכניקות למידת המכונה Support-Vector Machines (קראו עוד על הטכניקות האלה בהמשך). בשיטה הזו אפשר לבחור 'kernel' כדי לקבוע כיצד לקבץ את התוויות. הפרמטר 'C' מתייחס ל'רגולריזציה', המווסתת את השפעת הפרמטרים. ה-kernel יכול להיות אחד מתוך [כמה סוגים](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); כאן הגדרנו אותו כ-'linear' כדי לוודא שאנחנו משתמשים ב-Linear SVC. ברירת המחדל של Probability היא 'false'; כאן הגדרנו אותה כ-'true' כדי לקבל אומדני הסתברות. הגדרנו את מצב האקראיות ל-'0' כדי לערבב את הנתונים ולקבל הסתברויות.

### תרגיל — שימוש ב-Linear SVC

התחילו ביצירת מערך של מסווגים. תוסיפו למערך בהדרגה בזמן הבדיקות. 

1. התחילו ב-Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. אמנו את המודל באמצעות Linear SVC והציגו דוח:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    התוצאה טובה למדי:

    ```output
    Accuracy (test) for Linear SVC: 74.0%
                  precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

## מסווג K-Neighbors

K-Neighbors שייך למשפחת שיטות למידת המכונה "neighbors", שאפשר להשתמש בהן ללמידה מפוקחת ולא מפוקחת. בשיטה הזו נוצרת מראש כמות מוגדרת של נקודות, והנתונים נאספים סביבן כך שאפשר יהיה לחזות תוויות מכלילות עבור הנתונים.

### תרגיל — שימוש במסווג K-Neighbors

המסווג הקודם היה טוב ועבד היטב עם הנתונים, אבל אולי נוכל להשיג דיוק טוב יותר. נסו מסווג K-Neighbors.

1. הוסיפו שורה למערך המסווגים שלכם (הוסיפו פסיק אחרי הפריט Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    התוצאה מעט פחות טובה:

    ```output
    Accuracy (test) for KNN classifier: 66.0%
                  precision    recall  f1-score   support
    
         chinese       0.57      0.69      0.63       133
          indian       0.86      0.82      0.84       179
        japanese       0.41      0.73      0.53        96
          korean       0.86      0.53      0.66       240
            thai       0.56      0.56      0.56        87
    
        accuracy                           0.66       735
       macro avg       0.65      0.67      0.64       735
    weighted avg       0.72      0.66      0.67       735
    ```

    ✅ למדו על [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## מסווג Support Vector

מסווגי Support-Vector הם חלק ממשפחת השיטות [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) של למידת מכונה, המשמשות למשימות סיווג ורגרסיה. שיטות SVM "ממפות דוגמאות אימון לנקודות במרחב" כדי למקסם את המרחק בין שתי קטגוריות. לאחר מכן, נתונים נוספים ממופים למרחב הזה כדי שאפשר יהיה לחזות את הקטגוריה שלהם.

### תרגיל — שימוש במסווג Support Vector

ננסה להשיג דיוק מעט טוב יותר באמצעות מסווג Support Vector.

1. הוסיפו פסיק אחרי הפריט K-Neighbors, ולאחר מכן הוסיפו את השורה הזו:

    ```python
    'SVC': SVC(),
    ```

    התוצאה טובה למדי!

    ```output
    Accuracy (test) for SVC: 77.4%
                  precision    recall  f1-score   support
    
         chinese       0.68      0.71      0.69       133
          indian       0.91      0.93      0.92       179
        japanese       0.61      0.70      0.65        96
          korean       0.85      0.75      0.80       240
            thai       0.67      0.69      0.68        87
    
        accuracy                           0.77       735
       macro avg       0.74      0.76      0.75       735
    weighted avg       0.78      0.77      0.78       735
    ```

    ✅ למדו על [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## מסווגי Ensemble

נמשיך לאורך המסלול עד סופו, אף על פי שהבדיקה הקודמת הייתה טובה למדי. ננסה כמה מסווגי Ensemble, ובייחוד Random Forest ו-AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

התוצאות מאפשרות לנו להשוות בין Random Forest ל-AdaBoost באמצעות אותם מתכונים מקוריים מקבוצת הבדיקה:

```output
Accuracy (test) for RFST: 77.3%
              precision    recall  f1-score   support

     chinese       0.69      0.65      0.67       133
      indian       0.91      0.93      0.92       179
    japanese       0.61      0.68      0.64        96
      korean       0.81      0.79      0.80       240
        thai       0.70      0.70      0.70        87

    accuracy                           0.77       735
   macro avg       0.74      0.75      0.75       735
weighted avg       0.77      0.77      0.77       735

Accuracy (test) for ADA: 70.7%
              precision    recall  f1-score   support

     chinese       0.61      0.42      0.50       133
      indian       0.92      0.88      0.90       179
    japanese       0.52      0.60      0.56        96
      korean       0.73      0.79      0.76       240
        thai       0.59      0.68      0.63        87

    accuracy                           0.71       735
   macro avg       0.67      0.67      0.67       735
weighted avg       0.71      0.71      0.70       735
```

✅ למדו על [מסווגי Ensemble](https://scikit-learn.org/stable/modules/ensemble.html)

שיטת למידת המכונה הזו "משלבת את התחזיות של כמה אומדני בסיס" כדי לשפר את איכות המודל. בדוגמה שלנו השתמשנו ב-Random Trees וב-AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), שיטת מיצוע, בונה 'יער' של 'עצי החלטה' עם מרכיב של אקראיות כדי למנוע התאמת יתר. הפרמטר n_estimators מוגדר למספר העצים.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) מתאים מסווג למערך נתונים, ואז מתאים עותקים של אותו מסווג לאותו מערך נתונים. הוא מתמקד במשקלים של פריטים שסווגו באופן שגוי ומתאים את ההתאמה עבור המסווג הבא כדי לתקן זאת.

---

## 🚀אתגר

לכל אחת מהטכניקות האלה יש מספר רב של פרמטרים שאפשר לכוונן. חקרו את פרמטרי ברירת המחדל של כל אחת מהן וחשבו מה המשמעות של שינוי הפרמטרים האלה עבור איכות המודל.

## [בוחן לאחר השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## חזרה ולימוד עצמי

יש בשיעורים האלה הרבה מונחים מקצועיים, אז הקדישו רגע לעיון חוזר ב [רשימה הזו](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) של מונחים שימושיים!

## מטלה 

[משחק בפרמטרים](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->