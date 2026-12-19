# מבוא לסיווג

בארבעת השיעורים האלה תכירו תחום מרכזי בלמידת מכונה קלאסית — _סיווג_. נעבור על שימוש באלגוריתמים שונים לסיווג בעזרת מערך נתונים על המטבחים הנהדרים של אסיה והודו. מקווים שאתם רעבים!

![רק קורט!](../../../../translated_images/he/pinch.1b035ec9ba7e0d40.webp)

> חגגו את המטבחים הפאן־אסייתיים בשיעורים האלה! תמונה מאת [Jen Looper](https://twitter.com/jenlooper)

סיווג הוא סוג של [למידה מונחית](https://wikipedia.org/wiki/Supervised_learning) שיש לו הרבה מן המשותף עם שיטות רגרסיה. אם למידת מכונה עוסקת בחיזוי ערכים או שמות של דברים באמצעות מערכי נתונים, אז הסיווג מתחלק בדרך כלל לשתי קבוצות: _סיווג בינארי_ ו־ _סיווג רב־מחלקתי_.

[![מבוא לסיווג](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 לחצו על התמונה שלמעלה כדי לצפות בסרטון: ג'ון גוטגט מ־MIT מציג את נושא הסיווג

זכרו:

- **רגרסיה ליניארית** עזרה לכם לחזות קשרים בין משתנים ולחזות במדויק היכן נקודת נתונים חדשה תימצא ביחס לקו הזה. כך יכולתם לחזות, למשל, _מה יהיה מחירו של דלעת בספטמבר לעומת דצמבר_, לדוגמה.
- **רגרסיה לוגיסטית** עזרה לכם לגלות ״קטגוריות בינאריות״: בנקודת המחיר הזו, _האם הדלעת הזו כתומה או לא כתומה_?

סיווג משתמש באלגוריתמים שונים כדי לקבוע בדרכים אחרות את התווית או המחלקה של נקודת נתונים. נעבוד עם נתוני המטבחים האלה ונבדוק אם אפשר לזהות את המטבח שממנו הגיעו, על סמך קבוצת המרכיבים.

## [בוחן לפני השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [השיעור הזה זמין ב־R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### מבוא

סיווג הוא אחת הפעולות המרכזיות של חוקרי למידת מכונה ומדעני נתונים. מסיווג בסיסי של ערך בינארי (״האם הודעת הדוא״ל הזו היא ספאם או לא?״), ועד לסיווג ולפילוח מורכבים של תמונות באמצעות ראייה ממוחשבת, תמיד מועיל למיין נתונים למחלקות ולשאול עליהם שאלות.

בניסוח מדעי יותר, שיטת הסיווג שלכם יוצרת מודל חיזוי שמאפשר למפות את הקשר בין משתני הקלט למשתני הפלט.

![סיווג בינארי לעומת רב־מחלקתי](../../../../translated_images/he/binary-multiclass.b56d0c86c81105a6.webp)

> בעיות בינאריות לעומת רב־מחלקתיות שבהן אלגוריתמי סיווג צריכים לטפל. אינפוגרפיקה מאת [Jen Looper](https://twitter.com/jenlooper)

לפני שנתחיל לנקות את הנתונים, להמחיש אותם ולהכין אותם למשימות למידת המכונה שלנו, נלמד קצת על הדרכים השונות שבהן אפשר להשתמש בלמידת מכונה לסיווג נתונים.

מקורו ב־ [סטטיסטיקה](https://wikipedia.org/wiki/Statistical_classification), סיווג באמצעות למידת מכונה קלאסית משתמש במאפיינים, כגון `smoker`, `weight`, וגם ב־ `age` כדי לקבוע את _הסבירות לפתח מחלה X_. בדומה לתרגילי הרגרסיה שביצעתם קודם, זוהי שיטת למידה מונחית: הנתונים שלכם מתויגים, ואלגוריתמי למידת המכונה משתמשים בתוויות האלה כדי לסווג ולחזות מחלקות (או ״מאפיינים״) של מערך נתונים ולהקצות אותם לקבוצה או לתוצאה.

✅ הקדישו רגע לדמיין מערך נתונים על מטבחים. על אילו שאלות יוכל מודל רב־מחלקתי לענות? ועל אילו שאלות יוכל מודל בינארי לענות? מה אם תרצו לקבוע אם סביר שמטבח מסוים משתמש בחילבה? מה אם תרצו לבדוק אם אפשר להכין מנה הודית טיפוסית, בהינתן שקית מצרכים מלאה בכוכבי אניס, ארטישוקים, כרובית וחזרת?

[![סלי התעלומה המטורפים](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 לחצו על התמונה שלמעלה כדי לצפות בסרטון. כל הרעיון של התוכנית ״Chopped״ מבוסס על ״סל התעלומה״, שבו שפים צריכים להכין מנה כלשהי ממבחר אקראי של מרכיבים. אין ספק שמודל למידת מכונה היה יכול לעזור!

## שלום ל״מסווג״

השאלה שאנחנו רוצים לשאול על מערך הנתונים הזה של מטבחים היא למעשה **שאלה רב־מחלקתית**, מכיוון שיש לנו כמה מטבחים לאומיים אפשריים לעבוד איתם. לאיזו מבין המחלקות הרבות האלה יתאימו הנתונים, בהינתן אוסף מרכיבים?

Scikit-learn מציעה כמה אלגוריתמים שונים לסיווג נתונים, בהתאם לסוג הבעיה שתרצו לפתור. בשני השיעורים הבאים תלמדו על כמה מהאלגוריתמים האלה.

## תרגיל — ניקוי ואיזון הנתונים

המשימה הראשונה לפני תחילת הפרויקט היא לנקות את הנתונים ולגלות איך **לאזן** אותם. התחילו עם קובץ _notebook.ipynb_ הריק שבתיקיית השורש הזו.

הדבר הראשון שיש להתקין הוא [imblearn](https://imbalanced-learn.org/stable/). זוהי חבילה של Scikit-learn שתאפשר לכם לאזן את הנתונים טוב יותר (תלמדו עוד על המשימה הזו בעוד רגע).

1. כדי להתקין `imblearn`, הריצו `pip install`, כך:

    ```python
    pip install imblearn
    ```

1. ייבאו את החבילות הדרושות לייבוא הנתונים ולהמחשתם, וייבאו גם את `SMOTE` מאת `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    כעת אתם מוכנים לקרוא ולייבא את הנתונים בשלב הבא.

1. המשימה הבאה היא לייבא את הנתונים:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   באמצעות `read_csv()` נקרא את התוכן של קובץ ה־csv _cusines.csv_ ונשמור אותו במשתנה `df`.

1. בדקו את צורת הנתונים:

    ```python
    df.head()
    ```

   כך נראות חמש השורות הראשונות:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. קבלו מידע על הנתונים האלה באמצעות קריאה ל־ `info()`:

    ```python
    df.info()
    ```

    הפלט שלכם ייראה כך:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## תרגיל — היכרות עם המטבחים

עכשיו העבודה מתחילה להיות מעניינת יותר. נגלה את התפלגות הנתונים לפי מטבח 

1. שרטטו את הנתונים כתרשים עמודות באמצעות קריאה ל־ `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![התפלגות נתוני המטבחים](../../../../translated_images/he/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. גלו כמה נתונים זמינים לכל מטבח והציגו אותם:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    הפלט ייראה כך:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## גילוי המרכיבים

עכשיו תוכלו להעמיק בנתונים ולגלות מהם המרכיבים האופייניים לכל מטבח. כדאי להסיר נתונים חוזרים שיוצרים בלבול בין המטבחים, ולכן נלמד על הבעיה הזו.

1. צרו פונקציה `create_ingredient()` ב־Python ליצירת מסגרת נתונים של מרכיבים. הפונקציה תתחיל בהסרת עמודה לא מועילה ותמיין את המרכיבים לפי מספר ההופעות שלהם:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   כעת תוכלו להשתמש בפונקציה הזו כדי לקבל מושג מהם עשרת המרכיבים הפופולריים ביותר בכל מטבח.

1. קראו ל־ `create_ingredient()` ושרטטו אותו באמצעות קריאה ל־ `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![תאילנדי](../../../../translated_images/he/thai.0269dbab2e78bd38.webp)

1. עשו אותו הדבר עבור הנתונים היפניים:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![יפני](../../../../translated_images/he/japanese.30260486f2a05c46.webp)

1. ועכשיו המרכיבים הסיניים:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![סיני](../../../../translated_images/he/chinese.e62cafa5309f111a.webp)

1. שרטטו את המרכיבים ההודיים:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![הודי](../../../../translated_images/he/indian.2c4292002af1a1f9.webp)

1. ולבסוף, שרטטו את המרכיבים הקוריאניים:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![קוריאני](../../../../translated_images/he/korean.4a4f0274f3d9805a.webp)

1. כעת הסירו את המרכיבים הנפוצים ביותר שיוצרים בלבול בין מטבחים שונים, באמצעות קריאה ל־ `drop()`: 

   כולם אוהבים אורז, שום וג׳ינג׳ר!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## איזון מערך הנתונים

כעת, לאחר שניקיתם את הנתונים, השתמשו ב־ [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) — ״טכניקת הגדלת־יתר של מחלקת מיעוט סינתטית״ — כדי לאזן אותם.

זו הדגמה בלבד: נשמור את הנתונים המקוריים והנקיים, ולא את הדוגמאות הסינתטיות האלה. בשיעורים הבאים, פצלו תחילה את הנתונים והחילו את SMOTE רק על קבוצת האימון. דגימה מחדש לפני הפיצול מדליפה מידע בין דוגמאות האימון והבדיקה ועלולה לנפח את ציוני ההערכה. קבוצת הבדיקה צריכה להכיל דוגמאות מקוריות בלבד, עם התפלגות המחלקות הטבעית שלהן. באימות צולב, השתמשו ב־ `imblearn` צינור עיבוד כך ש־SMOTE יופעל רק בתוך כל קפל אימון.

1. קראו ל־ `fit_resample()`, האסטרטגיה הזו יוצרת דוגמאות חדשות באמצעות אינטרפולציה.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    איזון הנתונים יניב תוצאות טובות יותר בסיווג. חשבו על סיווג בינארי. אם רוב הנתונים שלכם שייכים למחלקה אחת, מודל למידת מכונה יחזה את המחלקה הזו בתדירות גבוהה יותר, פשוט מפני שיש לה יותר נתונים. איזון הנתונים מטפל בנתונים מוטים ומסייע לצמצם את חוסר האיזון הזה. 

1. כעת תוכלו לבדוק את מספר התוויות לכל מרכיב:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    הפלט שלכם ייראה כך:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    הנתונים נקיים ומאוזנים, וגם טעימים מאוד! 

1. השלב האחרון הוא לשלב את התוויות המקוריות עם המאפיינים שנוקו, תוך שמירת הנתונים הלא־מאוזנים לשיעורים הבאים:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. אפשר להעיף מבט נוסף בנתונים באמצעות `cleaned_df.head()` ו־ `cleaned_df.info()`. שמרו עותק של הנתונים האלה לשימוש בשיעורים הבאים:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    כעת אפשר למצוא את קובץ ה־CSV המעודכן בתיקיית הנתונים הראשית.

---

## 🚀אתגר

בתוכנית הלימודים הזו יש כמה מערכי נתונים מעניינים. עברו על תיקיות ה־ `data` ובדקו אם יש בהן מערכי נתונים שמתאימים לסיווג בינארי או רב־מחלקתי. אילו שאלות הייתם שואלים על מערך הנתונים הזה?

## [בוחן לאחר השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## סקירה ולמידה עצמית

בדקו את ה־API של SMOTE. לאילו שימושים הוא מתאים במיוחד? אילו בעיות הוא פותר?

## מטלה 

[למדו על שיטות סיווג](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->