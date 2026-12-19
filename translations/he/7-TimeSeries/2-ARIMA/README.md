# חיזוי סדרות עתיות באמצעות ARIMA

בשיעור הקודם למדתם מעט על חיזוי סדרות עתיות וטעינתם מערך נתונים המציג את התנודות בעומס החשמלי לאורך פרק זמן.

[![מבוא ל-ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 לחצו על התמונה למעלה כדי לצפות בסרטון: מבוא קצר למודלים של ARIMA. הדוגמה מוצגת ב-R, אך המושגים כלליים.

## [בוחן לפני השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## מבוא

בשיעור הזה תכירו דרך מסוימת לבניית מודלים באמצעות [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). מודלים של ARIMA מתאימים במיוחד להתאמת נתונים שמציגים [אי-נייחות](https://wikipedia.org/wiki/Stationary_process).

## מושגים כלליים

כדי לעבוד עם ARIMA, עליכם להכיר כמה מושגים:

- 🎓 **נייחות**. בהקשר סטטיסטי, נייחות מתייחסת לנתונים שהתפלגותם אינה משתנה עם הזזה בזמן. נתונים לא-נייחים מציגים תנודות עקב מגמות, שאותן יש לשנות כדי שיהיה אפשר לנתח אותם. עונתיות, למשל, עלולה לגרום לתנודות בנתונים, ואפשר לסלק אותה באמצעות תהליך של 'הפרשים עונתיים'.

- 🎓 **[הפרשים](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. בהקשר סטטיסטי, הפרשים של נתונים הם תהליך של הפיכת נתונים לא-נייחים לנייחים, באמצעות הסרת המגמה שאינה קבועה. "חישוב הפרשים מסיר את השינויים ברמתה של סדרה עתית, מבטל מגמה ועונתיות, וכך מייצב את הממוצע של הסדרה העתית." [מאמר מאת Shixiong ואחרים](https://arxiv.org/abs/1904.07632)

## ARIMA בהקשר של סדרות עתיות

נפרק את חלקי ARIMA כדי להבין טוב יותר כיצד היא עוזרת לנו למדל סדרות עתיות ולחזות אותן.

- **AR – עבור אוטורגרסיבי**. מודלים אוטורגרסיביים, כשמם כן הם, מביטים 'לאחור' בזמן כדי לנתח ערכים קודמים בנתונים ולהסיק לגביהם הנחות. הערכים הקודמים האלה נקראים 'פיגורים'. דוגמה לכך היא נתונים המציגים מכירות חודשיות של עפרונות. סך המכירות בכל חודש ייחשב ל'משתנה מתפתח' במערך הנתונים. המודל הזה בנוי כך ש"המשתנה המתפתח שמעניין אותנו עובר רגרסיה על הפיגור שלו עצמו (כלומר, ערכים קודמים) ". [ויקיפדיה](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – עבור משולב**. בניגוד למודלים דומים מסוג 'ARMA', האות 'I' ב-ARIMA מתייחסת להיבט *[המשולב](https://wikipedia.org/wiki/Order_of_integration)* שלו. הנתונים 'משולבים' כאשר מחילים עליהם שלבים של חישוב הפרשים כדי לסלק אי-נייחות.

- **MA – עבור ממוצע נע**. היבט ה [ממוצע הנע](https://wikipedia.org/wiki/Moving-average_model) של המודל מתייחס למשתנה הפלט, שנקבע באמצעות בחינת הערכים הנוכחיים והקודמים של הפיגורים.

בשורה התחתונה: משתמשים ב-ARIMA כדי להתאים מודל לצורה המיוחדת של נתוני סדרות עתיות באופן הקרוב ביותר האפשרי.

## תרגיל – בניית מודל ARIMA

פתחו את [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) התיקייה בשיעור הזה, ואתרו את הקובץ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. הריצו את המחברת כדי לטעון את ספריית `statsmodels` Python; תזדקקו לה עבור מודלים של ARIMA.

1. טעינת הספריות הנחוצות

1. כעת, טענו עוד כמה ספריות שימושיות לשרטוט נתונים:

    ```python
    import os
    import warnings
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import datetime as dt
    import math

    from pandas.plotting import autocorrelation_plot
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.preprocessing import MinMaxScaler
    from common.utils import load_data, mape
    from IPython.display import Image

    %matplotlib inline
    pd.options.display.float_format = '{:,.2f}'.format
    np.set_printoptions(precision=2)
    warnings.filterwarnings("ignore") # specify to ignore warning messages
    ```

1. טעינת הנתונים מהקובץ `/data/energy.csv` לתוך מסגרת נתונים של Pandas והצצה בהם:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. שרטטו את כל נתוני האנרגיה הזמינים מינואר 2012 עד דצמבר 2014. לא אמורות להיות הפתעות, כי ראינו את הנתונים האלה בשיעור הקודם:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    כעת, נבנה מודל!

### יצירת מערכי נתונים לאימון ולבדיקה

פצלו את הקריאות השעתיות לפי זמן, בלי לערבב אותן. התחילו בקריאות המוקדמות יותר לצורך האימון, ואז בדקו את התחזיות מול קריאות מאוחרות יותר, שעדיין לא היו זמינות בעת הפקת כל תחזית.

1. השתמשו בתקופה שבין 1 בנובמבר ל-29 בדצמבר 2014 לאימון. השאירו את 48 השעות האחרונות, 30 ו-31 בדצמבר, לבדיקה:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. המחישו את ההבדלים:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![נתוני אימון ובדיקה](../../../../translated_images/he/train-test.8928d14e5b91fc94.webp)

### הכנת הנתונים לאימון

כעת עליכם להכין את הנתונים לאימון באמצעות סינון ושינוי קנה מידה. סננו את מערך הנתונים כך שיכלול רק את פרקי הזמן והעמודות הנחוצים, ושנו את קנה המידה כדי לוודא שהנתונים ימופו לטווח 0–1.

1. סננו את מערך הנתונים המקורי כך שיכלול רק את פרקי הזמן שצוינו עבור כל קבוצה, וכן רק את העמודה הנחוצה 'load' לצד התאריך:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    אפשר לראות את צורת הנתונים:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. שנו את קנה המידה של הנתונים כך שיהיו בטווח (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. המחישו את הנתונים המקוריים לעומת הנתונים ששונה קנה המידה שלהם:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![מקוריים](../../../../translated_images/he/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/he/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. כעת, לאחר שהתאמתם את קנה המידה של הנתונים, אפשר לשנות גם את קנה המידה של נתוני הבדיקה:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### הטמעת ARIMA

הגיע הזמן להטמיע את ARIMA! כעת תשתמשו בספריית `statsmodels` שהתקנתם קודם לכן.

כעת עליכם לבצע כמה שלבים

   1. הגדירו את המודל באמצעות קריאה ל- `SARIMAX()` והעבירו את פרמטרי המודל: p, d ו-q, וכן P, D ו-Q.
   2. הכינו את המודל לנתוני האימון באמצעות קריאה לפונקציה fit() .
   3. בצעו תחזיות באמצעות קריאה לפונקציה `forecast()` וציינו את מספר הצעדים (שאותם `horizon`) יש לחזות.

> 🎓 למה נועדו כל הפרמטרים האלה? במודל ARIMA משתמשים בשלושה פרמטרים כדי למדל את ההיבטים העיקריים של סדרה עתית: עונתיות, מגמה ורעש. אלה הפרמטרים:

`p`: הפרמטר המשויך להיבט האוטורגרסיבי של המודל, המשלב ערכים *קודמים* .
`d`: הפרמטר המשויך לחלק המשולב של המודל, המשפיע על כמות חישובי ה *הפרשים* (🎓 זוכרים את חישוב ההפרשים 👆?) שיש להחיל על סדרה עתית.
`q`: הפרמטר המשויך לחלק הממוצע הנע של המודל.

> הערה: אם לנתונים שלכם יש היבט עונתי — וכך הדבר כאן — משתמשים במודל ARIMA עונתי (SARIMA). במקרה כזה צריך להשתמש בקבוצה נוספת של פרמטרים: `P`, `D`, וכן `Q` שמתארים את אותם קשרים כמו `p`, `d`, וכן `q`, אך מתייחסים לרכיבים העונתיים של המודל.

1. התחילו בקביעת ערך אופק התחזית הרצוי. ננסה שלוש שעות:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    בחירת הערכים המתאימים ביותר לפרמטרים של מודל ARIMA עלולה להיות מאתגרת, משום שהיא במידה מסוימת סובייקטיבית וגוזלת זמן. אפשר לשקול להשתמש בפונקציה `auto_arima()` מתוך הספרייה [`pyramid` של](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. בינתיים, נסו לבחור ערכים ידנית כדי למצוא מודל טוב.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    טבלת תוצאות מוצגת.

בניתם את המודל הראשון שלכם! כעת צריך למצוא דרך להעריך אותו.

### הערכת המודל

הסיכום שלמעלה מתאר התאמה לנתוני האימון. כדי לראות עד כמה המודל חוזה היטב את השעות המאוחרות יותר, השתמשו ב **הערכה מתגלגלת קדימה**. הלולאה שלהלן מתאימה מודל ל-720 הקריאות השעתיות העדכניות ביותר וחוזה את שלוש השעות הבאות, לפני שנחשפים לעומס שלהן.

אחרי כל תחזית, הוסיפו רק את העומס החדש הראשון שנצפה והסירו את הקריאה הישנה ביותר. התחזית הבאה מתחילה כעבור שעה, ולא כעבור שלוש שעות. כך נשמר חלון אימון בגודל קבוע, אם כי התאמה מחדש בכל שלב אורכת זמן.

1. ראשית, צרו נקודת נתוני בדיקה עבור כל צעד של HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | עומס | עומס+1 | עומס+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. הפיקו תחזיות על נתוני הבדיקה באמצעות גישת חלון ההזזה הזו, בלולאה שאורכה כאורך נתוני הבדיקה:

    ```python
    %%time
    training_window = 720 # dedicate 30 days (720 hours) for training

    train_ts = train['load']
    test_ts = test_shifted

    history = [x for x in train_ts]
    history = history[(-training_window):]

    predictions = list()

    order = (2, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    for t in range(test_ts.shape[0]):
        model = SARIMAX(endog=history, order=order, seasonal_order=seasonal_order)
        model_fit = model.fit()
        yhat = model_fit.forecast(steps = HORIZON)
        predictions.append(yhat)
        obs = list(test_ts.iloc[t])
        # move the training window
        history.append(obs[0])
        history.pop(0)
        print(test_ts.index[t])
        print(t+1, ': predicted =', yhat, 'expected =', obs)
    ```

    אפשר לצפות בתהליך האימון:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. השוו בין התחזיות לעומס בפועל:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    פלט
    |     |            | חותמת זמן | שעה   | תחזית | בפועל   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### בדיקת דיוק המודל

בדקו את דיוק המודל באמצעות בחינת השגיאה הממוצעת באחוזים מוחלטים שלו (MAPE) בכל התחזיות.

> **🧮 הראו לי את החישוב**
>
> ![MAPE](../../../../translated_images/he/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) משמש להצגת דיוק התחזית כיחס שמוגדר באמצעות הנוסחה שלמעלה. ההפרש בין הערך בפועל<sub>t</sub> לבין הערך החזוי<sub>t</sub> מחולק בערך בפועל<sub>t</sub>. "הערך המוחלט בחישוב הזה נסכם עבור כל נקודת זמן שנחזתה, ונחלק במספר הנקודות שהותאמו, n." [ויקיפדיה](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. ביטוי המשוואה בקוד:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. חישוב MAPE של צעד אחד:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE של תחזית לצעד אחד: 0.5570581332313952 %

1. הדפסת MAPE של תחזית רב-שלבית:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE נמוך יותר הוא טוב יותר. כנקודת ייחוס, נסו לחזות את העומס האחרון שנצפה עבור כל שלוש השעות בכל תחזית. השוו את השגיאה שלו לשגיאת המודל עבור אותן שעות בדיקה, אופק תחזית אחד בכל פעם.

1. אבל כמו תמיד, קל יותר לראות את המדידה הזו של הדיוק באופן חזותי, אז נשרטט אותה:

    ```python
    if(HORIZON == 1):
        ## Plotting single step forecast
        eval_df.plot(x='timestamp', y=['actual', 'prediction'], style=['r', 'b'], figsize=(15, 8))

    else:
        ## Plotting multi step forecast
        plot_df = eval_df[(eval_df.h=='t+1')][['timestamp', 'actual']]
        for t in range(1, HORIZON+1):
            plot_df['t+'+str(t)] = eval_df[(eval_df.h=='t+'+str(t))]['prediction'].values

        fig = plt.figure(figsize=(15, 8))
        ax = fig.add_subplot(111)
        ax.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![מודל סדרה עתית](../../../../translated_images/he/accuracy.2c47fe1bf15f44b3.webp)

באילו מקומות התחזית עוקבת היטב אחר העומס, ובאילו מקומות היא מפספסת שיא?

---

## 🚀 אתגר

חקרו דרכים לבדיקת הדיוק של מודל סדרה עתית. בשיעור הזה עסקנו ב-MAPE, אבל האם יש שיטות אחרות שאפשר להשתמש בהן? חקרו אותן והוסיפו להן הערות. מסמך שימושי נמצא [כאן](https://otexts.com/fpp2/accuracy.html)

## [בוחן לאחר השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## חזרה ולימוד עצמי

השיעור הזה נוגע רק ביסודות של חיזוי סדרות עתיות באמצעות ARIMA. הקדישו זמן להעמקת הידע שלכם על ידי עיון ב [המאגר הזה](https://microsoft.github.io/forecasting/) ובסוגי המודלים השונים שבו, כדי ללמוד דרכים נוספות לבניית מודלים של סדרות עתיות.

## מטלה

[מודל ARIMA חדש](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->