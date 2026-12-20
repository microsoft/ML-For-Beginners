# ניתוח סנטימנט של ביקורות על בתי מלון

כעת, לאחר שבחנתם את מערך הנתונים בפירוט, הגיע הזמן לסנן את העמודות ואז להשתמש בטכניקות NLP במערך הנתונים כדי לקבל תובנות חדשות על בתי המלון.

## [חידון לפני השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### פעולות סינון וניתוח סנטימנט

כפי שוודאי שמתם לב, יש כמה בעיות במערך הנתונים. חלק מהעמודות מכילות מידע חסר תועלת, ואחרות נראות שגויות. אם הן נכונות, לא ברור כיצד חושבו, ואי אפשר לאמת את התשובות באופן עצמאי באמצעות חישובים משלכם.

## תרגיל: עיבוד נתונים נוסף

נקו את הנתונים עוד קצת. הוסיפו עמודות שיהיו שימושיות בהמשך, שנו ערכים בעמודות אחרות ומחקו עמודות מסוימות לחלוטין.

1. עיבוד ראשוני של העמודות

   1. מחקו את `lat` ואת `lng`

   2. החליפו את הערכים של `Hotel_Address` בערכים הבאים (אם הכתובת מכילה גם את שם העיר וגם את שם המדינה, שנו אותה כך שתכיל רק את שם העיר והמדינה).

      אלה הערים והמדינות היחידות במערך הנתונים:

      אמסטרדם, הולנד

      ברצלונה, ספרד

      לונדון, הממלכה המאוחדת

      מילאנו, איטליה

      פריז, צרפת

      וינה, אוסטריה 

      ```python
      def replace_address(row):
          if "Netherlands" in row["Hotel_Address"]:
              return "Amsterdam, Netherlands"
          elif "Barcelona" in row["Hotel_Address"]:
              return "Barcelona, Spain"
          elif "United Kingdom" in row["Hotel_Address"]:
              return "London, United Kingdom"
          elif "Milan" in row["Hotel_Address"]:        
              return "Milan, Italy"
          elif "France" in row["Hotel_Address"]:
              return "Paris, France"
          elif "Vienna" in row["Hotel_Address"]:
              return "Vienna, Austria" 
      
      # Replace all the addresses with a shortened, more useful form
      df["Hotel_Address"] = df.apply(replace_address, axis = 1)
      # The sum of the value_counts() should add up to the total number of reviews
      print(df["Hotel_Address"].value_counts())
      ```

      כעת אפשר להריץ שאילתות על נתונים ברמת המדינה:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | אמסטרדם, הולנד |    105     |
      | ברצלונה, ספרד       |    211     |
      | לונדון, הממלכה המאוחדת |    400     |
      | מילאנו, איטליה           |    162     |
      | פריז, צרפת          |    458     |
      | וינה, אוסטריה        |    158     |

2. עיבוד עמודות הביקורות המסכמות על בתי המלון

  1. מחקו את `Additional_Number_of_Scoring`

  1. החליפו את `Total_Number_of_Reviews` במספר הכולל של הביקורות על אותו מלון שקיימות בפועל במערך הנתונים 

  1. החליפו את `Average_Score` בציון שחישבנו בעצמנו

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. עיבוד עמודות הביקורות

   1. מחקו את `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` ואת `days_since_review`

   2. השאירו את `Reviewer_Score`, `Negative_Review`, ואת `Positive_Review` כפי שהן,
     
   3. השאירו את `Tags` לעת עתה

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. עיבוד עמודות המבקרים

  1. מחקו את `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. השאירו את `Reviewer_Nationality`

### עמודות התגיות

העמודה `Tag` בעייתית כי היא רשימה (בצורת טקסט) שמאוחסנת בעמודה. למרבה הצער, הסדר ומספר תתי-הסעיפים בעמודה הזאת אינם תמיד זהים. קשה לאדם לזהות את הביטויים הנכונים שבהם יש להתעניין, כי יש 515,000 שורות ו-1427 בתי מלון, ולכל אחד מהם אפשרויות מעט שונות שהמבקר יכול לבחור. כאן NLP מצטיין. אפשר לסרוק את הטקסט, למצוא את הביטויים הנפוצים ביותר ולספור אותם.

למרבה הצער, איננו מעוניינים במילים בודדות, אלא בביטויים המורכבים מכמה מילים (למשל, *נסיעת עסקים*). הפעלת אלגוריתם להתפלגות שכיחויות של ביטויים מרובי מילים על כמות נתונים כזאת (6,762,646 מילים) עלולה לארוך זמן רב במיוחד, אבל בלי לבחון את הנתונים היה נדמה שזו הוצאה הכרחית. כאן ניתוח נתונים חקרני מועיל, כי ראיתם דוגמה של תגיות כגון `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , ולכן תוכלו להתחיל לשאול אם אפשר לצמצם במידה ניכרת את העיבוד שעליכם לבצע. למרבה המזל, אפשר לעשות זאת — אבל קודם יש לבצע כמה שלבים כדי לברר באילו תגיות להתעניין.

### סינון תגיות

זכרו שמטרת מערך הנתונים היא להוסיף ניתוח סנטימנט ועמודות שיעזרו לכם לבחור את המלון הטוב ביותר (עבורכם, או אולי עבור לקוח שביקש מכם ליצור בוט להמלצה על בתי מלון). עליכם לשאול את עצמכם אם התגיות שימושיות במערך הנתונים הסופי. הנה פרשנות אפשרית אחת (אם הייתם זקוקים למערך הנתונים למטרות אחרות, ייתכן שהתגיות השונות היו נשארות/מחוץ לבחירה):

1. סוג הנסיעה רלוונטי, ולכן יש להשאיר אותו
2. סוג קבוצת האורחים חשוב, ולכן יש להשאיר אותו
3. סוג החדר, הסוויטה או הסטודיו שבו התארח האורח אינו רלוונטי (לכל בתי המלון יש בעיקרון אותם חדרים)
4. המכשיר שממנו נשלחה הביקורת אינו רלוונטי
5. מספר הלילות שבהם המבקר שהה *עשוי* להיות רלוונטי אם תייחסו שהייה ארוכה יותר לאהדה רבה יותר כלפי המלון, אבל זו הנחה מרחיקת לכת, וכנראה שזה לא רלוונטי

לסיכום, **השאירו שני סוגי תגיות והסירו את השאר**.

ראשית, אין לספור את התגיות עד שיהיו בפורמט מתאים יותר, כלומר יש להסיר את הסוגריים המרובעים ואת המרכאות. אפשר לעשות זאת בכמה דרכים, אבל כדאי לבחור בדרך המהירה ביותר, כי עיבוד כמות גדולה של נתונים עלול לארוך זמן רב. למרבה המזל, ל-pandas יש דרך פשוטה לבצע כל אחד מהשלבים האלה.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

כל תגית הופכת למשהו כזה: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

לאחר מכן מתגלה בעיה. לחלק מהביקורות, או השורות, יש 5 עמודות, לחלקן 3 ולחלקן 6. זה נובע מהאופן שבו נוצר מערך הנתונים, וקשה לתקן זאת. רוצים לספור את השכיחות של כל ביטוי, אבל הם מופיעים בסדר שונה בכל ביקורת, ולכן הספירה עלולה להיות שגויה, וייתכן שמלון לא יקבל תגית שמגיעה לו.

במקום זאת, ננצל את סדר הפריטים השונה לטובתנו, מכיוון שכל תגית מורכבת מכמה מילים אך גם מופרדת בפסיק! הדרך הפשוטה ביותר לעשות זאת היא ליצור 6 עמודות זמניות, ולהכניס כל תגית לעמודה המתאימה למיקומה ברשימת התגיות. לאחר מכן אפשר למזג את 6 העמודות לעמודה גדולה אחת ולהפעיל עליה את שיטת `value_counts()` על העמודה שנוצרה. כשתדפיסו את התוצאה, תראו שיש 2428 תגיות ייחודיות. הנה דוגמה קטנה:

| תגית                            | מספר מופעים  |
| ------------------------------ | ------ |
| נסיעת פנאי                   | 417778 |
| נשלח ממכשיר נייד | 307640 |
| זוג                         | 252294 |
| שהייה של לילה אחד                 | 193645 |
| שהייה של שני לילות                | 133937 |
| מטייל יחיד                  | 108545 |
| שהייה של שלושה לילות                | 95821  |
| נסיעת עסקים                  | 82939  |
| קבוצה                          | 65392  |
| משפחה עם ילדים קטנים     | 61015  |
| שהייה של ארבעה לילות                | 47817  |
| חדר זוגי                    | 35207  |
| חדר זוגי סטנדרטי           | 32248  |
| חדר זוגי משודרג           | 31393  |
| משפחה עם ילדים גדולים     | 26349  |
| חדר זוגי דלוקס             | 24823  |
| חדר זוגי או טווין            | 22393  |
| שהייה של חמישה לילות                | 20845  |
| חדר זוגי או טווין סטנדרטי   | 17483  |
| חדר זוגי קלאסי            | 16989  |
| חדר זוגי או טווין משודרג   | 13570  |
| 2 חדרים                        | 12393  |

חלק מהתגיות הנפוצות, כמו `Submitted from a mobile device` אינן מועילות לנו, ולכן אולי כדאי להסיר אותן לפני שסופרים את הופעות הביטויים. עם זאת, הפעולה מהירה כל כך שאפשר להשאיר אותן ולהתעלם מהן.

### הסרת תגיות משך השהייה

הסרת התגיות האלה היא שלב 1, והיא מצמצמת מעט את מספר התגיות שיש להביא בחשבון. שימו לב שאין מסירים אותן ממערך הנתונים, אלא רק בוחרים שלא להתייחס אליהן כאל ערכים שיש לספור ולהשאיר/במערך הנתונים של הביקורות.

| משך השהייה   | מספר מופעים  |
| ---------------- | ------ |
| שהייה של לילה אחד   | 193645 |
| שהייה של שני לילות | 133937 |
| שהייה של שלושה לילות  | 95821  |
| שהייה של ארבעה לילות | 47817  |
| שהייה של חמישה לילות  | 20845  |
| שהייה של שישה לילות | 9776   |
| שהייה של שבעה לילות  | 7399   |
| שהייה של שמונה לילות | 2502   |
| שהייה של תשעה לילות  | 1293   |
| ...              | ...    |

יש מגוון עצום של חדרים, סוויטות, סטודיו, דירות וכדומה. כולם משמעותם דומה פחות או יותר והם אינם רלוונטיים לכם, לכן הסירו אותם מהשיקולים.

| סוג החדר                  | מספר מופעים |
| ----------------------------- | ----- |
| חדר זוגי                   | 35207 |
| חדר זוגי סטנדרטי         | 32248 |
| חדר זוגי משודרג          | 31393 |
| חדר זוגי דלוקס           | 24823 |
| חדר זוגי או טווין           | 22393 |
| חדר זוגי או טווין סטנדרטי | 17483 |
| חדר זוגי קלאסי           | 16989 |
| חדר זוגי או טווין משודרג | 13570 |

ולבסוף, וזה משמח (כי כמעט שלא נדרשה עבודת עיבוד), יישארו לכם התגיות הבאות *השימושיות* :

| תגית                                           | מספר מופעים  |
| --------------------------------------------- | ------ |
| נסיעת פנאי                                  | 417778 |
| זוג                                        | 252294 |
| מטייל יחיד                                | 108545 |
| נסיעת עסקים                                 | 82939  |
| קבוצה (בשילוב עם מטיילים עם חברים) | 67535  |
| משפחה עם ילדים קטנים                    | 61015  |
| משפחה עם ילדים גדולים                   | 26349  |
| עם חיית מחמד                                   | 1405   |

אפשר לטעון ש `Travellers with friends` זהה ל `Group` פחות או יותר, ובצדק אפשר לאחד את שתי התגיות כפי שמוצג למעלה. הקוד לזיהוי התגיות המתאימות נמצא ב [מחברת Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

השלב האחרון הוא ליצור עמודה חדשה לכל אחת מהתגיות האלה. לאחר מכן, עבור כל שורת ביקורת, אם העמודה של `Tag` תואמת לאחת מהעמודות החדשות, הוסיפו 1; אם לא, הוסיפו 0. התוצאה הסופית תהיה ספירה של מספר המבקרים שבחרו במלון הזה (בסך הכול) למשל, לנסיעת עסקים לעומת נסיעת פנאי, או להבאת חיית מחמד, וזהו מידע שימושי כשממליצים על מלון.

```python
# Process the Tags into new columns
# The file Hotel_Reviews_Tags.py, identifies the most important tags
# Leisure trip, Couple, Solo traveler, Business trip, Group combined with Travelers with friends, 
# Family with young children, Family with older children, With a pet
df["Leisure_trip"] = df.Tags.apply(lambda tag: 1 if "Leisure trip" in tag else 0)
df["Couple"] = df.Tags.apply(lambda tag: 1 if "Couple" in tag else 0)
df["Solo_traveler"] = df.Tags.apply(lambda tag: 1 if "Solo traveler" in tag else 0)
df["Business_trip"] = df.Tags.apply(lambda tag: 1 if "Business trip" in tag else 0)
df["Group"] = df.Tags.apply(lambda tag: 1 if "Group" in tag or "Travelers with friends" in tag else 0)
df["Family_with_young_children"] = df.Tags.apply(lambda tag: 1 if "Family with young children" in tag else 0)
df["Family_with_older_children"] = df.Tags.apply(lambda tag: 1 if "Family with older children" in tag else 0)
df["With_a_pet"] = df.Tags.apply(lambda tag: 1 if "With a pet" in tag else 0)

```

### שמירת הקובץ

לבסוף, שמרו את מערך הנתונים כפי שהוא כעת בשם חדש.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## פעולות ניתוח סנטימנט

בחלק האחרון הזה תיישמו ניתוח סנטימנט על עמודות הביקורות ותשמרו את התוצאות במערך נתונים.

## תרגיל: טעינה ושמירה של הנתונים המסוננים

שימו לב שכעת אתם טוענים את מערך הנתונים המסונן שנשמר בחלק הקודם, **ולא** את מערך הנתונים המקורי.

```python
import time
import pandas as pd
import nltk as nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')

# Load the filtered hotel reviews from CSV
df = pd.read_csv('../../data/Hotel_Reviews_Filtered.csv')

# You code will be added here


# Finally remember to save the hotel reviews with new NLP data added
print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r'../data/Hotel_Reviews_NLP.csv', index = False)
```

### הסרת מילות עצירה

אם תפעילו ניתוח סנטימנט על עמודות הביקורות החיוביות והשליליות, הפעולה עלולה לארוך זמן רב. בבדיקה שנערכה במחשב נייד חזק עם מעבד מהיר, היא ארכה 12–14 דקות, בהתאם לספריית הסנטימנט שבה נעשה שימוש. זהו (פרק זמן) ארוך, ולכן כדאי לבדוק אם אפשר לזרז את הפעולה. 

הסרת מילות עצירה, כלומר מילים נפוצות באנגלית שאינן משנות את הסנטימנט של משפט, היא השלב הראשון. הסרתן אמורה לזרז את ניתוח הסנטימנט, מבלי לפגוע בדיוק (מכיוון שמילות העצירה אינן משפיעות על הסנטימנט, אך הן מאטות את הניתוח). 

הביקורת השלילית הארוכה ביותר הייתה בת 395 מילים, אך לאחר הסרת מילות העצירה נותרו בה 195 מילים.

הסרת מילות העצירה היא גם פעולה מהירה: הסרתן משתי עמודות ביקורת, לאורך 515,000 שורות, ארכה 3.3 שניות במכשיר הבדיקה. ייתכן שהפעולה תארך מעט יותר או פחות אצלכם, בהתאם למהירות המעבד של המכשיר, לזיכרון RAM, לשאלה אם יש לכם כונן SSD ולגורמים נוספים. מכיוון שהפעולה קצרה יחסית, כדאי לבצע אותה אם היא משפרת את זמן ניתוח הסנטימנט.

```python
from nltk.corpus import stopwords

# Load the hotel reviews from CSV
df = pd.read_csv("../../data/Hotel_Reviews_Filtered.csv")

# Remove stop words - can be slow for a lot of text!
# Ryan Han (ryanxjhan on Kaggle) has a great post measuring performance of different stop words removal approaches
# https://www.kaggle.com/ryanxjhan/fast-stop-words-removal # using the approach that Ryan recommends
start = time.time()
cache = set(stopwords.words("english"))
def remove_stopwords(review):
    text = " ".join([word for word in review.split() if word not in cache])
    return text

# Remove the stop words from both columns
df.Negative_Review = df.Negative_Review.apply(remove_stopwords)   
df.Positive_Review = df.Positive_Review.apply(remove_stopwords)
```

### ביצוע ניתוח סנטימנט

כעת עליכם לחשב את ניתוח הסנטימנט עבור עמודות הביקורות החיוביות והשליליות ולשמור את התוצאה בשתי עמודות חדשות. את הסנטימנט תבדקו על ידי השוואתו לציון שנתן המבקר לאותה ביקורת. לדוגמה, אם הניתוח מזהה בביקורת השלילית סנטימנט בעוצמה 1 (של סנטימנט חיובי ביותר) ולביקורת החיובית מזהה סנטימנט בעוצמה 1, אך המבקר נתן למלון את הציון הנמוך ביותר האפשרי, אז או שטקסט הביקורת אינו תואם לציון, או שמנתח הסנטימנט לא זיהה את הסנטימנט כראוי. יש לצפות שחלק מציוני הסנטימנט יהיו שגויים לחלוטין, ולעיתים קרובות תהיה לכך סיבה מובנת. למשל, הביקורת עשויה להיות צינית מאוד: "ברור שאהבתי לישון בחדר בלי חימום", ומנתח הסנטימנט יחשוב שמדובר בסנטימנט חיובי, אף שאדם שיקרא את הביקורת יבין שמדובר בסרקזם. 

NLTK מספקת מנתחי סנטימנט שונים שאפשר להתנסות בהם. תוכלו להחליף ביניהם ולבדוק אם ניתוח הסנטימנט מדויק יותר או פחות. כאן נעשה שימוש בניתוח הסנטימנט VADER.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: מודל חסכוני מבוסס כללים לניתוח רגשות בטקסטים של מדיה חברתית. הכנס הבינלאומי השמיני לבלוגים ולמדיה חברתית (ICWSM-14). אן ארבור, מישיגן, יוני 2014.

```python
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Create the vader sentiment analyser (there are others in NLTK you can try too)
vader_sentiment = SentimentIntensityAnalyzer()
# Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, June 2014.

# There are 3 possibilities of input for a review:
# It could be "No Negative", in which case, return 0
# It could be "No Positive", in which case, return 0
# It could be a review, in which case calculate the sentiment
def calc_sentiment(review):    
    if review == "No Negative" or review == "No Positive":
        return 0
    return vader_sentiment.polarity_scores(review)["compound"]    
```

בהמשך התוכנית, כשתהיו מוכנים לחשב את ניתוח הרגשות, תוכלו להחיל אותו על כל ביקורת כך:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

הפעולה נמשכת כ־120 שניות במחשב שלי, אך משך הזמן ישתנה ממחשב למחשב. אם תרצו להדפיס את התוצאות ולבדוק אם ניתוח הרגשות תואם את הביקורת:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

הדבר האחרון שעליכם לעשות עם הקובץ לפני השימוש בו באתגר הוא לשמור אותו! כדאי גם לשקול לסדר מחדש את כל העמודות החדשות כך שיהיה נוח לעבוד איתן (עבור אדם, זהו שינוי קוסמטי).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

עליכם להריץ את כל הקוד של [מחברת ניתוח הנתונים](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (לאחר שהרצתם את [מחברת הסינון שלכם](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) כדי ליצור את קובץ Hotel_Reviews_Filtered.csv).

לסיכום, אלה השלבים:

1. קובץ מערך הנתונים המקורי **Hotel_Reviews.csv** נחקר בשיעור הקודם באמצעות [מחברת הסקירה](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv מסונן באמצעות [מחברת הסינון](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) וכך מתקבל **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv מעובד באמצעות [מחברת ניתוח הרגשות](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) וכך מתקבל **Hotel_Reviews_NLP.csv**
4. השתמשו ב־ Hotel_Reviews_NLP.csv באתגר ה-NLP שלהלן

### סיכום

כשהתחלתם, היה לכם מערך נתונים עם עמודות ונתונים, אך לא ניתן היה לאמת או להשתמש בכולם. חקרתם את הנתונים, סיננתם את מה שלא הייתם צריכים, המרתם תגיות למשהו שימושי, חישבתם ממוצעים משלכם, הוספתם כמה עמודות לניתוח רגשות, ואני מקווה שלמדתם דברים מעניינים על עיבוד טקסט טבעי.

## [בחן לאחר ההרצאה](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## אתגר

כעת, לאחר שניתחתם את ניתוח הרגשות במערך הנתונים שלכם, בדקו אם תוכלו להשתמש באסטרטגיות שלמדתם בתוכנית הלימודים (אולי באשכולות?) כדי לזהות דפוסים הקשורים לניתוח רגשות. 

## סקירה ולימוד עצמי

עברו על [מודול Learn הזה](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) כדי ללמוד עוד ולהשתמש בכלים שונים לחקר ניתוח רגשות בטקסט.
## מטלה 

[נסו מערך נתונים אחר](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->