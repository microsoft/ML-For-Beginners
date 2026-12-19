# ہوٹل کے جائزوں کے ساتھ جذبات کا تجزیہ

اب جب آپ ڈیٹاسیٹ کو تفصیل سے دیکھ چکے ہیں، تو کالمز کو فلٹر کرنے اور پھر ڈیٹاسیٹ پر NLP تکنیکیں استعمال کرکے ہوٹلوں کے بارے میں نئی معلومات حاصل کرنے کا وقت ہے۔

## [لیکچر سے پہلے کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### فلٹرنگ اور جذبات کے تجزیے کے آپریشنز

جیسا کہ آپ نے شاید دیکھا ہوگا، ڈیٹاسیٹ میں چند مسائل ہیں۔ کچھ کالمز میں بے کار معلومات بھری ہوئی ہیں، جبکہ دوسرے غلط معلوم ہوتے ہیں۔ اگر وہ درست ہیں، تو یہ واضح نہیں کہ ان کا حساب کیسے لگایا گیا، اور آپ اپنے حساب سے ان کے جوابات کی آزادانہ طور پر تصدیق نہیں کر سکتے۔

## مشق: کچھ مزید ڈیٹا پراسیسنگ

ڈیٹا کو مزید تھوڑا سا صاف کریں۔ ایسے کالمز شامل کریں جو بعد میں کام آئیں گے، دوسرے کالمز میں قدریں تبدیل کریں، اور کچھ کالمز کو مکمل طور پر حذف کردیں۔

1. کالمز کی ابتدائی پراسیسنگ

   1. حذف کریں `lat` اور `lng`

   2. تبدیل کریں `Hotel_Address` قدروں کو درج ذیل قدروں سے (اگر پتے میں شہر اور ملک کا نام ایک ساتھ موجود ہو، تو اسے صرف شہر اور ملک کے نام سے بدل دیں).

      ڈیٹاسیٹ میں صرف یہ شہر اور ممالک ہیں:

      ایمسٹرڈیم، نیدرلینڈز

      بارسلونا، اسپین

      لندن، برطانیہ

      میلان، اٹلی

      پیرس، فرانس

      ویانا، آسٹریا 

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

      اب آپ ملک کی سطح کا ڈیٹا حاصل کرسکتے ہیں:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | ایمسٹرڈیم، نیدرلینڈز |    105     |
      | بارسلونا، اسپین       |    211     |
      | لندن، برطانیہ |    400     |
      | میلان، اٹلی           |    162     |
      | پیرس، فرانس          |    458     |
      | ویانا، آسٹریا        |    158     |

2. ہوٹل کے میٹا ریویو کالمز کی پراسیسنگ کریں

  1. حذف کریں `Additional_Number_of_Scoring`

  1. تبدیل کریں `Total_Number_of_Reviews` اس ہوٹل کے جائزوں کی کل تعداد سے جو حقیقتاً ڈیٹاسیٹ میں موجود ہیں 

  1. تبدیل کریں `Average_Score` اپنے حساب سے نکالے گئے اسکور سے

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. جائزے کے کالمز کی پراسیسنگ کریں

   1. حذف کریں `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` اور `days_since_review`

   2. برقرار رکھیں `Reviewer_Score`, `Negative_Review`، اور `Positive_Review` جوں کے توں
     
   3. برقرار رکھیں `Tags` فی الحال

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. جائزہ دینے والے کے کالمز کی پراسیسنگ کریں

  1. حذف کریں `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. برقرار رکھیں `Reviewer_Nationality`

### ٹیگ کالمز

یہ `Tag` کالم مسئلہ خیز ہے کیونکہ اس میں فہرست (متنی شکل میں) محفوظ ہے۔ بدقسمتی سے، اس کالم میں ذیلی حصوں کی ترتیب اور تعداد ہمیشہ یکساں نہیں ہوتی۔ انسان کے لیے یہ پہچاننا مشکل ہے کہ کن فقروں میں دلچسپی لینی چاہیے، کیونکہ اس میں 515,000 قطاریں اور 1427 ہوٹل ہیں، اور ہر ہوٹل کے لیے جائزہ دینے والا قدرے مختلف اختیارات چن سکتا ہے۔ NLP اس کام میں بہترین ہے۔ آپ متن کو اسکین کرکے سب سے عام فقروں کو تلاش اور شمار کرسکتے ہیں۔

بدقسمتی سے، ہمیں اکیلے الفاظ میں نہیں بلکہ کئی الفاظ پر مشتمل فقروں میں دلچسپی ہے (مثلاً *کاروباری سفر*)۔ اتنے زیادہ ڈیٹا پر کئی الفاظ والے فقروں کی تعدد کی تقسیم کا الگورتھم چلانے میں (6762646 الفاظ) کو غیر معمولی طور پر زیادہ وقت لگ سکتا ہے، لیکن ڈیٹا دیکھے بغیر ایسا لگتا ہے کہ یہ ضروری خرچ ہے۔ یہاں ابتدائی ڈیٹا تجزیہ کام آتا ہے، کیونکہ آپ نے ٹیگز کا ایک نمونہ دیکھا ہے، مثلاً `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` ، اس لیے آپ یہ پوچھنا شروع کرسکتے ہیں کہ کیا پراسیسنگ کو بہت کم کرنا ممکن ہے۔ خوش قسمتی سے، ایسا ممکن ہے—لیکن پہلے آپ کو مطلوبہ ٹیگز کی شناخت کے لیے چند مراحل پر عمل کرنا ہوگا۔

### ٹیگز فلٹر کرنا

یاد رکھیں کہ ڈیٹاسیٹ کا مقصد جذبات اور ایسے کالمز شامل کرنا ہے جو آپ کو بہترین ہوٹل منتخب کرنے میں مدد دیں (اپنے لیے یا شاید کسی ایسے کلائنٹ کے کام کے لیے جو آپ سے ہوٹل کی سفارش کرنے والا بوٹ بنانے کو کہے)۔ آپ کو خود سے پوچھنا چاہیے کہ آیا حتمی ڈیٹاسیٹ میں ٹیگز مفید ہیں یا نہیں۔ اس کی ایک تشریح یہ ہے (اگر آپ کو دوسرے مقاصد کے لیے ڈیٹاسیٹ درکار ہوتا، تو مختلف ٹیگز شامل رہ سکتے تھے/منتخب کیے گئے ٹیگز میں سے):

1. سفر کی قسم متعلقہ ہے، اسے برقرار رہنا چاہیے
2. مہمانوں کے گروپ کی قسم اہم ہے، اسے برقرار رہنا چاہیے
3. مہمان نے جس کمرے، سوئٹ یا اسٹوڈیو میں قیام کیا، اس کی قسم غیر متعلقہ ہے (تمام ہوٹلوں کے کمرے بنیادی طور پر ایک جیسے ہوتے ہیں)
4. جس ڈیوائس سے جائزہ جمع کرایا گیا، وہ غیر متعلقہ ہے
5. جائزہ دینے والے کے قیام کی راتوں کی تعداد *ہوسکتی* ہے کہ اگر آپ طویل قیام کو ہوٹل زیادہ پسند آنے سے منسوب کریں تو یہ متعلقہ ہو، لیکن یہ بات کچھ کھنچی ہوئی ہے، اور غالباً غیر متعلقہ ہے

خلاصہ یہ کہ، **دو قسم کے ٹیگز برقرار رکھیں اور باقی حذف کردیں**.

پہلے، آپ ٹیگز کو اس وقت تک شمار نہیں کرنا چاہیں گے جب تک وہ بہتر فارمیٹ میں نہ ہوں، یعنی مربع بریکٹ اور اقتباسی نشانات ہٹانے ہوں گے۔ یہ کام کئی طریقوں سے کیا جاسکتا ہے، لیکن آپ تیز ترین طریقہ چاہیں گے کیونکہ زیادہ ڈیٹا پراسیس کرنے میں کافی وقت لگ سکتا ہے۔ خوش قسمتی سے، pandas میں ان میں سے ہر کام کرنے کا آسان طریقہ موجود ہے۔

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

ہر ٹیگ کچھ اس طرح بن جاتا ہے: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

اس کے بعد ہمیں ایک مسئلہ نظر آتا ہے۔ کچھ جائزوں، یا قطاروں، میں 5 کالمز ہیں، کچھ میں 3 اور کچھ میں 6۔ یہ ڈیٹاسیٹ بنانے کے طریقے کا نتیجہ ہے، اور اسے درست کرنا مشکل ہے۔ آپ ہر فقرے کی تعدد شمار کرنا چاہتے ہیں، لیکن ہر جائزے میں ان کی ترتیب مختلف ہے، اس لیے شمار غلط ہوسکتا ہے، اور کسی ہوٹل کو ایسا ٹیگ نہیں ملے گا جس کا وہ مستحق ہو۔

اس کے بجائے، آپ مختلف ترتیب کو اپنے فائدے کے لیے استعمال کریں گے، کیونکہ ہر ٹیگ کئی الفاظ پر مشتمل ہوتا ہے اور کوما سے الگ بھی ہوتا ہے! اس کا آسان ترین طریقہ یہ ہے کہ 6 عارضی کالمز بنائیں اور ہر ٹیگ کو اس کی ترتیب کے مطابق متعلقہ کالم میں رکھیں۔ اس کے بعد آپ ان 6 کالمز کو ملا کر ایک بڑا کالم بناسکتے ہیں اور اس پر `value_counts()` طریقہ استعمال کرسکتے ہیں۔ اسے پرنٹ کرنے پر آپ دیکھیں گے کہ 2428 منفرد ٹیگز تھے۔ یہاں ایک چھوٹا سا نمونہ ہے:

| ٹیگ                            | تعداد  |
| ------------------------------ | ------ |
| تفریحی سفر                   | 417778 |
| موبائل ڈیوائس سے جمع کرایا گیا | 307640 |
| جوڑا                         | 252294 |
| 1 رات قیام کیا                 | 193645 |
| 2 راتیں قیام کیا                | 133937 |
| تنہا مسافر                  | 108545 |
| 3 راتیں قیام کیا                | 95821  |
| کاروباری سفر                  | 82939  |
| گروپ                          | 65392  |
| چھوٹے بچوں کے ساتھ خاندان     | 61015  |
| 4 راتیں قیام کیا                | 47817  |
| ڈبل کمرہ                    | 35207  |
| معیاری ڈبل کمرہ           | 32248  |
| اعلیٰ معیار کا ڈبل کمرہ           | 31393  |
| بڑے بچوں کے ساتھ خاندان     | 26349  |
| ڈیلکس ڈبل کمرہ             | 24823  |
| ڈبل یا ٹوئن کمرہ            | 22393  |
| 5 راتیں قیام کیا                | 20845  |
| معیاری ڈبل یا ٹوئن کمرہ   | 17483  |
| کلاسک ڈبل کمرہ            | 16989  |
| اعلیٰ معیار کا ڈبل یا ٹوئن کمرہ   | 13570  |
| 2 کمرے                        | 12393  |

کچھ عام ٹیگز، مثلاً `Submitted from a mobile device` ہمارے لیے بے کار ہیں، اس لیے فقروں کی تعداد گننے سے پہلے انہیں ہٹانا دانش مندی ہوسکتی ہے، لیکن یہ اتنا تیز عمل ہے کہ آپ انہیں شامل رہنے دے کر نظر انداز بھی کرسکتے ہیں۔

### قیام کی مدت والے ٹیگز ہٹانا

ان ٹیگز کو ہٹانا پہلا مرحلہ ہے، اس سے زیرِ غور ٹیگز کی کل تعداد کچھ کم ہوجاتی ہے۔ دھیان رہے کہ انہیں ڈیٹاسیٹ سے حذف نہیں کرنا، صرف جائزوں کے ڈیٹاسیٹ میں شمار کی جانے والی قدروں کے طور پر/شامل نہ کرنے کا انتخاب کرنا ہے۔

| قیام کی مدت   | تعداد  |
| ---------------- | ------ |
| 1 رات قیام کیا   | 193645 |
| 2 راتیں قیام کیا | 133937 |
| 3 راتیں قیام کیا  | 95821  |
| 4 راتیں قیام کیا | 47817  |
| 5 راتیں قیام کیا  | 20845  |
| 6 راتیں قیام کیا | 9776   |
| 7 راتیں قیام کیا  | 7399   |
| 8 راتیں قیام کیا | 2502   |
| 9 راتیں قیام کیا  | 1293   |
| ...              | ...    |

کمروں، سوئٹس، اسٹوڈیوز، اپارٹمنٹس وغیرہ کی بہت سی اقسام ہیں۔ ان سب کا مطلب تقریباً ایک ہی ہے اور یہ آپ کے لیے متعلقہ نہیں، اس لیے انہیں زیرِ غور ٹیگز سے نکال دیں۔

| کمرے کی قسم                  | تعداد |
| ----------------------------- | ----- |
| ڈبل کمرہ                   | 35207 |
| معیاری ڈبل کمرہ         | 32248 |
| اعلیٰ معیار کا ڈبل کمرہ          | 31393 |
| ڈیلکس ڈبل کمرہ           | 24823 |
| ڈبل یا ٹوئن کمرہ           | 22393 |
| معیاری ڈبل یا ٹوئن کمرہ | 17483 |
| کلاسک ڈبل کمرہ           | 16989 |
| اعلیٰ معیار کا ڈبل یا ٹوئن کمرہ | 13570 |

آخرکار، اور یہ خوشی کی بات ہے (کیونکہ اس میں زیادہ پراسیسنگ نہیں لگی)، آپ کے پاس درج ذیل *مفید* ٹیگز باقی رہ جائیں گے:

| ٹیگ                                           | تعداد  |
| --------------------------------------------- | ------ |
| تفریحی سفر                                  | 417778 |
| جوڑا                                        | 252294 |
| تنہا مسافر                                | 108545 |
| کاروباری سفر                                 | 82939  |
| گروپ (دوستوں کے ساتھ مسافروں کے زمرے کے ساتھ ملا کر) | 67535  |
| چھوٹے بچوں کے ساتھ خاندان                    | 61015  |
| بڑے بچوں کے ساتھ خاندان                   | 26349  |
| پالتو جانور کے ساتھ                                   | 1405   |

آپ یہ دلیل دے سکتے ہیں کہ `Travellers with friends` اس کا مطلب بھی تقریباً وہی ہے جو `Group` کا ہے، اور اوپر دکھائے گئے طریقے سے ان دونوں کو ملانا بھی درست ہوگا۔ درست ٹیگز کی شناخت کا کوڈ [Tags نوٹ بک میں ہے](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

آخری مرحلہ ان میں سے ہر ٹیگ کے لیے نئے کالمز بنانا ہے۔ پھر ہر جائزے کی قطار کے لیے، اگر `Tag` کالم نئے کالمز میں سے کسی ایک سے میل کھاتا ہو، تو 1 شامل کریں، ورنہ 0 شامل کریں۔ نتیجے میں یہ شمار ہوگا کہ کتنے جائزہ دینے والوں نے مجموعی طور پر یہ ہوٹل (منتخب کیا) مثلاً کاروباری یا تفریحی سفر کے لیے، یا پالتو جانور ساتھ لے جانے کے لیے؛ ہوٹل کی سفارش کرتے وقت یہ مفید معلومات ہیں۔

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

### اپنی فائل محفوظ کریں

آخر میں، ڈیٹاسیٹ کو اسی حالت میں ایک نئے نام سے محفوظ کریں۔

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## جذبات کے تجزیے کے آپریشنز

اس آخری حصے میں، آپ جائزے کے کالمز پر جذبات کا تجزیہ کریں گے اور نتائج کو ایک ڈیٹاسیٹ میں محفوظ کریں گے۔

## مشق: فلٹر کیا گیا ڈیٹا لوڈ اور محفوظ کریں

نوٹ کریں کہ اب آپ وہ فلٹر کیا ہوا ڈیٹاسیٹ لوڈ کررہے ہیں جو پچھلے حصے میں محفوظ کیا گیا تھا، **نہ کہ** اصل ڈیٹاسیٹ۔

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

### غیر ضروری الفاظ ہٹانا

اگر آپ منفی اور مثبت جائزوں کے کالمز پر جذبات کا تجزیہ چلائیں، تو اس میں کافی وقت لگ سکتا ہے۔ تیز CPU والے طاقتور ٹیسٹ لیپ ٹاپ پر آزمانے سے، استعمال کی گئی جذباتی تجزیے کی لائبریری کے لحاظ سے، 12 سے 14 منٹ لگے۔ یہ (نسبتاً) زیادہ وقت ہے، اس لیے تحقیق کرنا مناسب ہے کہ کیا اسے تیز کیا جاسکتا ہے۔ 

غیر ضروری الفاظ، یا عام انگریزی الفاظ جو جملے کے جذبات کو تبدیل نہیں کرتے، ہٹانا پہلا مرحلہ ہے۔ انہیں ہٹانے سے جذبات کا تجزیہ تیزی سے چلنا چاہیے، لیکن اس کی درستگی کم نہیں ہونی چاہیے (کیونکہ غیر ضروری الفاظ جذبات پر اثر انداز نہیں ہوتے، لیکن تجزیے کو سست ضرور کرتے ہیں). 

سب سے طویل منفی جائزہ 395 الفاظ کا تھا، لیکن غیر ضروری الفاظ ہٹانے کے بعد یہ 195 الفاظ کا رہ گیا۔

غیر ضروری الفاظ ہٹانا ایک تیز عمل بھی ہے؛ ٹیسٹ ڈیوائس پر 515,000 قطاروں پر مشتمل جائزوں کے 2 کالمز سے یہ الفاظ ہٹانے میں 3.3 سیکنڈ لگے۔ آپ کی ڈیوائس کے CPU کی رفتار، RAM، SSD ہونے یا نہ ہونے اور کچھ دیگر عوامل کے لحاظ سے اس میں کچھ کم یا زیادہ وقت لگ سکتا ہے۔ اس عمل کا نسبتاً مختصر دورانیہ اس بات کو قابلِ قدر بناتا ہے کہ اگر اس سے جذبات کے تجزیے کا وقت کم ہوتا ہے تو یہ کام کیا جائے۔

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

### جذبات کا تجزیہ کرنا

اب آپ کو منفی اور مثبت، دونوں جائزوں کے کالمز کے جذبات کا تجزیہ کرکے نتیجہ 2 نئے کالمز میں محفوظ کرنا چاہیے۔ جذباتی تجزیے کا نتیجہ اسی جائزے کے لیے جائزہ دینے والے کے اسکور سے موازنہ کیا جائے گا۔ مثال کے طور پر، اگر تجزیہ کار سمجھے کہ منفی جائزے کا جذبہ 1 ہے (یعنی انتہائی مثبت جذبہ) اور مثبت جائزے کا جذبہ بھی 1 ہو، لیکن جائزہ دینے والے نے ہوٹل کو ممکنہ طور پر سب سے کم اسکور دیا ہو، تو یا تو جائزے کا متن اسکور سے مطابقت نہیں رکھتا، یا جذباتی تجزیہ کار جذبے کو درست طور پر نہیں پہچان سکا۔ آپ کو توقع رکھنی چاہیے کہ کچھ جذباتی اسکور بالکل غلط ہوں گے، اور اکثر اس کی وضاحت ممکن ہوگی۔ مثلاً جائزہ انتہائی طنزیہ ہوسکتا ہے: ”یقیناً مجھے بغیر ہیٹنگ والے کمرے میں سونا بے حد پسند آیا“، اور جذباتی تجزیہ کار اسے مثبت جذبہ سمجھے، حالانکہ اسے پڑھنے والا انسان سمجھ جائے گا کہ یہ طنز ہے۔ 

NLTK سیکھنے کے لیے مختلف جذباتی تجزیہ کار فراہم کرتا ہے۔ آپ انہیں بدل کر دیکھ سکتے ہیں کہ کون سا تجزیہ کم و بیش زیادہ درست ہے۔ یہاں VADER جذباتی تجزیہ استعمال کیا گیا ہے۔

> Hutto, C.J. اور Gilbert, E.E. (2014). VADER: سوشل میڈیا کے متن کے جذباتی رجحان کے تجزیے کے لیے ایک سادہ اصول پر مبنی ماڈل۔ ویبلاگز اور سوشل میڈیا پر آٹھویں بین الاقوامی کانفرنس (ICWSM-14). این آربر، مشی گن، جون 2014۔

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

بعد میں، جب آپ اپنے پروگرام میں جذباتی رجحان کا حساب لگانے کے لیے تیار ہوں، تو اسے ہر جائزے پر اس طرح لاگو کر سکتے ہیں:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

میرے کمپیوٹر پر اس میں تقریباً 120 سیکنڈ لگتے ہیں، لیکن ہر کمپیوٹر پر وقت مختلف ہوگا۔ اگر آپ نتائج پرنٹ کرکے دیکھنا چاہتے ہیں کہ آیا جذباتی رجحان جائزے سے مطابقت رکھتا ہے:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

چیلنج میں فائل استعمال کرنے سے پہلے آخری کام اسے محفوظ کرنا ہے! آپ کو اپنے تمام نئے کالموں کی ترتیب بھی بدلنی چاہیے تاکہ ان کے ساتھ کام کرنا آسان ہو (انسان کے لیے یہ محض ظاہری تبدیلی ہے).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

آپ کو اس کا پورا کوڈ چلانا چاہیے [تجزیے کی نوٹ بک](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (چلانے کے بعد [اپنی فلٹرنگ نوٹ بک](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) تاکہ تیار کی جا سکے Hotel_Reviews_Filtered.csv فائل).

جائزے کے لیے، مراحل یہ ہیں:

1. اصل ڈیٹاسیٹ فائل **Hotel_Reviews.csv** پچھلے سبق میں دریافت کی جاتی ہے، اس کے ذریعے [ایکسپلورر نوٹ بک](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv کو فلٹر کیا جاتا ہے، اس کے ذریعے [فلٹرنگ نوٹ بک](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) جس کے نتیجے میں حاصل ہوتی ہے **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv پر کارروائی کی جاتی ہے، اس کے ذریعے [جذباتی رجحان کے تجزیے کی نوٹ بک](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) جس کے نتیجے میں حاصل ہوتی ہے **Hotel_Reviews_NLP.csv**
4. استعمال کریں Hotel_Reviews_NLPنیچے NLP چیلنج میں .csv

### نتیجہ

جب آپ نے آغاز کیا تھا، تو آپ کے پاس کالموں اور ڈیٹا والا ایک ڈیٹاسیٹ تھا، لیکن اس کے تمام حصوں کی تصدیق یا استعمال ممکن نہیں تھا۔ آپ نے ڈیٹا دریافت کیا، غیر ضروری چیزیں فلٹر کیں، ٹیگز کو مفید چیز میں تبدیل کیا، اپنی اوسطیں نکالیں، جذباتی رجحان کے کچھ کالم شامل کیے اور امید ہے کہ قدرتی متن پر کارروائی کے بارے میں کچھ دلچسپ باتیں سیکھیں۔

## [لیکچر کے بعد کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## چیلنج

اب جب کہ آپ نے اپنے ڈیٹاسیٹ کے جذباتی رجحان کا تجزیہ کر لیا ہے، دیکھیں کہ کیا آپ اس نصاب میں سیکھی ہوئی حکمت عملیاں استعمال کر سکتے ہیں (شاید کلسٹرنگ؟) تاکہ جذباتی رجحان سے متعلق نمونوں کا تعین کیا جا سکے۔ 

## جائزہ اور خود مطالعہ

ملاحظہ کریں [یہ Learn ماڈیول](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) تاکہ مزید سیکھ سکیں اور متن میں جذباتی رجحان دریافت کرنے کے لیے مختلف ٹولز استعمال کر سکیں۔
## اسائنمنٹ 

[ایک مختلف ڈیٹاسیٹ آزمائیں](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->