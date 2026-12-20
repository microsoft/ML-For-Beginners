# تحلیل احساسات با استفاده از نظرات هتل

حالا که مجموعه‌داده را با جزئیات بررسی کرده‌اید، وقت آن است که ستون‌ها را فیلتر کنید و سپس با استفاده از تکنیک‌های NLP، بینش‌های تازه‌ای دربارهٔ هتل‌ها به دست آورید.

## [آزمون پیش از درس](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### عملیات فیلتر و تحلیل احساسات

احتمالاً متوجه شده‌اید که مجموعه‌داده چند ایراد دارد. بعضی ستون‌ها پر از اطلاعات بی‌فایده‌اند و بعضی دیگر نادرست به نظر می‌رسند. حتی اگر درست باشند، معلوم نیست چگونه محاسبه شده‌اند و نمی‌توان پاسخ‌ها را مستقلاً با محاسبات خودتان تأیید کرد.

## تمرین: کمی پردازش بیشتر داده‌ها

داده‌ها را کمی بیشتر پاک‌سازی کنید. ستون‌هایی را که بعداً به کارتان می‌آیند اضافه کنید، مقادیر ستون‌های دیگر را تغییر دهید و بعضی ستون‌ها را به‌کلی حذف کنید.

1. پردازش اولیهٔ ستون‌ها

   1. حذف کنید `lat` و `lng`

   2. مقادیر را با مقادیر زیر جایگزین کنید `Hotel_Address` مقادیر را با مقادیر زیر جایگزین کنید (اگر نشانی شامل نام شهر و کشور باشد، آن را به نام شهر و کشور محدود کنید).

      تنها شهرها و کشورهای موجود در مجموعه‌داده این‌ها هستند:

      آمستردام، هلند

      بارسلونا، اسپانیا

      لندن، بریتانیا

      میلان، ایتالیا

      پاریس، فرانسه

      وین، اتریش 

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

      حالا می‌توانید داده‌ها را بر اساس کشور پرس‌وجو کنید:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | آمستردام، هلند |    105     |
      | بارسلونا، اسپانیا       |    211     |
      | لندن، بریتانیا |    400     |
      | میلان، ایتالیا           |    162     |
      | پاریس، فرانسه          |    458     |
      | وین، اتریش        |    158     |

2. پردازش ستون‌های فرادادهٔ بازبینی هتل

  1. حذف کنید `Additional_Number_of_Scoring`

  1. جایگزین کنید `Total_Number_of_Reviews` با تعداد کل نظرات مربوط به آن هتل که واقعاً در مجموعه‌داده وجود دارند 

  1. جایگزین کنید `Average_Score` با امتیازی که خودمان محاسبه کرده‌ایم

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. پردازش ستون‌های نظرها

   1. حذف کنید `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` و `days_since_review`

   2. نگه دارید `Reviewer_Score`, `Negative_Review`، و `Positive_Review` همان‌طور که هستند،
     
   3. نگه دارید `Tags` فعلاً

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. پردازش ستون‌های نظر‌دهندگان

  1. حذف کنید `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. نگه دارید `Reviewer_Nationality`

### ستون‌های برچسب

ستونِ `Tag` مشکل‌ساز است، چون به‌صورت فهرستی (در قالب متن) در ستون ذخیره شده است. متأسفانه ترتیب و تعداد بخش‌های فرعی این ستون همیشه یکسان نیست. برای انسان دشوار است که عبارت‌های موردنظر را تشخیص دهد، زیرا ۵۱۵٬۰۰۰ ردیف و ۱۴۲۷ هتل وجود دارد و هر هتل گزینه‌های کمی متفاوتی دارد که نظر‌دهندگان می‌توانند انتخاب کنند. اینجاست که NLP می‌درخشد. می‌توانید متن را بررسی کنید، رایج‌ترین عبارت‌ها را پیدا کنید و آن‌ها را بشمارید.

متأسفانه، علاقهٔ ما به واژه‌های تکی نیست، بلکه به عبارت‌های چندواژه‌ای است (برای مثال، *سفر کاری*)است. اجرای الگوریتم توزیع فراوانی عبارت‌های چندواژه‌ای روی چنین حجمی از داده‌ها (۶٬۷۶۲٬۶۴۶ واژه) می‌تواند زمان فوق‌العاده زیادی ببرد، اما بدون بررسی داده‌ها، به نظر می‌رسد این هزینه لازم باشد. اینجاست که تحلیل اکتشافی داده‌ها به کار می‌آید؛ چون نمونه‌ای از برچسب‌ها، مانند `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` ، را دیده‌اید و می‌توانید بپرسید آیا می‌شود حجم پردازشی لازم را به‌شدت کاهش داد یا نه. خوشبختانه می‌شود؛ اما اول باید چند مرحله را دنبال کنید تا برچسب‌های موردنظر را مشخص کنید.

### فیلتر کردن برچسب‌ها

به یاد داشته باشید که هدف مجموعه‌داده افزودن تحلیل احساسات و ستون‌هایی است که به شما کمک کنند بهترین هتل را انتخاب کنید (برای خودتان، یا شاید برای مشتری‌ای که از شما خواسته رباتی برای پیشنهاد هتل بسازید). باید از خودتان بپرسید که آیا برچسب‌ها در مجموعه‌دادهٔ نهایی مفید هستند یا نه. یک برداشت از این موضوع چنین است: (اگر مجموعه‌داده را برای هدف‌های دیگری لازم داشتید، ممکن بود برچسب‌های متفاوتی را نگه دارید/از مجموعهٔ انتخاب‌شده):

1. نوع سفر مرتبط است و باید نگه داشته شود
2. نوع گروه مهمان مهم است و باید نگه داشته شود
3. نوع اتاق، سوئیت یا استودیویی که مهمان در آن اقامت داشته، بی‌اهمیت است (همهٔ هتل‌ها تقریباً اتاق‌های یکسانی دارند)
4. دستگاهی که نظر با آن ثبت شده، بی‌اهمیت است
5. تعداد شب‌هایی که نظر‌دهنده اقامت داشته است *می‌تواند* مرتبط باشد، اگر اقامت طولانی‌تر را به علاقهٔ بیشتر آن‌ها به هتل نسبت دهید؛ اما این برداشت چندان محکم نیست و احتمالاً بی‌اهمیت است

در جمع‌بندی، **دو نوع برچسب را نگه دارید و بقیه را حذف کنید**.

اول، نباید برچسب‌ها را بشمارید تا وقتی که قالب بهتری پیدا کنند؛ یعنی باید کروشه‌ها و گیومه‌ها را حذف کنید. این کار را می‌توان به چند روش انجام داد، اما باید سریع‌ترین روش را انتخاب کنید، چون پردازش حجم زیادی از داده‌ها ممکن است زمان‌بر باشد. خوشبختانه pandas راه ساده‌ای برای انجام هر یک از این مراحل دارد.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

هر برچسب به چیزی شبیه این تبدیل می‌شود: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

بعد با مشکلی روبه‌رو می‌شویم. بعضی نظرها یا ردیف‌ها ۵ ستون دارند، بعضی ۳ ستون و بعضی ۶ ستون. علت این تفاوت، شیوهٔ ایجاد مجموعه‌داده است و رفع آن دشوار است. می‌خواهید فراوانی هر عبارت را بشمارید، اما ترتیب عبارت‌ها در هر نظر متفاوت است؛ بنابراین ممکن است شمارش دقیق نباشد و هتلی برچسبی را که سزاوارش بوده دریافت نکند.

در عوض، از ترتیب‌های متفاوت به سود خود استفاده می‌کنید، چون هر برچسب چندواژه‌ای است و با ویرگول هم از بقیه جدا شده است! ساده‌ترین راه این است که ۶ ستون موقت بسازید و هر برچسب را در ستونی قرار دهید که با ترتیب آن برچسب مطابقت دارد. سپس می‌توانید ۶ ستون را در یک ستون بزرگ ادغام کنید و روش `value_counts()` را روی ستون حاصل اجرا کنید. با چاپ نتیجه می‌بینید که ۲۴۲۸ برچسب یکتا وجود داشته است. این هم نمونه‌ای کوچک:

| برچسب                            | تعداد  |
| ------------------------------ | ------ |
| سفر تفریحی                   | 417778 |
| ثبت‌شده از دستگاه همراه | 307640 |
| زوج                         | 252294 |
| اقامت ۱ شب                 | 193645 |
| اقامت ۲ شب                | 133937 |
| مسافر تنها                  | 108545 |
| اقامت ۳ شب                | 95821  |
| سفر کاری                  | 82939  |
| گروه                          | 65392  |
| خانواده با کودکان خردسال     | 61015  |
| اقامت ۴ شب                | 47817  |
| اتاق دو نفره                    | 35207  |
| اتاق دو نفرهٔ استاندارد           | 32248  |
| اتاق دو نفرهٔ سوپریور           | 31393  |
| خانواده با کودکان بزرگ‌تر     | 26349  |
| اتاق دو نفرهٔ دلوکس             | 24823  |
| اتاق دو نفره یا دوقلو            | 22393  |
| اقامت ۵ شب                | 20845  |
| اتاق دو نفره یا دوقلوی استاندارد   | 17483  |
| اتاق دو نفرهٔ کلاسیک            | 16989  |
| اتاق دو نفره یا دوقلوی سوپریور   | 13570  |
| ۲ اتاق                        | 12393  |

بعضی از برچسب‌های رایج، مانند `Submitted from a mobile device` برای ما فایده‌ای ندارند؛ بنابراین شاید بهتر باشد پیش از شمارش فراوانی عبارت‌ها آن‌ها را حذف کنید، اما این کار آن‌قدر سریع است که می‌توانید آن‌ها را نگه دارید و نادیده بگیرید.

### حذف برچسب‌های مدت اقامت

حذف این برچسب‌ها مرحلهٔ اول است و تعداد کل برچسب‌هایی را که باید بررسی شوند کمی کاهش می‌دهد. توجه داشته باشید که آن‌ها را از مجموعه‌داده حذف نمی‌کنید؛ فقط از شمردنشان به‌عنوان مقادیر/در مجموعه‌دادهٔ نظرها صرف‌نظر می‌کنید.

| مدت اقامت   | تعداد  |
| ---------------- | ------ |
| اقامت ۱ شب   | 193645 |
| اقامت ۲ شب | 133937 |
| اقامت ۳ شب  | 95821  |
| اقامت ۴ شب | 47817  |
| اقامت ۵ شب  | 20845  |
| اقامت ۶ شب | 9776   |
| اقامت ۷ شب  | 7399   |
| اقامت ۸ شب | 2502   |
| اقامت ۹ شب  | 1293   |
| ...              | ...    |

انواع بسیار متنوعی از اتاق‌ها، سوئیت‌ها، استودیوها، آپارتمان‌ها و موارد دیگر وجود دارد. معنای همهٔ آن‌ها تقریباً یکسان است و برای شما اهمیتی ندارند؛ بنابراین آن‌ها را از بررسی کنار بگذارید.

| نوع اتاق                  | تعداد |
| ----------------------------- | ----- |
| اتاق دو نفره                   | 35207 |
| اتاق دو نفرهٔ استاندارد         | 32248 |
| اتاق دو نفرهٔ سوپریور          | 31393 |
| اتاق دو نفرهٔ دلوکس           | 24823 |
| اتاق دو نفره یا دوقلو           | 22393 |
| اتاق دو نفره یا دوقلوی استاندارد | 17483 |
| اتاق دو نفرهٔ کلاسیک           | 16989 |
| اتاق دو نفره یا دوقلوی سوپریور | 13570 |

در نهایت، و این بخش دل‌چسب است (چون اصلاً به پردازش زیادی نیاز نداشت)، موارد زیر برایتان باقی می‌مانند: *مفید* برچسب‌ها:

| برچسب                                           | تعداد  |
| --------------------------------------------- | ------ |
| سفر تفریحی                                  | 417778 |
| زوج                                        | 252294 |
| مسافر تنها                                | 108545 |
| سفر کاری                                 | 82939  |
| گروه (ترکیب‌شده با «مسافران همراه دوستان») | 67535  |
| خانواده با کودکان خردسال                    | 61015  |
| خانواده با کودکان بزرگ‌تر                   | 26349  |
| همراه با حیوان خانگی                                   | 1405   |

می‌توانید استدلال کنید که `Travellers with friends` کمابیش همان `Group` است و منصفانه است که این دو را همان‌طور که در بالا آمده با هم ادغام کنید. کد شناسایی برچسب‌های درست در [دفترچهٔ یادداشت Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

مرحلهٔ نهایی ساختن ستون‌های جدید برای هر یک از این برچسب‌هاست. سپس، برای هر ردیف نظر، اگر ستونِ `Tag` با یکی از ستون‌های جدید مطابقت داشته باشد، مقدار ۱ را اضافه کنید و اگر نداشته باشد، مقدار ۰ را اضافه کنید. در پایان، تعداد نظر‌دهندگانی را خواهید داشت که این هتل را انتخاب کرده‌اند (در مجموع) برای مثال، برای سفر کاری در برابر سفر تفریحی یا برای آوردن حیوان خانگی؛ این اطلاعات هنگام پیشنهاد هتل مفید است.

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

### فایل را ذخیره کنید

در پایان، مجموعه‌داده را با نامی جدید و در وضعیت فعلی ذخیره کنید.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## عملیات تحلیل احساسات

در این بخش پایانی، تحلیل احساسات را روی ستون‌های نظر اعمال می‌کنید و نتایج را در یک مجموعه‌داده ذخیره می‌کنید.

## تمرین: بارگذاری و ذخیرهٔ داده‌های فیلترشده

توجه داشته باشید که حالا مجموعه‌دادهٔ فیلترشده‌ای را بارگذاری می‌کنید که در بخش قبلی ذخیره شده است، **نه** مجموعه‌دادهٔ اصلی را.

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

### حذف واژه‌های ایستا

اگر تحلیل احساسات را روی ستون‌های نظرهای منفی و مثبت اجرا کنید، ممکن است زمان زیادی ببرد. آزمایش روی یک لپ‌تاپ آزمایشی قدرتمند با پردازندهٔ سریع، بسته به کتابخانهٔ تحلیل احساسات مورد استفاده، ۱۲ تا ۱۴ دقیقه طول کشید. این مدت (نسبتاً) زیادی است؛ بنابراین بهتر است بررسی کنیم آیا می‌توان آن را سریع‌تر کرد. 

حذف واژه‌های ایستا، یا واژه‌های رایج انگلیسی که احساس جمله را تغییر نمی‌دهند، گام نخست است. با حذف آن‌ها، تحلیل احساسات باید سریع‌تر اجرا شود، بی‌آنکه دقتش کمتر شود (زیرا واژه‌های ایستا بر احساسات تأثیری ندارند، اما تحلیل را کند می‌کنند). 

طولانی‌ترین نظر منفی ۳۹۵ واژه داشت؛ اما پس از حذف واژه‌های ایستا، به ۱۹۵ واژه رسید.

حذف واژه‌های ایستا نیز عملیاتی سریع است. حذف این واژه‌ها از دو ستون نظر در ۵۱۵٬۰۰۰ ردیف، روی دستگاه آزمایشی ۳٫۳ ثانیه طول کشید. بسته به سرعت پردازندهٔ دستگاهتان، مقدار RAM، داشتن یا نداشتن SSD و عوامل دیگر، ممکن است برای شما کمی بیشتر یا کمتر طول بکشد. چون این عملیات نسبتاً کوتاه است، اگر باعث بهبود زمان تحلیل احساسات شود، انجام دادنش می‌ارزد.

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

### اجرای تحلیل احساسات

حالا باید تحلیل احساسات را برای هر دو ستون نظرهای منفی و مثبت محاسبه و نتیجه را در دو ستون جدید ذخیره کنید. برای ارزیابی تحلیل احساسات، نتیجهٔ آن را با امتیازی که نظر‌دهنده به همان نظر داده است مقایسه می‌کنید. برای مثال، اگر تحلیل احساسات تشخیص دهد که احساس نظر منفی برابر با ۱ بوده است (یعنی احساسی به‌شدت مثبت) و احساس نظر مثبت نیز برابر با ۱ باشد، اما نظر‌دهنده کمترین امتیاز ممکن را به هتل داده باشد، یا متن نظر با امتیاز مطابقت ندارد یا تحلیل‌گر احساسات نتوانسته احساس را درست تشخیص دهد. باید انتظار داشته باشید که بعضی امتیازهای احساسات کاملاً نادرست باشند و اغلب بتوان دلیلش را توضیح داد؛ مثلاً ممکن است نظر به‌شدت کنایه‌آمیز باشد: «البته که عاشق خوابیدن در اتاقی بدون گرمایش بودم» و تحلیل‌گر احساسات آن را مثبت تشخیص دهد، درحالی‌که انسانی که آن را می‌خواند متوجه کنایه می‌شود. 

NLTK ابزارهای گوناگونی برای تحلیل احساسات در اختیارتان می‌گذارد که می‌توانید آن‌ها را جایگزین کنید و ببینید کدام‌یک دقت بیشتر یا کمتری دارد. در اینجا از تحلیل احساسات VADER استفاده شده است.

> Hutto, C.J. و Gilbert, E.E. (2014). VADER: مدلی قانون‌محور و کمینه‌گرا برای تحلیل احساسات در متن رسانه‌های اجتماعی. هشتمین کنفرانس بین‌المللی وبلاگ‌ها و رسانه‌های اجتماعی (ICWSM-14). آن آربر، میشیگان، ژوئن ۲۰۱۴.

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

بعدتر در برنامه‌تان، وقتی آماده محاسبه احساسات شدید، می‌توانید آن را به این صورت برای هر مرور اعمال کنید:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

این کار در رایانه من حدود ۱۲۰ ثانیه طول می‌کشد، اما این زمان در هر رایانه متفاوت است. اگر می‌خواهید نتایج را چاپ کنید و ببینید آیا احساسات با مرور مطابقت دارد:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

آخرین کاری که باید پیش از استفاده از فایل در چالش انجام دهید، ذخیره کردن آن است! همچنین بهتر است همه ستون‌های جدیدتان را دوباره مرتب کنید تا کار با آن‌ها آسان باشد (برای انسان، این تغییری ظاهری است).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

باید کل کد مربوط به [دفترچه یادداشت تحلیل](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (را اجرا کنید، پس از آنکه [دفترچه یادداشت پالایش](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) را اجرا کردید تا Hotel_Reviews_Filteredفایل .csv را ایجاد کنید).

برای مرور، مراحل عبارت‌اند از:

1. فایل مجموعه‌داده اصلی **Hotel_Reviews.csv** در درس قبلی با [دفترچه یادداشت کاوشگر](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviewsفایل .csv با استفاده از [دفترچه یادداشت پالایش](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) پالایش می‌شود و در نتیجه **Hotel_Reviews_Filtered.csv به دست می‌آید**
3. Hotel_Reviews_Filteredفایل .csv با استفاده از [دفترچه یادداشت تحلیل احساسات](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) پردازش می‌شود و در نتیجه **Hotel_Reviews_NLP.csv به دست می‌آید**
4. از Hotel_Reviews_NLP.csv در چالش NLP زیر استفاده کنید

### جمع‌بندی

وقتی شروع کردید، مجموعه‌داده‌ای با ستون‌ها و داده‌ها داشتید، اما نمی‌شد همه آن را تأیید یا استفاده کرد. داده‌ها را کاوش کردید، مواردی را که نیاز نداشتید پالایش کردید، برچسب‌ها را به چیزی مفید تبدیل کردید، میانگین‌های خودتان را محاسبه کردید، چند ستون احساسات افزودید و امیدواریم نکات جالبی درباره پردازش متن طبیعی آموخته باشید.

## [آزمون پس از درس](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## چالش

اکنون که احساسات مجموعه‌داده‌تان را تحلیل کرده‌اید، ببینید آیا می‌توانید از راهبردهایی که در این برنامه درسی آموخته‌اید (مثلاً خوشه‌بندی؟) برای تعیین الگوهای مربوط به احساسات استفاده کنید. 

## مرور و مطالعهٔ بیشتر

این [ماژول Learn را بگذرانید](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) تا بیشتر بیاموزید و از ابزارهای مختلف برای کاوش احساسات در متن استفاده کنید.
## تکلیف 

[مجموعه‌داده دیگری را امتحان کنید](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->