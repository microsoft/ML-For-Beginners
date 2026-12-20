# تحليل المشاعر باستخدام تقييمات الفنادق

بعد أن استكشفت مجموعة البيانات بالتفصيل، حان الوقت لتصفية الأعمدة، ثم استخدام تقنيات معالجة اللغة الطبيعية على مجموعة البيانات لاكتساب رؤى جديدة عن الفنادق.

## [اختبار ما قبل المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### عمليات التصفية وتحليل المشاعر

كما لاحظت على الأرجح، تحتوي مجموعة البيانات على بعض المشكلات. فبعض الأعمدة مليئة بمعلومات عديمة الفائدة، ويبدو أن بعضها الآخر غير صحيح. وحتى إن كانت صحيحة، فليس واضحًا كيف حُسبت، ولا يمكن التحقق من الإجابات بصورة مستقلة باستخدام حساباتك الخاصة.

## تمرين: معالجة المزيد من البيانات

نظّف البيانات قليلًا أكثر. أضف أعمدة ستكون مفيدة لاحقًا، وغيّر القيم في أعمدة أخرى، واحذف بعض الأعمدة نهائيًا.

1. المعالجة الأولية للأعمدة

   1. احذف `lat` و `lng`

   2. استبدل `Hotel_Address` القيم بالقيم التالية (إذا كان العنوان يتضمن اسم المدينة والبلد معًا، فغيّره ليقتصر على المدينة والبلد).

      هذه هي المدن والبلدان الوحيدة في مجموعة البيانات:

      أمستردام، هولندا

      برشلونة، إسبانيا

      لندن، المملكة المتحدة

      ميلانو، إيطاليا

      باريس، فرنسا

      فيينا، النمسا 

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

      يمكنك الآن الاستعلام عن البيانات على مستوى البلد:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | أمستردام، هولندا |    105     |
      | برشلونة، إسبانيا       |    211     |
      | لندن، المملكة المتحدة |    400     |
      | ميلانو، إيطاليا           |    162     |
      | باريس، فرنسا          |    458     |
      | فيينا، النمسا        |    158     |

2. معالجة أعمدة المراجعات الوصفية للفندق

  1. احذف `Additional_Number_of_Scoring`

  1. استبدل `Total_Number_of_Reviews` بعدد المراجعات الخاصة بهذا الفندق الموجودة فعليًا في مجموعة البيانات 

  1. استبدل `Average_Score` بالدرجة التي حسبناها بأنفسنا

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. معالجة أعمدة المراجعات

   1. احذف `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` و `days_since_review`

   2. احتفظ بـ `Reviewer_Score`, `Negative_Review`، و `Positive_Review` كما هي،
     
   3. احتفظ بـ `Tags` في الوقت الحالي

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. معالجة أعمدة المراجعين

  1. احذف `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. احتفظ بـ `Reviewer_Nationality`

### أعمدة الوسوم

إن `Tag` عمود يثير المشكلات لأنه عبارة عن قائمة (بصيغة نصية) مخزّنة في العمود. وللأسف، لا يكون ترتيب الأقسام الفرعية في هذا العمود وعددها متماثلين دائمًا. يصعب على الإنسان تحديد العبارات الصحيحة التي ينبغي الاهتمام بها، لأن هناك 515,000 صف و1427 فندقًا، ولكل منها خيارات مختلفة قليلًا يمكن للمراجع اختيارها. وهنا تبرز قوة معالجة اللغة الطبيعية. يمكنك فحص النص والعثور على العبارات الأكثر شيوعًا وإحصاءها.

للأسف، لا نهتم بالكلمات المفردة، بل بالعبارات متعددة الكلمات (مثلًا *رحلة عمل*). إن تشغيل خوارزمية لتوزيع تكرارات العبارات متعددة الكلمات على هذا الكم من البيانات (6,762,646 كلمة) قد يستغرق وقتًا طويلًا للغاية، لكن من دون الاطلاع على البيانات، قد يبدو ذلك تكلفة ضرورية. وهنا يفيد تحليل البيانات الاستكشافي، لأنك رأيت عينة من الوسوم مثل `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` ، ويمكنك البدء بالتساؤل عما إذا كان من الممكن تقليل المعالجة المطلوبة بدرجة كبيرة. ولحسن الحظ، هذا ممكن، لكن عليك أولًا اتباع بضع خطوات لتحديد الوسوم التي تهمك.

### تصفية الوسوم

تذكّر أن الهدف من مجموعة البيانات هو إضافة المشاعر والأعمدة التي ستساعدك في اختيار أفضل فندق (لك أو ربما لعميل كلّفك بإنشاء روبوت للتوصية بالفنادق). عليك أن تسأل نفسك ما إذا كانت الوسوم مفيدة في مجموعة البيانات النهائية أم لا. إليك أحد التفسيرات (إذا كنت تحتاج إلى مجموعة البيانات لأسباب أخرى، فقد تُبقي وسومًا مختلفة ضمن/المجموعة المختارة):

1. نوع الرحلة ذو صلة، وينبغي الإبقاء عليه
2. نوع مجموعة الضيوف مهم، وينبغي الإبقاء عليه
3. نوع الغرفة أو الجناح أو الاستوديو الذي أقام فيه الضيف غير مهم (فجميع الفنادق لديها غرف متشابهة إلى حد كبير)
4. الجهاز الذي أُرسلت منه المراجعة غير مهم
5. عدد الليالي التي أقامها المراجع *قد* يكون ذا صلة إذا اعتبرت الإقامة الأطول دليلًا على إعجابهم بالفندق أكثر، لكن هذا استنتاج بعيد الاحتمال، وربما لا يكون مهمًا

باختصار، **احتفظ بنوعين من الوسوم واحذف الأنواع الأخرى**.

أولًا، لا تريد إحصاء الوسوم قبل أن تصبح بصيغة أفضل، وهذا يعني إزالة الأقواس المربعة وعلامات الاقتباس. يمكنك فعل ذلك بطرائق عدة، لكنك تريد أسرع طريقة، إذ قد تستغرق معالجة كمية كبيرة من البيانات وقتًا طويلًا. ولحسن الحظ، توفر pandas طريقة سهلة لتنفيذ كل خطوة من هذه الخطوات.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

سيصبح كل وسم على غرار: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

بعد ذلك نلاحظ مشكلة. تحتوي بعض المراجعات، أو الصفوف، على 5 أعمدة، وبعضها على 3، وبعضها على 6. وهذا ناتج عن طريقة إنشاء مجموعة البيانات، ومن الصعب إصلاحه. تريد حساب تكرار كل عبارة، لكن ترتيب العبارات يختلف من مراجعة إلى أخرى، لذلك قد لا يكون الإحصاء دقيقًا، وقد لا يُسنَد إلى فندق وسم يستحقه.

بدلًا من ذلك، ستستفيد من اختلاف الترتيب، لأن كل وسم يتكون من عدة كلمات، كما أنه مفصول بفاصلة! إن أبسط طريقة لذلك هي إنشاء 6 أعمدة مؤقتة، وإدراج كل وسم في العمود الذي يطابق ترتيبه ضمن الوسوم. يمكنك بعد ذلك دمج الأعمدة الستة في عمود كبير واحد وتشغيل `value_counts()` الطريقة على العمود الناتج. وعند طباعة النتائج، سترى أن هناك 2428 وسمًا فريدًا. إليك عينة صغيرة:

| الوسم                            | العدد  |
| ------------------------------ | ------ |
| رحلة ترفيهية                   | 417778 |
| أُرسلت من جهاز محمول | 307640 |
| زوجان                         | 252294 |
| إقامة ليلة واحدة                 | 193645 |
| إقامة ليلتين                | 133937 |
| مسافر بمفرده                  | 108545 |
| إقامة 3 ليالٍ                | 95821  |
| رحلة عمل                  | 82939  |
| مجموعة                          | 65392  |
| عائلة لديها أطفال صغار     | 61015  |
| إقامة 4 ليالٍ                | 47817  |
| غرفة مزدوجة                    | 35207  |
| غرفة مزدوجة عادية           | 32248  |
| غرفة مزدوجة ممتازة           | 31393  |
| عائلة لديها أطفال أكبر سنًا     | 26349  |
| غرفة مزدوجة فاخرة             | 24823  |
| غرفة مزدوجة أو بسريرين منفصلين            | 22393  |
| إقامة 5 ليالٍ                | 20845  |
| غرفة مزدوجة أو بسريرين منفصلين عادية   | 17483  |
| غرفة مزدوجة كلاسيكية            | 16989  |
| غرفة مزدوجة أو بسريرين منفصلين ممتازة   | 13570  |
| غرفتان                        | 12393  |

بعض الوسوم الشائعة مثل `Submitted from a mobile device` لا تفيدنا، لذا قد يكون من الحكمة إزالتها قبل حساب تكرار العبارات، لكن العملية سريعة جدًا، لذا يمكنك إبقاؤها وتجاهلها.

### إزالة وسوم مدة الإقامة

إزالة هذه الوسوم هي الخطوة الأولى، إذ تقلل قليلًا العدد الإجمالي للوسوم التي يجب أخذها في الاعتبار. لاحظ أنك لا تحذفها من مجموعة البيانات، بل تختار فقط استبعادها من القيم التي/ستُحصى في مجموعة بيانات المراجعات.

| مدة الإقامة   | العدد  |
| ---------------- | ------ |
| إقامة ليلة واحدة   | 193645 |
| إقامة ليلتين | 133937 |
| إقامة 3 ليالٍ  | 95821  |
| إقامة 4 ليالٍ | 47817  |
| إقامة 5 ليالٍ  | 20845  |
| إقامة 6 ليالٍ | 9776   |
| إقامة 7 ليالٍ  | 7399   |
| إقامة 8 ليالٍ | 2502   |
| إقامة 9 ليالٍ  | 1293   |
| ...              | ...    |

هناك تنوع هائل في الغرف والأجنحة والاستوديوهات والشقق وما إلى ذلك. وكلها تعني تقريبًا الشيء نفسه، وهي غير مهمة لك، لذا استبعدها من الحساب.

| نوع الغرفة                  | العدد |
| ----------------------------- | ----- |
| غرفة مزدوجة                   | 35207 |
| غرفة مزدوجة عادية         | 32248 |
| غرفة مزدوجة ممتازة          | 31393 |
| غرفة مزدوجة فاخرة           | 24823 |
| غرفة مزدوجة أو بسريرين منفصلين           | 22393 |
| غرفة مزدوجة أو بسريرين منفصلين عادية | 17483 |
| غرفة مزدوجة كلاسيكية           | 16989 |
| غرفة مزدوجة أو بسريرين منفصلين ممتازة | 13570 |

وأخيرًا، وهذا أمر رائع (لأنه لم يتطلب قدرًا كبيرًا من المعالجة إطلاقًا)، سيتبقى لديك ما يلي *من* الوسوم المفيدة:

| الوسم                                           | العدد  |
| --------------------------------------------- | ------ |
| رحلة ترفيهية                                  | 417778 |
| زوجان                                        | 252294 |
| مسافر بمفرده                                | 108545 |
| رحلة عمل                                 | 82939  |
| مجموعة (مجمعة مع مسافرين برفقة أصدقاء) | 67535  |
| عائلة لديها أطفال صغار                    | 61015  |
| عائلة لديها أطفال أكبر سنًا                   | 26349  |
| برفقة حيوان أليف                                   | 1405   |

يمكنك القول إن `Travellers with friends` تعني الشيء نفسه تقريبًا مثل `Group` ، وسيكون من المنطقي دمج الاثنين كما سبق. يوجد رمز تحديد الوسوم الصحيحة في [دفتر ملاحظات الوسوم](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

الخطوة الأخيرة هي إنشاء أعمدة جديدة لكل واحد من هذه الوسوم. ثم، لكل صف مراجعة، إذا تطابق العمود مع أحد الأعمدة الجديدة، فأضف 1، وإذا لم يتطابق، فأضف 0. وستكون النتيجة النهائية عدد المراجعين الذين اختاروا هذا الفندق `Tag` العمود (إجمالًا) مثلًا، لرحلات العمل مقابل الرحلات الترفيهية، أو لاصطحاب حيوان أليف، وهذه معلومات مفيدة عند التوصية بفندق.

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

### احفظ ملفك

أخيرًا، احفظ مجموعة البيانات كما هي الآن باسم جديد.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## عمليات تحليل المشاعر

في هذا القسم الأخير، ستطبّق تحليل المشاعر على أعمدة المراجعات وتحفظ النتائج في مجموعة بيانات.

## تمرين: تحميل البيانات المصفّاة وحفظها

لاحظ أنك تحمّل الآن مجموعة البيانات المصفّاة التي حُفظت في القسم السابق، **وليس** مجموعة البيانات الأصلية.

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

### إزالة كلمات الوقف

إذا أجريت تحليل المشاعر على عمودي المراجعات السلبية والإيجابية، فقد يستغرق ذلك وقتًا طويلًا. في اختبار أُجري على حاسوب محمول قوي مخصص للاختبار بمعالج سريع، استغرق الأمر من 12 إلى 14 دقيقة، بحسب مكتبة تحليل المشاعر المستخدمة. وهذه مدة (طويلة نسبيًا) لذا يجدر التحقق مما إذا كان بالإمكان تسريع العملية. 

إن إزالة كلمات الوقف، أو الكلمات الإنجليزية الشائعة التي لا تغيّر مشاعر الجملة، هي الخطوة الأولى. ومن المفترض أن تؤدي إزالتها إلى تسريع تحليل المشاعر من دون تقليل دقته (لأن كلمات الوقف لا تؤثر في المشاعر، لكنها تبطئ التحليل). 

بلغ طول أطول مراجعة سلبية 395 كلمة، لكن بعد إزالة كلمات الوقف، أصبح طولها 195 كلمة.

إزالة كلمات الوقف عملية سريعة أيضًا؛ إذ استغرقت إزالة كلمات الوقف من عمودي المراجعات في 515,000 صف 3.3 ثوانٍ على جهاز الاختبار. وقد تستغرق وقتًا أطول أو أقصر قليلًا لديك، حسب سرعة معالج جهازك وذاكرته العشوائية، وما إذا كان يحتوي على SSD، وعوامل أخرى. وبما أن العملية قصيرة نسبيًا، فإذا حسّنت زمن تحليل المشاعر، فمن الجدير تنفيذها.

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

### إجراء تحليل المشاعر

ينبغي الآن حساب تحليل المشاعر لكل من عمودي المراجعات السلبية والإيجابية، وتخزين النتيجة في عمودين جديدين. وستكون طريقة اختبار المشاعر بمقارنتها بدرجة المراجع للمراجعة نفسها. على سبيل المثال، إذا رأى تحليل المشاعر أن المراجعة السلبية تحمل مشاعر بدرجة 1 (أي مشاعر إيجابية للغاية) وكانت مشاعر المراجعة الإيجابية بدرجة 1، لكن المراجع منح الفندق أدنى درجة ممكنة، فإما أن نص المراجعة لا يتوافق مع الدرجة، أو أن محلل المشاعر لم يتمكن من التعرّف على المشاعر بدقة. توقّع أن تكون بعض درجات المشاعر خاطئة تمامًا، وغالبًا ما يكون لذلك تفسير؛ فقد تكون المراجعة شديدة السخرية، مثل «بالطبع أحببت النوم في غرفة بلا تدفئة»، فيظن محلل المشاعر أن النبرة إيجابية، مع أن أي إنسان يقرأها سيدرك أنها ساخرة. 

توفر NLTK محللات مشاعر مختلفة للتعلّم، ويمكنك استبدالها وملاحظة ما إذا كانت النتائج أكثر دقة أم أقل. يُستخدم هنا محلل المشاعر VADER.

> هوتو، سي. جيه. وجيلبرت، إي. إي. (2014). VADER: نموذج مقتصد قائم على القواعد لتحليل المشاعر في نصوص وسائل التواصل الاجتماعي. المؤتمر الدولي الثامن للمدونات ووسائل التواصل الاجتماعي (ICWSM-14). آن آربر، ميشيغان، يونيو 2014.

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

لاحقًا في برنامجك، عندما تكون مستعدًا لحساب المشاعر، يمكنك تطبيق ذلك على كل مراجعة كما يلي:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

يستغرق هذا نحو 120 ثانية على جهازي، لكن المدة ستختلف من جهاز لآخر. إذا أردت طباعة النتائج والتحقق مما إذا كانت المشاعر تتطابق مع المراجعة:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

آخر ما ينبغي فعله بالملف قبل استخدامه في التحدي هو حفظه! ينبغي أيضًا التفكير في إعادة ترتيب جميع الأعمدة الجديدة لتسهيل العمل بها (لأن ذلك تغيير شكلي يسهّل التعامل معها على البشر).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

ينبغي تشغيل الشيفرة كاملة الخاصة بـ [دفتر التحليل](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (بعد تشغيل [دفتر التصفية الخاص بك](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) لإنشاء ملف Hotel_Reviews_Filtered.csv).

للمراجعة، الخطوات هي:

1. ملف مجموعة البيانات الأصلية **Hotel_Reviews.csv** استُكشف في الدرس السابق باستخدام [دفتر استكشاف البيانات](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviewsتتم تصفية ملف .csv بواسطة [دفتر التصفية](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) وينتج عن ذلك **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filteredتُعالَج ملفات .csv بواسطة [دفتر تحليل المشاعر](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) وينتج عن ذلك **Hotel_Reviews_NLP.csv**
4. استخدم Hotel_Reviews_NLPملف .csv في تحدي معالجة اللغة الطبيعية أدناه

### الخلاصة

عندما بدأت، كانت لديك مجموعة بيانات تحتوي على أعمدة وبيانات، لكن تعذّر التحقق من كل ما فيها أو استخدامه. لقد استكشفت البيانات، واستبعدت ما لا تحتاج إليه، وحوّلت الوسوم إلى شيء مفيد، وحسبت متوسطاتك الخاصة، وأضفت بعض أعمدة المشاعر، ونأمل أن تكون قد تعلمت أشياء ممتعة عن معالجة النصوص الطبيعية.

## [اختبار ما بعد المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## التحدي

بعد أن حللت مجموعة البيانات لتحديد المشاعر، حاول استخدام الاستراتيجيات التي تعلمتها في هذا المنهج (ربما باستخدام التجميع؟) للتعرّف على الأنماط المرتبطة بالمشاعر. 

## المراجعة والتعلم الذاتي

أكمل [وحدة Learn هذه](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) لتتعلم المزيد وتستخدم أدوات مختلفة لاستكشاف المشاعر في النصوص.
## الواجب 

[جرّب مجموعة بيانات مختلفة](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->