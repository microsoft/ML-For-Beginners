# Анализ на тоналността на хотелските отзиви

След като разгледахте подробно набора от данни, е време да филтрирате колоните и след това да използвате техники за НЛП върху набора от данни, за да получите нови сведения за хотелите.

## [Тест преди лекцията](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Операции по филтриране и анализ на тоналността

Както вероятно сте забелязали, наборът от данни има няколко проблема. Някои колони са попълнени с безполезна информация, а други изглеждат неточни. Дори да са верни, не е ясно как са били изчислени и не можете самостоятелно да проверите отговорите със собствени изчисления.

## Упражнение: още малко обработка на данните

Почистете данните още малко. Добавете колони, които ще бъдат полезни по-късно, променете стойностите в други колони и изтрийте напълно определени колони.

1. Първоначална обработка на колоните

   1. Премахнете `lat` и `lng`

   2. Заменете `Hotel_Address` стойностите със следните стойности (ако адресът съдържа името на града и държавата, заменете го само с града и държавата).

      Това са единствените градове и държави в набора от данни:

      Амстердам, Нидерландия

      Барселона, Испания

      Лондон, Обединеното кралство

      Милано, Италия

      Париж, Франция

      Виена, Австрия 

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

      Сега можете да извличате данни на ниво държава:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Амстердам, Нидерландия |    105     |
      | Барселона, Испания       |    211     |
      | Лондон, Обединеното кралство |    400     |
      | Милано, Италия           |    162     |
      | Париж, Франция          |    458     |
      | Виена, Австрия        |    158     |

2. Обработете колоните с метаотзивите за хотелите

  1. Премахнете `Additional_Number_of_Scoring`

  1. Заменете `Total_Number_of_Reviews` с общия брой отзиви за този хотел, които действително присъстват в набора от данни 

  1. Заменете `Average_Score` със собствената ни изчислена оценка

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Обработете колоните с отзивите

   1. Премахнете `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` и `days_since_review`

   2. Запазете `Reviewer_Score`, `Negative_Review`, а `Positive_Review` оставете без промяна
     
   3. Запазете `Tags` засега

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Обработете колоните с рецензентите

  1. Премахнете `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Запазете `Reviewer_Nationality`

### Колони с тагове

Колоната `Tag` е проблематична, тъй като представлява списък (в текстов вид) съхранен в колоната. За съжаление редът и броят на подкатегориите в тази колона не винаги са еднакви. На човек му е трудно да определи кои фрази са подходящи, тъй като има 515 000 реда и 1427 хотела, като всеки от тях предлага малко по-различни възможности за избор на рецензентите. Тук НЛП показва силните си страни. Можете да прегледате текста, да намерите най-често срещаните фрази и да ги преброите.

За съжаление не ни интересуват отделни думи, а фрази от няколко думи (например *Служебно пътуване*). Изпълнението на алгоритъм за честотно разпределение на фрази от няколко думи върху толкова много данни (6 762 646 думи) може да отнеме изключително много време, но без да разгледате данните, би изглеждало, че това е необходим разход. Тук проучвателният анализ на данни е полезен, защото вече сте видели примерни тагове като `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , можете да започнете да преценявате дали е възможно значително да намалите обема на обработката. За щастие, възможно е — но първо трябва да изпълните няколко стъпки, за да определите кои тагове са подходящи.

### Филтриране на таговете

Не забравяйте, че целта на набора от данни е да добави информация за тоналността и колони, които ще ви помогнат да изберете най-добрия хотел (за себе си или, например, за клиент, който ви е възложил да създадете бот за препоръчване на хотели). Трябва да се запитате дали таговете са полезни в крайния набор от данни. Ето едно тълкуване (ако наборът от данни ви трябваше за други цели, можеше да запазите и други тагове/от избраните):

1. Типът на пътуването е от значение и трябва да бъде запазен
2. Видът на групата гости е важен и трябва да бъде запазен
3. Типът на стаята, апартамента или студиото, в което е отседнал гостът, е без значение (почти всички хотели предлагат едни и същи стаи)
4. Устройството, от което е изпратен отзивът, е без значение
5. Броят нощувки на рецензента *може* да е от значение, ако приемете, че хората, отседнали по-дълго, харесват хотела повече, но това е малко пресилено и вероятно е без значение

В обобщение, **запазете 2 вида тагове и премахнете останалите**.

Първо, не бива да броите таговете, преди да бъдат преобразувани в по-подходящ формат. Това означава да премахнете квадратните скоби и кавичките. Има няколко начина да го направите, но е добре да изберете най-бързия, тъй като обработката на голямо количество данни може да отнеме много време. За щастие, pandas предлага лесен начин за изпълнение на всяка от тези стъпки.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Всеки таг ще изглежда приблизително така: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

След това откриваме проблем. Някои отзиви или редове имат 5 колони, други — 3, а трети — 6. Това се дължи на начина, по който е създаден наборът от данни, и е трудно за поправяне. Искате да преброите честотата на всяка фраза, но те са в различен ред във всеки отзив, затова броят може да е неточен и даден хотел може да не получи таг, който заслужава.

Вместо това ще използвате различния ред в наша полза, тъй като всеки таг се състои от няколко думи, но е отделен със запетая! Най-лесният начин е да създадете 6 временни колони и да поставите всеки таг в колоната, съответстваща на позицията му в списъка. След това можете да обедините 6-те колони в една голяма колона и да приложите `value_counts()` метода към получената колона. Когато я изведете, ще видите, че има 2428 уникални тага. Ето малка извадка:

| Таг                            | Брой  |
| ------------------------------ | ------ |
| Пътуване за удоволствие                   | 417778 |
| Изпратено от мобилно устройство | 307640 |
| Двойка                         | 252294 |
| 1 нощувка                 | 193645 |
| 2 нощувки                | 133937 |
| Самостоятелно пътуващ                  | 108545 |
| 3 нощувки                | 95821  |
| Служебно пътуване                  | 82939  |
| Група                          | 65392  |
| Семейство с малки деца     | 61015  |
| 4 нощувки                | 47817  |
| Двойна стая                    | 35207  |
| Стандартна двойна стая           | 32248  |
| Супериорна двойна стая           | 31393  |
| Семейство с по-големи деца     | 26349  |
| Делукс двойна стая             | 24823  |
| Двойна стая с едно двойно или две единични легла            | 22393  |
| 5 нощувки                | 20845  |
| Стандартна стая с едно двойно или две единични легла   | 17483  |
| Класическа двойна стая            | 16989  |
| Супериорна стая с едно двойно или две единични легла   | 13570  |
| 2 стаи                        | 12393  |

Някои от често срещаните тагове, като `Submitted from a mobile device` не са ни от полза, така че може да е разумно да ги премахнете, преди да преброите появяванията на фразите. Но операцията е толкова бърза, че можете да ги оставите и да ги пренебрегнете.

### Премахване на таговете за продължителността на престоя

Премахването на тези тагове е първа стъпка и леко намалява общия брой тагове, които трябва да се разгледат. Обърнете внимание, че не ги премахвате от набора от данни, а само решавате да не ги броите като стойности и да ги/запазите в набора от данни с отзиви.

| Продължителност на престоя   | Брой  |
| ---------------- | ------ |
| 1 нощувка   | 193645 |
| 2 нощувки | 133937 |
| 3 нощувки  | 95821  |
| 4 нощувки | 47817  |
| 5 нощувки  | 20845  |
| 6 нощувки | 9776   |
| 7 нощувки  | 7399   |
| 8 нощувки | 2502   |
| 9 нощувки  | 1293   |
| ...              | ...    |

Съществува огромно разнообразие от стаи, апартаменти, студиа и т.н. Всички те означават приблизително едно и също и не са от значение за вас, затова ги изключете от разглеждането.

| Тип стая                  | Брой |
| ----------------------------- | ----- |
| Двойна стая                   | 35207 |
| Стандартна двойна стая         | 32248 |
| Супериорна двойна стая          | 31393 |
| Делукс двойна стая           | 24823 |
| Двойна стая с едно двойно или две единични легла           | 22393 |
| Стандартна стая с едно двойно или две единични легла | 17483 |
| Класическа двойна стая           | 16989 |
| Супериорна стая с едно двойно или две единични легла | 13570 |

Накрая, и това е чудесно (защото обработката отне съвсем малко време), ще ви останат следните *полезни* тагове:

| Таг                                           | Брой  |
| --------------------------------------------- | ------ |
| Пътуване за удоволствие                                  | 417778 |
| Двойка                                        | 252294 |
| Самостоятелно пътуващ                                | 108545 |
| Служебно пътуване                                 | 82939  |
| Група (в съчетание с „Пътуващи с приятели“) | 67535  |
| Семейство с малки деца                    | 61015  |
| Семейство с по-големи деца                   | 26349  |
| С домашен любимец                                   | 1405   |

Може да се твърди, че `Travellers with friends` е същото като `Group` в общи линии, и би било разумно да обедините двата тага, както е показано по-горе. Кодът за определяне на правилните тагове е в [тетрадката Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Последната стъпка е да създадете нова колона за всеки от тези тагове. След това, за всеки ред с отзив, ако `Tag` колоната съвпада с една от новите колони, задайте стойност 1; ако не — задайте 0. В крайна сметка ще получите броя на рецензентите, избрали този хотел (общо) например за служебно пътуване или за пътуване с домашен любимец. Това е полезна информация при препоръчване на хотел.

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

### Запазете файла си

Накрая запазете набора от данни в текущия му вид под ново име.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Операции за анализ на тоналността

В този последен раздел ще приложите анализ на тоналността към колоните с отзиви и ще запазите резултатите в набор от данни.

## Упражнение: зареждане и запазване на филтрираните данни

Обърнете внимание, че сега зареждате филтрирания набор от данни, запазен в предишния раздел, **а не** първоначалния набор от данни.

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

### Премахване на стоп думите

Ако извършите анализ на тоналността върху колоните с отрицателни и положителни отзиви, това може да отнеме много време. При тестване на мощен лаптоп с бърз процесор бяха необходими 12–14 минути в зависимост от използваната библиотека за анализ на тоналността. Това е (сравнително) дълго време, затова си струва да проверите дали процесът може да се ускори. 

Премахването на стоп думите, тоест често срещаните английски думи, които не променят тоналността на изречението, е първата стъпка. Премахването им би трябвало да ускори анализа на тоналността, без да намали точността му (тъй като стоп думите не влияят на тоналността, но забавят анализа). 

Най-дългият отрицателен отзив съдържаше 395 думи, но след премахването на стоп думите останаха 195 думи.

Премахването на стоп думите също е бърза операция: премахването им от 2 колони с отзиви в 515 000 реда отне 3,3 секунди на тестовото устройство. В зависимост от скоростта на процесора, обема на RAM паметта, наличието на SSD и някои други фактори, при вас може да отнеме малко повече или по-малко време. Тъй като тази операция е сравнително кратка, струва си да я изпълните, ако ускорява анализа на тоналността.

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

### Извършване на анализ на тоналността

Сега трябва да изчислите тоналността както на отрицателните, така и на положителните отзиви и да запишете резултата в 2 нови колони. Ще проверите анализа на тоналността, като сравните резултата с оценката на рецензента за същия отзив. Например, ако анализът определи тоналността на отрицателния отзив като 1 (изключително положителна) а тоналността на положителния отзив — също като 1, но рецензентът е дал на хотела възможно най-ниската оценка, значи или текстът на отзива не съответства на оценката, или анализаторът на тоналността не е разпознал правилно тоналността. Очаквайте някои оценки на тоналността да бъдат напълно погрешни; често причината ще е ясна. Например отзивът може да е крайно саркастичен: „Разбира се, че ОБОЖАВАХ да спя в стая без отопление“, а анализаторът да го определи като положителен, въпреки че всеки човек би разбрал сарказма. 

NLTK предлага различни анализатори на тоналността, с които можете да експериментирате. Можете да ги заменяте и да проверявате кой дава по-точни резултати. Тук се използва анализът на тоналността VADER.

> Хътто, C.J. и Гилбърт, E.E. (2014). VADER: Пестелив модел, базиран на правила, за анализ на настроенията в текстове от социалните мрежи. Осма международна конференция за уеблогове и социални медии (ICWSM-14). Ан Арбър, Мичиган, юни 2014 г.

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

По-късно в програмата, когато сте готови да изчислите настроението, можете да приложите метода към всеки отзив по следния начин:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

На моя компютър това отнема приблизително 120 секунди, но времето ще е различно на всеки компютър. Ако искате да отпечатате резултатите и да проверите дали настроението съответства на отзива:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Последното нещо, което трябва да направите с файла, преди да го използвате в предизвикателството, е да го запишете! Трябва също да помислите за пренареждане на всички нови колони, така че да са лесни за работа (от човек; това е козметична промяна).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Трябва да изпълните целия код за [тетрадката за анализ](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (след като сте изпълнили [тетрадката за филтриране](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) за да генерирате Hotel_Reviews_Filtered.csv файл).

Обобщение на стъпките:

1. Файлът с оригиналния набор от данни **Hotel_Reviews.csv** беше разгледан в предишния урок с помощта на [тетрадката за изследване](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv беше филтриран с помощта на [тетрадката за филтриране](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) в резултат на което се получи **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv беше обработен от [тетрадката за анализ на настроенията](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) в резултат на което се получи **Hotel_Reviews_NLP.csv**
4. Използвайте Hotel_Reviews_NLP.csv в предизвикателството по NLP по-долу

### Заключение

В началото разполагахте с набор от данни с колони и данни, но не всичко в него можеше да бъде проверено или използвано. Проучихте данните, отфилтрирахте ненужното, преобразувахте етикетите в нещо полезно, изчислихте собствени средни стойности, добавихте колони с данни за настроенията и, надяваме се, научихте интересни неща за обработката на естествен текст.

## [Тест след лекцията](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Предизвикателство

След като вече сте анализирали настроенията в набора си от данни, вижте дали можете да използвате стратегиите, научени в тази учебна програма (може би клъстеризация?) за да определите закономерностите в настроенията. 

## Преглед и самостоятелно изучаване

Преминете през [този учебен модул Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) за да научите повече и да използвате различни инструменти за изследване на настроенията в текст.
## Задание 

[Опитайте с друг набор от данни](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от отговорност**:
Този документ е преведен с помощта на AI преводачески услуга [Co-op Translator](https://github.com/Azure/co-op-translator). Въпреки че се стремим към точност, моля имайте предвид, че автоматизираните преводи могат да съдържат грешки или неточности. Оригиналният документ на неговия роден език трябва да се счита за авторитетен източник. За критична информация се препоръчва професионален човешки превод. Ние не носим отговорност за каквито и да е недоразумения или неправилни тълкувания, произтичащи от използването на този превод.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->