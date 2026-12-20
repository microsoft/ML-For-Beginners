# Анализ тональности отзывов об отелях

Теперь, когда вы подробно изучили набор данных, пора отфильтровать столбцы и применить к данным методы NLP, чтобы получить новые сведения об отелях.

## [Тест перед уроком](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Операции фильтрации и анализа тональности

Как вы, вероятно, заметили, в наборе данных есть несколько проблем. Некоторые столбцы заполнены бесполезной информацией, другие, похоже, содержат ошибки. Даже если данные верны, неясно, как они были получены, и проверить ответы самостоятельно невозможно.

## Упражнение: дополнительная обработка данных

Ещё немного очистите данные. Добавьте столбцы, которые пригодятся позже, измените значения в других столбцах и полностью удалите некоторые столбцы.

1. Первичная обработка столбцов

   1. Удалите `lat` и `lng`

   2. Замените `Hotel_Address` значения на следующие (если адрес содержит название города и страны, замените его на название города и страны).

      В наборе данных есть только следующие города и страны:

      Амстердам, Нидерланды

      Барселона, Испания

      Лондон, Соединённое Королевство

      Милан, Италия

      Париж, Франция

      Вена, Австрия 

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

      Теперь можно запрашивать данные по странам:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Амстердам, Нидерланды |    105     |
      | Барселона, Испания       |    211     |
      | Лондон, Соединённое Королевство |    400     |
      | Милан, Италия           |    162     |
      | Париж, Франция          |    458     |
      | Вена, Австрия        |    158     |

2. Обработайте столбцы с метаданными и отзывами об отелях

  1. Удалите `Additional_Number_of_Scoring`

  1. Замените `Total_Number_of_Reviews` на общее количество отзывов об этом отеле, фактически присутствующих в наборе данных 

  1. Замените `Average_Score` на оценку, рассчитанную нами самостоятельно

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Обработайте столбцы с отзывами

   1. Удалите `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` и `days_since_review`

   2. Оставьте `Reviewer_Score`, `Negative_Review`, а также `Positive_Review` без изменений,
     
   3. Оставьте `Tags` пока

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Обработайте столбцы с данными об авторах отзывов

  1. Удалите `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Оставьте `Reviewer_Nationality`

### Столбцы с тегами

Столбец `Tag` проблематичен, так как представляет собой список (в текстовом виде) в столбце. К сожалению, порядок и количество подразделов в этом столбце не всегда одинаковы. Человеку сложно определить нужные фразы, поскольку здесь 515 000 строк и 1427 отелей, у каждого из которых немного различается набор вариантов, доступных автору отзыва. Здесь и проявляется сила NLP. Можно просканировать текст, найти наиболее распространённые фразы и подсчитать их количество.

К сожалению, нас интересуют не отдельные слова, а фразы из нескольких слов (например, *Деловая поездка*). Запуск алгоритма подсчёта частотности многословных фраз на таком объёме данных (6 762 646 слов) может занять очень много времени, и, не изучив данные, можно решить, что этих затрат не избежать. Здесь пригодится исследовательский анализ данных: вы уже видели примеры тегов, например `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , и можете задаться вопросом, можно ли значительно сократить объём обработки. К счастью, можно, но сначала нужно выполнить несколько шагов, чтобы определить интересующие нас теги.

### Фильтрация тегов

Помните, что цель этого набора данных — добавить тональность и столбцы, которые помогут выбрать лучший отель (для себя или, возможно, для клиента, поручившего вам создать бота для рекомендаций отелей). Нужно решить, полезны ли теги в итоговом наборе данных. Вот один из вариантов интерпретации (если бы набор данных предназначался для других целей, набор тегов мог бы быть иным/из выбранных тегов):

1. Тип поездки имеет значение, поэтому его нужно оставить
2. Тип группы гостей важен, поэтому его нужно оставить
3. Тип номера, люкса или студии, в которой остановился гость, не имеет значения (ведь во всех отелях в основном одинаковые номера)
4. Устройство, с которого отправили отзыв, не имеет значения
5. Количество ночей, проведённых автором отзыва *может* иметь значение, если считать, что чем дольше гость останавливался, тем больше ему понравился отель, но это довольно натянутое предположение и, вероятно, оно не имеет значения

Итак, **оставьте два типа тегов, а остальные удалите**.

Сначала не нужно подсчитывать теги, пока они не приведены к более удобному формату, то есть необходимо удалить квадратные скобки и кавычки. Это можно сделать несколькими способами, но лучше выбрать самый быстрый, поскольку обработка большого объёма данных может занять много времени. К счастью, pandas позволяет легко выполнить каждый из этих шагов.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Каждый тег будет выглядеть примерно так: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Затем возникает проблема. В некоторых отзывах, то есть строках, есть 5 столбцов, в других — 3, а в некоторых — 6. Это связано с тем, как был создан набор данных, и исправить это сложно. Нужно подсчитать частоту каждой фразы, но в каждом отзыве они расположены в разном порядке, поэтому подсчёт может быть неточным, а отелю может не достаться заслуженный им тег.

Вместо этого вы воспользуетесь разным порядком тегов: каждый тег состоит из нескольких слов, а сами теги разделены запятыми! Проще всего создать 6 временных столбцов и поместить каждый тег в столбец, соответствующий его порядку. Затем можно объединить эти 6 столбцов в один большой столбец и применить `value_counts()` метод к полученному столбцу. Выведя результат, вы увидите, что обнаружено 2428 уникальных тегов. Вот небольшой пример:

| Тег                            | Количество  |
| ------------------------------ | ------ |
| Поездка на отдых                   | 417778 |
| Отправлено с мобильного устройства | 307640 |
| Пара                         | 252294 |
| Останавливался на 1 ночь                 | 193645 |
| Останавливался на 2 ночи                | 133937 |
| Путешественник-одиночка                  | 108545 |
| Останавливался на 3 ночи                | 95821  |
| Деловая поездка                  | 82939  |
| Группа                          | 65392  |
| Семья с маленькими детьми     | 61015  |
| Останавливался на 4 ночи                | 47817  |
| Двухместный номер                    | 35207  |
| Стандартный двухместный номер           | 32248  |
| Улучшенный двухместный номер           | 31393  |
| Семья со взрослыми детьми     | 26349  |
| Двухместный номер Делюкс             | 24823  |
| Двухместный номер с двуспальной кроватью или двумя отдельными кроватями            | 22393  |
| Останавливался на 5 ночей                | 20845  |
| Стандартный двухместный номер с двуспальной кроватью или двумя отдельными кроватями   | 17483  |
| Классический двухместный номер            | 16989  |
| Улучшенный двухместный номер с двуспальной кроватью или двумя отдельными кроватями   | 13570  |
| 2 номера                        | 12393  |

Некоторые распространённые теги, например `Submitted from a mobile device` нам не нужны, поэтому разумно удалить их до подсчёта частоты фраз. Однако эта операция выполняется так быстро, что их можно оставить и просто не учитывать.

### Удаление тегов о продолжительности проживания

Удаление этих тегов — первый шаг, который немного сокращает общее количество тегов, подлежащих рассмотрению. Обратите внимание: вы не удаляете их из набора данных, а лишь исключаете из подсчёта значений, которые нужно/сохранить в наборе данных отзывов.

| Продолжительность проживания   | Количество  |
| ---------------- | ------ |
| Останавливался на 1 ночь   | 193645 |
| Останавливался на 2 ночи | 133937 |
| Останавливался на 3 ночи  | 95821  |
| Останавливался на 4 ночи | 47817  |
| Останавливался на 5 ночей  | 20845  |
| Останавливался на 6 ночей | 9776   |
| Останавливался на 7 ночей  | 7399   |
| Останавливался на 8 ночей | 2502   |
| Останавливался на 9 ночей  | 1293   |
| ...              | ...    |

Существует огромное разнообразие номеров, люксов, студий, апартаментов и так далее. Все они означают примерно одно и то же и для вас не важны, поэтому исключите их из рассмотрения.

| Тип номера                  | Количество |
| ----------------------------- | ----- |
| Двухместный номер                   | 35207 |
| Стандартный двухместный номер         | 32248 |
| Улучшенный двухместный номер          | 31393 |
| Двухместный номер Делюкс           | 24823 |
| Двухместный номер с двуспальной кроватью или двумя отдельными кроватями           | 22393 |
| Стандартный двухместный номер с двуспальной кроватью или двумя отдельными кроватями | 17483 |
| Классический двухместный номер           | 16989 |
| Улучшенный двухместный номер с двуспальной кроватью или двумя отдельными кроватями | 13570 |

Наконец, и это замечательно (поскольку обработка почти не потребовалась), у вас останутся следующие *полезные* теги:

| Тег                                           | Количество  |
| --------------------------------------------- | ------ |
| Поездка на отдых                                  | 417778 |
| Пара                                        | 252294 |
| Путешественник-одиночка                                | 108545 |
| Деловая поездка                                 | 82939  |
| Группа (в сочетании с тегом «Путешественники с друзьями») | 67535  |
| Семья с маленькими детьми                    | 61015  |
| Семья со взрослыми детьми                   | 26349  |
| С питомцем                                   | 1405   |

Можно утверждать, что `Travellers with friends` это то же самое, что и `Group` примерно, и было бы вполне разумно объединить эти два тега, как показано выше. Код для определения нужных тегов находится в [блокноте Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Последний шаг — создать новые столбцы для каждого из этих тегов. Затем для каждой строки с отзывом, если значение в столбце `Tag` совпадает с одним из новых столбцов, добавьте 1, а если нет — 0. В результате получится подсчёт того, сколько авторов отзывов выбрали этот отель (в целом) например, для деловой или туристической поездки либо для поездки с питомцем. Эта информация пригодится при рекомендации отеля.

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

### Сохраните файл

Наконец, сохраните текущий набор данных под новым именем.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Операции анализа тональности

В этом заключительном разделе вы примените анализ тональности к столбцам с отзывами и сохраните результаты в наборе данных.

## Упражнение: загрузка и сохранение отфильтрованных данных

Обратите внимание: теперь вы загружаете отфильтрованный набор данных, сохранённый в предыдущем разделе, **а не** исходный набор данных.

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

### Удаление стоп-слов

Если запустить анализ тональности для столбцов с отрицательными и положительными отзывами, это может занять много времени. На мощном тестовом ноутбуке с быстрым процессором проверка заняла 12–14 минут в зависимости от использованной библиотеки анализа тональности. Это (довольно) долго, поэтому стоит выяснить, можно ли ускорить процесс. 

Удаление стоп-слов — распространённых английских слов, не влияющих на тональность предложения, — это первый шаг. После их удаления анализ тональности должен выполняться быстрее, но его точность не должна снизиться (поскольку стоп-слова не влияют на тональность, но замедляют анализ). 

Самый длинный отрицательный отзыв содержал 395 слов, а после удаления стоп-слов в нём осталось 195 слов.

Удаление стоп-слов также выполняется быстро: на тестовом устройстве удаление стоп-слов из двух столбцов с отзывами для 515 000 строк заняло 3,3 секунды. У вас это может занять немного больше или меньше времени в зависимости от скорости процессора, объёма оперативной памяти, наличия SSD и других факторов. Поскольку операция сравнительно быстрая, её стоит выполнять, если она ускоряет анализ тональности.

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

### Выполнение анализа тональности

Теперь нужно рассчитать тональность для столбцов с отрицательными и положительными отзывами и сохранить результаты в двух новых столбцах. Результат анализа тональности нужно сравнить с оценкой автора для того же отзыва. Например, если анализ определил, что тональность отрицательного отзыва равна 1 (крайне положительной тональности) а тональность положительного отзыва тоже равна 1, но автор поставил отелю самую низкую оценку, значит, либо текст отзыва не соответствует оценке, либо анализатор не смог правильно определить тональность. Некоторые оценки тональности могут оказаться совершенно неверными, и часто этому будет объяснение: например, отзыв может быть крайне саркастичным — «Конечно, мне ОЧЕНЬ ПОНРАВИЛОСЬ спать в комнате без отопления», — а анализатор сочтёт его положительным, хотя человек сразу поймёт, что это сарказм. 

В NLTK доступны различные анализаторы тональности, с которыми можно поэкспериментировать: попробуйте заменить один анализатор другим и проверить, насколько изменится точность. Здесь используется анализ тональности VADER.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: лаконичная модель анализа тональности текста в социальных сетях на основе правил. Восьмая международная конференция по веб-журналам и социальным медиа (ICWSM-14). Энн-Арбор, штат Мичиган, июнь 2014 года.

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

Позже, когда будете готовы вычислить тональность, можно применить этот метод к каждому отзыву следующим образом:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

На моём компьютере это занимает около 120 секунд, но на разных компьютерах время будет отличаться. Если хотите вывести результаты на экран и проверить, соответствует ли оценка тональности отзыву:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Перед использованием файла в задании осталось сделать последнее: сохранить его! Также стоит переставить все новые столбцы так, чтобы с ними было проще работать (человеку; это лишь косметическое изменение).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Вам следует выполнить весь код для [блокнота анализа](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (после того, как вы выполнили [блокнот фильтрации](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) чтобы создать файл Hotel_Reviews_Filtered.csv-файл).

Итак, последовательность действий следующая:

1. Исходный файл набора данных **Hotel_Reviews.csv** рассматривается в предыдущем уроке с помощью [блокнота для исследования данных](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv фильтруется с помощью [блокнота фильтрации](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) в результате получается **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv обрабатывается с помощью [блокнота анализа тональности](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) в результате получается **Hotel_Reviews_NLP.csv**
4. Используйте Hotel_Reviews_NLP.csv в приведённом ниже задании по NLP

### Заключение

В начале у вас был набор данных со столбцами и данными, но проверить или использовать можно было не всё. Вы исследовали данные, отфильтровали ненужное, преобразовали теги во что-то полезное, вычислили собственные средние значения, добавили несколько столбцов с оценками тональности и, надеюсь, узнали кое-что интересное об обработке текста на естественном языке.

## [Тест после лекции](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Задание

Теперь, когда вы проанализировали тональность набора данных, попробуйте применить стратегии, изученные в этой программе (например, кластеризацию?) чтобы выявить закономерности, связанные с тональностью. 

## Повторение и самостоятельное изучение

Пройдите [этот модуль Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) чтобы узнать больше и изучить тональность текста с помощью различных инструментов.
## Задание 

[Попробуйте другой набор данных](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от ответственности**:
Этот документ был переведен с использованием сервиса машинного перевода [Co-op Translator](https://github.com/Azure/co-op-translator). Несмотря на наши усилия по обеспечению точности, имейте в виду, что автоматический перевод может содержать ошибки или неточности. Оригинальный документ на его исходном языке следует считать авторитетным источником. Для получения критически важной информации рекомендуется обратиться к профессиональному человеческому переводу. Мы не несем ответственности за любые недоразумения или неправильные толкования, возникшие в результате использования этого перевода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->