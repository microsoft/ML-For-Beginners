# Аналіз тональності відгуків про готелі

Тепер, коли ви детально ознайомилися з набором даних, час відфільтрувати стовпці, а потім застосувати до набору даних методи NLP, щоб отримати нові відомості про готелі.

## [Тест перед лекцією](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Операції фільтрування й аналізу тональності

Як ви, мабуть, помітили, у наборі даних є кілька проблем. Деякі стовпці заповнені непотрібною інформацією, інші, здається, містять помилки. Якщо ж дані правильні, незрозуміло, як їх обчислили, а перевірити результати самостійними обчисленнями неможливо.

## Вправа: додаткова обробка даних

Ще трохи очистьте дані. Додайте стовпці, які стануть у пригоді пізніше, змініть значення в інших стовпцях і повністю видаліть деякі стовпці.

1. Початкова обробка стовпців

   1. Видаліть `lat` і `lng`

   2. Замініть `Hotel_Address` значення на такі значення (якщо адреса містить назву міста й країни, замініть її лише на місто та країну).

      У наборі даних є лише такі міста й країни:

      Амстердам, Нідерланди

      Барселона, Іспанія

      Лондон, Велика Британія

      Мілан, Італія

      Париж, Франція

      Відень, Австрія 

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

      Тепер можна виконувати запити на рівні країн:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Амстердам, Нідерланди |    105     |
      | Барселона, Іспанія       |    211     |
      | Лондон, Велика Британія |    400     |
      | Мілан, Італія           |    162     |
      | Париж, Франція          |    458     |
      | Відень, Австрія        |    158     |

2. Обробіть стовпці метаоцінок готелів

  1. Видаліть `Additional_Number_of_Scoring`

  1. Замініть `Total_Number_of_Reviews` на загальну кількість відгуків про цей готель, які фактично є в наборі даних 

  1. Замініть `Average_Score` на обчислену нами оцінку

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Обробіть стовпці відгуків

   1. Видаліть `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` і `days_since_review`

   2. Залиште `Reviewer_Score`, `Negative_Review`, а також `Positive_Review` без змін,
     
   3. Залиште `Tags` поки що

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Обробіть стовпці рецензентів

  1. Видаліть `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Залиште `Reviewer_Nationality`

### Стовпці тегів

Стовпець `Tag` має проблемний формат: це список (у текстовому вигляді) у стовпці. На жаль, порядок і кількість підрозділів у цьому стовпці не завжди однакові. Людині важко визначити потрібні фрази, адже тут 515 000 рядків і 1427 готелів, а в кожного готелю трохи відрізняється набір варіантів, які міг вибрати рецензент. Саме тут NLP показує свої переваги. Можна просканувати текст, знайти найпоширеніші фрази та підрахувати їхню кількість.

На жаль, нас цікавлять не окремі слова, а фрази з кількох слів (наприклад, *Ділова поїздка*). Запуск алгоритму підрахунку частотності багатослівних фраз на такому обсязі даних (6 762 646 слів) може забрати надзвичайно багато часу, але без перегляду даних видається, що таких витрат не уникнути. Тут стає в пригоді дослідницький аналіз даних: побачивши приклади тегів, як-от `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , можна замислитися, чи реально значно скоротити обсяг обробки. На щастя, це можливо, але спершу потрібно виконати кілька кроків, щоб визначити потрібні теги.

### Фільтрування тегів

Пам’ятайте, що мета набору даних — додати тональність і стовпці, які допоможуть вам вибрати найкращий готель (для себе або для клієнта, який доручив вам створити бота для рекомендації готелів). Потрібно вирішити, чи будуть теги корисними в остаточному наборі даних. Ось один із варіантів тлумачення (якщо вам потрібен набір даних для інших цілей, можна залишити інші теги/з-поміж вибраних):

1. Тип поїздки важливий, тож його слід залишити
2. Тип групи гостей важливий, тож його слід залишити
3. Тип номера, люкса чи студії, у якому зупинився гість, не має значення (адже в усіх готелях номери загалом однакові)
4. Пристрій, з якого надіслали відгук, не має значення
5. Кількість ночей, які прожив рецензент, *може* мати значення, якщо припустити, що тим, кому готель подобався більше, властиво зупинятися довше. Але це сумнівне припущення, тож, найімовірніше, цей параметр не має значення

Підсумовуючи, **залиште два види тегів, а решту видаліть**.

Спершу не потрібно підраховувати теги, доки вони не матимуть зручнішого формату, а отже, слід прибрати квадратні дужки та лапки. Це можна зробити кількома способами, але оберіть найшвидший, адже обробка великого обсягу даних може забрати багато часу. На щастя, у pandas є простий спосіб виконати кожен із цих кроків.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Кожен тег матиме приблизно такий вигляд: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Далі виникає проблема. У деяких відгуках, або рядках, є 5 стовпців, у деяких — 3, а в інших — 6. Так склалося через спосіб створення набору даних, і це важко виправити. Потрібно підрахувати частотність кожної фрази, але в кожному відгуку вони розташовані в різному порядку, тож підрахунок може бути неточним, а готель може не отримати тег, на який заслуговує.

Натомість використайте різний порядок собі на користь: кожен тег складається з кількох слів, але також відокремлений комою! Найпростіший спосіб — створити 6 тимчасових стовпців і вставити в кожен тег у стовпець, що відповідає його порядковому номеру. Потім можна об’єднати 6 стовпців в один великий стовпець і застосувати до нього метод `value_counts()` до отриманого стовпця. Якщо вивести результат, побачите, що є 2428 унікальних тегів. Ось невеликий приклад:

| Тег                            | Кількість  |
| ------------------------------ | ------ |
| Відпочинкова поїздка                   | 417778 |
| Надіслано з мобільного пристрою | 307640 |
| Пара                         | 252294 |
| Зупинявся(-лася) на 1 ніч                 | 193645 |
| Зупинявся(-лася) на 2 ночі                | 133937 |
| Мандрівник(-ця) сам(-а)                  | 108545 |
| Зупинявся(-лася) на 3 ночі                | 95821  |
| Ділова поїздка                  | 82939  |
| Група                          | 65392  |
| Сім’я з малими дітьми     | 61015  |
| Зупинявся(-лася) на 4 ночі                | 47817  |
| Двомісний номер                    | 35207  |
| Стандартний двомісний номер           | 32248  |
| Покращений двомісний номер           | 31393  |
| Сім’я зі старшими дітьми     | 26349  |
| Двомісний номер делюкс             | 24823  |
| Двомісний номер із двома окремими ліжками            | 22393  |
| Зупинявся(-лася) на 5 ночей                | 20845  |
| Стандартний двомісний номер із двома окремими ліжками   | 17483  |
| Класичний двомісний номер            | 16989  |
| Покращений двомісний номер із двома окремими ліжками   | 13570  |
| 2 номери                        | 12393  |

Деякі поширені теги, як-от `Submitted from a mobile device` нам не потрібні, тож, можливо, варто видалити їх перед підрахунком частотності фраз. Але ця операція виконується так швидко, що їх можна залишити й просто не враховувати.

### Видалення тегів із тривалістю перебування

Видалення цих тегів — перший крок, який трохи скорочує загальну кількість тегів для розгляду. Зверніть увагу: їх не видаляють із набору даних, а лише виключають із підрахунку значень, які потрібно/залишити в наборі даних відгуків.

| Тривалість перебування   | Кількість  |
| ---------------- | ------ |
| Зупинявся(-лася) на 1 ніч   | 193645 |
| Зупинявся(-лася) на 2 ночі | 133937 |
| Зупинявся(-лася) на 3 ночі  | 95821  |
| Зупинявся(-лася) на 4 ночі | 47817  |
| Зупинявся(-лася) на 5 ночей  | 20845  |
| Зупинявся(-лася) на 6 ночей | 9776   |
| Зупинявся(-лася) на 7 ночей  | 7399   |
| Зупинявся(-лася) на 8 ночей | 2502   |
| Зупинявся(-лася) на 9 ночей  | 1293   |
| ...              | ...    |

Є безліч різновидів номерів, люксів, студій, апартаментів тощо. Усі вони означають приблизно одне й те саме й не мають для вас значення, тож виключіть їх із розгляду.

| Тип номера                  | Кількість |
| ----------------------------- | ----- |
| Двомісний номер                   | 35207 |
| Стандартний двомісний номер         | 32248 |
| Покращений двомісний номер          | 31393 |
| Двомісний номер делюкс           | 24823 |
| Двомісний номер із двома окремими ліжками           | 22393 |
| Стандартний двомісний номер із двома окремими ліжками | 17483 |
| Класичний двомісний номер           | 16989 |
| Покращений двомісний номер із двома окремими ліжками | 13570 |

Нарешті, і це чудово, (адже обробки знадобилося зовсім небагато), залишаться такі *корисні* теги:

| Тег                                           | Кількість  |
| --------------------------------------------- | ------ |
| Відпочинкова поїздка                                  | 417778 |
| Пара                                        | 252294 |
| Мандрівник(-ця) сам(-а)                                | 108545 |
| Ділова поїздка                                 | 82939  |
| Група (разом із категорією «Подорожували з друзями») | 67535  |
| Сім’я з малими дітьми                    | 61015  |
| Сім’я зі старшими дітьми                   | 26349  |
| З домашнім улюбленцем                                   | 1405   |

Можна стверджувати, що `Travellers with friends` це те саме, що й `Group` приблизно, і цілком доречно об’єднати їх, як зазначено вище. Код для визначення потрібних тегів міститься в [ноутбуці Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Останній крок — створити нові стовпці для кожного з цих тегів. Потім у кожному рядку відгуку, якщо значення стовпця `Tag` збігається з одним із нових стовпців, додайте 1, а якщо ні — додайте 0. У результаті отримаємо кількість рецензентів, які вибрали цей готель (загалом) наприклад, для ділової чи відпочинкової поїздки або для подорожі з домашнім улюбленцем. Це корисна інформація для рекомендації готелю.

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

### Збережіть файл

Нарешті, збережіть поточний набір даних під новою назвою.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Операції аналізу тональності

У цьому останньому розділі ви застосуєте аналіз тональності до стовпців із відгуками та збережете результати в наборі даних.

## Вправа: завантаження та збереження відфільтрованих даних

Зверніть увагу: тепер ви завантажуєте відфільтрований набір даних, збережений у попередньому розділі, **а не** початковий набір даних.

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

### Видалення стоп-слів

Аналіз тональності стовпців із негативними та позитивними відгуками може тривати довго. Під час тестування на потужному ноутбуці з швидким процесором це займало від 12 до 14 хвилин — залежно від використаної бібліотеки для аналізу тональності. Це (доволі) довго, тож варто з’ясувати, чи можна пришвидшити процес. 

Перший крок — видалити стоп-слова, тобто поширені англійські слова, які не змінюють тональність речення. Після їх видалення аналіз тональності має виконуватися швидше, але не менш точно (оскільки стоп-слова не впливають на тональність, але сповільнюють аналіз). 

Найдовший негативний відгук містив 395 слів, але після видалення стоп-слів у ньому залишилося 195 слів.

Видалення стоп-слів також виконується швидко: на тестовому пристрої обробка двох стовпців відгуків у 515 000 рядках тривала 3,3 секунди. У вас це може зайняти трохи більше або менше часу залежно від швидкості процесора, обсягу оперативної пам’яті, наявності SSD та інших чинників. Оскільки ця операція коротка, її варто виконати, якщо вона пришвидшує аналіз тональності.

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

### Виконання аналізу тональності

Тепер обчисліть тональність відгуків для обох стовпців — негативного й позитивного — та збережіть результат у 2 нових стовпцях. Перевірити результат аналізу тональності можна, порівнявши його з оцінкою рецензента за той самий відгук. Наприклад, якщо аналіз визначить тональність негативного відгуку як 1 (надзвичайно позитивну) і тональність позитивного відгуку також як 1, але рецензент поставив готелю найнижчу оцінку, то або текст відгуку не відповідає оцінці, або аналізатор не зміг правильно розпізнати тональність. Очікуйте, що деякі оцінки тональності будуть зовсім неправильними, і часто цьому буде пояснення. Наприклад, відгук може бути вкрай саркастичним: «Звісно, мені ДУЖЕ сподобалося спати в кімнаті без опалення», а аналізатор вирішить, що тональність позитивна, хоча людина зрозуміла б, що це сарказм. 

NLTK пропонує різні аналізатори тональності, з якими можна поекспериментувати: їх можна замінювати й перевіряти, чи точніший результат. Тут використовується аналізатор тональності VADER.

> Гатто, К. Дж. та Гілберт, Е. Е. (2014). VADER: ощадлива модель на основі правил для аналізу тональності текстів у соціальних мережах. Восьма міжнародна конференція з веблогів і соціальних медіа (ICWSM-14). Анн-Арбор, штат Мічиган, червень 2014 року.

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

Пізніше у своїй програмі, коли будете готові обчислити тональність, застосуйте цей метод до кожного відгуку так:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

На моєму комп’ютері це займає приблизно 120 секунд, але час може відрізнятися на різних комп’ютерах. Якщо хочете вивести результати й перевірити, чи відповідає тональність відгуку:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Останнє, що потрібно зробити з файлом перед використанням у завданні, — зберегти його! Також варто впорядкувати всі нові стовпці, щоб із ними було зручно працювати (для людини це косметична зміна).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Вам слід виконати весь код для [ноутбука аналізу](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (після того, як ви запустили [ноутбук фільтрації](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) щоб створити файл Hotel_Reviews_Filtered.csv).

Підсумовуючи, кроки такі:

1. Файл початкового набору даних **Hotel_Reviews.csv** досліджується в попередньому уроці за допомогою [ноутбука для дослідження](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv фільтрується за допомогою [ноутбука фільтрації](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) у результаті чого утворюється **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv обробляється за допомогою [ноутбука аналізу тональності](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) у результаті чого утворюється **Hotel_Reviews_NLP.csv**
4. Використайте Hotel_Reviews_NLP.csv у наведеному нижче завданні з NLP

### Висновок

На початку у вас був набір даних зі стовпцями та даними, але не все з них можна було перевірити або використати. Ви дослідили дані, відфільтрували непотрібне, перетворили теги на щось корисне, обчислили власні середні значення, додали стовпці з тональністю і, сподіваємося, дізналися дещо цікаве про обробку тексту природною мовою.

## [Тест після лекції](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Завдання

Тепер, коли ви проаналізували тональність у своєму наборі даних, спробуйте застосувати стратегії, які ви засвоїли в цій навчальній програмі (наприклад, кластеризацію?) щоб виявити закономірності, пов’язані з тональністю. 

## Огляд і самостійне опрацювання

Пройдіть [цей навчальний модуль Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) щоб дізнатися більше та скористатися різними інструментами для дослідження тональності тексту.
## Завдання 

[Спробуйте інший набір даних](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Відмова від відповідальності**:
Цей документ було перекладено за допомогою сервісу штучного інтелекту для перекладу [Co-op Translator](https://github.com/Azure/co-op-translator). Хоча ми прагнемо до точності, будь ласка, майте на увазі, що автоматичні переклади можуть містити помилки або неточності. Оригінальний документ рідною мовою слід вважати авторитетним джерелом. Для критично важливої інформації рекомендується професійний людський переклад. Ми не несемо відповідальності за будь-які непорозуміння або неправильні тлумачення, що виникли внаслідок використання цього перекладу.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->