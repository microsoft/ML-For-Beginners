# Анализа сентимента рецензија хотела

Сада када сте детаљно истражили скуп података, време је да филтрирате колоне, а затим примените НЛП технике на скуп података како бисте стекли нове увиде о хотелима.

## [Квиз пре предавања](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Операције филтрирања и анализе сентимента

Као што сте вероватно приметили, скуп података има неколико проблема. Неке колоне су попуњене бескорисним информацијама, док друге делују нетачно. Ако су тачне, није јасно како су израчунате, а одговори се не могу независно проверити сопственим прорачунима.

## Вежба: још мало обраде података

Још мало очистите податке. Додајте колоне које ће касније бити корисне, промените вредности у другим колонама и потпуно уклоните одређене колоне.

1. Почетна обрада колона

   1. Уклоните `lat` и `lng`

   2. замените `Hotel_Address` вредности следећим вредностима (ако адреса садржи назив града и државу, замените је само називом града и државе).

      Ово су једини градови и државе у скупу података:

      Амстердам, Холандија

      Барселона, Шпанија

      Лондон, Уједињено Краљевство

      Милан, Италија

      Париз, Француска

      Беч, Аустрија 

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

      Сада можете да упитујете податке на нивоу државе:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Амстердам, Холандија |    105     |
      | Барселона, Шпанија       |    211     |
      | Лондон, Уједињено Краљевство |    400     |
      | Милан, Италија           |    162     |
      | Париз, Француска          |    458     |
      | Беч, Аустрија        |    158     |

2. Обрадите колоне метапрегледа хотела

  1. Уклоните `Additional_Number_of_Scoring`

  1. Замените `Total_Number_of_Reviews` укупним бројем рецензија тог хотела које се заправо налазе у скупу података 

  1. Замените `Average_Score` сопственим израчунатим резултатом

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Обрадите колоне рецензија

   1. Уклоните `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` и `days_since_review`

   2. Задржите `Reviewer_Score`, `Negative_Review`, и `Positive_Review` такве какве јесу,
     
   3. Задржите `Tags` за сада

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Обрадите колоне рецензената

  1. Уклоните `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Задржите `Reviewer_Nationality`

### Колоне са ознакама

Колона `Tag` је проблематична јер је у питању листа (у текстуалном облику) сачувана у колони. Нажалост, редослед и број пододељака у овој колони нису увек исти. Човеку је тешко да препозна релевантне фразе, јер постоји 515.000 редова и 1.427 хотела, а сваки има помало другачије опције које рецензент може да изабере. Ту НЛП долази до изражаја. Можете да прегледате текст, пронађете најчешће фразе и пребројите их.

Нажалост, не занимају нас појединачне речи, већ вишечлане фразе (нпр. *Пословно путовање*). Покретање алгоритма за расподелу учесталости вишечланих фраза на толикој количини података (6.762.646 речи) могло би да одузме изузетно много времена, али без прегледа података деловало би да је то неопходан трошак. Ту је корисна истраживачка анализа података, јер сте видели узорак ознака као што је `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , па можете да се запитате да ли је могуће знатно смањити количину обраде коју треба обавити. Срећом, могуће је — али најпре треба да следите неколико корака како бисте утврдили које су ознаке релевантне.

### Филтрирање ознака

Имајте на уму да је циљ скупа података да дода сентимент и колоне које ће вам помоћи да изаберете најбољи хотел (за себе или, можда, за клијента који вас је задужио да направите бота за препоруке хотела). Треба да се запитате да ли су ознаке корисне у коначном скупу података. Ево једног тумачења (ако вам је скуп података потребан у друге сврхе, можда би требало задржати друге ознаке/изван избора):

1. Врста путовања је релевантна и треба је задржати
2. Врста групе гостију је важна и треба је задржати
3. Врста собе, апартмана или студија у којем је гост одсео није релевантна (сви хотели углавном имају исте собе)
4. Уређај са ког је послата рецензија није релевантан
5. Број ноћења рецензента *може* бити релевантан ако бисте дуже боравке повезали са већим задовољством хотелом, али то је натегнуто и вероватно није релевантно

Укратко, **задржите две врсте ознака, а остале уклоните**.

Прво, не желите да пребројавате ознаке док не буду у одговарајућем формату, што значи да треба уклонити угласте заграде и наводнике. То можете урадити на више начина, али желите најбржи, јер обрада велике количине података може дуго да траје. Срећом, pandas нуди једноставан начин да обавите сваки од ових корака.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Свака ознака постаје нешто попут: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Затим наилазимо на проблем. Неке рецензије, односно редови, имају 5 колона, неке 3, а неке 6. То је последица начина на који је скуп података направљен и тешко га је исправити. Желите да пребројите учесталост сваке фразе, али њихов редослед се разликује у свакој рецензији, па број може бити погрешан, а хотел можда неће добити ознаку коју заслужује.

Уместо тога, искористићете различит редослед у своју корист, јер се свака ознака састоји од више речи, али је и одвојена зарезом! Најједноставнији начин је да направите 6 привремених колона и сваку ознаку уметнете у колону која одговара њеном редоследу у ознаци. Затим можете спојити 6 колона у једну велику колону и применити `value_counts()` метод на добијену колону. Када то прикажете, видећете да постоје 2.428 јединствених ознака. Ево малог узорка:

| Ознака                            | Број  |
| ------------------------------ | ------ |
| Путовање ради одмора                   | 417778 |
| Послато са мобилног уређаја | 307640 |
| Пар                         | 252294 |
| Боравак од 1 ноћења                 | 193645 |
| Боравак од 2 ноћења                | 133937 |
| Путник који путује сам                  | 108545 |
| Боравак од 3 ноћења                | 95821  |
| Пословно путовање                  | 82939  |
| Група                          | 65392  |
| Породица са малом децом     | 61015  |
| Боравак од 4 ноћења                | 47817  |
| Двокреветна соба                    | 35207  |
| Стандардна двокреветна соба           | 32248  |
| Супериор двокреветна соба           | 31393  |
| Породица са старијом децом     | 26349  |
| Делукс двокреветна соба             | 24823  |
| Двокреветна соба са брачним или одвојеним креветима            | 22393  |
| Боравак од 5 ноћења                | 20845  |
| Стандардна двокреветна соба са брачним или одвојеним креветима   | 17483  |
| Класична двокреветна соба            | 16989  |
| Супериор двокреветна соба са брачним или одвојеним креветима   | 13570  |
| 2 собе                        | 12393  |

Неке уобичајене ознаке, као што су `Submitted from a mobile device` нам нису корисне, па би било паметно уклонити их пре бројања појављивања фраза. Међутим, то је толико брза операција да их можете оставити и занемарити.

### Уклањање ознака за дужину боравка

Уклањање ових ознака је први корак и незнатно смањује укупан број ознака које треба размотрити. Имајте на уму да их не уклањате из скупа података, већ само искључујете из бројања вредности које треба/задржати у скупу података рецензија.

| Дужина боравка   | Број  |
| ---------------- | ------ |
| Боравак од 1 ноћења   | 193645 |
| Боравак од 2 ноћења | 133937 |
| Боравак од 3 ноћења  | 95821  |
| Боравак од 4 ноћења | 47817  |
| Боравак од 5 ноћења  | 20845  |
| Боравак од 6 ноћења | 9776   |
| Боравак од 7 ноћења  | 7399   |
| Боравак од 8 ноћења | 2502   |
| Боравак од 9 ноћења  | 1293   |
| ...              | ...    |

Постоји огроман избор соба, апартмана, студија и слично. Све оне отприлике значе исто и нису вам релевантне, па их искључите из разматрања.

| Врста собе                  | Број |
| ----------------------------- | ----- |
| Двокреветна соба                   | 35207 |
| Стандардна двокреветна соба         | 32248 |
| Супериор двокреветна соба          | 31393 |
| Делукс двокреветна соба           | 24823 |
| Двокреветна соба са брачним или одвојеним креветима           | 22393 |
| Стандардна двокреветна соба са брачним или одвојеним креветима | 17483 |
| Класична двокреветна соба           | 16989 |
| Супериор двокреветна соба са брачним или одвојеним креветима | 13570 |

Коначно, и ово је дивно (јер није захтевало много обраде), остаће вам следеће *корисне* ознаке:

| Ознака                                           | Број  |
| --------------------------------------------- | ------ |
| Путовање ради одмора                                  | 417778 |
| Пар                                        | 252294 |
| Путник који путује сам                                | 108545 |
| Пословно путовање                                 | 82939  |
| Група (у комбинацији са путницима који су пријатељи) | 67535  |
| Породица са малом децом                    | 61015  |
| Породица са старијом децом                   | 26349  |
| Са кућним љубимцем                                   | 1405   |

Могло би се тврдити да је `Travellers with friends` исто што и `Group` мање-више, и било би разумно спојити те две ознаке као што је приказано изнад. Код за препознавање одговарајућих ознака налази се у [бележници Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Последњи корак је да направите нове колоне за сваку од ових ознака. Затим, за сваки ред рецензије, ако се `Tag` колона подудара са једном од нових колона, упишите 1, а ако се не подудара, упишите 0. Крајњи резултат ће показати колико је рецензената изабрало овај хотел (укупно) за, на пример, пословно или рекреативно путовање, или за боравак са кућним љубимцем; ово су корисне информације приликом препоручивања хотела.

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

### Сачувајте датотеку

На крају сачувајте скуп података у овом стању под новим именом.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Операције анализе сентимента

У овом последњем одељку применићете анализу сентимента на колоне рецензија и сачувати резултате у скупу података.

## Вежба: учитавање и чување филтрираних података

Имајте на уму да сада учитавате филтрирани скуп података који је сачуван у претходном одељку, **а не** изворни скуп података.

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

### Уклањање зауставних речи

Ако бисте покренули анализу сентимента над колонама негативних и позитивних рецензија, то би могло дуго да траје. Тестирање на снажном пробном лаптопу са брзим процесором трајало је 12–14 минута, у зависности од коришћене библиотеке за анализу сентимента. То је (прилично) дуго, па вреди проверити да ли се поступак може убрзати. 

Уклањање зауставних речи, односно уобичајених енглеских речи које не мењају сентимент реченице, представља први корак. Њиховим уклањањем анализа сентимента требало би да се извршава брже, али не и мање прецизно (јер зауставне речи не утичу на сентимент, али успоравају анализу). 

Најдужа негативна рецензија имала је 395 речи, али након уклањања зауставних речи има 195 речи.

Уклањање зауставних речи је такође брза операција: уклањање зауставних речи из 2 колоне рецензија и 515.000 редова трајало је 3,3 секунде на пробном уређају. У зависности од брзине процесора вашег уређаја, РАМ меморије, тога да ли имате SSD и других фактора, могло би да траје нешто краће или дуже. Пошто операција траје релативно кратко, вреди је обавити ако тиме убрзавате анализу сентимента.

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

### Извођење анализе сентимента

Сада треба да израчунате анализу сентимента за колоне негативних и позитивних рецензија и сачувате резултат у 2 нове колоне. Резултат анализе сентимента упоредићете са оценом рецензента за исту рецензију. На пример, ако анализа процени да негативна рецензија има сентимент 1 (изузетно позитиван сентимент) и да позитивна рецензија има сентимент 1, а рецензент је хотелу дао најнижу могућу оцену, онда се или текст рецензије не слаже са оценом или анализатор сентимента није исправно препознао сентимент. Очекујте да неке оцене сентимента буду потпуно погрешне, а то ће често бити објашњиво: рецензија може бити изузетно саркастична, на пример: „Наравно да сам ОБОЖАВАО да спавам у соби без грејања“, а анализатор сентимента ће то протумачити као позитиван сентимент, иако би човек који то прочита препознао сарказам. 

NLTK нуди различите анализаторе сентимента за упознавање; можете да их замените и проверите да ли је анализа сентимента мање или више прецизна. Овде се користи анализа сентимента VADER.

> Hutto, C.J. i Gilbert, E.E. (2014). VADER: Štedljiv model zasnovan na pravilima za analizu sentimenta u tekstu društvenih medija. Osma međunarodna konferencija o veb-dnevnicima i društvenim medijima (ICWSM-14). Ann Arbor, MI, jun 2014.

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

Kasnije u programu, kada budete spremni da izračunate sentiment, možete ga primeniti na svaku recenziju na sledeći način:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Ovo traje približno 120 sekundi na mom računaru, ali vreme će se razlikovati od računara do računara. Ako želite da odštampate rezultate i proverite da li se sentiment poklapa sa recenzijom:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Poslednje što treba da uradite sa datotekom pre nego što je upotrebite u izazovu jeste da je sačuvate! Trebalo bi i da razmotrite promenu redosleda svih novih kolona kako bi se s njima lakše radilo (ljudskom korisniku; ovo je samo kozmetička izmena).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Trebalo bi da pokrenete čitav kôd za [svesku za analizu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (nakon što pokrenete [svesku za filtriranje](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) da biste generisali Hotel_Reviews_Filtered.csv datoteku).

Da rezimiramo, koraci su:

1. Datoteka izvornog skupa podataka **Hotel_Reviews.csv** istražuje se u prethodnoj lekciji pomoću [istraživačke sveske](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv se filtrira pomoću [sveske za filtriranje](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) što daje **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv se obrađuje pomoću [sveske za analizu sentimenta](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) što daje **Hotel_Reviews_NLP.csv**
4. Upotrebite Hotel_Reviews_NLP.csv u NLP izazovu u nastavku

### Zaključak

Na početku ste imali skup podataka sa kolonama i podacima, ali nije sve moglo da se proveri ili upotrebi. Istražili ste podatke, uklonili ono što vam nije bilo potrebno, pretvorili oznake u nešto korisno, izračunali sopstvene proseke, dodali kolone sa sentimentom i, nadamo se, naučili nešto zanimljivo o obradi običnog teksta.

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Izazov

Sada kada ste analizirali sentiment u svom skupu podataka, pogledajte da li možete da primenite strategije koje ste naučili u ovom nastavnom programu (možda klasterovanje?) da biste utvrdili obrasce povezane sa sentimentom. 

## Pregled i samostalno učenje

Prođite kroz [ovaj Learn modul](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) da biste saznali više i koristili različite alate za istraživanje sentimenta u tekstu.
## Zadatak 

[Isprobajte drugi skup podataka](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Изјава о одрицању одговорности**:
Овај документ је преведен коришћењем услуге за аутоматски превод [Co-op Translator](https://github.com/Azure/co-op-translator). Иако тежимо тачности, имајте у виду да аутоматски преводи могу садржати грешке или нетачности. Оригинални документ на његовом изворном језику треба сматрати ауторитативним извором. За критичне информације препоручује се професионални људски превод. Нисмо одговорни за било каква неспоразума или погрешна тумачења која произилазе из коришћења овог превода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->