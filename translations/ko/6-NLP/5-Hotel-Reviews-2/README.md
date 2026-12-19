# 호텔 리뷰 감성 분석

데이터 세트를 자세히 살펴보았으니, 이제 열을 필터링한 다음 NLP 기법을 데이터 세트에 적용해 호텔에 관한 새로운 정보를 얻어 보겠습니다.

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### 필터링 및 감성 분석 작업

아마 눈치채셨겠지만 데이터 세트에는 몇 가지 문제가 있습니다. 일부 열에는 쓸모없는 정보만 있고, 다른 열의 값은 잘못된 것처럼 보입니다. 값이 올바르더라도 어떻게 계산되었는지 알 수 없고, 직접 계산해 결과를 독립적으로 검증할 수도 없습니다.

## 실습: 데이터 조금 더 처리하기

데이터를 조금 더 정리해 보겠습니다. 나중에 유용하게 사용할 열을 추가하고, 다른 열의 값을 변경하고, 일부 열은 완전히 삭제합니다.

1. 초기 열 처리

   1. 삭제 `lat` 그리고 `lng`

   2. 다음 값으로 바꾸기 `Hotel_Address` 값을 다음 값으로 바꿉니다 (주소에 도시 이름과 국가 이름이 함께 있으면 도시와 국가만 남기도록 바꿉니다).

      데이터 세트에 있는 도시는 다음과 같습니다:

      암스테르담, 네덜란드

      바르셀로나, 스페인

      런던, 영국

      밀라노, 이탈리아

      파리, 프랑스

      빈, 오스트리아 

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

      이제 국가 수준의 데이터를 조회할 수 있습니다:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | 암스테르담, 네덜란드 |    105     |
      | 바르셀로나, 스페인       |    211     |
      | 런던, 영국 |    400     |
      | 밀라노, 이탈리아           |    162     |
      | 파리, 프랑스          |    458     |
      | 빈, 오스트리아        |    158     |

2. 호텔 메타 리뷰 열 처리

  1. 삭제 `Additional_Number_of_Scoring`

  1. 바꾸기 `Total_Number_of_Reviews` 해당 호텔의 리뷰 중 데이터 세트에 실제로 포함된 리뷰의 총개수로 

  1. 바꾸기 `Average_Score` 자체 계산한 점수로

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. 리뷰 열 처리

   1. 삭제 `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` 그리고 `days_since_review`

   2. 유지 `Reviewer_Score`, `Negative_Review`, 그리고 `Positive_Review` 그대로
     
   3. 유지 `Tags` 현재는

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. 리뷰 작성자 열 처리

  1. 삭제 `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. 유지 `Reviewer_Nationality`

### 태그 열

태그 `Tag` 열은 목록이므로 문제가 됩니다 (텍스트 형식으로) 열에 저장되어 있습니다. 안타깝게도 이 열의 하위 항목은 순서와 개수가 항상 같지 않습니다. 행이 515,000개이고 호텔이 1,427개이며, 리뷰 작성자가 선택할 수 있는 항목도 호텔마다 조금씩 다르기 때문에 사람이 관심 있는 구문을 찾아내기가 어렵습니다. 이럴 때 NLP가 유용합니다. 텍스트를 훑어 가장 흔한 구문을 찾고 개수를 셀 수 있습니다.

안타깝게도 우리가 관심 있는 것은 단어 하나가 아니라 여러 단어로 이루어진 구문입니다 (예를 들어 <em>출장</em>). 이처럼 많은 데이터에 다중 단어 빈도 분포 알고리즘을 실행하면 (6,762,646개 단어의) 처리에 엄청난 시간이 걸릴 수 있습니다. 데이터를 살펴보지 않고 판단한다면 꼭 필요한 작업처럼 보일 수 있지만, 여기서 탐색적 데이터 분석이 유용해집니다. 예를 들어 `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` 와 같은 태그의 표본을 확인했으므로

### 태그 필터링

데이터 세트의 목표는 최적의 호텔을 고르는 데 도움이 될 감성 점수와 열을 추가하는 것임을 기억하세요 (본인이 선택할 호텔이나 호텔 추천 봇을 만들어 달라고 요청한 고객을 위해)말입니다. 최종 데이터 세트에 태그가 유용한지 스스로 판단해야 합니다. 다음은 한 가지 해석입니다 (데이터 세트가 다른 목적에 필요하다면 다른 태그를/선택 항목에서 제외하지 않고 남겨 둘 수도 있습니다):

1. 여행 유형은 관련이 있으므로 남겨 두어야 합니다
2. 동행인 유형은 중요하므로 남겨 두어야 합니다
3. 투숙한 객실, 스위트룸 또는 스튜디오 유형은 관련이 없습니다 (모든 호텔의 객실은 기본적으로 동일하기 때문입니다)
4. 리뷰를 제출한 기기는 관련이 없습니다
5. 리뷰 작성자가 숙박한 박수는 <em>관련이</em> 있을 수도 있습니다. 숙박 기간이 길수록 호텔을 더 좋아했다고 볼 수는 있지만, 억지스러운 해석이며 아마 관련이 없을 것입니다

요약하면, **두 종류의 태그만 남기고 나머지는 제거하세요**.

먼저 태그를 더 나은 형식으로 바꿀 때까지 개수를 세지 않는 것이 좋습니다. 그러려면 대괄호와 따옴표를 제거해야 합니다. 여러 방법으로 할 수 있지만, 많은 데이터를 처리하면 시간이 오래 걸릴 수 있으므로 가장 빠른 방법을 사용하세요. 다행히 pandas에는 각 단계를 손쉽게 처리하는 방법이 있습니다.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

각 태그는 다음과 같은 형태가 됩니다: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

다음으로 문제를 살펴보겠습니다. 리뷰 또는 행에 열이 5개 있는 경우도 있고, 3개나 6개 있는 경우도 있습니다. 이는 데이터 세트가 만들어진 방식 때문에 생긴 문제라 수정하기 어렵습니다. 각 구문의 빈도를 세려 하지만, 리뷰마다 순서가 달라 집계가 잘못될 수 있으며 호텔에 있어야 할 태그가 지정되지 않을 수도 있습니다.

대신 태그마다 여러 단어가 들어 있고 쉼표로 구분된다는 점을 이용해 순서가 다른 것을 장점으로 활용합니다! 가장 간단한 방법은 태그마다 임시 열 6개를 만들고 각 태그를 순서에 해당하는 열에 넣는 것입니다. 그런 다음 6개 열을 하나의 큰 열로 합친 뒤 `value_counts()` 그 결과 열에 메서드를 실행하면 됩니다. 출력 결과를 보면 고유 태그가 2,428개였습니다. 다음은 그중 일부입니다:

| 태그                            | 개수  |
| ------------------------------ | ------ |
| 레저 여행                   | 417778 |
| 모바일 기기에서 제출됨 | 307640 |
| 커플                         | 252294 |
| 1박 숙박                 | 193645 |
| 2박 숙박                | 133937 |
| 나 홀로 여행객                  | 108545 |
| 3박 숙박                | 95821  |
| 출장                  | 82939  |
| 단체                          | 65392  |
| 어린 자녀가 있는 가족     | 61015  |
| 4박 숙박                | 47817  |
| 더블룸                    | 35207  |
| 스탠다드 더블룸           | 32248  |
| 슈페리어 더블룸           | 31393  |
| 청소년 자녀가 있는 가족     | 26349  |
| 디럭스 더블룸             | 24823  |
| 더블룸 또는 트윈룸            | 22393  |
| 5박 숙박                | 20845  |
| 스탠다드 더블룸 또는 트윈룸   | 17483  |
| 클래식 더블룸            | 16989  |
| 슈페리어 더블룸 또는 트윈룸   | 13570  |
| 객실 2개                        | 12393  |

다음과 같은 흔한 태그 중 일부는 `Submitted from a mobile device` 우리에게 쓸모가 없으므로 구문 발생 횟수를 세기 전에 제거하는 편이 좋을 수 있습니다. 하지만 작업이 아주 빠르기 때문에 그대로 두고 무시해도 됩니다.

### 숙박 기간 태그 제거

이 태그를 제거하는 것이 첫 번째 단계이며, 고려할 전체 태그 수를 조금 줄여 줍니다. 데이터 세트에서 태그를 삭제하는 것이 아니라 개수를 셀 값으로 고려하지 않도록 제외하는 것입니다/리뷰 데이터 세트에는 그대로 남겨 둡니다.

| 숙박 기간   | 개수  |
| ---------------- | ------ |
| 1박 숙박   | 193645 |
| 2박 숙박 | 133937 |
| 3박 숙박  | 95821  |
| 4박 숙박 | 47817  |
| 5박 숙박  | 20845  |
| 6박 숙박 | 9776   |
| 7박 숙박  | 7399   |
| 8박 숙박 | 2502   |
| 9박 숙박  | 1293   |
| ...              | ...    |

객실, 스위트룸, 스튜디오, 아파트 등은 종류가 매우 다양합니다. 모두 대략 같은 의미이고 여러분에게는 관련이 없으므로 고려 대상에서 제외하세요.

| 객실 유형                  | 개수 |
| ----------------------------- | ----- |
| 더블룸                   | 35207 |
| 스탠다드 더블룸         | 32248 |
| 슈페리어 더블룸          | 31393 |
| 디럭스 더블룸           | 24823 |
| 더블룸 또는 트윈룸           | 22393 |
| 스탠다드 더블룸 또는 트윈룸 | 17483 |
| 클래식 더블룸           | 16989 |
| 슈페리어 더블룸 또는 트윈룸 | 13570 |

마지막으로, 반가운 점은 (처리에 많은 시간이 들지 않았다는 것입니다), 이제 다음과 같은 항목만 남게 됩니다 <em>유용한</em> 태그:

| 태그                                           | 개수  |
| --------------------------------------------- | ------ |
| 레저 여행                                  | 417778 |
| 커플                                        | 252294 |
| 나 홀로 여행객                                | 108545 |
| 출장                                 | 82939  |
| 단체 (친구와 함께한 여행객과 합쳐진 항목) | 67535  |
| 어린 자녀가 있는 가족                    | 61015  |
| 청소년 자녀가 있는 가족                   | 26349  |
| 반려동물 동반                                   | 1405   |

다음과 같이 주장할 수도 있습니다 `Travellers with friends` 도 `Group` 거의 같은 의미이므로 위와 같이 둘을 합쳐도 괜찮습니다. 올바른 태그를 식별하는 코드는 [Tags 노트북에 있습니다](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

마지막 단계는 각 태그에 해당하는 새 열을 만드는 것입니다. 그런 다음 각 리뷰 행에서 `Tag` 열 값이 새 열 중 하나와 일치하면 1을, 그렇지 않으면 0을 추가합니다. 최종 결과는 리뷰 작성자가 이 호텔을 선택한 횟수를 집계한 값이 됩니다 (전체적으로) 예를 들어 출장과 레저 여행을 비교하거나 반려동물을 데려갈 수 있는 호텔을 알아볼 수 있으며, 호텔 추천에 유용한 정보입니다.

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

### 파일 저장

마지막으로 데이터 세트를 새 이름으로 저장합니다.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## 감성 분석 작업

마지막 섹션에서는 리뷰 열에 감성 분석을 적용하고 그 결과를 데이터 세트에 저장합니다.

## 실습: 필터링된 데이터 불러오고 저장하기

이제 이전 섹션에서 저장한 필터링된 데이터 세트를 불러온다는 점에 유의하세요. <strong>원본</strong> 데이터 세트가 아닙니다.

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

### 불용어 제거

부정 및 긍정 리뷰 열에 감성 분석을 실행하면 시간이 오래 걸릴 수 있습니다. 고성능 CPU를 탑재한 테스트용 노트북에서 시험했을 때 사용한 감성 분석 라이브러리에 따라 12~14분이 걸렸습니다. 이는 (상당히) 오랜 시간이므로 속도를 높일 방법이 있는지 알아볼 가치가 있습니다. 

문장의 감성을 바꾸지 않는 흔한 영어 단어인 불용어를 제거하는 것이 첫 단계입니다. 불용어를 제거하면 감성 분석이 더 빨라지고 정확도는 떨어지지 않을 것입니다 (불용어는 감성에 영향을 주지 않지만 분석을 느리게 하기 때문입니다). 

가장 긴 부정 리뷰는 395단어였지만 불용어를 제거한 뒤에는 195단어가 되었습니다.

불용어 제거 작업 자체도 빠릅니다. 테스트 장치에서는 515,000개 행에 있는 리뷰 열 2개에서 불용어를 제거하는 데 3.3초가 걸렸습니다. 장치의 CPU 속도, RAM 용량, SSD 사용 여부 및 기타 요인에 따라 조금 더 걸리거나 덜 걸릴 수 있습니다. 작업 시간이 비교적 짧으므로 감성 분석 시간을 줄일 수 있다면 수행할 가치가 있습니다.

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

### 감성 분석 수행

이제 부정 리뷰 열과 긍정 리뷰 열 모두에 대해 감성 분석을 계산하고 결과를 새 열 2개에 저장해야 합니다. 감성 점수를 같은 리뷰에 대한 리뷰 작성자의 점수와 비교해 결과를 검증합니다. 예를 들어 감성 분석 결과 부정 리뷰의 감성이 1이라고 나왔다면 (매우 긍정적인 감성) 긍정 리뷰의 감성도 1로 나왔는데 리뷰 작성자가 호텔에 가능한 가장 낮은 점수를 줬다면, 리뷰 텍스트와 점수가 일치하지 않거나 감성 분석기가 감성을 제대로 인식하지 못한 것입니다. 감성 점수가 완전히 틀리는 경우도 있을 것이며, 그런 경우에는 대개 이유를 설명할 수 있습니다. 예를 들어 리뷰가 매우 빈정대는 내용일 수 있습니다. "난방도 없는 방에서 자는 게 정말 좋았어." 감성 분석기는 이를 긍정적인 감성으로 판단하겠지만, 사람이 읽으면 비꼬는 표현이라는 것을 알 수 있습니다. 

NLTK는 학습에 사용할 수 있는 다양한 감성 분석기를 제공하므로, 다른 분석기로 바꿔 가며 감성 분석의 정확도가 어느 정도인지 확인할 수 있습니다. 여기서는 VADER 감성 분석을 사용합니다.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: 소셜 미디어 텍스트의 감성 분석을 위한 간결한 규칙 기반 모델. 제8회 웹로그 및 소셜 미디어 국제 학회 (ICWSM-14). 2014년 6월, 미시간주 앤아버.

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

프로그램에서 감성을 계산할 준비가 되면, 다음과 같이 각 리뷰에 적용할 수 있습니다.

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

제 컴퓨터에서는 약 120초가 걸리지만, 컴퓨터마다 다를 수 있습니다. 결과를 출력해 감성이 리뷰와 일치하는지 확인하려면 다음과 같이 하세요.

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

챌린지에서 파일을 사용하기 전에 마지막으로 해야 할 일은 파일을 저장하는 것입니다! 새로 추가한 모든 열을 작업하기 쉽도록 순서를 바꾸는 것도 고려해 보세요 (사람이 보기 위한 외관상의 변경입니다).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

전체 코드를 실행해야 합니다 [분석 노트북](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (실행한 후에 [필터링 노트북](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) 생성하려면 Hotel_Reviews_Filtered.csv 파일).

단계를 다시 살펴보면 다음과 같습니다.

1. 원본 데이터 파일 **Hotel_Reviews.csv** 이전 강의에서 살펴봅니다. 다음을 사용해 [탐색 노트북](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv는 다음을 사용해 필터링됩니다 [필터링 노트북](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) 그 결과 **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv는 다음을 통해 처리됩니다 [감성 분석 노트북](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) 그 결과 **Hotel_Reviews_NLP.csv**
4. 사용하세요 Hotel_Reviews_NLP.csv 파일(아래 NLP 챌린지에서)

### 결론

처음에는 열과 데이터가 포함된 데이터 세트가 있었지만, 모든 항목을 검증하거나 사용할 수 있는 것은 아니었습니다. 데이터를 탐색하고, 필요하지 않은 항목을 걸러내고, 태그를 유용한 형태로 변환하고, 직접 평균을 계산하고, 감성 열을 추가했습니다. 자연어를 처리하는 방법에 관해 흥미로운 점도 배웠기를 바랍니다.

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## 챌린지

이제 데이터 세트의 감성 분석을 마쳤으니, 이 교육 과정에서 배운 전략을 활용해 보세요 (예를 들면 클러스터링을 해 볼 수 있을까요?) 감성에 관한 패턴을 파악해 보세요. 

## 복습 및 자기 학습

다음 자료를 살펴보세요: [이 Learn 모듈](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) 텍스트의 감성을 더 알아보고 다양한 도구를 사용해 탐색해 보세요.
## 과제 

[다른 데이터 세트를 사용해 보세요](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->