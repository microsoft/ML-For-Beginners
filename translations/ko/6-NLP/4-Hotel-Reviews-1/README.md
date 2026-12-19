# 호텔 리뷰를 이용한 감성 분석 - 데이터 처리

이 섹션에서는 이전 강의에서 배운 기법을 사용해 대규모 데이터 세트를 탐색적으로 분석합니다. 여러 열이 각각 얼마나 유용한지 잘 이해하고 나면 다음을 배우게 됩니다. 

- 불필요한 열을 제거하는 방법
- 기존 열을 바탕으로 새로운 데이터를 계산하는 방법
- 최종 과제에 사용할 수 있도록 결과 데이터 세트를 저장하는 방법

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### 소개

지금까지 텍스트 데이터가 숫자형 데이터와 상당히 다르다는 점을 배웠습니다. 사람이 작성하거나 말한 텍스트라면 패턴과 빈도, 감정, 의미를 찾아 분석할 수 있습니다. 이 강의에서는 실제 데이터 세트와 실제 과제를 다룹니다. **[유럽 호텔 리뷰 데이터 515K개](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** 그리고 [CC0: 퍼블릭 도메인 라이선스](https://creativecommons.org/publicdomain/zero/1.0/)가 적용됩니다. 공개된 출처에서 Booking.com의 데이터를 스크랩했습니다. 데이터 세트 제작자는 Jiashen Liu입니다.

### 준비

다음이 필요합니다.

* Python 3으로 .ipynb 노트북을 실행할 수 있는 환경
* pandas
* NLTK [를 로컬에 설치해야 합니다](https://www.nltk.org/install.html)
* Kaggle에서 제공되는 데이터 세트 [유럽 호텔 리뷰 데이터 515K개](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). 압축을 풀면 약 230MB입니다. 다음의 루트 `/data` 폴더에 다운로드하세요. 이 폴더는 NLP 강의와 함께 사용됩니다.

## 탐색적 데이터 분석

이 과제에서는 감성 분석과 투숙객 리뷰 점수를 사용해 호텔 추천 봇을 만든다고 가정합니다. 사용할 데이터 세트에는 6개 도시의 호텔 1,493곳에 대한 리뷰가 포함되어 있습니다. 

Python, 호텔 리뷰 데이터 세트, NLTK의 감성 분석을 사용하면 다음을 알아볼 수 있습니다.

* 리뷰에서 가장 자주 사용되는 단어와 구문은 무엇일까요?
<em> 공식 </em>태그가<em> 호텔을 설명하는 방식은 리뷰 점수와 상관관계가 있을까요? (예를 들어 특정 호텔의 부정적인 리뷰가 더 많은 투숙객 유형은  </em>어린 자녀를 동반한 가족<em> 일까요, 아니면 </em>혼자 여행하는 사람<em>, 일까요? 그렇다면 해당 호텔은 </em>혼자 여행하는 사람*?)
* 에게 더 적합할 수도 있습니다. NLTK 감성 점수는 호텔 리뷰 작성자의 숫자 점수와 ‘일치’할까요?

#### 데이터 세트

다운로드하여 로컬에 저장한 데이터 세트를 살펴보겠습니다. VS Code 같은 편집기나 Excel에서 파일을 여세요.

데이터 세트의 헤더는 다음과 같습니다.

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, 태그, days_since_review, 위도, 경도*

살펴보기 쉽도록 다음과 같이 그룹화했습니다. 
##### 호텔 열

* `Hotel_Name`, `Hotel_Address`, `lat` (위도), `lng` (경도)
  <em> 를 사용하면 </em>위도<em> 와 </em>경도* 를 바탕으로 Python에서 호텔 위치를 보여주는 지도를 그릴 수 있습니다. (부정적 리뷰와 긍정적 리뷰를 색으로 구분할 수도 있습니다)
  * Hotel_Address 우리에게는 별로 유용해 보이지 않으므로, 정렬과 검색을 쉽게 할 수 있도록 국가 정보로 바꾸는 편이 나을 것 같습니다.

**호텔 메타 리뷰 열**

* `Average_Score`
  <em> 데이터 세트 제작자에 따르면, 이 열은 </em>지난 1년간 작성된 최신 리뷰를 바탕으로 계산한 호텔 평균 점수입니다*. 점수를 계산하는 방식이 다소 특이해 보이지만, 스크랩한 데이터이므로 일단은 표시된 그대로 받아들이겠습니다. 
  
  ✅ 이 데이터의 다른 열을 바탕으로 평균 점수를 계산할 다른 방법을 생각해 볼 수 있나요?

* `Total_Number_of_Reviews`
  * 이 호텔이 받은 리뷰 총수입니다. 다만 (코드를 작성해 확인하지 않는 한) 이 값이 데이터 세트에 포함된 리뷰 수를 뜻하는지는 명확하지 않습니다.
* `Additional_Number_of_Scoring`
  * 리뷰 점수는 부여했지만 리뷰 작성자가 긍정적 또는 부정적인 리뷰를 작성하지 않았다는 뜻입니다.

**리뷰 열**

- `Reviewer_Score`
  - 최솟값 2.5와 최댓값 10 사이의 숫자이며, 소수점 첫째 자리까지 표시됩니다.
  - 가능한 최저 점수가 2.5인 이유는 설명되어 있지 않습니다.
- `Negative_Review`
  - 리뷰 작성자가 아무것도 작성하지 않았다면 이 필드에는 "**부정적인 내용 없음**"
  - 리뷰 작성자가 부정적 리뷰 열에 긍정적 리뷰를 쓸 수도 있다는 점에 유의하세요. (예: "이 호텔에는 나쁜 점이 하나도 없다")
- `Review_Total_Negative_Word_Counts`
  - 부정적 단어 수가 많을수록 점수가 낮다는 뜻입니다. (감성을 확인하지 않는다면)
- `Positive_Review`
  - 리뷰 작성자가 아무것도 작성하지 않았다면 이 필드에는 "**긍정적인 내용 없음**"
  - 리뷰 작성자가 긍정적 리뷰 열에 부정적 리뷰를 쓸 수도 있다는 점에 유의하세요. (예: "이 호텔에는 좋은 점이 하나도 없다")
- `Review_Total_Positive_Word_Counts`
  - 긍정적 단어 수가 많을수록 점수가 높다는 뜻입니다. (감성을 확인하지 않는다면)
- `Review_Date` 및 `days_since_review`
  - 리뷰의 최신성 또는 경과 시간을 측정하는 지표를 적용할 수도 있습니다. (호텔 경영진이 바뀌었거나, 리모델링을 했거나, 수영장이 추가되는 등의 변화가 있었을 수 있으므로 오래된 리뷰는 새 리뷰보다 정확하지 않을 수 있습니다.)
- `Tags`
  - 리뷰 작성자가 자신이 어떤 유형의 투숙객이었는지 설명하기 위해 선택할 수 있는 짧은 설명입니다. (예: 혼자 여행 또는 가족), 이용한 객실 유형, 숙박 기간, 리뷰를 작성한 방식도 포함됩니다. 
  - 안타깝게도 이러한 태그를 사용하는 데에는 문제가 있습니다. 아래에서 태그의 유용성을 논의하는 부분을 확인하세요.

**리뷰 작성자 열**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - 예를 들어 리뷰를 수백 개 작성한 다작 리뷰 작성자가 긍정적 리뷰보다 부정적 리뷰를 더 많이 쓴다는 사실을 알아낼 수 있다면 추천 모델의 한 요소로 활용할 수 있습니다. 하지만 특정 리뷰의 작성자를 고유 코드로 식별하지 않으므로 리뷰 묶음과 연결할 수 없습니다. 리뷰를 100개 이상 작성한 리뷰 작성자가 30명 있지만, 이 정보가 추천 모델에 어떻게 도움이 될지는 알기 어렵습니다.
- `Reviewer_Nationality`
  - 어떤 사람들은 특정 국적의 사람들이 타고난 성향 때문에 긍정적 또는 부정적 리뷰를 더 많이 쓸 것이라고 생각할 수 있습니다. 이런 일화적인 견해를 모델에 반영할 때는 주의하세요. 이는 국적에 따른 (때로는 인종에 따른) 고정관념이며, 리뷰 작성자는 모두 각자의 경험을 바탕으로 리뷰를 쓴 개인입니다. 이전 호텔 투숙 경험, 이동 거리, 개인의 기질 등 여러 요소가 경험에 영향을 주었을 수 있습니다. 리뷰 점수의 원인이 작성자의 국적이라고 보는 것은 정당화하기 어렵습니다.

##### 예시

| 평균 점수 | 리뷰 총수 | 리뷰 작성자 점수 | 부정적 <br />리뷰                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 긍정적 리뷰                 | 태그                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | 현재 이곳은 호텔이 아니라 공사 현장입니다. 긴 여행을 마치고 객실에서 쉬며 일하고 있었는데, 이른 아침부터 하루 종일 용납할 수 없는 공사 소음에 시달렸습니다. 인접한 객실에서 착암기 등을 사용해 온종일 작업하고 있었습니다. 객실을 바꿔 달라고 요청했지만 조용한 객실이 없었습니다. 설상가상으로 요금도 과다 청구되었습니다. 이른 비행기를 타야 해서 저녁에 체크아웃했고, 적절한 금액이 청구된 것을 확인했습니다. 그런데 하루 뒤 호텔에서 예약 가격보다 많은 금액을 동의 없이 추가로 청구했습니다. 끔찍한 곳입니다. 스스로를 괴롭히지 말고 이곳을 예약하지 마세요. | 끔찍합니다. 끔찍한 곳이니 피하세요. | 출장                                커플 스탠다드 더블룸 2박 |

보시다시피 이 투숙객은 이 호텔에서 즐거운 시간을 보내지 못했습니다. 호텔의 평균 점수는 7.8점이고 리뷰는 1,945개지만, 이 리뷰 작성자는 2.5점을 주고 투숙이 얼마나 나빴는지 115단어로 작성했습니다. 만약 Positive_Review 열에 아무것도 쓰지 않았다면 긍정적인 점이 없었다고 추측할 수도 있겠지만, 실제로는 경고의 말 7개를 작성했습니다. 단어의 의미나 감성을 고려하지 않고 단어 수만 세면 리뷰 작성자의 의도를 잘못 파악할 수 있습니다. 이상하게도 2.5점이라는 점수는 이해하기 어렵습니다. 호텔 투숙이 그렇게 나빴다면 왜 점수를 조금이라도 줬을까요? 데이터 세트를 자세히 살펴보면 가능한 최저 점수는 0점이 아니라 2.5점입니다. 가능한 최고 점수는 10점입니다.

##### 태그

앞서 언급했듯이, 처음에는 태그를 사용해 데이터를 `Tags` 분류한다는 생각이 타당해 보입니다. 안타깝게도 이 태그는 표준화되어 있지 않습니다. 따라서 한 호텔에서는 다음과 같은 선택지가 있을 수 있습니다. <em>싱글룸</em>, <em>트윈룸</em>, 및 <em>더블룸</em>, 하지만 다음 호텔에서는 다음과 같이 표시됩니다. *디럭스 싱글룸*, *클래식 퀸룸*, 및 *이그제큐티브 킹룸*. 같은 유형의 객실일 수도 있지만 변형이 너무 많아 다음과 같은 선택지가 생깁니다.

1. 모든 용어를 하나의 표준으로 바꾸려고 시도합니다. 각 경우에 어떤 변환 과정을 거쳐야 하는지 명확하지 않아 매우 어렵습니다. (예: *클래식 싱글룸* 은 다음과 대응합니다. <em>싱글룸</em> 하지만 *안뜰 정원 또는 도시 전망이 있는 수페리어 퀸룸* 은 대응시키기가 훨씬 어렵습니다.)

1. NLP 접근법을 사용해 다음과 같은 특정 용어의 빈도를 측정할 수 있습니다. *혼자 여행*, <em>출장객</em>, 또는 *어린 자녀가 있는 가족* 이 각 호텔에 어떻게 적용되는지 살펴보고 추천에 반영할 수 있습니다.  

태그는 대개 (항상 그런 것은 아니지만) 쉼표로 구분된 5~6개의 값이 하나의 필드에 들어 있으며, 다음 항목에 대응합니다. *여행 유형*, *투숙객 유형*, *객실 유형*, *숙박 일수*, 및 *리뷰를 제출한 기기 유형*. 하지만 일부 리뷰 작성자는 모든 필드를 채우지 않으므로 (필드 하나를 비워 둘 수 있습니다), 값의 순서가 항상 같지는 않습니다.

예를 들어 *그룹 유형*. 을 살펴보겠습니다. 이 필드에는 고유한 값이 1,025개 있으며, 안타깝게도 그중 일부만 그룹 유형을 나타냅니다. `Tags` 열에서 (일부는 객실 유형 등을 나타냅니다.). 가족을 언급하는 항목만 필터링하면 결과에 다음 항목이 많이 포함됩니다. <em>패밀리룸</em> 유형의 결과입니다. 여기에 <em>포함</em>, 이라는 용어를 넣어, *어린 자녀가 있는 가족* 이라는 값을 세면 결과가 더 나아집니다. 515,000개 결과 중 80,000개가 넘는 항목에 "어린 자녀가 있는 가족" 또는 "나이가 더 많은 자녀가 있는 가족"이라는 문구가 포함됩니다.

따라서 태그 열이 완전히 쓸모없는 것은 아니지만, 유용하게 만들려면 작업이 필요합니다.

##### 호텔 평균 점수

데이터 세트에는 제가 설명할 수 없는 몇 가지 특이점이나 불일치가 있지만, 모델을 만들 때 참고할 수 있도록 여기에 소개합니다. 원인을 알아내면 토론 섹션에서 알려 주세요.!

데이터 세트에는 평균 점수 및 리뷰 수와 관련된 다음 열이 있습니다. 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

이 데이터 세트에서 리뷰가 가장 많은 호텔은 *Britannia International Hotel Canary Wharf* 이며, 리뷰는 515,000개 중 4,789개입니다. 하지만 이 호텔의 `Total_Number_of_Reviews` 값을 보면 9,086입니다. 리뷰 없이 점수만 매긴 항목이 더 많을 수도 있으니, `Additional_Number_of_Scoring` 열의 값도 더해야 할지 모릅니다. 그 값은 2,682이며, 여기에 4,789를 더하면 7,471이 됩니다. 그래도 `Total_Number_of_Reviews`. 

보다 1,615개가 적습니다. 만약 `Average_Score` 열을 보면 데이터 세트에 있는 리뷰의 평균이라고 추측할 수도 있지만, Kaggle의 설명은 다음과 같습니다. "*지난 1년간 작성된 최신 리뷰를 바탕으로 계산한 호텔 평균 점수*". 그다지 유용해 보이지는 않지만, 데이터 세트의 리뷰 점수를 이용해 직접 평균을 계산할 수 있습니다. 같은 호텔을 예로 들면 호텔 평균 점수는 7.1로 표시되어 있지만, 계산한 (리뷰 작성자 점수의 평균 <em>은</em> 데이터 세트에서) 6.8입니다. 비슷하지만 같은 값은 아닙니다. 다음에 있는 점수들이 `Additional_Number_of_Scoring` 리뷰로 인해 평균이 7.1까지 올라갔다고 추측할 수는 있습니다. 하지만 그 주장을 검증하거나 증명할 방법이 없으므로, `Average_Score`, `Additional_Number_of_Scoring` 및 `Total_Number_of_Reviews` 우리가 가지고 있지 않은 데이터를 바탕으로 하거나 참조하는 값은 사용하거나 신뢰하기 어렵습니다.

상황을 더 복잡하게 만드는 것은 리뷰 수가 두 번째로 많은 호텔의 계산된 평균 점수가 8.12이고, 데이터 세트의 `Average_Score` 값은 8.1이라는 점입니다. 이 점수가 맞는 것은 우연일까요, 아니면 첫 번째 호텔의 값에 불일치가 있는 걸까요? 

이러한 호텔이 이상치일 수도 있고 대부분의 값은 일치하지만 (어떤 이유로 일부 값만 일치하지 않을 수도 있다고 가정하고) 다음에는 짧은 프로그램을 작성해 데이터 세트의 값을 살펴보고 올바른 사용법을 파악하겠습니다. (또는 미사용 방법을) 알아보겠습니다.

> 🚨 주의 사항
>
> 이 데이터 세트로 작업할 때는 텍스트를 직접 읽거나 분석하지 않고도 텍스트에서 무언가를 계산하는 코드를 작성하게 됩니다. 이것이 바로 NLP의 핵심으로, 사람이 직접 처리하지 않아도 의미나 감정을 해석하는 것입니다. 하지만 부정적인 리뷰를 읽게 될 수도 있습니다. 그럴 필요가 없으니 읽지 않으시기를 권합니다. 그중 일부는 어리석거나 호텔과 무관한 부정적인 리뷰입니다. 예를 들어 “날씨가 좋지 않았다”처럼 호텔은 물론 누구도 통제할 수 없는 일에 관한 내용입니다. 하지만 일부 리뷰에는 어두운 면도 있습니다. 때때로 부정적인 리뷰에는 인종 차별, 성차별 또는 연령 차별이 담겨 있습니다. 공개 웹사이트에서 수집한 데이터 세트에서는 안타깝지만 예상할 수 있는 일입니다. 어떤 리뷰 작성자는 불쾌하거나 불편하거나 속상할 만한 리뷰를 남깁니다. 직접 읽고 속상해하기보다는 코드가 감정을 측정하게 하는 편이 낫습니다. 물론 그런 글을 쓰는 사람은 소수지만, 분명 존재합니다. 

## 실습 - 데이터 탐색
### 데이터 불러오기

데이터를 눈으로 살펴보는 것은 이쯤 하고, 이제 코드를 작성해 몇 가지 답을 구해 보겠습니다! 이 섹션에서는 pandas 라이브러리를 사용합니다. 가장 먼저 할 일은 CSV 데이터를 불러와 읽을 수 있는지 확인하는 것입니다. pandas 라이브러리에는 빠른 CSV 로더가 있으며, 이전 강의에서처럼 결과는 데이터프레임에 저장됩니다. 여기서 불러올 CSV에는 행이 50만 개가 넘지만 열은 17개뿐입니다. pandas를 사용하면 데이터프레임의 모든 행에 연산을 수행하는 기능을 비롯해 데이터프레임과 상호작용하는 다양한 강력한 방법을 활용할 수 있습니다. 

이 강의의 나머지 부분에서는 코드 조각과 코드에 대한 설명, 그리고 결과의 의미에 관한 논의가 나옵니다. 제공된 _notebook.ipynb_ 에서 코드를 작성하세요.

먼저 사용할 데이터 파일을 불러와 보겠습니다.

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

이제 데이터를 불러왔으니 몇 가지 작업을 수행할 수 있습니다. 다음 부분을 진행하는 동안 이 코드를 프로그램 맨 위에 두세요.

## 데이터 탐색

이 경우 데이터는 이미 <em>정제되어</em>, 있으므로 작업할 준비가 되어 있으며, 영어 문자만을 예상하는 알고리즘에 문제를 일으킬 수 있는 다른 언어의 문자는 포함되어 있지 않습니다. 

✅ NLP 기법을 적용하기 전에 데이터 형식을 맞추기 위한 초기 처리가 필요한 데이터를 다뤄야 할 수도 있지만, 이번에는 그렇지 않습니다. 그런 상황이라면 영어가 아닌 문자를 어떻게 처리하시겠어요?

잠시 시간을 내어 데이터를 불러온 뒤 코드로 탐색할 수 있는지 확인하세요. 다음 항목들에 `Negative_Review` 와 `Positive_Review` 집중하고 싶어지기 쉽습니다. 이 열에는 NLP 알고리즘이 처리할 자연어 텍스트가 들어 있습니다. 하지만 잠깐만요! NLP와 감정 분석을 시작하기 전에, 아래 코드를 따라 데이터 세트에 주어진 값이 pandas로 계산한 값과 일치하는지 확인해야 합니다.

## 데이터프레임 연산

이 강의의 첫 번째 과제는 데이터프레임을 변경하지 않고 살펴보는 코드를 작성해 다음 주장이 올바른지 확인하는 것입니다 (변경하지 않고).

> 많은 프로그래밍 과제와 마찬가지로 이를 완료하는 방법은 여러 가지입니다. 하지만 특히 나중에 이 코드를 다시 볼 때 이해하기 쉬우려면 가장 간단하고 쉬운 방법을 사용하는 것이 좋습니다. 데이터프레임에는 포괄적인 API가 있어서 원하는 작업을 효율적으로 수행하는 방법을 찾을 수 있는 경우가 많습니다.

다음 질문을 코딩 과제로 여기고, 해답을 보지 말고 답해 보세요. 

1. 방금 불러온 데이터프레임의 <em>형태를</em> 출력하세요 (형태는 행과 열의 개수입니다)
2. 리뷰 작성자의 국적별 빈도를 계산하세요:
   1. 열의 서로 다른 값은 몇 개이며 `Reviewer_Nationality` 그 값들은 무엇인가요?
   2. 데이터 세트에서 가장 흔한 리뷰 작성자의 국적은 무엇인가요 (국가와 리뷰 개수를 출력하세요)?
   3. 그다음으로 자주 등장하는 국적 상위 10개와 각 빈도는 무엇인가요?
3. 리뷰 작성자의 국적 상위 10개 각각에서 가장 자주 리뷰된 호텔은 무엇인가요?
4. 호텔별 리뷰는 몇 개 있나요 (호텔의 빈도) 를 데이터 세트에서 구하세요.
5. 데이터 세트에는 호텔별 `Average_Score` 열이 있지만 평균 점수도 계산할 수 있습니다 (각 호텔에 대해 데이터 세트의 모든 리뷰 점수의 평균을 구하면 됩니다). 계산한 평균이 들어갈 새 열을 데이터프레임에 추가하고 열 머리글을 `Calc_Average_Score` 로 지정하세요. 
6. 반올림한 (값이 소수점 첫째 자리까지 같고) `Average_Score` 인 호텔이 있나요? `Calc_Average_Score`?
   1. Series를 인수로 받는 Python 함수를 작성해 보세요 (행을) 인수로 받아 값들을 비교하고, 값이 같지 않으면 메시지를 출력하는 함수입니다. 그런 다음 `.apply()` 메서드를 사용해 이 함수로 모든 행을 처리하세요.
7. 열의 값이 "No Negative"인 행의 개수를 계산해 출력하세요 `Negative_Review` 값인 행의 개수를 계산해 출력하세요 
8. 열의 값이 "No Positive"인 행의 개수를 계산해 출력하세요 `Positive_Review` 값인 행의 개수를 계산해 출력하세요
9. 열의 값이 "No Positive"인 행의 개수를 계산해 출력하세요 `Positive_Review` 값인 행의 개수를 계산해 출력하세요 <strong>그리고</strong> `Negative_Review` 값인 행의 개수를 계산해 출력하세요
### 코드 해답

1. 방금 불러온 데이터프레임의 <em>형태를</em> 출력하세요 (형태는 행과 열의 개수입니다)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. 리뷰 작성자의 국적별 빈도를 계산하세요:

   1. 열의 서로 다른 값은 몇 개이며 `Reviewer_Nationality` 그 값들은 무엇인가요?
   2. 데이터 세트에서 가장 흔한 리뷰 작성자의 국적은 무엇인가요 (국가와 리뷰 개수를 출력하세요)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. 그다음으로 자주 등장하는 국적 상위 10개와 각 빈도는 무엇인가요?

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. 리뷰 작성자의 국적 상위 10개 각각에서 가장 자주 리뷰된 호텔은 무엇인가요?

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. 호텔별 리뷰는 몇 개 있나요 (호텔의 빈도) 를 데이터 세트에서 구하세요.

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |           135           |         10          |
   |            Hotel Gallitzinberg             |           173           |          8          |
   
   다음 항목이 *데이터 세트에서 집계한* 결과와 값이 일치하지 않는다는 점을 알아차렸을 수 있습니다 `Total_Number_of_Reviews`. 데이터 세트의 이 값이 호텔이 받은 전체 리뷰 수를 나타내지만 일부 리뷰가 수집되지 않은 것인지, 아니면 다른 계산값인지는 분명하지 않습니다. `Total_Number_of_Reviews` 이러한 불확실성 때문에 모델에서는 사용하지 않습니다.

5. 데이터 세트에는 호텔별 `Average_Score` 열이 있지만 평균 점수도 계산할 수 있습니다 (각 호텔에 대해 데이터 세트의 모든 리뷰 점수의 평균을 구하면 됩니다). 계산한 평균이 들어갈 새 열을 데이터프레임에 추가하고 열 머리글을 `Calc_Average_Score` 로 지정하세요. 열을 출력하세요 `Hotel_Name`, `Average_Score`, 그리고 `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   또한 `Average_Score` 값과 계산한 평균 점수가 때때로 다른 이유가 궁금할 수도 있습니다. 어떤 값은 일치하고 다른 값은 차이가 나는 이유를 알 수 없으므로, 이 경우에는 보유한 리뷰 점수로 직접 평균을 계산해 사용하는 것이 가장 안전합니다. 그렇다고 해도 차이는 대개 매우 작습니다. 다음은 데이터 세트의 평균과 계산한 평균의 편차가 가장 큰 호텔입니다:

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   점수 차이가 1보다 큰 호텔은 하나뿐이므로, 이 차이는 무시하고 계산한 평균 점수를 사용해도 될 것 같습니다.

6. 열의 값이 "No Negative"인 행의 개수를 계산해 출력하세요 `Negative_Review` 값인 행의 개수를 계산해 출력하세요 

7. 열의 값이 "No Positive"인 행의 개수를 계산해 출력하세요 `Positive_Review` 값인 행의 개수를 계산해 출력하세요

8. 열의 값이 "No Positive"인 행의 개수를 계산해 출력하세요 `Positive_Review` 값인 행의 개수를 계산해 출력하세요 <strong>그리고</strong> `Negative_Review` 값인 행의 개수를 계산해 출력하세요

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## 다른 방법

람다를 사용하지 않고 항목을 세는 또 다른 방법은 sum을 사용해 행을 세는 것입니다:

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   열에 "No Negative"와 "No Positive" 값이 모두 있는 행이 127개라는 점을 알아차렸을 수 있습니다 `Negative_Review` 그리고 `Positive_Review` 각각의 열에 해당합니다. 이는 리뷰 작성자가 호텔에 수치 점수를 주었지만 긍정적 리뷰나 부정적 리뷰는 작성하지 않았다는 뜻입니다. 다행히 이런 행은 많지 않습니다 (515738개 중 127개, 즉 0.02%). 따라서 모델이나 결과에 특정 방향으로 영향을 미치지는 않을 가능성이 높습니다. 하지만 리뷰 데이터 세트에 리뷰가 없는 행이 있을 거라고 예상하지 못했을 수도 있으므로, 이런 행을 찾아내기 위해 데이터를 살펴볼 가치가 있습니다.

이제 데이터 세트를 살펴보았으니, 다음 강의에서는 데이터를 필터링하고 감정 분석을 추가합니다.

---
## 🚀 도전 과제

이 강의에서는 이전 강의에서 살펴본 것처럼, 데이터를 대상으로 작업하기 전에 데이터와 그 특이점을 이해하는 일이 얼마나 중요한지 보여줍니다. 특히 텍스트 기반 데이터는 세심하게 살펴봐야 합니다. 텍스트가 많은 다양한 데이터 세트를 자세히 살펴보고, 모델에 편향이나 왜곡된 감정을 유발할 수 있는 부분을 찾아보세요. 

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## 복습 및 자기 주도 학습

다음 [NLP 학습 경로를 따라가며](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) 음성 및 텍스트가 많은 모델을 만들 때 시도해 볼 도구를 알아보세요.

## 과제 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->