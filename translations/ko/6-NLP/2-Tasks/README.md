# 자연어 처리의 일반적인 작업과 기법

대부분의 *자연어 처리* 작업에서는 처리할 텍스트를 분해하고 분석한 다음, 결과를 규칙 및 데이터 세트와 함께 저장하거나 상호 참조해야 합니다. 이러한 작업을 통해 프로그래머는 _의미_ 또는 _의도_ 또는 단지 _빈도_ 를 도출할 수 있습니다.

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/33)

텍스트 처리에 사용되는 일반적인 기법을 살펴보겠습니다. 이러한 기법은 머신러닝과 결합하면 대량의 텍스트를 효율적으로 분석하는 데 도움이 됩니다. 하지만 이 작업에 ML을 적용하기 전에 NLP 전문가가 마주하는 문제를 알아보겠습니다.

## NLP의 일반적인 작업

작업 중인 텍스트를 분석하는 방법은 다양합니다. 텍스트를 이해하고 결론을 도출하기 위해 수행할 수 있는 작업들이 있습니다. 일반적으로 이러한 작업은 순서대로 수행합니다.

### 토큰화

대부분의 NLP 알고리즘이 가장 먼저 해야 하는 일은 텍스트를 토큰, 즉 단어로 나누는 것입니다. 간단해 보이지만 구두점과 언어마다 다른 단어 및 문장 구분 기호를 고려해야 하므로 까다로울 수 있습니다. 경계를 판별하기 위해 여러 방법을 사용해야 할 수도 있습니다.

![토큰화](../../../../translated_images/ko/tokenization.1641a160c66cd2d9.webp)
> 다음 작품의 문장을 토큰화한 결과: **오만과 편견**. 인포그래픽 제작: [Jen Looper](https://twitter.com/jenlooper)

### 임베딩

[단어 임베딩](https://wikipedia.org/wiki/Word_embedding) 은 텍스트 데이터를 숫자로 변환하는 방법입니다. 임베딩은 의미가 비슷하거나 함께 사용되는 단어들이 서로 가까이 모이도록 만들어집니다.

![단어 임베딩](../../../../translated_images/ko/embedding.2cf8953c4b3101d1.webp)
> 『내 신경을 가장 존중해 주시는군요. 신경은 나의 오랜 친구랍니다.』 - 다음 문장의 단어 임베딩: **오만과 편견**. 인포그래픽 제작: [Jen Looper](https://twitter.com/jenlooper)

✅ 다음을 사용해 보세요: [이 흥미로운 도구](https://projector.tensorflow.org/) 를 이용해 단어 임베딩을 실험해 보세요. 단어를 클릭하면 비슷한 단어들의 군집이 표시됩니다. 'toy'는 'disney', 'lego', 'playstation', 'console'과 같은 군집에 속합니다.

### 구문 분석 및 품사 태깅

토큰화된 각 단어에는 명사, 동사, 형용사와 같은 품사를 태그로 붙일 수 있습니다. 문장 `the quick red fox jumped over the lazy brown dog` 은 fox = 명사, jumped = 동사와 같이 품사 태그를 붙일 수 있습니다.

![구문 분석](../../../../translated_images/ko/parse.d0c5bbe1106eae8f.webp)

> 다음 작품의 문장을 구문 분석한 결과: **오만과 편견**. 인포그래픽 제작: [Jen Looper](https://twitter.com/jenlooper)

구문 분석은 문장에서 어떤 단어들이 서로 관련되어 있는지 파악하는 것입니다. 예를 들어 `the quick red fox jumped` 는 형용사-명사-동사 순서로, 다음 `lazy brown dog` 순서와는 별개입니다.  

### 단어 및 구문 빈도

대량의 텍스트를 분석할 때 유용한 절차 중 하나는 관심 있는 모든 단어나 구문과 그 출현 횟수를 사전으로 만드는 것입니다. 이 구문은 `the quick red fox jumped over the lazy brown dog` the에서 단어 빈도가 2입니다.

단어 빈도를 세는 예시 텍스트를 살펴보겠습니다. Rudyard Kipling의 시 「The Winners」에는 다음 구절이 나옵니다:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

필요에 따라 구문 빈도를 대소문자를 구분하거나 구분하지 않도록 할 수 있으므로, 구문 `a friend` 의 빈도는 2이고 `the` 의 빈도는 6이며 `travels` 의 빈도는 2입니다.

### N-그램

텍스트는 일정한 길이의 단어 시퀀스로 나눌 수 있습니다. 단어 하나는 (유니그램)이고, 두 단어는 (바이그램)이며, 세 단어는 (트라이그램) 이고, 단어 수에 제한이 없는 경우는 (n-그램).

입니다. 예를 들어 `the quick red fox jumped over the lazy brown dog` 를 n-그램 점수 2로 처리하면 다음 n-그램이 생성됩니다:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

문장 위로 상자를 밀어 이동한다고 생각하면 시각화하기 쉽습니다. 다음은 3개 단어로 된 n-그램의 예로, 각 문장에서 n-그램을 굵게 표시했습니다:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![n-그램 슬라이딩 윈도](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> n-그램 값 3: 인포그래픽 제작: [Jen Looper](https://twitter.com/jenlooper)

### 명사구 추출

대부분의 문장에는 문장의 주어나 목적어인 명사가 있습니다. 영어에서는 명사 앞에 'a', 'an' 또는 'the'가 오는 경우가 많아 명사를 알아보기 쉽습니다. 문장의 의미를 파악하고자 할 때 '명사구 추출'을 통해 문장의 주어나 목적어를 식별하는 것은 NLP의 일반적인 작업입니다.

✅ 다음 문장에서 명사구를 찾을 수 있나요? "어느 시간에, 어느 장소에서, 어떤 표정이나 어떤 말이 시작점이 되었는지 알 수 없습니다. 너무 오래전 일이니까요. 제가 시작했다는 사실을 깨닫기도 전에 이미 한가운데에 있었습니다."

문장 `the quick red fox jumped over the lazy brown dog` 에는 명사구가 2개 있습니다: **quick red fox** 그리고 **lazy brown dog**.

### 감정 분석

문장이나 텍스트를 분석해 감정, 즉 얼마나 <em>긍정적인지</em> 또는 <em>부정적인지</em> 를 알아볼 수 있습니다. 감정은 <em>극성</em> 과 *객관성/주관성*. 으로 측정합니다. 극성은 -1.0부터 1.0까지의 범위로, (부정적에서 긍정적까지) 측정하고, 객관성은 0.0부터 1.0까지의 범위로 (가장 객관적인 상태에서 가장 주관적인 상태까지).

측정합니다. ✅ 나중에 머신러닝을 사용해 감정을 판별하는 다양한 방법을 배우게 됩니다. 한 가지 방법은 인간 전문가가 긍정적 또는 부정적으로 분류한 단어와 구문의 목록을 만들고, 그 모델을 텍스트에 적용해 극성 점수를 계산하는 것입니다. 이런 방법이 어떤 상황에서는 잘 작동하고 다른 상황에서는 잘 작동하지 않는 이유를 알 수 있나요?

NLP 도구는 학습에 사용된 텍스트에서 패턴을 익히므로 언어, 방언, 문화적 맥락에 따라 다르게 작동할 수 있습니다. 감정 점수는 반어법, 관용 표현, 부정 표현 또는 앞뒤 대화의 맥락을 놓칠 수 있습니다. 점수를 사람에 대한 판단이 아니라 살펴볼 단서로 여기세요.

### 어형 변화

어형 변화는 단어를 입력해 해당 단어의 단수형이나 복수형을 구하는 것입니다.

### 표제어 추출

하나의 <em>표제어</em> 는 단어 집합의 어근 또는 기본형입니다. 예를 들어 *flew*, *flies*, *flying* 은 동사 *fly*.

의 표제어를 공유합니다. NLP 연구자가 사용할 수 있는 유용한 데이터베이스도 있으며, 그중 대표적인 것은 다음과 같습니다:

### WordNet

[WordNet](https://wordnet.princeton.edu/) 은 여러 언어의 단어와 동의어, 반의어 및 기타 여러 정보를 제공하는 데이터베이스입니다. 번역기, 맞춤법 검사기 또는 모든 종류의 언어 도구를 만들 때 매우 유용합니다.

## NLP 라이브러리

다행히 이러한 기법을 모두 직접 구현할 필요는 없습니다. 자연어 처리나 머신러닝을 전문으로 하지 않는 개발자도 쉽게 활용할 수 있는 훌륭한 Python 라이브러리가 있습니다. 다음 단원에서 이러한 라이브러리의 예를 더 살펴보겠지만, 여기서는 다음 과제에 도움이 되는 몇 가지 유용한 예를 알아보겠습니다.

### 연습 - `TextBlob` 라이브러리 사용하기

이러한 작업에 유용한 API가 포함된 TextBlob이라는 라이브러리를 사용해 보겠습니다. TextBlob은 "다음의 거인의 어깨 위에 서 있으며: [NLTK](https://nltk.org) 와 [pattern](https://github.com/clips/pattern)두 라이브러리와도 잘 어울립니다." API에 상당한 양의 ML 기능이 내장되어 있습니다.

> 참고: 경험 있는 Python 개발자에게 권장하는 TextBlob용 유용한 [빠른 시작](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) 가이드가 있습니다. 

명사구를 식별하려는 경우 *TextBlob은*, 명사구를 찾기 위해 여러 추출기를 제공합니다. 

1. 다음을 살펴보세요: `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > 여기서 무슨 일이 일어나고 있나요? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) 는 "ConLL-2000 학습 말뭉치로 학습한 청크 구문 분석을 사용하는 명사구 추출기"입니다. ConLL-2000은 2000년 전산 자연어 학습 학회를 가리킵니다. 이 학회에서는 매년 까다로운 NLP 문제를 다루는 워크숍을 열었으며, 2000년의 주제는 명사 청킹이었습니다. Wall Street Journal을 사용해 모델을 학습했으며, "15~18절은 학습 데이터로 사용했습니다. (211727개 토큰) 20절은 테스트 데이터로 사용했습니다. (47377개 토큰)". 다음에서 읽을 수 있습니다: [공동 과제 논문](https://aclanthology.org/W00-0726/) 및 [결과](https://ifarm.nl/erikt/research/np-chunking.html).

### 과제 - NLP로 봇 개선하기

이전 단원에서는 아주 간단한 Q&A 봇을 만들었습니다. 이제 입력의 감정을 분석하고 그에 맞는 응답을 출력해 Marvin을 좀 더 공감하는 봇으로 만들어 보겠습니다. 또한 `noun_phrase` 를 식별하고 그것에 관해 질문해야 합니다.

더 나은 대화형 봇을 만들 때 수행할 단계:

1. 사용자가 봇과 상호작용하는 방법을 안내하는 지침 출력
2. 반복문 시작 
   1. 사용자 입력 받기
   2. 사용자가 종료를 요청했다면 반복문 종료
   3. 사용자 입력을 처리하고 적절한 감정 응답 판별
   4. 감정 표현에서 명사구가 감지되면 복수형으로 바꾸고 해당 주제에 관해 추가 입력 요청
   5. 응답 출력
3. 2단계로 돌아가기

다음은 TextBlob으로 감정을 판별하는 코드 조각입니다. 감정 응답의 <em>단계</em> 는 네 가지뿐입니다. (원한다면 더 추가할 수 있습니다.):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

다음은 참고할 수 있는 샘플 출력입니다. (사용자 입력은 앞에 >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

가 붙은 줄에 표시됩니다: [여기](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ 지식 확인

1. 공감하는 응답을 통해 봇이 실제로 사용자를 이해했다고 누군가가 착각하게 만들 수 있을까요?
2. 명사구를 식별하면 봇이 더 '그럴듯해' 보일까요?
3. 문장에서 '명사구'를 추출하는 것이 유용한 이유는 무엇일까요?

---

앞의 지식 확인에서 봇을 구현하고 친구에게 테스트해 보세요. 친구를 속일 수 있나요? 봇을 더 '그럴듯하게' 만들 수 있나요?

## 🚀 도전 과제

앞의 지식 확인에 나온 과제 하나를 선택해 구현해 보세요. 친구에게 봇을 테스트해 보세요. 친구를 속일 수 있나요? 봇을 더 '그럴듯하게' 만들 수 있나요?

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## 복습 및 자기 학습

다음 몇 개 단원에서는 감정 분석에 대해 더 배우게 됩니다. 다음과 같은 글을 읽으며 이 흥미로운 기법을 조사해 보세요: [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## 과제 

[봇이 대답하도록 만들기](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->