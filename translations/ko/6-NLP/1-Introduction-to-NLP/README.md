# 자연어 처리 소개

이 수업에서는 *자연어 처리*, 의 하위 분야인 <em>계산언어학</em>.

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## 소개

일반적으로 NLP라고 불리는 자연어 처리는 머신 러닝이 적용되어 실제 소프트웨어에 사용된 가장 잘 알려진 분야 중 하나입니다.

✅ 여러분이 매일 사용하는 소프트웨어 중 NLP가 내장되어 있을 법한 것이 무엇인지 생각해 볼 수 있나요? 워드 프로세서나 자주 사용하는 모바일 앱은 어떤가요?

다음 내용을 배우게 됩니다:

- **언어의 개념**. 언어가 어떻게 발달했으며 주요 연구 분야는 무엇이었는지 알아봅니다.
- **정의와 개념**. 또한 구문 분석, 문법, 명사와 동사의 식별을 비롯해 컴퓨터가 텍스트를 처리하는 방법에 관한 정의와 개념을 배웁니다. 이 수업에는 몇 가지 코딩 과제가 있으며, 다음 수업에서 코딩하는 법을 배우게 될 중요한 개념도 여러 가지 소개합니다.

## 계산언어학

계산언어학은 수십 년에 걸쳐 연구와 개발이 이루어진 분야로, 컴퓨터가 언어를 다루고 심지어 이해하고 번역하며 언어로 소통하는 방법을 연구합니다. 자연어 처리 (NLP) 는 이와 관련된 분야로, 컴퓨터가 '자연어', 즉 인간의 언어를 처리하는 방법에 초점을 맞춥니다.

### 예시 - 휴대폰 받아쓰기

키보드로 입력하는 대신 휴대폰에 받아쓰기를 하거나 가상 비서에게 질문해 본 적이 있다면, 여러분의 음성은 텍스트 형태로 변환된 다음 처리되거나 *구문 분석되어* 여러분이 말한 언어에서 내용을 파악합니다. 그런 다음 감지된 키워드를 휴대폰이나 비서가 이해하고 동작할 수 있는 형식으로 처리합니다.

![이해](../../../../translated_images/ko/comprehension.619708fc5959b0f6.webp)
> 실제 언어 이해는 어렵습니다! 이미지 제공: [Jen Looper](https://twitter.com/jenlooper)

### 이 기술은 어떻게 구현될까요?

누군가 이를 수행하는 컴퓨터 프로그램을 작성했기 때문에 가능합니다. 수십 년 전 일부 공상 과학 작가들은 사람들이 대부분 컴퓨터와 대화하고 컴퓨터는 사람들이 의도한 바를 항상 정확히 이해할 것이라고 예측했습니다. 안타깝게도 이 문제는 많은 사람이 생각했던 것보다 더 어려운 것으로 드러났습니다. 오늘날에는 훨씬 더 잘 이해되고 있지만, 문장의 의미를 이해하는 측면에서 '완벽한' 자연어 처리를 구현하는 데는 여전히 상당한 어려움이 있습니다. 유머를 이해하거나 문장에서 빈정거림 같은 감정을 감지하는 일은 특히 어렵습니다.

이쯤에서 선생님이 문장의 문법 요소를 설명했던 학교 수업이 떠오를 수도 있습니다. 일부 국가에서는 학생들이 문법과 언어학을 별도 과목으로 배우지만, 많은 국가에서는 초등학교에서 모국어를 배우는 과정의 일부로 이러한 주제를 다룹니다. (읽기와 쓰기 배우기) 그리고 어쩌면 초등학교 이후나 고등학교에서 제2외국어를 배우기도 합니다. 명사와 동사, 부사와 형용사를 구분하는 데 능숙하지 않더라도 걱정하지 마세요.!

만약 여러분이 *단순 현재 시제* 와 *현재 진행형*, 의 차이를 어려워한다면, 여러분만 그런 것은 아닙니다. 이 차이를 알아내는 일은 언어의 원어민에게도 많은 사람에게 어려운 일입니다. 다행히 컴퓨터는 형식적인 규칙을 적용하는 데 매우 능숙하며, 사람처럼 문장을 *구문 분석하는* 코드를 작성하는 법을 배우게 됩니다. 나중에 살펴볼 더 큰 과제는 문장의 <em>의미</em>, 와 <em>정서</em>, 를 이해하는 것입니다.

## 선수 지식

이 수업의 주요 선수 지식은 수업에서 사용하는 언어를 읽고 이해할 수 있는 것입니다. 풀어야 할 수학 문제나 방정식은 없습니다. 원저자는 이 수업을 영어로 작성했지만 다른 언어로도 번역되어 있으므로 번역본을 읽고 있을 수도 있습니다. 여기에는 여러 언어의 문법 규칙을 (비교하기 위해 다양한 언어를 사용하는 예시가 있습니다). 이 예시들은 *번역되지 않았지만* 설명 문구는 번역되었으므로 의미를 이해하는 데 문제가 없을 것입니다.

코딩 과제에서는 Python을 사용하며, 예시는 Python 3.8을 사용합니다.

이 섹션에서는 다음이 필요하며 이를 사용합니다:

- **Python 3 프로그래밍 이해도**.  Python 3 프로그래밍 언어에 대한 이해가 필요합니다. 이 수업에서는 입력, 반복문, 파일 읽기, 배열을 사용합니다.
- **Visual Studio Code + 확장**. Visual Studio Code와 Python 확장을 사용합니다. 원하는 Python IDE를 사용해도 됩니다.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) 은 Python용 간소화된 텍스트 처리 라이브러리입니다. TextBlob 사이트의 안내에 따라 시스템에 설치하세요. (아래에 나온 것처럼 말뭉치도 설치하세요):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 팁: VS Code 환경에서 Python을 바로 실행할 수 있습니다. 자세한 내용은 [문서](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) 를 참조하세요.

## 기계와 대화하기

컴퓨터가 인간의 언어를 이해하도록 만들려는 노력의 역사는 수십 년 전으로 거슬러 올라갑니다. 자연어 처리를 처음으로 고려한 과학자 중 한 명은 *앨런 튜링*.

### '튜링 테스트'

튜링은 1950년대에 <em>인공지능</em> 을 연구하면서, 사람과 컴퓨터가 대화를 나누는 테스트를 (문자로 주고받는 방식으로) 진행할 수 있을지 생각했습니다. 이 대화에 참여한 사람은 자신이 다른 사람과 대화하는지 컴퓨터와 대화하는지 확신할 수 없어야 했습니다.

일정 시간 대화를 나눈 뒤에도 사람이 답변이 컴퓨터에게서 나온 것인지 판단할 수 없다면, 컴퓨터가 <em>생각한다고</em>?

### 할 수 있을까요?

이 아이디어는 *모방 게임* 이라는 파티 게임에서 비롯되었습니다. 이 게임에서는 심문자가 혼자 방에 있고 두 사람 중 누가 (다른 방에 있는) 남성이고 여성인지 판별해야 합니다. 심문자는 쪽지를 보낼 수 있으며, 답변을 읽고 정체를 알 수 없는 사람의 성별을 알아낼 수 있는 질문을 생각해 내야 합니다. 물론 다른 방의 참가자들은 심문자를 속이거나 혼란스럽게 하면서도 솔직히 답하는 듯 보이도록 대답해 심문자를 속이려 합니다.

### Eliza 개발하기

1960년대에 MIT의 한 과학자 *조지프 와이젠바움이* 개발한 [*Eliza는*](https://wikipedia.org/wiki/ELIZA)사람에게 질문을 하고 답변을 이해하는 듯한 인상을 주는 컴퓨터 '치료사'였습니다. 하지만 Eliza는 문장을 구문 분석하고 특정 문법 구조와 키워드를 식별해 그럴듯한 답변을 할 수 있었지만, 문장을 <em>이해한다고</em> I am "<strong>저는</strong> <u>슬퍼요</u>라는 형식의 문장을 입력하면, 문장의 단어를 재배열하고 바꾸어 "얼마나 오랫동안 <strong>당신은</strong> <u>슬퍼했나요</u>". 

?"라고 답할 수도 있었습니다. 이렇게 하면 Eliza가 그 말을 이해하고 후속 질문을 하는 것처럼 보였지만, 실제로는 시제를 바꾸고 단어 몇 개를 덧붙였을 뿐입니다. Eliza가 답변할 수 있는 키워드를 식별하지 못하면, 대신 여러 가지 문장에 두루 적용할 수 있는 무작위 답변을 내놓았습니다. 예를 들어 사용자가 "<strong>당신은</strong> 자전거 <u>예요</u>라고 쓰면, 더 합리적인 답변 대신 "얼마나 오랫동안 <strong>저는</strong> 자전거 <u>였나요</u>?"라고 답해 쉽게 속일 수 있었습니다.

[![Eliza와 대화하기](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 위 이미지를 클릭하면 원본 ELIZA 프로그램에 관한 동영상을 볼 수 있습니다

> 참고: ACM 계정이 있다면 1966년에 발표된 [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) 의 원본 설명을 읽을 수 있습니다. 또는 [위키백과](https://wikipedia.org/wiki/ELIZA)

## 연습 - 기본 대화형 봇 코딩하기

Eliza와 같은 대화형 봇은 사용자의 입력을 받아 마치 이해하고 지능적으로 응답하는 듯한 프로그램입니다. Eliza와 달리 우리가 만들 봇에는 지능적인 대화를 하는 듯한 인상을 주는 여러 규칙이 없습니다. 대신 거의 모든 단순한 대화에서 사용할 수 있는 무작위 응답으로 대화를 이어가는 한 가지 기능만 갖게 됩니다.

### 계획

대화형 봇을 만들 때의 단계:

1. 봇과 상호작용하는 방법을 사용자에게 안내하는 지침을 출력합니다
2. 반복문을 시작합니다
   1. 사용자 입력을 받습니다
   2. 사용자가 종료를 요청했다면 종료합니다
   3. 사용자 입력을 처리하고 응답을 결정합니다 (이 경우 응답은 여러 일반적인 응답 목록에서 무작위로 선택합니다)
   4. 응답을 출력합니다
3. 2단계로 돌아갑니다

### 봇 만들기

이제 봇을 만들어 봅시다. 먼저 몇 가지 문구를 정의하겠습니다.

1. 다음 무작위 응답을 사용해 Python으로 직접 봇을 만들어 보세요:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    참고할 수 있는 예시 출력은 다음과 같습니다 (사용자 입력은 다음으로 시작하는 줄에 있습니다 `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    과제에 대한 한 가지 가능한 해결책은 [여기](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀도전 과제

위의 "멈추고 생각하기" 항목 중 하나를 선택해 코드로 구현해 보거나, 의사 코드로 종이에 해결책을 작성해 보세요.

다음 수업에서는 자연어 구문 분석과 머신 러닝에 관한 몇 가지 다른 접근 방식을 배웁니다.

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## 복습 및 자기 학습

더 읽어 볼 자료로 아래 참고 문헌을 살펴보세요.

### 참고 문헌

1. Schubert, Lenhart, "계산언어학", *스탠퍼드 철학 백과사전* (2020년 봄판), Edward N. Zalta (편집), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. 프린스턴 대학교, "WordNet 소개." [WordNet](https://wordnet.princeton.edu/). 프린스턴 대학교. 2010년. 

## 과제 

[봇을 검색하세요](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->