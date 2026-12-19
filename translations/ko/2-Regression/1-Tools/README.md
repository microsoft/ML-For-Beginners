# Python과 Scikit-learn으로 회귀 모델 시작하기

![스케치노트로 보는 회귀 요약](../../../../translated_images/ko/ml-regression.4e4f70e3b3ed446e.webp)

> 스케치노트 작성: [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [이 강의는 R로도 제공됩니다!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## 소개

이 네 개의 강의에서는 회귀 모델을 만드는 방법을 알아봅니다. 회귀 모델의 용도는 잠시 후에 살펴보겠습니다. 하지만 무엇이든 시작하기 전에 필요한 도구를 준비해 두세요!

이 강의에서는 다음을 배웁니다:

- 로컬 머신 러닝 작업을 위해 컴퓨터를 구성합니다.
- Jupyter Notebook을 사용합니다.
- 설치를 포함해 Scikit-learn을 사용합니다.
- 실습을 통해 선형 회귀를 살펴봅니다.

## 설치 및 구성

[![초보자를 위한 머신 러닝 - 머신 러닝 모델을 만들 수 있도록 도구 설정하기](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 위 이미지를 클릭하면 머신 러닝을 위해 컴퓨터를 구성하는 과정을 다룬 짧은 동영상을 볼 수 있습니다.

1. **Python 설치**. 다음 사항을 확인하세요: [Python](https://www.python.org/downloads/) 이 컴퓨터에 설치되어 있어야 합니다. Python은 데이터 과학 및 머신 러닝 작업에 다양하게 사용됩니다. 대부분의 컴퓨터에는 이미 Python이 설치되어 있습니다. 안내에 따라 설치하려면 다음을 참고하세요: [Visual Studio Code용 Python 튜토리얼](https://code.visualstudio.com/docs/python/python-tutorial).

   하지만 Python을 사용하는 경우에 따라 필요한 소프트웨어 버전이 다를 수 있습니다. 따라서 [가상 환경](https://docs.python.org/3/library/venv.html).

2. **Visual Studio Code 설치**. 컴퓨터에 Visual Studio Code가 설치되어 있는지 확인하세요. 다음 안내에 따라 [Visual Studio Code 설치](https://code.visualstudio.com/) 기본 설치를 진행하세요. 이 과정에서는 Visual Studio Code에서 Python을 사용할 예정이므로, 다음 방법을 알아두면 좋습니다: [Visual Studio Code에서 Python 사용](https://code.visualstudio.com/docs/python/python-tutorial).

   > 다음 모음을 따라 실습하며 Python 사용에 익숙해지세요: [학습 모듈](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Visual Studio Code에서 Python 설정하기](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 위 이미지를 클릭하면 VS Code에서 Python을 사용하는 방법을 다룬 동영상을 볼 수 있습니다.

3. **Scikit-learn 설치**, 다음 안내를 [따라 진행하세요](https://scikit-learn.org/stable/install.html). Python 3을 사용해야 하므로 가상 환경을 사용하는 것이 좋습니다. 참고로 M1 Mac에 이 라이브러리를 설치하는 경우, 위에 링크된 페이지에 특별 안내가 있습니다.

1. **Jupyter Notebook 설치**. 다음을 [설치해야 합니다: Jupyter 패키지](https://pypi.org/project/jupyter/).

## 머신 러닝 개발 환경

다음을 사용해 <strong>노트북에서</strong> Python 코드를 작성하고 머신 러닝 모델을 만들게 됩니다. 이러한 파일은 데이터 과학자들이 흔히 사용하는 도구이며, 접미사나 확장자로 식별할 수 있습니다: `.ipynb`.

노트북은 개발자가 코드를 작성하는 동시에 메모를 추가하고 코드에 대한 문서를 작성할 수 있는 대화형 환경입니다. 실험이나 연구 중심 프로젝트에 매우 유용합니다.

[![초보자를 위한 머신 러닝 - 회귀 모델 만들기를 시작하기 위한 Jupyter Notebook 설정](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 위 이미지를 클릭하면 이 실습 과정을 다룬 짧은 동영상을 볼 수 있습니다.

### 실습 - 노트북 사용하기

이 폴더에서 다음 파일을 찾을 수 있습니다: _notebook.ipynb_.

1. 열기 _notebook.ipynb_ 를 Visual Studio Code에서 엽니다.

   Python 3 이상이 시작된 Jupyter 서버가 실행됩니다. 노트북에는 다음과 같은 영역이 있습니다: `run`, 코드 조각. 재생 버튼처럼 생긴 아이콘을 선택하면 코드 블록을 실행할 수 있습니다.

1. 선택하세요: `md` 아이콘을 선택하고 마크다운을 조금 추가한 다음, 다음 텍스트를 입력합니다: **# 노트북에 오신 것을 환영합니다**.

   그런 다음 Python 코드를 추가합니다.

1. 입력하세요: **print('hello notebook')** 를 코드 블록에 입력합니다.
1. 화살표를 선택해 코드를 실행합니다.

   다음 문장이 출력되는 것을 확인할 수 있습니다:

    ```output
    hello notebook
    ```

![노트북을 연 VS Code](../../../../translated_images/ko/notebook.4a3ee31f396b8832.webp)

노트북에 주석을 추가해 코드와 번갈아 배치하면 스스로 이해할 수 있도록 기록을 남길 수 있습니다.

✅ 잠시 생각해 보세요. 웹 개발자의 작업 환경은 데이터 과학자의 작업 환경과 어떻게 다를까요?

## Scikit-learn 시작하기

로컬 환경에서 Python을 설정했고 Jupyter Notebook 사용에도 익숙해졌으니, 이제 Scikit-learn에도 익숙해져 봅시다 (다음과 같이 발음합니다: `sci` 와 같은 소리입니다 `science`). Scikit-learn은 다음을 제공합니다: [광범위한 API](https://scikit-learn.org/stable/modules/classes.html#api-ref) 를 통해 머신 러닝 작업을 수행할 수 있습니다.

공식 [웹사이트](https://scikit-learn.org/stable/getting_started.html)에 따르면, "Scikit-learn은 지도 학습과 비지도 학습을 지원하는 오픈 소스 머신 러닝 라이브러리입니다. 또한 모델 적합, 데이터 전처리, 모델 선택 및 평가를 위한 다양한 도구와 여러 유틸리티를 제공합니다."

이 과정에서는 Scikit-learn과 다른 도구를 사용해 '전통적인 머신 러닝' 작업을 수행하는 모델을 만듭니다. 신경망과 딥러닝은 이후에 제공될 '초보자를 위한 AI' 교육과정에서 더 적절하게 다루므로 의도적으로 제외했습니다.

Scikit-learn을 사용하면 모델을 손쉽게 만들고 평가할 수 있습니다. 주로 숫자 데이터를 다루며 학습 도구로 활용할 수 있는 여러 가지 데이터 세트를 제공합니다. 학생들이 실습해 볼 수 있는 사전 제작 모델도 포함되어 있습니다. 기본 데이터를 불러오고 내장된 추정기를 사용해 간단한 데이터를 바탕으로 첫 Scikit-learn 머신 러닝 모델을 만드는 과정을 살펴봅시다.

## 실습 - 첫 Scikit-learn 노트북

> 이 튜토리얼은 다음 예제에서 영감을 얻었습니다: [선형 회귀 예제](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) Scikit-learn 웹사이트에 있는 예제입니다.


[![초보자를 위한 머신 러닝 - Python으로 첫 선형 회귀 프로젝트 만들기](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 위 이미지를 클릭하면 이 실습 과정을 다룬 짧은 동영상을 볼 수 있습니다.

이 강의와 함께 제공되는 _notebook.ipynb_ 파일에서 '휴지통' 아이콘을 눌러 모든 셀을 지우세요.

이 섹션에서는 학습 목적으로 Scikit-learn에 내장된 당뇨병 관련 소규모 데이터 세트를 사용합니다. 당뇨병 환자를 위한 치료법을 시험하려 한다고 가정해 보세요. 머신 러닝 모델은 여러 변수의 조합을 바탕으로 어떤 환자가 치료에 더 잘 반응할지 알아내는 데 도움이 될 수 있습니다. 시각화한 매우 기본적인 회귀 모델만으로도 이론적인 임상 시험을 구성하는 데 도움이 될 변수에 관한 정보를 얻을 수 있습니다.

✅ 회귀 방법에는 여러 종류가 있으며, 어떤 방법을 선택할지는 알고자 하는 답에 따라 달라집니다. 특정 나이의 사람에게 예상되는 키를 예측하려면 선형 회귀를 사용합니다. 찾으려는 값이 <strong>수치이기</strong>. 때문입니다. 어떤 음식 종류를 비건 음식으로 보아야 하는지 알고 싶다면, 찾으려는 것은 **범주 분류** 이므로 로지스틱 회귀를 사용합니다. 로지스틱 회귀에 대해서는 나중에 더 알아보겠습니다. 데이터에 어떤 질문을 할 수 있을지, 그리고 어떤 방법이 더 적절할지 잠시 생각해 보세요.

이제 작업을 시작해 봅시다.

### 라이브러리 가져오기

이 작업에서는 다음 라이브러리를 가져옵니다:

- **matplotlib**. 유용한 [그래프 도구](https://matplotlib.org/) 이며 선 그래프를 만드는 데 사용합니다.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) 는 Python에서 숫자 데이터를 처리하는 데 유용한 라이브러리입니다.
- **sklearn**. 이것은 [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) 라이브러리입니다.

작업에 도움이 될 라이브러리를 가져옵니다.

1. 다음 코드를 입력해 가져오기를 추가합니다:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   위 코드에서는 다음을 가져옵니다: `matplotlib`, `numpy` 그리고 다음을 가져옵니다: `datasets`, `linear_model` 그리고 `model_selection` 에서 `sklearn`. `model_selection` 는 데이터를 학습 세트와 테스트 세트로 나누는 데 사용됩니다.

### 당뇨병 데이터 세트

내장된 [당뇨병 데이터 세트](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) 에는 당뇨병과 관련된 데이터 샘플 442개와 특성 변수 10개가 포함되어 있으며, 그중 일부는 다음과 같습니다:

- age: 나이(년)
- bmi: 체질량 지수
- bp: 평균 혈압
- s1 tc: T세포 (백혈구의 한 종류)

✅ 이 데이터 세트에는 당뇨병 연구에서 중요한 특성 변수로 '성별'이라는 개념이 포함되어 있습니다. 많은 의료 데이터 세트에서 이러한 이진 분류를 사용합니다. 이와 같은 분류가 어떻게 인구 집단의 일부를 치료 대상에서 배제할 수 있는지 생각해 보세요.

이제 X와 y 데이터를 불러옵니다.

> 🎓 기억하세요. 이것은 지도 학습이므로 이름이 지정된 'y' 타깃이 필요합니다.

새 코드 셀에서 다음을 호출해 당뇨병 데이터 세트를 불러옵니다: `load_diabetes()`. 입력 `return_X_y=True` 은 `X` 가 데이터 행렬이 되고 `y` 가 회귀 타깃이 된다는 것을 나타냅니다.

1. 데이터 행렬의 형태와 첫 번째 요소를 표시하는 print 명령을 추가합니다:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    응답으로 튜플이 반환됩니다. 튜플의 처음 두 값을 각각 다음에 할당합니다: `X` 및 `y` 각각에 대한 자세한 내용은 다음에서 확인하세요: [튜플 정보](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ 데이터와 회귀 타깃 사이의 관계를 생각해 보세요. 선형 회귀는 특성 X와 타깃 변수 y 사이의 관계를 예측합니다. 문서에서 당뇨병 데이터 세트의 [타깃](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) 을 찾을 수 있나요? 이 타깃을 고려할 때 이 데이터 세트는 무엇을 보여 주나요?

2. 다음으로 데이터 세트의 세 번째 열을 선택해 그 일부를 그래프로 표시합니다. 다음을 사용하면 됩니다: `:` 연산자로 모든 행을 선택한 다음, 인덱스 (2)를 사용해 세 번째 열을 선택합니다. 그래프를 그리는 데 필요한 2차원 배열로 데이터를 변형할 수도 있습니다. 이때 `reshape(n_rows, n_columns)`를 사용합니다. 매개변수 중 하나가 -1이면 해당 차원은 자동으로 계산됩니다.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ 언제든 데이터를 출력해 형태를 확인하세요.

3. 이제 그래프로 표시할 데이터가 준비되었으니, 머신이 이 데이터 세트의 숫자 사이에서 논리적인 경계를 찾는 데 도움이 되는지 확인할 수 있습니다. 그러려면 데이터 (X) 와 타깃 (y) 를 모두 테스트 세트와 학습 세트로 나누어야 합니다. Scikit-learn에서는 간단하게 처리할 수 있으며, 지정한 위치에서 테스트 데이터를 나눌 수 있습니다.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. 이제 모델을 학습할 준비가 되었습니다! 선형 회귀 모델을 불러오고 다음을 사용해 X와 y 학습 세트로 학습시킵니다: `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` 는 TensorFlow와 같은 여러 머신 러닝 라이브러리에서 볼 수 있는 함수입니다

5. 그런 다음 함수를 사용해 테스트 데이터로 예측을 만듭니다: `predict()`. 이 예측은 데이터 그룹 사이에 선을 그리는 데 사용됩니다

    ```python
    y_pred = model.predict(X_test)
    ```

6. 이제 데이터를 그래프로 표시할 차례입니다. Matplotlib은 이 작업에 매우 유용한 도구입니다. 모든 X 및 y 테스트 데이터를 산점도로 표시하고, 예측값을 사용해 모델의 데이터 그룹 사이에 가장 적절한 위치로 선을 그립니다.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![당뇨병 데이터 포인트를 표시한 산점도](../../../../translated_images/ko/scatterplot.ad8b356bcbb33be6.webp)

   ✅ 여기서 어떤 일이 일어나고 있는지 생각해 보세요. 작은 데이터 점들 사이로 직선이 지나가는데, 이 선은 정확히 무엇을 나타낼까요? 이 선을 사용해 새로 관측된 데이터 포인트가 그래프의 y축을 기준으로 어디에 위치할지 예측할 수 있는 이유를 알 수 있나요? 이 모델을 실제로 어떻게 활용할 수 있는지 말로 설명해 보세요.

축하합니다! 첫 선형 회귀 모델을 만들고, 이를 이용해 예측한 다음 그래프로 표시했습니다!

---
## 🚀 도전 과제

이 데이터 세트에서 다른 변수를 그래프로 표시해 보세요. 힌트: 다음 줄을 수정하세요: `X = X[:,2]`. 이 데이터 세트의 타깃을 고려할 때, 당뇨병이 진행성 질환이라는 점에 관해 무엇을 알아낼 수 있나요?
## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## 복습 및 자기 학습

이 튜토리얼에서는 단변량 또는 다중 선형 회귀가 아니라 단순 선형 회귀를 다뤘습니다. 이러한 방법의 차이에 대해 조금 읽어 보거나 다음을 살펴보세요: [이 동영상](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

회귀 개념에 대해 더 읽고, 이 기법으로 어떤 종류의 질문에 답할 수 있는지 생각해 보세요. 다음 [튜토리얼](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) 을 통해 이해를 더 깊이 해 보세요.

## 과제

[다른 데이터 세트](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->