# 머신러닝을 위한 회귀 모델
## 지역 주제: 북미 호박 가격을 예측하는 회귀 모델 🎃

북미에서는 핼러윈에 호박을 무서운 얼굴로 조각하는 일이 흔합니다. 이 매력적인 채소에 대해 더 알아봅시다!

![잭오랜턴](../../../translated_images/ko/jack-o-lanterns.181c661a9212457d.webp)
> 사진 제공: <a href="https://unsplash.com/@teutschmann?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Beth Teutschmann</a> 출처: <a href="https://unsplash.com/s/photos/jack-o-lanterns?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
## 배울 내용

[![회귀 소개](https://img.youtube.com/vi/5QnJtDad4iQ/0.jpg)](https://youtu.be/5QnJtDad4iQ "Regression Introduction video - Click to Watch!")
> 🎥 위 이미지를 클릭하면 이 강의의 짧은 소개 영상을 볼 수 있습니다

이 섹션의 강의에서는 머신러닝의 맥락에서 여러 회귀 유형을 다룹니다. 회귀 모델은 변수 간의 관계를 파악하는 데 도움이 됩니다 _관계_ 를 변수 간에 분석합니다. 이러한 유형의 모델은 길이, 온도, 나이와 같은 값을 예측할 수 있으며, 데이터 포인트를 분석하면서 변수 간의 관계를 밝혀냅니다.

이 강의 시리즈에서는 선형 회귀와 로지스틱 회귀의 차이점과 어느 한쪽을 다른 쪽보다 우선적으로 사용해야 하는 경우를 알아봅니다.

[![초보자를 위한 머신러닝 - 머신러닝 회귀 모델 소개](https://img.youtube.com/vi/XA3OaoW86R8/0.jpg)](https://youtu.be/XA3OaoW86R8 "ML for beginners - Introduction to Regression models for Machine Learning")

> 🎥 위 이미지를 클릭하면 회귀 모델을 소개하는 짧은 동영상을 볼 수 있습니다.

이 강의 모음에서는 머신러닝 작업을 시작하기 위한 준비를 합니다. 여기에는 데이터 과학자들이 흔히 사용하는 환경인 노트북을 관리하도록 Visual Studio Code를 구성하는 과정이 포함됩니다. 머신러닝 라이브러리인 Scikit-learn을 알아보고, 이 장에서는 회귀 모델에 중점을 두어 첫 모델을 만들어 봅니다.

> 회귀 모델을 다루는 방법을 배우는 데 도움이 되는 유용한 로우코드 도구가 있습니다. 이 작업에 [Azure ML을 사용해 보세요](https://docs.microsoft.com/learn/modules/create-regression-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

### 강의

1. [도구 살펴보기](1-Tools/README.md)
2. [데이터 관리](2-Data/README.md)
3. [선형 및 다항 회귀](3-Linear/README.md)
4. [로지스틱 회귀](4-Logistic/README.md)

---
### 제작진

‘회귀를 활용한 머신러닝’은 다음 사람이 ♥️를 담아 작성했습니다: [Jen Looper](https://twitter.com/jenlooper)

♥️ 퀴즈 기여자: [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan) 및 [Ornella Altunyan](https://twitter.com/ornelladotcom)

호박 데이터 세트는 다음에서 제안했습니다: [Kaggle의 이 프로젝트](https://www.kaggle.com/usda/a-year-of-pumpkin-prices) 데이터 출처: [특용 작물 터미널 시장 표준 보고서](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) 미국 농무부에서 배포한 자료입니다. 분포를 정규화하기 위해 품종별 색상에 관한 데이터 포인트를 추가했습니다. 이 데이터는 퍼블릭 도메인에 속합니다.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->