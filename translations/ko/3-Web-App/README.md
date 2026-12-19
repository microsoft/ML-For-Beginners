# 머신러닝 모델을 사용하는 웹 앱 만들기

이 교육과정에서는 응용 머신러닝 주제를 소개합니다. Scikit-learn 모델을 파일로 저장하여 웹 애플리케이션에서 예측에 사용하는 방법을 알아봅니다. 모델을 저장한 다음에는 Flask로 만든 웹 앱에서 모델을 사용하는 방법을 배웁니다. 먼저 UFO 목격 기록에 관한 데이터로 모델을 만듭니다! 그런 다음 위도와 경도 값, 그리고 초 단위의 숫자를 입력하면 어느 국가에서 UFO 목격을 신고했는지 예측하는 웹 앱을 만듭니다.

![UFO 주차장](../../../translated_images/ko/ufo.9e787f5161da9d4d.webp)

사진 제공: <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> 게시 위치: <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## 강의

1. [웹 앱 만들기](1-Web-App/README.md)

## 크레딧

‘웹 앱 만들기’는 다음 분의 ♥️와 함께 작성되었습니다: [Jen Looper](https://twitter.com/jenlooper).

♥️ 퀴즈는 Rohan Raj가 작성했습니다.

이 데이터 세트에는 미국 국립 UFO 보고 센터에 신고된 UFO 목격 기록이 포함되어 있습니다 (NUFORC). 이 데이터 세트는 원래 다음에 게시되었습니다: [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (보관된 사본), 이 저장소에는 다음 파일로 포함되어 있습니다: [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

웹 앱 아키텍처는 부분적으로 다음 분의 작업을 참고했습니다: [Abhinav Sagar의 작업](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->