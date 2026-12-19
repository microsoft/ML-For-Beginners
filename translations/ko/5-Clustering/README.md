# 머신러닝을 위한 클러스터링 모델

클러스터링은 서로 비슷한 객체를 찾아 클러스터라고 하는 그룹으로 묶는 머신러닝 작업입니다. 클러스터링이 다른 머신러닝 접근 방식과 다른 점은 이 과정이 자동으로 이루어진다는 것입니다. 실제로 지도 학습의 반대라고 해도 무방합니다.

## 지역별 주제: 나이지리아 청중의 음악 취향을 위한 클러스터링 모델 🎧

나이지리아의 다양한 청중은 음악 취향도 다양합니다. Spotify에서 스크랩한 데이터를 사용하여 (영감을 받은 [이 글](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), 나이지리아에서 인기 있는 음악을 살펴보겠습니다. 이 데이터 세트에는 여러 곡의 ‘댄서블’ 점수, ‘어쿠스틱니스’, 음량, ‘스피치니스’, 인기도 및 에너지에 관한 데이터가 포함되어 있습니다. 이 데이터에서 패턴을 찾아보면 흥미로울 것입니다!

![턴테이블](../../../translated_images/ko/turntable.f2b86b13c53302dc.webp)

> 사진: <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> / <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
이 강의 시리즈에서는 클러스터링 기법을 사용해 데이터를 분석하는 새로운 방법을 알아봅니다. 클러스터링은 데이터 세트에 레이블이 없을 때 특히 유용합니다. 레이블이 있다면 이전 강의에서 배운 분류 기법이 더 유용할 수 있습니다. 하지만 레이블이 없는 데이터를 그룹화하려는 경우에는 클러스터링이 패턴을 찾는 좋은 방법입니다.

> 클러스터링 모델을 다루는 방법을 배우는 데 도움이 되는 유용한 로우코드 도구가 있습니다. 이 작업에는 [Azure ML을 사용해 보세요](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## 강의

1. [클러스터링 소개](1-Visualize/README.md)
2. [K-Means 클러스터링](2-K-Means/README.md)

## 크레딧

이 강의는 🎶 [Jen Looper](https://www.twitter.com/jenlooper) 가 작성했으며, 유용한 검토를 해 주신 [Rishit Dagli](https://twitter.com/rishit_dagli) 와 [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

‘ [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) ’ 데이터 세트는 Spotify에서 스크랩한 데이터를 바탕으로 Kaggle에서 제공되었습니다.

이 강의를 만드는 데 도움이 된 유용한 K-Means 예시로는 다음이 있습니다. [붓꽃 데이터 탐색](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), [입문용 노트북](https://www.kaggle.com/prashant111/k-means-clustering-with-python), 그리고 Kaggle 사용자 ankandash가 만든 가상의 NGO 예시가 있습니다. 이 예시는 현재 더 이상 제공되지 않습니다.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->