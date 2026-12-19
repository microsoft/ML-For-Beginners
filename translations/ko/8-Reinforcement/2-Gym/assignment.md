# Mountain Car 학습

[Gymnasium](https://gymnasium.farama.org/) 는 모든 환경이 동일한 API를 제공하도록 설계되었습니다. 즉, 동일한 메서드 `reset`, `step` 와 `render`동일한 추상화 **행동 공간** 및 **관측 공간**. 구체적으로, `reset()` 반환합니다 `(observation, info)`, `step(action)` 반환합니다 `(observation, reward, terminated, truncated, info)`렌더링은 다음을 통해 설정됩니다 `render_mode` 호출할 때 `gym.make(...)`. 따라서 최소한의 코드 변경만으로 동일한 강화 학습 알고리즘을 서로 다른 환경에 적용할 수 있어야 합니다.

## Mountain Car 환경

[Mountain Car 환경](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) 에는 계곡에 갇힌 자동차가 있습니다:

<img src="../../../../translated_images/ko/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

목표는 매 단계마다 다음 행동 중 하나를 수행하여 계곡을 빠져나와 깃발을 획득하는 것입니다:

| 값 | 의미 |
|---|---|
| 0 | 왼쪽으로 가속 |
| 1 | 가속하지 않음 |
| 2 | 오른쪽으로 가속 |

하지만 이 문제의 핵심은 자동차의 엔진이 한 번에 산을 오를 만큼 강하지 않다는 것입니다. 따라서 성공하는 유일한 방법은 앞뒤로 움직이며 추진력을 키우는 것입니다.

관측 공간은 두 개의 값으로만 구성됩니다:

| 번호 | 관측값  | 최솟값 | 최댓값 |
|-----|--------------|-----|-----|
|  0  | 자동차 위치 | -1.2| 0.6 |
|  1  | 자동차 속도 | -0.07 | 0.07 |

Mountain Car의 보상 체계는 다소 까다롭습니다:

 * 에이전트는 `-1` 매 시간 단계마다 보상을 받으며, 에피소드가 끝날 때까지 가능한 한 적은 단계로 깃발에 도달하도록 유도됩니다 (등록된 보상 임계값은 `-110`).

자동차가 위치의 깃발에 도달하면 에피소드가 종료됩니다 `>= 0.5` (`terminated=True`)또는 200단계 시간 제한에 도달하면 종료됩니다 (`truncated=True`).
## 지침

강화 학습 알고리즘을 조정해 Mountain Car 문제를 해결하세요. 기존의 [notebook.ipynb](notebook.ipynb) 코드에서 새 환경으로 교체하고, 상태 이산화 함수를 변경한 다음, 기존 알고리즘을 최소한의 코드 수정으로 학습시켜 보세요. 하이퍼파라미터를 조정해 결과를 최적화하세요.

> <strong>참고</strong>: 알고리즘이 수렴하도록 하려면 하이퍼파라미터를 조정해야 할 가능성이 높습니다. 
## 평가 기준

| 기준 | 우수 | 적절 | 개선 필요 |
| -------- | --------- | -------- | ----------------- |
|          | CartPole 예제의 Q-Learning 알고리즘을 최소한의 코드 수정으로 성공적으로 조정하여, 200단계 이내에 깃발을 획득하는 문제를 해결할 수 있음 | 인터넷에서 새로운 Q-Learning 알고리즘을 가져와 잘 문서화했거나, 기존 알고리즘을 적용했지만 원하는 결과를 얻지 못함 | 학생이 어떤 알고리즘도 성공적으로 적용하지 못했지만, 해결을 향해 상당한 진전을 이루었음 (상태 이산화, Q-Table 데이터 구조 등을 구현함.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->