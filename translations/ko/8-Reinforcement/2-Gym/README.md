# 카트폴 스케이팅

이전 강의에서 다룬 문제는 실제 상황에 적용하기 어려운 장난감 문제처럼 보일 수 있습니다. 하지만 그렇지 않습니다. 체스나 바둑처럼 현실의 많은 문제도 이와 비슷한 상황을 공유하기 때문입니다. 주어진 규칙이 있는 보드와 **이산 상태**.

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## 소개

이번 강의에서는 Q-러닝의 동일한 원리를 다음과 같은 문제에 적용해 보겠습니다. **연속 상태**, 즉, 하나 이상의 실수로 주어지는 상태입니다. 다음 문제를 다루겠습니다:

> <strong>문제</strong>: 피터가 늑대에게서 도망치려면 더 빠르게 움직일 수 있어야 합니다. Q-러닝을 사용해 피터가 스케이트를 타는 법, 특히 균형을 유지하는 법을 어떻게 배울 수 있는지 살펴보겠습니다.

![위대한 탈출!](../../../../translated_images/ko/escape.18862db9930337e3.webp)

> 피터와 친구들이 늑대에게서 탈출하기 위해 기발한 방법을 생각해 냅니다! 이미지 제공: [Jen Looper](https://twitter.com/jenlooper)

균형 잡기의 간소화된 버전인 <strong>카트폴</strong> 문제를 사용하겠습니다. 카트폴 세계에서는 좌우로 움직일 수 있는 수평 슬라이더가 있고, 목표는 슬라이더 위에 수직 막대의 균형을 잡는 것입니다.

<img alt="a cartpole" src="../../../../translated_images/ko/cartpole.b5609cc0494a14f7.webp" width="200"/>

## 사전 준비 사항

이번 강의에서는 **Gymnasium** (유지 관리되고 있는 기존 OpenAI Gym의 후속 라이브러리) 다양한 <strong>환경을</strong>. 이 강의의 코드는 로컬에서 실행할 수 있습니다 (예를 들어 Visual Studio Code 또는 Jupyter Notebook에서 실행할 수 있습니다). 이 경우 다음을 사용해 환경을 만들면 `render_mode="human"` 새 창에서 시뮬레이션이 열립니다. 디스플레이가 없는 헤드리스 또는 클라우드 환경에서 실행할 때는 학습 중에 생략하거나 `render_mode` 프레임을 이미지로 캡처하려면 사용하세요. `render_mode="rgb_array"` 프레임을 이미지로 캡처하려면 사용하세요.

## Gymnasium

이전 강의에서는 게임의 규칙과 상태를 다음으로 지정했습니다. `Board` 직접 정의한 클래스입니다. 여기서는 특수한 **시뮬레이션 환경을**, 사용해 균형 잡기 막대의 물리 현상을 시뮬레이션합니다. 강화 학습 알고리즘을 학습하는 데 가장 널리 쓰이는 시뮬레이션 라이브러리 중 하나는 [Gymnasium](https://gymnasium.farama.org/)이며, 다음에서 유지 관리합니다: [Farama Foundation](https://farama.org/). Gymnasium을 사용하면 다양한 <strong>환경을</strong>, 만들 수 있습니다. 클래식 제어 문제인 CartPole부터 Atari 게임까지 다룰 수 있습니다.

> <strong>참고</strong>: 다른 클래식 제어 환경은 다음에서 살펴볼 수 있습니다: [Gymnasium 문서](https://gymnasium.farama.org/environments/classic_control/).

먼저 Gymnasium을 설치하고 (CartPole 렌더링용 추가 패키지를 포함해 `classic-control` 필요한 라이브러리를 가져오겠습니다) 코드 블록 1 (코드 블록 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## 연습 - 카트폴 환경 초기화

카트폴 균형 잡기 문제를 다루려면 해당 환경을 초기화해야 합니다. 각 환경에는 다음이 있습니다:

- **관측 공간** 환경에서 받는 정보의 구조를 정의합니다. 카트폴 문제에서는 막대의 위치와 속도, 그리고 몇 가지 다른 값을 받습니다.

- **행동 공간** 가능한 행동을 정의합니다. 여기서 행동 공간은 이산적이며, 두 가지 행동으로 이루어집니다. 즉, <strong>왼쪽</strong> 과 <strong>오른쪽입니다</strong>. (코드 블록 2)

1. 로컬 디스플레이 창에서 환경을 초기화하려면 다음을 전달하세요: `render_mode="human"` 다음에 `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

환경이 어떻게 작동하는지 알아보기 위해 100단계의 짧은 시뮬레이션을 실행해 보겠습니다. 각 단계에서 취할 행동 하나를 지정합니다. 이 시뮬레이션에서는 다음 중 하나를 무작위로 선택합니다: `action_space`. 

1. 아래 코드를 실행하고 어떤 결과가 나오는지 확인하세요. 환경을 다음 옵션으로 만들었기 때문에 `render_mode="human"`Gymnasium이 각 단계를 자동으로 렌더링하므로 다음을 직접 호출할 필요가 없습니다: `env.render()` 에피소드가 끝날 때마다 환경을 초기화하세요 (`terminated or truncated`).

    ✅ 이 코드는 로컬 Python 설치 환경에서 실행하는 것이 좋습니다! (코드 블록 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    다음과 비슷한 이미지가 표시될 것입니다:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. 시뮬레이션 중에는 행동을 결정하기 위해 관측값을 가져와야 합니다. Gymnasium에서 `reset()` 은 다음을 반환하고, `(observation, info)`은 `step()` 다섯 가지 값을 반환합니다. 현재 관측값, 보상, `terminated` 플래그 (막대가 쓰러지거나 카트가 경계를 벗어났는지 여부), 또 다른 `truncated` 플래그 (에피소드가 최대 단계 수에 도달했는지 여부), 그리고 `info` 딕셔너리입니다. 다음 중 하나가 `terminated` 또는 `truncated` 이면 에피소드가 끝납니다 `True`: (코드 블록 4)

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        print(f"{obs} -> {rew}")

    env.close()
    ```

    노트북 출력에서 다음과 같은 내용을 확인할 수 있습니다:

    ```text
    [ 0.03403272 -0.24301182  0.02669811  0.2895829 ] -> 1.0
    [ 0.02917248 -0.04828055  0.03248977  0.00543839] -> 1.0
    [ 0.02820687  0.14636075  0.03259854 -0.27681916] -> 1.0
    [ 0.03113408  0.34100283  0.02706215 -0.55904489] -> 1.0
    [ 0.03795414  0.53573468  0.01588125 -0.84308041] -> 1.0
    ...
    [ 0.17299878  0.15868546 -0.20754175 -0.55975453] -> 1.0
    [ 0.17617249  0.35602306 -0.21873684 -0.90998894] -> 1.0
    ```

    시뮬레이션의 각 단계에서 반환되는 관측 벡터에는 다음 값이 포함됩니다:
    - 카트 위치
    - 카트 속도
    - 막대 각도
    - 막대 회전 속도

1. 해당 값의 최소값과 최대값을 구합니다: (코드 블록 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    또한 시뮬레이션의 각 단계에서 보상 값이 항상 1이라는 점을 알 수 있습니다. 이는 가능한 한 오래 생존하는 것, 즉 가능한 한 오랫동안 막대를 적당히 수직인 상태로 유지하는 것이 목표이기 때문입니다.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## 상태 이산화

Q-러닝에서는 각 상태에서 무엇을 할지 정의하는 Q-테이블을 만들어야 합니다. 이를 위해 상태는 <strong>이산적이어야</strong>, 합니다. 더 정확히 말하면 유한한 개수의 이산 값으로 이루어져야 합니다. 따라서 관측값을 <strong>이산화하여</strong> 유한한 상태 집합에 대응시켜야 합니다.

이를 위한 몇 가지 방법이 있습니다:

- **구간으로 나누기**. 특정 값의 범위를 알고 있다면 해당 범위를 여러 <strong>구간으로</strong>, 나누고 값을 해당하는 구간 번호로 바꿀 수 있습니다. 이는 numpy의 다음 메서드를 사용해 수행할 수 있습니다: [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) 메서드. 이 경우 이산화에 사용할 구간 수에 따라 상태 크기가 결정되므로 상태 크기를 정확히 알 수 있습니다.
  
✅ 선형 보간을 사용해 값을 유한한 구간으로 변환할 수 있습니다 (예를 들어 -20에서 20까지로)바꾼 다음 반올림하여 정수로 변환합니다. 이렇게 하면 상태 크기를 조금 덜 통제할 수 있습니다. 특히 입력값의 정확한 범위를 모르는 경우에 그렇습니다. 예를 들어 여기서는 값 4개 중 2개에 상한이/또는 하한이 없어 상태 수가 무한해질 수 있습니다.

이 예에서는 두 번째 방법을 사용하겠습니다. 나중에 알게 되겠지만, 상한과/하한이 정의되지 않은 값도 특정한 유한 구간을 벗어나는 경우는 드뭅니다. 따라서 극단적인 값을 갖는 상태는 매우 드뭅니다.

1. 다음은 모델의 관측값을 받아 정수 4개로 된 튜플을 생성하는 함수입니다: (코드 블록 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. 구간을 사용하는 또 다른 이산화 방법도 살펴보겠습니다: (코드 블록 7)

    ```python
    def create_bins(i, num):
        return np.arange(num + 1) * (i[1] - i[0]) / num + i[0]

    print("Sample bins for interval (-5,5) with 10 bins\n", create_bins((-5, 5), 10))

    ints = [(-5, 5), (-2, 2), (-0.5, 0.5), (-2, 2)]  # intervals of values for each parameter
    nbins = [20, 20, 10, 10]  # number of bins for each parameter
    bins = [create_bins(ints[i], nbins[i]) for i in range(4)]

    def discretize_bins(x):
        return tuple(int(np.digitize(x[i], bins[i])) for i in range(4))
    ```

1. 이제 짧은 시뮬레이션을 실행하고 환경의 이산화된 값을 관찰해 보겠습니다. 다음 두 가지를 모두 시도해 보고 `discretize` 서로 `discretize_bins` 차이가 있는지 확인해 보세요.

    ✅ discretize_bins 은 0부터 시작하는 구간 번호를 반환합니다. 따라서 입력 변수 값이 0 근처이면 구간의 중간에 해당하는 번호를 반환합니다 (10). discretize에서는 출력값의 범위를 제한하지 않고 음수도 허용했으므로 상태 값은 이동되지 않으며, 0은 0에 해당합니다. (코드 블록 8)

    ```python
    env = gym.make("CartPole-v1")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        # print(discretize_bins(obs))
        print(discretize(obs))

    env.close()
    ```

    ✅ 다음을 생략했으므로 `render_mode`, 이 시뮬레이션은 창을 열지 않고 백그라운드에서 헤드리스 모드로 실행되며, 훨씬 빠릅니다. 다음을 전달하면 `render_mode="human"` 실행 과정을 보려면 `gym.make` 을 사용하세요. Q-러닝 학습 루프에서는 이 헤드리스 모드를 사용하겠습니다.

## Q-테이블 구조

이전 강의에서 상태는 0부터 8까지의 숫자 쌍이므로 Q-테이블을 8x8x2 형태의 numpy 텐서로 나타내는 것이 편리했습니다. 구간 이산화를 사용하면 상태 벡터의 크기도 알려져 있으므로 같은 방법을 사용해 상태를 20x20x10x10x2 형태의 배열로 나타낼 수 있습니다 (여기서 2는 행동 공간의 차원이고, 앞의 차원들은 관측 공간의 각 매개변수에 사용할 구간 수에 해당합니다).

하지만 관측 공간의 정확한 차원을 모르는 경우도 있습니다. 다음의 `discretize` 함수를 사용하는 경우, 원래 값 중 일부에 범위 제한이 없으므로 상태가 특정 한계 안에 머무를지 확신할 수 없습니다. 따라서 조금 다른 방법을 사용해 Q-테이블을 딕셔너리로 나타내겠습니다. 

1. 쌍인 *(상태와 행동을)* 딕셔너리 키로 사용하고, 값은 Q-테이블 항목 값에 해당하도록 합니다. (코드 블록 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    여기서는 다음 함수도 정의합니다: `qvalues()`. 이 함수는 주어진 상태의 모든 가능한 행동에 해당하는 Q-테이블 값 목록을 반환합니다. Q-테이블에 항목이 없으면 기본값으로 0을 반환합니다.

## Q-러닝 시작하기

이제 피터에게 균형 잡는 법을 가르칠 준비가 되었습니다!

1. 먼저 몇 가지 하이퍼파라미터를 설정합니다: (코드 블록 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    여기서 `alpha` 은 <strong>학습률</strong> 이며, 각 단계에서 Q-테이블의 현재 값을 어느 정도 조정할지 정의합니다. 이전 강의에서는 1로 시작한 뒤 학습 중에 `alpha` 를 더 낮은 값으로 줄였습니다. 이 예제에서는 간단히 하기 위해 값을 일정하게 유지하겠습니다. 나중에 `alpha` 값을 조정해 보셔도 좋습니다.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### 알고리즘 개선하기

이전 강의의 알고리즘을 두 가지 더 개선할 수 있습니다:

- **누적 보상 평균 계산**, 여러 시뮬레이션에 걸쳐 계산합니다. 진행 상황을 5000개 에피소드마다 출력하고, 각 5000개 에피소드 구간의 누적 보상 평균을 계산하겠습니다. Gymnasium의 `CartPole-v1`에서는 에피소드가 최대 500단계까지 진행될 수 있고, 등록된 보상 임계값은 **475**.
  
- **최대 평균 누적 결과 계산**, `Qmax`하고 해당 결과에 해당하는 Q-테이블 복사본을 저장합니다 (`Qbest`). 학습을 실행하면 평균 누적 결과가 때때로 떨어지기 시작하는 것을 볼 수 있습니다. 학습 중 관찰된 최상의 모델에 해당하는 Q-테이블 값을 유지하고자 합니다.

1. 각 시뮬레이션의 누적 보상을 모두 다음에 수집합니다: `rewards` 나중에 그래프로 그리기 위한 벡터입니다. (코드 블록 11)

    ```python
    def probs(v, eps=1e-4):
        v = v - v.min() + eps
        v = v / v.sum()
        return v

    env = gym.make("CartPole-v1")
    Qmax = 0
    Qbest = {}
    cum_rewards = []
    rewards = []

    for epoch in range(100000):
        obs, info = env.reset()
        terminated = False
        truncated = False
        cum_reward = 0

        # == do the simulation ==
        while not (terminated or truncated):
            s = discretize(obs)
            if random.random() < epsilon:
                # exploitation - choose an action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions, weights=v)[0]
            else:
                # exploration - choose a random action
                a = random.choice(actions)

            obs, rew, terminated, truncated, info = env.step(a)
            cum_reward += rew
            ns = discretize(obs)
            future_q = 0 if terminated else max(qvalues(ns))
            Q[(s, a)] = (1 - alpha) * Q.get((s, a), 0) + alpha * (rew + gamma * future_q)

        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)

        # == Periodically print results and calculate average reward ==
        if (epoch + 1) % 5000 == 0:
            avg_reward = np.mean(cum_rewards)
            print(f"{epoch + 1}: {avg_reward:.2f}, alpha={alpha}, epsilon={epsilon}")
            if avg_reward > Qmax:
                Qmax = avg_reward
                Qbest = Q.copy()
            cum_rewards = []

    env.close()
    ```

이 결과에서 다음과 같은 점을 확인할 수 있습니다:

- **학습 평균과 임계값 비교**. 학습 중에도 여전히 무작위 탐색을 수행하며 (`1 - epsilon` 시간의) 5000개 에피소드에 걸쳐 평균을 계산하므로, 학습 평균은 탐색 없이 탐욕적으로 학습된 정책을 평가했을 때보다 낮을 수 있습니다. 정책이 `CartPole-v1`의 보상 임계값인 **475** (최대 500단계 중)에 도달하는지 확인하려면 탐색 없이 독립적인 에피소드 100개에 걸쳐 평가하세요. `Qbest` 독립적인 에피소드 100개에 걸쳐 평가하세요.
  
- **보상이 떨어지기 시작함**. 때로는 보상이 떨어지기 시작하는데, 이는 이미 학습한 Q-테이블 값을 상황을 악화시키는 값으로 "망가뜨릴" 수 있다는 뜻입니다.

학습 진행 상황을 그래프로 그리면 이러한 현상을 더 명확하게 확인할 수 있습니다.

## 학습 진행 상황 그래프로 나타내기

학습 중 각 반복에서의 누적 보상 값을 다음에 수집했습니다: `rewards` 벡터입니다. 이를 반복 횟수에 따라 그래프로 나타내면 다음과 같습니다:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![원시 진행 상황](../../../../translated_images/ko/train_progress_raw.2adfdf2daea09c59.webp)

이 그래프만으로는 아무것도 알 수 없습니다. 확률적 학습 과정의 특성상 학습 세션의 길이가 크게 달라지기 때문입니다. 이 그래프를 더 의미 있게 해석하기 위해 계산할 수 있는 **누적 평균** 을 일련의 실험(예를 들어 100회)에 걸쳐 구하면 됩니다. 이는 다음을 사용해 간편하게 수행할 수 있습니다 `np.convolve`: (코드 블록 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![학습 진행 상황](../../../../translated_images/ko/train_progress_runav.c71694a8fa9ab359.webp)

## 하이퍼파라미터 조정

학습을 더 안정적으로 진행하려면 학습 중 일부 하이퍼파라미터를 조정하는 것이 좋습니다. 특히 다음과 같습니다:

- **학습률의 경우**, `alpha`, 처음에는 1에 가까운 값으로 시작한 다음 매개변수를 계속 낮출 수 있습니다. 시간이 지나면 Q-Table에서 좋은 확률 값을 얻을 수 있으므로, 새 값으로 완전히 덮어쓰지 말고 조금씩 조정해야 합니다.

- **엡실론을 높이기**. 탐색률을 `epsilon` 서서히 높여 탐색은 줄이고 활용은 늘릴 수 있습니다. 더 낮은 값의 `epsilon`에서 시작해 거의 1까지 올리는 것이 좋을 것입니다.

> **과제 1**: 하이퍼파라미터 값을 조정해 더 높은 누적 보상을 얻을 수 있는지 확인해 보세요. 보상 임계값인 `CartPole-v1` 475 ((최대 500))?

> **과제 2**: 학습한 정책을 (`Qbest`) 서로 독립적인 100개 에피소드에서 (탐색을 끈 상태로) 평균 보상이 `CartPole-v1` 임계값인 475에 도달하는지 확인하세요!!

## 결과를 직접 확인하기

학습된 모델이 실제로 어떻게 동작하는지 살펴보면 흥미로울 것입니다. 시뮬레이션을 실행하고 Q-Table의 확률 분포에 따라 샘플링하는 등 학습 중과 동일한 행동 선택 전략을 따라 보겠습니다: (코드 블록 13)

```python
env = gym.make("CartPole-v1", render_mode="human")
obs, info = env.reset()
terminated = False
truncated = False

while not (terminated or truncated):
    s = discretize(obs)
    v = probs(np.array(qvalues(s)))
    a = random.choices(actions, weights=v)[0]
    obs, _, terminated, truncated, info = env.step(a)

env.close()
```

다음과 같은 결과가 표시될 것입니다:

![균형을 잡는 카트폴](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀도전 과제

> **과제 3**: 여기서는 Q-Table의 마지막 사본을 사용했지만, 이것이 가장 좋은 사본이 아닐 수도 있습니다. 성능이 가장 좋은 Q-Table을 `Qbest` 변수에! 저장해 두었다는 점을 기억하세요. 성능이 가장 좋은 Q-Table을 사용해 같은 예제를 실행해 보세요. 이를 복사해 `Qbest` 로 옮긴 다음 `Q` 차이가 있는지 확인해 보세요.

> **과제 4**: 여기서는 매 단계에서 가장 좋은 행동을 선택하는 대신, 해당 확률 분포에 따라 샘플링했습니다. Q-Table 값이 가장 높은 행동을 항상 선택하는 편이 더 나을까요? `np.argmax` 함수를 사용해 가장 높은 Q-Table 값에 해당하는 행동 번호를 찾을 수 있습니다. 이 전략을 구현하고 균형 유지가 개선되는지 확인해 보세요.

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## 과제
[마운틴 카 학습하기](assignment.md)

## 결론

이제 게임에서 원하는 상태를 정의하는 보상 함수를 제공하고, 탐색 공간을 지능적으로 탐색할 기회를 줌으로써 에이전트가 좋은 결과를 얻도록 학습시키는 방법을 배웠습니다. 이산 환경과 연속 환경에서 이산 행동을 사용하는 경우에 Q-Learning 알고리즘을 성공적으로 적용해 보았습니다.

행동 상태도 연속적이고 관측 공간이 훨씬 복잡한 상황(예를 들어 Atari 게임 화면의 이미지)도 살펴보는 것이 중요합니다. 이러한 문제에서는 좋은 결과를 얻기 위해 신경망과 같은 더 강력한 머신러닝 기법을 사용해야 하는 경우가 많습니다. 이러한 고급 주제는 앞으로 제공될 보다 심화된 AI 강의에서 다룰 예정입니다.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->