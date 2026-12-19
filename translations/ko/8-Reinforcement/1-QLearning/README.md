# 강화 학습과 Q-Learning 소개

![스케치노트로 살펴보는 머신러닝의 강화 학습 요약](../../../../translated_images/ko/ml-reinforcement.94024374d63348db.webp)
> 스케치노트 작성: [Tomomi Imura](https://www.twitter.com/girlie_mac)

강화 학습에는 에이전트, 여러 상태, 각 상태에서 수행할 수 있는 일련의 행동이라는 세 가지 중요한 개념이 있습니다. 지정된 상태에서 행동을 수행하면 에이전트는 보상을 받습니다. 컴퓨터 게임 Super Mario를 다시 떠올려 보세요. 여러분은 Mario이고, 게임 레벨에서 절벽 가장자리에 서 있습니다. 머리 위에는 동전이 있습니다. Mario인 여러분이 게임 레벨의 특정 위치에 있는 것… 이것이 바로 여러분의 상태입니다. 오른쪽으로 한 걸음 이동하는 것 (하나의 행동) 은 절벽 아래로 떨어지게 하며, 낮은 점수를 받게 됩니다. 반면 점프 버튼을 누르면 점수를 얻고 살아남을 수 있습니다. 이는 긍정적인 결과이며, 양의 점수를 받아야 합니다.

강화 학습과 시뮬레이터 (게임)를 사용하면, 살아남고 가능한 한 많은 점수를 얻는 보상을 극대화하도록 게임을 플레이하는 방법을 배울 수 있습니다.

[![강화 학습 소개](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 위 이미지를 클릭하면 Dmitry가 강화 학습에 관해 설명하는 내용을 들을 수 있습니다

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## 사전 준비 및 설정

이번 강의에서는 Python 코드를 실습합니다. 컴퓨터에서든 클라우드 환경에서든 이 강의의 Jupyter Notebook 코드를 실행할 수 있어야 합니다.

다음을 열어 [강의 노트북](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) 강의를 따라 하며 실습을 진행할 수 있습니다.

> **참고:** 클라우드에서 이 코드를 여는 경우, 다음 파일도 가져와야 합니다. 이 파일은 노트북 코드에서 사용됩니다. 노트북과 같은 디렉터리에 넣으세요. 다음 항목이 설치되어 있는지 확인하세요. [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) 파일도 노트북 코드에서 사용됩니다. 노트북과 같은 디렉터리에 넣으세요. 다음 항목이 설치되어 있는지 확인하세요. `numpy`, `matplotlib`및 `opencv-python` 가 설치되어 있습니다 (`pip install numpy matplotlib opencv-python`)는 `rlboard.py` 보드를 렌더링하는 데 OpenCV를 사용합니다 (`cv2`) 보드를 렌더링합니다.

## 소개

이번 강의에서는 다음의 세계를 살펴보겠습니다. **[피터와 늑대](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, 러시아 작곡가의 음악 동화에서 영감을 얻은 [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev)를 바탕으로 **강화 학습** 을 사용해 Peter가 주변 환경을 탐험하고, 맛있는 사과를 모으고, 늑대와 마주치지 않도록 하겠습니다.

**강화 학습** (RL) 은 다음과 같은 대상의 최적 행동을 학습할 수 있게 해주는 학습 기법입니다. <strong>에이전트</strong> 어떤 <strong>환경</strong> 에서 여러 번 실험을 수행하는 방식으로 학습합니다. 이 환경의 에이전트에는 다음과 같은 <strong>목표</strong>, 가 있어야 하며, 목표는 다음과 같은 **보상 함수**.

## 환경

간단히 하기 위해 Peter의 세계가 한 변의 크기가 다음과 같은 정사각형 보드라고 가정해 봅시다. `width` × `height`. 다음과 같습니다.

![Peter의 환경](../../../../translated_images/ko/environment.40ba3cb66256c93f.webp)

이 보드의 각 칸은 다음 중 하나일 수 있습니다.

* <strong>땅</strong>, Peter와 다른 생명체가 걸어 다닐 수 있는 곳입니다.
* <strong>물</strong>, 물 위는 당연히 걸어 다닐 수 없습니다.
* 나무 <strong>나무</strong> 또는 <strong>풀</strong>, 쉴 수 있는 곳입니다.
* 사과 <strong>사과</strong>, Peter가 먹을 것을 얻기 위해 발견하면 기뻐할 만한 것을 나타냅니다.
* 늑대 <strong>늑대</strong>, 위험하므로 피해야 합니다.

별도의 Python 모듈이 있습니다. [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py)이 환경에서 작동하는 코드가 포함되어 있습니다. 개념을 이해하는 데 이 코드가 중요하지는 않으므로 모듈을 가져와 예제 보드를 만드는 데 사용하겠습니다. (코드 블록 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

이 코드를 실행하면 위 그림과 비슷한 환경의 이미지가 출력됩니다.

## 행동과 정책

이 예에서 Peter의 목표는 늑대와 다른 장애물을 피하면서 사과를 찾는 것입니다. 이를 위해 사과를 찾을 때까지 이리저리 걸어 다니면 됩니다.

따라서 어떤 위치에서든 위, 아래, 왼쪽, 오른쪽 중 하나의 행동을 선택할 수 있습니다.

이러한 행동을 딕셔너리로 정의하고, 각각을 해당하는 좌표 변화 쌍에 연결하겠습니다. 예를 들어 오른쪽으로 이동하는 것은 (`R`) 쌍에 해당합니다 `(1,0)`. (코드 블록 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

요약하면, 이 시나리오의 전략과 목표는 다음과 같습니다.

- <strong>전략</strong>, 우리 에이전트의 (Peter) 은 이른바 <strong>정책</strong>. 으로 정의됩니다. 정책은 주어진 상태에서 수행할 행동을 반환하는 함수입니다. 여기서 문제의 상태는 플레이어의 현재 위치를 포함한 보드로 나타냅니다.

- <strong>목표</strong>, 는 결국 문제를 효율적으로 해결할 수 있는 좋은 정책을 학습하는 것입니다. 기준으로 삼을 간단한 정책으로는 **무작위 이동**.

## 무작위 이동

먼저 무작위 이동 전략을 구현해 문제를 해결해 봅시다. 무작위 이동에서는 사과에 도달할 때까지 허용된 행동 중 다음 행동을 무작위로 선택합니다. (코드 블록 3).

1. 아래 코드로 무작위 이동을 구현하세요.

    ```python
    def random_policy(m):
        return random.choice(list(actions))
    
    def walk(m,policy,start_position=None):
        n = 0 # number of steps
        # set initial position
        if start_position:
            m.human = start_position 
        else:
            m.random_start()
        while True:
            if m.at() == Board.Cell.apple:
                return n # success!
            if m.at() in [Board.Cell.wolf, Board.Cell.water]:
                return -1 # eaten by wolf or drowned
            while True:
                a = actions[policy(m)]
                new_pos = m.move_pos(m.human,a)
                if m.is_valid(new_pos) and m.at(new_pos)!=Board.Cell.water:
                    m.move(a) # do the actual move
                    break
            n+=1
    
    walk(m,random_policy)
    ```

    다음의 호출은 `walk` 해당 경로의 길이를 반환해야 하며, 이 길이는 실행할 때마다 달라질 수 있습니다. 

1. 이동 실험을 여러 번 실행합니다. (예를 들어 100회)한 다음 결과 통계를 출력합니다 (코드 블록 4):

    ```python
    def print_statistics(policy):
        s,w,n = 0,0,0
        for _ in range(100):
            z = walk(m,policy)
            if z<0:
                w+=1
            else:
                s += z
                n += 1
        print(f"Average path length = {s/n}, eaten by wolf: {w} times")
    
    print_statistics(random_policy)
    ```

    경로의 평균 길이는 약 30~40걸음입니다. 가장 가까운 사과까지의 평균 거리가 약 5~6걸음이라는 점을 고려하면 상당히 긴 거리입니다.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## 보상 함수

정책을 더 지능적으로 만들려면 어떤 이동이 다른 이동보다 "더 나은지" 이해해야 합니다. 이를 위해 목표를 정의해야 합니다.

목표는 다음과 같은 **보상 함수**, 로 정의할 수 있습니다. 이 함수는 각 상태에 대해 점수를 반환합니다. 점수가 높을수록 보상 함수의 값이 큽니다. (코드 블록 5)

```python
move_reward = -0.1
goal_reward = 10
end_reward = -10

def reward(m,pos=None):
    pos = pos or m.human
    if not m.is_valid(pos):
        return end_reward
    x = m.at(pos)
    if x==Board.Cell.water or x == Board.Cell.wolf:
        return end_reward
    if x==Board.Cell.apple:
        return goal_reward
    return move_reward
```

보상 함수에서 흥미로운 점은 대부분의 경우 *게임이 끝날 때에만 상당한 보상을 받는다는 것입니다*. 즉, 알고리즘은 마지막에 긍정적인 보상으로 이어지는 "좋은" 단계를 기억하고 그 중요도를 높여야 합니다. 반대로 좋지 않은 결과로 이어지는 모든 이동은 억제해야 합니다.

## Q-Learning

여기서 살펴볼 알고리즘은 **Q-Learning**. 이라고 합니다. 이 알고리즘에서는 정책을 다음과 같은 함수 (또는 자료 구조) 로 정의하며, 이를 **Q-테이블**. 이라고 합니다. Q-테이블은 주어진 상태에서 각 행동이 얼마나 "좋은지" 기록합니다.

Q-테이블은 표나 다차원 배열로 나타내는 것이 편리한 경우가 많기 때문에 그렇게 부릅니다. 보드의 크기가 `width` × `height`이므로, 다음 형태의 numpy 배열을 사용해 Q-테이블을 나타낼 수 있습니다. `width` × `height` × `len(actions)`: (코드 블록 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Q-테이블의 모든 값을 같은 값, 여기서는 -0.25로 초기화한다는 점에 유의하세요. 각 상태에서 모든 이동이 똑같이 좋다는 뜻이므로, 이는 "무작위 이동" 정책에 해당합니다. Q-테이블을 다음 함수에 전달하면 보드에 표를 시각화할 수 있습니다. `plot` 보드에 표를 시각화하는 함수: `m.plot(Q)`.

![Peter의 환경](../../../../translated_images/ko/env_init.04e8f26d2d60089e.webp)

각 칸의 가운데에는 선호하는 이동 방향을 나타내는 "화살표"가 있습니다. 모든 방향이 동일하므로 점이 표시됩니다.

이제 시뮬레이션을 실행하고 환경을 탐색하여 Q-테이블 값의 더 나은 분포를 학습해야 합니다. 그러면 사과까지 가는 경로를 훨씬 빠르게 찾을 수 있습니다.

## Q-Learning의 핵심: 벨만 방정식

이동을 시작하면 각 행동에는 보상이 따릅니다. 즉, 이론적으로는 즉각적인 보상이 가장 큰 행동을 다음 행동으로 선택할 수 있습니다. 하지만 대부분의 상태에서는 한 번의 이동으로 사과에 도달하는 목표를 달성할 수 없으므로, 어느 방향이 더 나은지 즉시 판단할 수 없습니다.

> 중요한 것은 즉각적인 결과가 아니라, 시뮬레이션이 끝났을 때 얻게 될 최종 결과라는 점을 기억하세요.

이처럼 지연되는 보상을 고려하려면 다음의 원리를 사용해야 합니다. **[동적 계획법](https://en.wikipedia.org/wiki/Dynamic_programming)**, 을 사용하면 문제를 재귀적으로 생각할 수 있습니다.

현재 상태가 *s*, 이고 다음 상태 *s'*. 로 이동하려 한다고 가정해 봅시다. 그렇게 하면 즉각적인 보상 *r(s,a)*, 을 받으며, 여기에 미래의 보상이 더해집니다. Q-테이블이 각 행동의 "매력도"를 올바르게 반영한다고 가정하면, 상태 *s'* 에서 다음 행동 *a* 을 선택할 것이며, 이 행동은 다음 값 *Q(s',a')*. 의 최댓값에 해당합니다. 따라서 상태 *s* 에서 얻을 수 있는 최선의 미래 보상은 다음과 같이 정의됩니다. `max`<sub>a'</sub>*Q(s',a')* (여기서 최댓값은 가능한 모든 행동에 대해 계산합니다. *a'* 상태 *s'*).

이를 통해 다음의 **벨만 공식** 을 얻습니다. 이 공식은 상태 *s*, 에서 행동 *a*:

<img src="../../../../translated_images/ko/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

에 대한 Q-테이블 값을 계산합니다. 여기서 γ는 이른바 <strong>할인율</strong> 이며, 미래 보상보다 현재 보상을 얼마나 더 선호할지, 또는 그 반대일지를 결정합니다.

## 학습 알고리즘

위 방정식을 바탕으로 이제 학습 알고리즘의 의사 코드를 작성할 수 있습니다.

* 모든 상태와 행동에 대해 같은 숫자로 Q-테이블 Q를 초기화
* 학습률 α ← 1로 설정
* 시뮬레이션을 여러 번 반복
   1. 무작위 위치에서 시작
   1. 반복
        1. 행동 선택 *a* 상태 *s*
        2. 새 상태로 이동해 행동 수행 *s'*
        3. 게임 종료 조건에 도달하거나 총 보상이 너무 작으면 시뮬레이션 종료  
        4. 새 상태에서 보상 *r* 계산
        5. 벨만 방정식에 따라 Q-함수 갱신: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. 총 보상을 갱신하고 α를 감소시킵니다.

## 활용과 탐색

위 알고리즘에서는 2.1단계에서 행동을 정확히 어떻게 선택할지 지정하지 않았습니다. 무작위로 행동을 선택하면 환경을 무작위로 <strong>탐색하게</strong> 되며, 자주 죽을 가능성이 높고 평소에는 가지 않을 영역도 탐색하게 됩니다. 다른 방법으로는 이미 알고 있는 Q-테이블 값을 <strong>활용하여</strong> 최선의 행동을 선택하는 방법이 있습니다. 즉, (Q-테이블 값이 더 높은) 상태 *s*. 에서 최선의 행동을 선택하는 것입니다. 하지만 이렇게 하면 다른 상태를 탐색하지 못하므로 최적의 해결책을 찾지 못할 가능성이 있습니다.

따라서 가장 좋은 방법은 탐색과 활용 사이에서 균형을 잡는 것입니다. 상태 *s* 에서 Q-테이블의 값에 비례하는 확률로 행동을 선택하면 됩니다. 처음에는 Q-테이블의 값이 모두 같으므로 무작위 선택과 같습니다. 하지만 환경에 대해 더 많이 학습할수록 최적 경로를 따를 가능성이 커지는 한편, 에이전트가 때때로 탐색하지 않은 경로를 선택하도록 할 수 있습니다.

## Python 구현

이제 학습 알고리즘을 구현할 준비가 되었습니다. 그 전에 Q-테이블의 임의의 숫자를 해당 행동의 확률 벡터로 변환하는 함수도 필요합니다.

1. 함수 만들기 `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    몇 가지 `eps` 를 원래 벡터에 더합니다. 초기에는 벡터의 모든 구성 요소가 같으므로 0으로 나누는 일을 방지하기 위해서입니다.

학습 알고리즘을 5000회 실험(에포크라고도 함)에 걸쳐 실행합니다. <strong>에포크</strong>: (코드 블록 8)
```python
for epoch in range(5000):

    # Pick initial point
    m.random_start()

    # Start travelling
    n = 0
    cum_reward = 0
    while True:
        x, y = m.human
        v = probs(Q[x, y])
        a = random.choices(list(actions), weights=v)[0]
        dpos = actions[a]
        m.move(dpos, check_correctness=False) # we allow player to move outside the board, which terminates episode
        r = reward(m)
        cum_reward += r
        if r == end_reward or cum_reward < -1000:
            lpath.append(n)
            break
        alpha = np.exp(-n / 10e5)
        gamma = 0.5
        ai = action_idx[a]
        Q[x, y, ai] = (1 - alpha) * Q[x, y, ai] + alpha * (r + gamma * Q[x + dpos[0], y + dpos[1]].max())
        n += 1
```

이 알고리즘을 실행하면 각 단계에서 서로 다른 행동의 매력도를 나타내는 값으로 Q-테이블이 갱신됩니다. 각 칸에 원하는 이동 방향을 가리키는 벡터를 그려 Q-테이블을 시각화해 볼 수 있습니다. 간단히 하기 위해 화살촉 대신 작은 원을 그립니다.

<img src="../../../../translated_images/ko/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## 정책 확인

Q-Table에는 각 상태에서 각 행동의 "매력도"가 나열되어 있으므로, 이를 사용해 세계에서 효율적으로 이동하는 방법을 정의하기는 매우 쉽습니다. 가장 간단한 경우에는 Q-Table 값이 가장 높은 행동을 선택할 수 있습니다. (코드 블록 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> 위 코드를 여러 번 실행해 보면 가끔 코드가 "멈춰" 노트북의 STOP 버튼을 눌러 중단해야 하는 경우가 있습니다. 최적 Q-값의 관점에서 두 상태가 서로를 "가리키는" 상황이 발생할 수 있기 때문입니다. 이런 경우 에이전트는 두 상태 사이를 무한히 오가게 됩니다.

## 🚀도전 과제

> **과제 1:** 수정하세요 `walk` 경로의 최대 길이를 특정 단계 수로 제한하도록 함수를 (예를 들어 100)그리고 위 코드가 가끔 이 값을 반환하는지 확인하세요.

> **과제 2:** 수정하세요 `walk` 이미 방문한 장소로 되돌아가지 않도록 함수를 `walk` 반복 실행되는 것을 방지할 수 있지만, 에이전트는 여전히 빠져나올 수 없는 위치에 "갇힐" 수 있습니다.

## 이동

더 나은 이동 정책은 학습 중 사용했던 정책, 즉 활용과 탐색을 결합한 정책입니다. 이 정책에서는 Q-Table의 값에 비례하는 특정 확률로 각 행동을 선택합니다. 이 전략을 사용해도 에이전트가 이미 탐색한 위치로 되돌아갈 수는 있지만, 아래 코드에서 볼 수 있듯이 원하는 위치까지의 평균 경로 길이는 매우 짧습니다 (기억하세요 `print_statistics` 시뮬레이션을 100회 실행합니다): (코드 블록 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

이 코드를 실행하면 이전보다 평균 경로 길이가 훨씬 짧은 3~6 범위의 값이 나와야 합니다.

## 학습 과정 살펴보기

앞서 언급했듯이 학습 과정은 문제 공간의 구조에 대해 탐색하는 것과 습득한 지식을 활용하는 것 사이의 균형입니다. 학습 결과, (에이전트가 목표까지 짧은 경로를 찾도록 돕는 능력은) 향상되었지만, 학습 과정에서 평균 경로 길이가 어떻게 변하는지 살펴보는 것도 흥미롭습니다.

<img src="../../../../translated_images/ko/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

학습 과정에서 얻은 교훈은 다음과 같이 요약할 수 있습니다.

- **평균 경로 길이 증가**. 여기서 처음에는 평균 경로 길이가 증가하는 것을 볼 수 있습니다. 환경에 대해 아무것도 모를 때는 좋지 않은 상태, 즉 물이나 늑대가 있는 곳에 갇히기 쉽기 때문일 것입니다. 더 많이 학습하고 이 지식을 활용하기 시작하면 환경을 더 오래 탐색할 수 있지만, 사과가 어디 있는지는 아직 잘 모릅니다.

- **더 많이 학습할수록 경로 길이 감소**. 충분히 학습하고 나면 에이전트가 목표를 달성하기 쉬워지고 경로 길이가 줄어들기 시작합니다. 하지만 여전히 탐색을 계속하므로 최적 경로에서 벗어나 새로운 선택지를 탐색하는 일이 잦고, 이로 인해 경로가 최적 경로보다 길어집니다.

- **길이가 급격히 증가**. 이 그래프에서 길이가 어느 시점에 급격히 증가한 것도 볼 수 있습니다. 이는 과정이 확률적이며, Q-Table 계수를 새 값으로 덮어써서 어느 시점에 "망칠" 수 있음을 보여줍니다. 이상적으로는 학습률을 낮춰 이를 최소화해야 합니다 (예를 들어 학습이 끝날 무렵에는 Q-Table 값을 작은 폭으로만 조정합니다).

전반적으로 학습 과정의 성공과 품질은 학습률, 학습률 감소율, 할인율 등의 매개변수에 크게 좌우된다는 점을 기억해야 합니다. 이런 매개변수를 흔히 <strong>하이퍼파라미터</strong>, 다음과 구분하기 위해 이렇게 부릅니다 <strong>매개변수</strong>, 학습 중 최적화하는 (예를 들어 Q-Table 계수)입니다. 가장 적합한 하이퍼파라미터 값을 찾는 과정을 **하이퍼파라미터 최적화**, 라고 하며, 이 주제는 별도로 다룰 만합니다.

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## 과제 
[더 현실적인 세계](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->