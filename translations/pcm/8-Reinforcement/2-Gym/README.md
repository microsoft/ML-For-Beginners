# CartPole Skating

Di problem wey we dey solve for di lesson before fit look like small toy problem wey no really apply for real-life situations. But e no be so, because plenty real-world problems get dis same pattern too — including playing Chess or Go. Dem dey similar because we get board wey get rules and a **state wey get fixed number of values**.

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Introduction

For dis lesson, we go use di same Q-Learning principles for problem wey get **state wey dey continuous**, wey mean say state na one or more real numbers. We go handle dis problem:

> **Problem**: If Peter wan escape from di wolf, e need fit move faster. We go see how Peter fit learn to skate, especially how to keep balance, using Q-Learning.

![Di great escape!](../../../../translated_images/pcm/escape.18862db9930337e3.webp)

> Peter and im friends get creative to escape from di wolf! Image by [Jen Looper](https://twitter.com/jenlooper)

We go use one simplified way to balance wey dem dey call **CartPole** problem. For di cartpole world, we get one horizontal slider wey fit move go left or right, and di goal na to balance one upright pole on top di slider.

<img alt="a cartpole" src="../../../../translated_images/pcm/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Wetin you need before you start

For dis lesson, we go use **Gymnasium** (wey be di maintained successor to di old OpenAI Gym) to simulate different **environments**. You fit run di code for dis lesson locally (for example, from Visual Studio Code or Jupyter Notebook), and if na so, creating environment with `render_mode="human"` go open di simulation for new window. If you dey run am for headless or cloud environment wey no get display, no use `render_mode` while training, or use `render_mode="rgb_array"` to capture frames as images.

## Gymnasium

For di lesson before, di rules of di game and di state come from di `Board` class wey we define ourselves. For here, we go use special **simulation environment**, wey go simulate di physics behind di balancing pole. One of di most popular simulation libraries for training reinforcement learning algorithms na [Gymnasium](https://gymnasium.farama.org/), wey di [Farama Foundation](https://farama.org/)dey maintain. With Gymnasium, we fit create different **environments**, from classic control problems like CartPole reach Atari games.

> **Note**: You fit explore other classic control environments for di [Gymnasium documentation](https://gymnasium.farama.org/environments/classic_control/).

First, make we install Gymnasium (including di `classic-control` extra wey CartPole rendering need) and import di libraries we need (code block 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Exercise - set up cartpole environment

To work with cartpole balancing problem, we need initialize di environment wey match am. Each environment get:

- **Observation space** wey define how di information wey we receive from di environment dey arranged. For cartpole problem, we receive di pole position, speed, and some other values.

- **Action space** wey define di actions wey we fit take. For our case, di action space dey discrete, and e get two actions - **left** and **right**. (code block 2)

1. To initialize di environment with local display window, pass `render_mode="human"` to `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

To see how di environment dey work, make we run short simulation for 100 steps. For each step, we provide one action to take — for dis simulation, we just choose action randomly from `action_space`. 

1. Run di code below and see wetin e lead to. Because we create di environment with `render_mode="human"`, Gymnasium go render each step by itself — you no need call `env.render()` manually. Reset di environment anytime one episode end (`terminated or truncated`).

    ✅ Remember, e better make you run dis code for local Python installation! (code block 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    You suppose see something wey resemble dis image:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. During simulation, we need get observations so we fit decide wetin to do. For Gymnasium, `reset()` dey return `(observation, info)`, and `step()` dey return five values: current observations, reward, one `terminated` flag (wey show say di pole don fall or di cart don waka pass di boundary), one `truncated` flag (wey show say di episode don reach maximum step limit), and one `info` dictionary. Episode go end if `terminated` or `truncated` na `True`: (code block 4)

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

    You go see something like dis for di notebook output:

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

    Di observation vector wey dem return for each simulation step get dis values:
    - Cart position
    - Cart speed
    - Pole angle
    - Pole rotation speed

1. Get di minimum and maximum value of those numbers: (code block 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    You fit also notice say reward value for every simulation step dey always 1. Na because our goal na to survive as long as possible, meaning make di pole stay close to upright position for as long as e fit.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## State discretization

For Q-Learning, we need build Q-Table wey define wetin to do for each state. To do dis, di state need to be **discrete**, more exactly, e suppose get limited number of discrete values. So, we need somehow to **discretize** our observations, and map dem to a limited set of states.

We fit do dis in a few ways:

- **Divide am into bins**. If we know di interval of one value, we fit divide di interval into some number of **bins**, and replace di value with di bin number wey e belong to. We fit do dis with di numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) method. For dis case, we go know di exact size of di state, because e go depend on di number of bins we choose for discretization.
  
✅ We fit use linear interpolation to bring values inside one limited interval (for example, from -20 reach 20), then convert di numbers to integers by rounding dem. Dis give us small control over di size of di state, especially if we no know di exact ranges of input values. For example, for our case, 2 out of 4 values no get upper/or lower bounds, and dis fit lead to infinite number of states.

For our example, we go use di second approach. As you fit notice later, even though upper/and lower bounds no dey defined, those values hardly ever go outside certain limited intervals, so states with extreme values go dey very rare.

1. Na dis function go take observation from our model and produce tuple of 4 integer values: (code block 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Make we also explore another discretization method wey use bins: (code block 7)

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

1. Make we now run short simulation and observe those discrete environment values. You fit try both `discretize` and `discretize_bins` see whether dem dey different.

    ✅ discretize_bins dey return di bin number, wey start from 0. So, for input variable values around 0, e go return di number from di middle of di interval (10). For discretize, we no worry about di range of output values, so dem fit be negative too. Because of dis, di state values no shift, and 0 still mean 0. (code block 8)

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

    ✅ Because we no use `render_mode`, dis simulation go run for background without opening window, and e go run much faster. Pass `render_mode="human"` to `gym.make` if you wan watch am run. We go use dis headless mode during our Q-Learning training loop.

## Di Q-Table structure

For our lesson before, di state na simple pair of numbers from 0 to 8, so e make sense to represent Q-Table with numpy tensor wey get shape 8x8x2. If we use bins discretization, we still know di size of our state vector, so we fit use di same approach and represent state with array wey get shape 20x20x10x10x2 (here, 2 na di size of action space, and di first dimensions match di number of bins we choose to use for each parameter for observation space).

But sometimes, we no know di exact dimensions of di observation space. For `discretize` function, we fit never know for sure say our state go stay inside certain limits, because some original values no get bounds. So, we go use small different approach and represent Q-Table with dictionary. 

1. Use di pair *(state,action)* as di dictionary key, and di value go match di Q-Table entry value. (code block 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    For here, we also define one function `qvalues()`, wey dey return list of Q-Table values for one state, covering all di possible actions. If di entry no dey inside Q-Table, we go return 0 as di default.

## Make we start Q-Learning

Now we don ready to teach Peter how to balance!

1. First, make we set some hyperparameters: (code block 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    For here, `alpha` na di **learning rate** wey define how much we suppose adjust di current Q-Table values for each step. For di lesson before, we start with 1, then reduce `alpha` am to smaller values during training. For dis example, we go keep am constant just to make things simple, and you fit try adjusting `alpha` values later.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Make di algorithm better

We fit also make two improvements to di algorithm from di lesson before:

- **Calculate average cumulative reward**, across some simulations. We go print di progress every 5000 episodes and calculate di average cumulative reward for each 5000-episode window. For Gymnasium `CartPole-v1`, episodes fit last up to 500 steps, and di registered reward threshold na **475**.
  
- **Calculate di highest average cumulative result**, `Qmax`, then save one copy of di Q-Table wey match dat result (`Qbest`). When you run di training, you go notice say sometimes di average cumulative result start to drop. We wan keep di Q-Table values wey match di best model wey training don see.

1. Collect all cumulative rewards from each simulation inside `rewards` vector so we fit plot dem later. (code block 11)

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

Na some things you fit notice from those results:

- **Compare training averages with di threshold**. During training, we still dey explore randomly (`1 - epsilon` of di time) and calculate average across 5000 episodes, so training averages fit lower than di result wey you get when you evaluate di learned policy by always choosing di best action. To check whether di policy reach `CartPole-v1`'s reward threshold of **475** (out of 500 maximum steps), evaluate `Qbest` across 100 separate episodes without exploration.
  
- **Reward start to drop**. Sometimes di reward start to drop, meaning say we fit "spoil" values wey we don already learn inside Q-Table with values wey make di situation worse.

Dis observation dey show more clearly if we plot di training progress.

## Plotting Training Progress

During training, we don collect di cumulative reward value for each iteration inside `rewards` vector. Na so e look when we plot am against di iteration number:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![raw progress](../../../../translated_images/pcm/train_progress_raw.2adfdf2daea09c59.webp)

From dis graph, e no possible to know anything, because the way stochastic training process be, the length of training sessions dey vary well-well. To make dis graph make more sense, we fit calculate the **running average** for plenty experiments, make we talk say 100. We fit do dis easily with `np.convolve`: (code block 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![training progress](../../../../translated_images/pcm/train_progress_runav.c71694a8fa9ab359.webp)

## Changing hyperparameters

To make learning more stable, e make sense to adjust some of our hyperparameters during training. Especially:

- **For learning rate**, `alpha`, we fit start with values wey near 1, then dey reduce the parameter. As time dey go, we go dey get good probability values for the Q-Table, so we suppose dey adjust dem small-small, no be to replace dem completely with new values.

- **Increase epsilon**. We fit wan increase the `epsilon` small-small, so we go explore less and exploit more. E probably make sense to start with lower value of `epsilon`, then increase am reach almost 1.

> **Task 1**: Try different hyperparameter values and see if you fit get higher cumulative reward. How close you fit reach the `CartPole-v1` reward threshold of 475 (maximum 500)?

> **Task 2**: Evaluate your trained policy (`Qbest`) for 100 independent episodes (with exploration turned off) and check whether the average reward reach the `CartPole-v1` threshold of 475!

## See the result as e dey happen

E go interesting to actually see how the trained model dey behave. Make we run the simulation and follow the same action selection strategy we use during training, by sampling according to the probability distribution for Q-Table: (code block 13)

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

You suppose see something like dis:

![balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Challenge

> **Task 3**: For here, we use the final copy of Q-Table, wey fit no be the best one. Remember say we don save the Q-Table wey perform best inside `Qbest` variable! Try the same example with the Q-Table wey perform best, by copying `Qbest` go inside `Q` and see if you notice any difference.

> **Task 4**: For here, we no dey choose the best action for every step; instead, we dey sample based on the matching probability distribution. E go make more sense to always choose the best action, wey get the highest Q-Table value? We fit do dis by using `np.argmax` function to find the action number wey match the highest Q-Table value. Use dis strategy and see if e improve the balancing.

## [Quiz after the lecture](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Assignment
[Train one Mountain Car](assignment.md)

## Conclusion

We don learn now how to train agents to get good results just by giving dem a reward function wey define the game state we want, and by giving dem chance to intelligently explore the search space. We don successfully use the Q-Learning algorithm for discrete and continuous environments, but with discrete actions.

E important make we also study situations where action state dey continuous too, and where observation space dey much more complex, like image from Atari game screen. For those problems, many times we need to use more powerful machine learning techniques, like neural networks, to get good results. Those more advanced topics na wetin our upcoming more advanced AI course go cover.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->