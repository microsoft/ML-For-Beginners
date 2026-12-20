# Introduction to Reinforcement Learning and Q-Learning

![Summary of reinforcement for machine learning for sketchnote](../../../../translated_images/pcm/ml-reinforcement.94024374d63348db.webp)
> Sketchnote by [Tomomi Imura](https://www.twitter.com/girlie_mac)

Reinforcement learning get three important things inside: the agent, some states, and one set of actions for each state. When agent do one action for one particular state, dem dey give am reward. Make we imagine computer game Super Mario again. Na you be Mario, you dey inside game level, and you stand near edge of cliff. One coin dey above you. You as Mario, inside game level, for one particular position ... na your state be that. To move one step go right (one action) go carry you cross the edge, and that one go give you small numerical score. But if you press jump button, you go score one point and you go still dey alive. Na positive result be that, so e suppose give you positive numerical score.

If you use reinforcement learning and simulator (the game), you fit learn how to play the game to make the reward plenty pass — to stay alive and score as many points as possible.

[![Intro to Reinforcement Learning](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Click the image above to hear Dmitry discuss Reinforcement Learning

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Things wey you need before you start and setup

For this lesson, we go try some code for Python. You suppose fit run the Jupyter Notebook code from this lesson, either for your computer or somewhere for cloud.

You fit open [the lesson notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) and follow this lesson step by step to build am.

> **Note:** If you dey open this code from cloud, you still need to get the [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) file, wey the notebook code dey use. Add am to the same directory wey the notebook dey. Make sure say `numpy`, `matplotlib`, and `opencv-python` don install (`pip install numpy matplotlib opencv-python`), as `rlboard.py` dey use OpenCV (`cv2`) to render the board.

## Introduction

For this lesson, we go explore the world of **[Peter and the Wolf](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, wey take inspiration from musical fairy tale wey one Russian composer write, [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). We go use **Reinforcement Learning** make Peter explore im environment, collect tasty apples and avoid meeting the wolf.

**Reinforcement Learning** (RL) na learning technique wey allow us learn the best behavior for one **agent** inside some **environment** by running plenty experiments. Agent for this environment suppose get one **goal**, wey one **reward function**.

## The environment

To make am simple, make we see Peter's world as square board wey get size `width` x `height`, like this:

![Peter's Environment](../../../../translated_images/pcm/environment.40ba3cb66256c93f.webp)

Each cell for this board fit be any of these:

* **ground**, wey Peter and other creatures fit waka on top.
* **water**, wey you no fit waka on top, as you know.
* one **tree** or **grass**, place wey you fit rest.
* one **apple**, wey represent something wey Peter go happy to find so im fit feed imself.
* one **wolf**, wey dangerous and you suppose avoid.

One separate Python module dey, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), wey get the code to work with this environment. Since this code no important to understand wetin we dey learn, we go import the module and use am create the sample board (code block 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

This code suppose print picture of the environment wey resemble the one above.

## Actions and policy

For our example, Peter's goal na to find apple and avoid wolf and other obstacles. To do this, e fit waka around until e find apple.

So, for any position, e fit choose one of these actions: up, down, left and right.

We go define those actions as dictionary, and connect dem to pairs of coordinate changes wey match. For example, to move go right (`R`) go match one pair `(1,0)`. (code block 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

To summarize, na so the strategy and goal for this situation be:

- **The strategy**, wey our agent use (Peter) na wetin dem call **policy**. Policy na function wey dey return the action for any state. For our case, the problem state na the board, including where the player dey now.

- **The goal**, of reinforcement learning na to eventually learn good policy wey go help us solve the problem well. But for start, make we consider the simplest policy wey dem call **random walk**.

## Random walk

Make we first solve our problem by implementing random walk strategy. With random walk, we go choose the next action anyhow from the actions wey dey allowed, until we reach the apple (code block 3).

1. Implement the random walk with the code wey dey below:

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

    The call to `walk` suppose return the length of the path wey match, and e fit change from one run to another. 

1. Run the walk experiment plenty times (for example, 100), and print the statistics wey come out (code block 4):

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

    Note say the average length of one path na around 30-40 steps, wey plenty well well, when you consider say the average distance to the nearest apple na around 5-6 steps.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Reward function

To make our policy more intelligent, we need understand which moves dey "better" pass others. To do this, we need define our goal.

We fit define the goal with **reward function**, wey go return some score value for each state. The higher the number, the better the reward function. (code block 5)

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

One interesting thing about reward functions be say for most cases, *dem go only give us substantial reward at the end of the game*. This one mean say our algorithm suppose somehow remember the "good" steps wey lead to positive reward at the end, and increase their importance. In the same way, make we discourage all moves wey lead to bad results.

## Q-Learning

One algorithm wey we go discuss here na **Q-Learning**. For this algorithm, dem define the policy with one function (or data structure) wey dem call **Q-Table**. E dey record how "good" each action be for one particular state.

Dem call am Q-Table because e dey convenient to represent am as table, or multi-dimensional array. Since our board get dimensions `width` x `height`, we fit represent the Q-Table with numpy array wey get shape `width` x `height` x `len(actions)`: (code block 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Notice say we initialize all the values for Q-Table with the same value, for our case - 0.25. This one match the "random walk" policy, because all moves for each state dey equally good. We fit pass the Q-Table to the `plot` function so we fit visualize the table on the board: `m.plot(Q)`.

![Peter's Environment](../../../../translated_images/pcm/env_init.04e8f26d2d60089e.webp)

For the center of each cell, one "arrow" dey show the direction of movement wey dem prefer. Since all directions equal, dem dey show one dot.

Now we need run the simulation, explore our environment, and learn better distribution of Q-Table values, wey go help us find the path to the apple much faster.

## Wetin Q-Learning mean: Bellman Equation

Once we start to move, each action go get reward wey match am; we fit theoretically choose the next action based on the highest reward wey we go get immediately. But for most states, the move no go achieve our goal to reach the apple, so we no fit decide immediately which direction better.

> Remember say na no be the immediate result matter, na the final result matter, wey we go get at the end of the simulation.

To account for this reward wey go delay, we need use the principles of **[dynamic programming](https://en.wikipedia.org/wiki/Dynamic_programming)**, wey allow us think about our problem recursively.

Make we say we dey for state *s*, and we wan move go the next state *s'*. If we do am, we go receive the immediate reward *r(s,a)*, wey the reward function define, plus some future reward. If we assume say our Q-Table dey correctly show how "attractive" each action be, then for state *s'* we go choose one action *a* wey match the maximum value of *Q(s',a')*. So, the best future reward we fit get for state *s* go be `max`<sub>a'</sub>*Q(s',a')* (dem dey calculate the maximum here over all the actions wey possible *a'* for state *s'*).

This one give us the **Bellman formula** to calculate the value of Q-Table for state *s*, for action *a*:

<img src="../../../../translated_images/pcm/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Here γ na wetin dem call **discount factor** wey determine how much you suppose prefer the current reward over the future reward, or the other way round.

## Learning Algorithm

With the equation above, we fit now write pseudo-code for our learning algorithm:

* Initialize Q-Table Q with equal numbers for all states and actions
* Set learning rate α ← 1
* Repeat the simulation plenty times
   1. Start from random position
   1. Repeat
        1. Choose one action *a* for state *s*
        2. Do the action by moving go new state *s'*
        3. If we reach the end-of-game condition, or total reward too small - end the simulation  
        4. Calculate reward *r* for the new state
        5. Update Q-Function according to Bellman equation: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Update the total reward and reduce α.

## Exploit or explore

For the algorithm above, we no explain exactly how we suppose choose an action for step 2.1. If we dey choose the action anyhow, we go randomly **explore** the environment, and we fit die often plus explore areas we no normally go. Another way na to **exploit** the Q-Table values wey we don know, and choose the best action (wey get higher Q-Table value) for state *s*. But this one go stop us from exploring other states, and e likely say we no go find the best solution.

So, the best way na to balance exploration and exploitation. We fit do this by choosing the action for state *s* with probabilities wey proportional to values for Q-Table. For the beginning, when all Q-Table values dey the same, e go be like random choice. But as we learn more about our environment, e go more likely say we follow the best route, while still allowing agent choose path we never explore once in a while.

## Python implementation

We don ready now to implement the learning algorithm. Before we do that, we still need one function wey go change any numbers for Q-Table into vector of probabilities for the actions wey match dem.

1. Create one function `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    We add some `eps` to the original vector so e no go divide by 0 at the beginning, when all parts of the vector get the same value.

Run the learning algorithm for 5000 experiments, wey dem also call **epochs**: (code block 8)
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

After we run this algorithm, Q-Table suppose update with values wey show how attractive different actions be at each step. We fit try visualize Q-Table by drawing vector for each cell wey point to the direction of movement we want. To make am simple, we draw small circle instead of arrow head.

<img src="../../../../translated_images/pcm/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Checking the policy

Since Q-Table dey show how attractive each action be for each state, e easy well-well to use am define the best way to waka through our world. For the simplest case, we fit choose the action wey match the highest Q-Table value: (code block 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> If you try the code wey dey above several times, you fit notice say sometimes e "hang", and you go need press the STOP button for the notebook to stop am. This one dey happen because e fit get situations wey two states dey "point" to each other based on the best Q-Value. When this one happen, the agents go dey move between those states forever.

## 🚀Challenge

> **Task 1:** Change the `walk` function make e limit the maximum length of the path to a certain number of steps (for example, 100), and watch the code wey dey above sometimes return this value.

> **Task 2:** Change the `walk` function so e no go return to places wey e don visit before. This go stop `walk` from looping, but the agent fit still end up "trapped" for one place wey e no fit escape from.

## How to Navigate

One better way to navigate na the policy wey we use during training, wey combine exploitation and exploration. With this policy, we go choose each action with one certain probability, according to the values for Q-Table. This strategy fit still make the agent return to one position wey e don explore before, but as you fit see for the code below, e dey make the average path to the place wey e want reach very short (remember say `print_statistics` dey run the simulation 100 times): (code block 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

After you run this code, you suppose get average path length wey small pass before, around 3-6.

## Checking the Learning Process

As we don talk, the learning process na balance between exploration and using the knowledge we don gain about how the problem space take be. We don see say the learning results (the ability to help an agent find short path reach the goal) don improve, but e still interesting to watch how the average path length dey change during the learning process:

<img src="../../../../translated_images/pcm/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

We fit summarize wetin we learn like this:

- **Average path length dey increase**. Wetin we dey see here na say at first, the average path length dey increase. E probably be because when we no know anything about the environment, e easy make we enter bad states, like water or wolf. As we learn more and start to use this knowledge, we fit explore the environment for longer, but we still no sabi well where the apples dey.

- **Path length dey reduce as we learn more**. Once we don learn enough, e dey easier for the agent to reach the goal, and the path length go start to reduce. But we still dey open to exploration, so plenty times we go leave the best path and explore new options, wey go make the path longer pass the best one.

- **Length increase sharp-sharp**. Another thing we fit notice for this graph na say at one point, the length increase sharp-sharp. This show say the process get stochastic nature, and sometimes we fit "spoil" the Q-Table coefficients by writing new values on top them. Ideally, we suppose reduce this one by reducing learning rate (for example, near the end of training, we dey only adjust Q-Table values small-small).

All in all, e important make we remember say the success and quality of the learning process depend well-well on parameters like learning rate, learning rate decay, and discount factor. Dem dey often call these **hyperparameters**, to show the difference between them and **parameters**, wey we dey optimize during training (for example, Q-Table coefficients). Dem dey call the process of finding the best hyperparameter values **hyperparameter optimization**, and e deserve one separate topic.

## [Quiz After the Lecture](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Assignment 
[One More Realistic World](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->