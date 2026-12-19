# Train Mountain Car

[Gymnasium](https://gymnasium.farama.org/) dem design am so wey all environments dey provide the same API — dat is, the same methods `reset`, `step` and `render`, plus the same abstractions of **action space** and **observation space**. Specifically, `reset()` dey return `(observation, info)`, `step(action)` dey return `(observation, reward, terminated, truncated, info)`, and dem dey configure rendering through `render_mode` wen dem dey call `gym.make(...)`. So e suppose dey possible to adapt the same reinforcement learning algorithms to different environments with small code changes.

## Mountain Car Environment

[Mountain Car environment](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) get one car wey stuck inside valley:

<img src="../../../../translated_images/pcm/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Di goal na to comot from di valley and capture di flag, by doing one of these actions at each step:

| Value | Meaning |
|---|---|
| 0 | Accelerate go left |
| 1 | No accelerate |
| 2 | Accelerate go right |

But di main trick for dis problem be say di car engine no strong enough to climb di mountain in one go. So di only way to succeed na to drive back and forth to build up momentum.

Di observation space get only two values:

| Num | Observation  | Min | Max |
|-----|--------------|-----|-----|
|  0  | Car Position | -1.2| 0.6 |
|  1  | Car Velocity | -0.07 | 0.07 |

Di reward system for Mountain Car get some tricky parts:

 * Di agent dey receive reward of `-1` for every timestep until di episode end, to encourage am make e reach di flag in as few steps as possible (di registered reward threshold na `-110`).

Di episode dey end when di car reach di flag for position `>= 0.5` (`terminated=True`), or when di 200-step time limit reach (`truncated=True`).
## Instructions

Adapt our reinforcement learning algorithm to solve di Mountain Car problem. Start with di existing [notebook.ipynb](notebook.ipynb) code, change to di new environment, change di state discretization functions, and try make di existing algorithm train with as few code changes as possible. Optimize di result by adjusting hyperparameters.

> **Note**: You go likely need to adjust hyperparameters make di algorithm converge. 
## Rubric

| Criteria | Excellent | Okay | Needs Improvement |
| -------- | --------- | -------- | ----------------- |
|          | Dem successfully adapt di Q-Learning algorithm from di CartPole example with small code changes, and e fit solve di problem of capturing di flag in under 200 steps. | Dem use one new Q-Learning algorithm from di Internet, but e get good documentation; or dem adapt di existing algorithm, but e no reach di results dem want | Student no fit successfully adapt any algorithm, but e don make big steps towards di solution (e don implement state discretization, Q-Table data structure, and so on.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->