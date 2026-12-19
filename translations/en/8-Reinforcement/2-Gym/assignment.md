# Train Mountain Car

[Gymnasium](https://gymnasium.farama.org/) has been designed so that all environments provide the same API—that is, the same methods `reset`, `step` and `render`, and the same abstractions for **action space** and **observation space**. Specifically, `reset()` returns `(observation, info)`, `step(action)` returns `(observation, reward, terminated, truncated, info)`, and rendering is configured via `render_mode` when calling `gym.make(...)`. Thus, the same reinforcement learning algorithms should be adaptable to different environments with minimal code changes.

## A Mountain Car Environment

[Mountain Car environment](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) contains a car stuck in a valley:

<img src="../../../../translated_images/en/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

The goal is to get out of the valley and capture the flag by choosing one of the following actions at each step:

| Value | Meaning |
|---|---|
| 0 | Accelerate to the left |
| 1 | Do not accelerate |
| 2 | Accelerate to the right |

The main trick of this problem, however, is that the car's engine is not strong enough to climb the mountain in a single pass. Therefore, the only way to succeed is to drive back and forth to build up momentum.

The observation space consists of just two values:

| Num | Observation  | Min | Max |
|-----|--------------|-----|-----|
|  0  | Car Position | -1.2| 0.6 |
|  1  | Car Velocity | -0.07 | 0.07 |

The reward system for the Mountain Car is rather tricky:

 * The agent receives a reward of `-1` at every timestep until the episode ends, encouraging it to reach the flag in as few steps as possible (the registered reward threshold is `-110`).

The episode ends when the car reaches the flag at position `>= 0.5` (`terminated=True`), or when the 200-step time limit is reached (`truncated=True`).
## Instructions

Adapt our reinforcement learning algorithm to solve the Mountain Car problem. Start with the existing [notebook.ipynb](notebook.ipynb) code, substitute the new environment, change the state discretization functions, and try to train the existing algorithm with minimal code modifications. Optimize the result by adjusting the hyperparameters.

> **Note**: Hyperparameter adjustments may be needed to make the algorithm converge. 
## Rubric

| Criteria | Exemplary | Adequate | Needs Improvement |
| -------- | --------- | -------- | ----------------- |
|          | The Q-Learning algorithm is successfully adapted from the CartPole example with minimal code modifications and is able to capture the flag in under 200 steps. | A new Q-Learning algorithm has been adopted from the Internet and is well documented; or an existing algorithm has been adopted but does not achieve the desired results | The student was unable to successfully adopt an algorithm but has made substantial progress toward a solution (implemented state discretization, Q-Table data structure, etc.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
This document has been translated using AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). While we strive for accuracy, please be aware that automated translations may contain errors or inaccuracies. The original document in its native language should be considered the authoritative source. For critical information, professional human translation is recommended. We are not liable for any misunderstandings or misinterpretations arising from the use of this translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->