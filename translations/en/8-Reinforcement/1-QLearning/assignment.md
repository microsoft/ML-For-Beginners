# A More Realistic World

In our situation, Peter was able to move around almost without getting tired or hungry. In a more realistic world, we have to sit down and rest from time to time, and also feed ourselves. Let's make our world more realistic by implementing the following rules:

1. By moving from one place to another, Peter loses **energy** and gains some **fatigue**.
2. Peter can regain energy by eating apples.
3. Peter can get rid of fatigue by resting under a tree or on the grass (i.e., by moving onto a board tile with a tree or grass—a green field)
4. Peter needs to find and kill the wolf
5. To kill the wolf, Peter needs to have certain levels of energy and fatigue; otherwise, he loses the battle.
## Instructions

Use the original [notebook.ipynb](notebook.ipynb) notebook as a starting point for your solution.

Modify the reward function above according to the rules of the game, run the reinforcement learning algorithm to learn the best strategy for winning the game, and compare the results of a random walk with your algorithm in terms of the number of games won and lost.

> **Note**: In your new world, the state is more complex and, in addition to the human's position, also includes fatigue and energy levels. You may choose to represent the state as a tuple (Board, energy, fatigue), or define a class for the state (you may also want to derive it from `Board`), or even modify the original `Board` class inside [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

In your solution, please keep the code responsible for the random walk strategy, and compare your algorithm's results with those of the random walk at the end.

> **Note**: You may need to adjust the hyperparameters to make it work, especially the number of epochs. Because winning the game by (fighting the wolf) is a rare event, you can expect a much longer training time.
## Rubric

| Criteria | Exemplary                                                                                                                                                                                             | Adequate                                                                                                                                                                                | Needs Improvement                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | A notebook is presented with a definition of the new world rules, a Q-Learning algorithm, and some textual explanations. Q-Learning significantly improves the results compared with a random walk. | A notebook is presented and Q-Learning is implemented, but it improves the results compared with a random walk only slightly; or the notebook is poorly documented and the code is not well structured. | An attempt is made to redefine the rules of the world, but the Q-Learning algorithm does not work, or the reward function is not fully defined. |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
This document has been translated using AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). While we strive for accuracy, please be aware that automated translations may contain errors or inaccuracies. The original document in its native language should be considered the authoritative source. For critical information, professional human translation is recommended. We are not liable for any misunderstandings or misinterpretations arising from the use of this translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->