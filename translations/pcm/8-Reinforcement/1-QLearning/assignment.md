# Wurld Wey Realistic Pass

For our situation, Peter fit move around almost without getting tired or hungry. For one wurld wey realistic pass, we gats sit down rest from time to time, and also feed amself. Make we make our wurld realistic pass by implementing these rules:

1. As Peter dey move from one place go another, e dey lose **energy** and e dey gain small **fatigue**.
2. Peter fit gain more energy by eating apples.
3. Peter fit get rid of fatigue by resting under the tree or on the grass (meaning say e walk enter one board location wey get tree or grass - green field)
4. Peter need find and kill the wolf
5. To kill the wolf, Peter need get certain levels of energy and fatigue; otherwise, e go lose the battle.
## Instructions

Use the original [notebook.ipynb](notebook.ipynb) notebook as starting point for your solution.

Change the reward function above according to the game rules, run the reinforcement learning algorithm to learn the best strategy to win the game, and compare the results of random walk with your algorithm based on the number of games wey dem win and lose.

> **Note**: For your new wurld, the state get more details, and apart from human position, e also include fatigue and energy levels. You fit choose to represent the state as one tuple (Board,energy,fatigue), abi define one class for the state (you fit still wan derive am from `Board`), or even change the original `Board` class wey dey inside [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

For your solution, abeg keep the code wey handle random walk strategy, and compare your algorithm results with random walk for the end.

> **Note**: You fit need adjust hyperparameters make e work, especially the number of epochs. Because the game success (to fight the wolf) no dey happen often, expect say the training go take much more time.
## Rubric

| Criteria | Excellent                                                                                                                                                                                             | Good Enough                                                                                                                                                                                | Need Improvement                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Dem don present one notebook wey define new wurld rules, Q-Learning algorithm and some written explanations. Q-Learning fit improve the results well well compared with random walk. | Dem don present notebook, implement Q-Learning and e improve results compared with random walk, but no too much; or notebook no get enough documentation and code no well-organized | Dem try redefine the wurld rules, but Q-Learning algorithm no work, or dem no define the reward function completely |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->