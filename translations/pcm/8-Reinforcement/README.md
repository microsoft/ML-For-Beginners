# Introduction to reinforcement learning

Reinforcement learning, RL, dem dey see am as one of the basic machine learning ways, alongside supervised learning and unsupervised learning. RL na all about making decisions: to make the correct decisions, or at least learn from dem.

Imagine say you get one simulated environment, like stock market. Wetin go happen if you bring one regulation come? E go get positive or negative effect? If something bad happen, you need to take dis _negative reinforcement_, learn from am, and change direction. If na good result, you need to build on top of dat _positive reinforcement_.

![peter and the wolf](../../../translated_images/pcm/peter.779730f9ba3a8a8d.webp)

> Peter and im friends need escape from the hungry wolf! Image by [Jen Looper](https://twitter.com/jenlooper)

## Regional topic: Peter and the Wolf (Russia)

[Peter and the Wolf](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) na musical fairy tale wey one Russian composer write [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Na story about young pioneer Peter, wey bravely comot im house go the forest clearing to chase the wolf. For dis section, we go train machine learning algorithms wey go help Peter:

- **Explore** the area around am and build the best navigation map
- **Learn** how to use skateboard and balance on top am, so e fit move around faster.

[![Peter and the Wolf](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Click the image above to listen to Peter and the Wolf by Prokofiev

## Reinforcement learning

For the sections before dis one, you don see two examples of machine learning problems:

- **Supervised**, where we get datasets wey show sample solutions to the problem we wan solve. [Classification](../4-Classification/README.md) and [regression](../2-Regression/README.md) na supervised learning tasks.
- **Unsupervised**, where we no get training data wey get labels. The main example of unsupervised learning na [Clustering](../5-Clustering/README.md).

For dis section, we go introduce you to one new type of learning problem wey no need training data wey get labels. E get different types of dis kind problem:

- **[Semi-supervised learning](https://wikipedia.org/wiki/Semi-supervised_learning)**, where we get plenty data wey no get labels, wey we fit use to pre-train the model.
- **[Reinforcement learning](https://wikipedia.org/wiki/Reinforcement_learning)**, where one agent learn how to behave by doing experiments for some simulated environment.

### Example - computer game

Suppose say you wan teach computer to play game, like chess, or [Super Mario](https://wikipedia.org/wiki/Super_Mario). Make computer fit play game, we need am to predict which move e go make for each state of the game. E fit look like classification problem, but e no be so—because we no get dataset wey get states and the actions wey match dem. We fit get some data, like chess matches wey don happen or recordings of people playing Super Mario, but e likely say the data no go cover enough of all the possible states.

Instead of searching for game data wey already dey, **Reinforcement Learning** (RL) dey based on the idea of *making the computer play* many times and observing the result. So, to use Reinforcement Learning, we need two things:

- **An environment** and **a simulator** wey go allow us to play game many times. This simulator go define all the game rules, and all the possible states and actions.

- **A reward function**, wey go tell us how well we do for each move or game.

The main difference between other types of machine learning and RL na say for RL, most times we no know whether we win or lose until we finish the game. So, we no fit talk whether one particular move by itself good or bad—we only get reward at the end of the game. Our goal na to design algorithms wey go let us train model when things no certain. We go learn about one RL algorithm wey dem call **Q-learning**.

## Lessons

1. [Introduction to reinforcement learning and Q-Learning](1-QLearning/README.md)
2. [Using a Gymnasium simulation environment](2-Gym/README.md)

## Credits

Dem write "Introduction to Reinforcement Learning" with ♥️, and [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->