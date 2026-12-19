# Introduction to reinforcement learning

Reinforcement learning (RL) is considered one of the fundamental machine learning paradigms, alongside supervised and unsupervised learning. RL is all about making decisions: making the right decisions, or at least learning from them.

Imagine you have a simulated environment such as the stock market. What happens if you impose a given regulation? Does it have a positive or negative effect? If something negative happens, you need to take this _negative reinforcement_, learn from it and change course. If the outcome is positive, you need to build on that _positive reinforcement_.

![peter and the wolf](../../../translated_images/en/peter.779730f9ba3a8a8d.webp)

> Peter and his friends need to escape the hungry wolf! Image by [Jen Looper](https://twitter.com/jenlooper)

## Regional topic: Peter and the Wolf (Russia)

[Peter and the Wolf](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) is a musical fairy tale written by the Russian composer [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). It is a story about a young pioneer named Peter, who bravely leaves his house and goes to a forest clearing to chase the wolf. In this section, we will train machine learning algorithms to help Peter:

- **Explore** the surrounding area and build an optimal navigation map
- **Learn** how to use a skateboard and balance on it to move around faster.

[![Peter and the Wolf](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Click the image above to listen to Prokofiev's Peter and the Wolf

## Reinforcement learning

In previous sections, you saw two examples of machine learning problems:

- **Supervised**, where we have datasets that suggest sample solutions to the problem we want to solve. [Classification](../4-Classification/README.md) and [regression](../2-Regression/README.md) are supervised learning tasks.
- **Unsupervised**, where we do not have labeled training data. The main example of unsupervised learning is [Clustering](../5-Clustering/README.md).

In this section, we will introduce a new type of learning problem that does not require labeled training data. There are several types of such problems:

- **[Semi-supervised learning](https://wikipedia.org/wiki/Semi-supervised_learning)**, where we have a lot of unlabeled data that can be used to pre-train the model.
- **[Reinforcement learning](https://wikipedia.org/wiki/Reinforcement_learning)**, in which an agent learns how to behave by performing experiments in a simulated environment.

### Example: computer game

Suppose you want to teach a computer to play a game, such as chess or [Super Mario](https://wikipedia.org/wiki/Super_Mario). For the computer to play a game, it needs to predict which move to make in each game state. While this may seem like a classification problem, it is not, because we do not have a dataset of states and corresponding actions. Although we may have some data, such as existing chess matches or recordings of players playing Super Mario, that data is unlikely to cover a sufficiently large number of possible states.

Instead of looking for existing game data, **Reinforcement Learning** (RL) is based on the idea of *having the computer play* many times and observing the result. Thus, to apply reinforcement learning, we need two things:

- **An environment** and **a simulator** that allow us to play a game many times. This simulator would define all the game rules, as well as the possible states and actions.

- **A reward function**, that would tell us how well we did during each move or game.

The main difference between other types of machine learning and RL is that in RL, we typically do not know whether we have won or lost until we finish the game. Thus, we cannot say whether a particular move is good or not on its own—we only receive a reward at the end of the game. Our goal is to design algorithms that will allow us to train a model under uncertain conditions. We will learn about an RL algorithm called **Q-learning**.

## Lessons

1. [Introduction to reinforcement learning and Q-Learning](1-QLearning/README.md)
2. [Using a Gymnasium simulation environment](2-Gym/README.md)

## Credits

"Introduction to Reinforcement Learning" was written with ♥️ by [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
This document has been translated using AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). While we strive for accuracy, please be aware that automated translations may contain errors or inaccuracies. The original document in its native language should be considered the authoritative source. For critical information, professional human translation is recommended. We are not liable for any misunderstandings or misinterpretations arising from the use of this translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->