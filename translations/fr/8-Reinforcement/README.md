# Introduction à l’apprentissage par renforcement

L’apprentissage par renforcement, ou RL, est considéré comme l’un des paradigmes fondamentaux de l’apprentissage automatique, aux côtés de l’apprentissage supervisé et de l’apprentissage non supervisé. Le RL concerne les décisions : prendre les bonnes décisions ou, à tout le moins, apprendre de ses erreurs.

Imaginez que vous disposiez d’un environnement simulé, comme le marché boursier. Que se passe-t-il si vous imposez une réglementation donnée ? A-t-elle un effet positif ou négatif ? Si quelque chose de négatif se produit, vous devez prendre ce _renforcement négatif_, et en tirer des leçons, puis changer de cap. Si le résultat est positif, vous devez vous appuyer sur ce _renforcement positif_.

![Pierre et le Loup](../../../translated_images/fr/peter.779730f9ba3a8a8d.webp)

> Pierre et ses amis doivent échapper au loup affamé! Image de [Jen Looper](https://twitter.com/jenlooper)

## Sujet régional : Pierre et le Loup (Russie)

[Pierre et le Loup](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) est un conte musical écrit par le compositeur russe [Sergueï Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). C’est l’histoire du jeune pionnier Pierre, qui sort courageusement de chez lui pour se rendre dans une clairière et poursuivre le loup. Dans cette section, nous entraînerons des algorithmes d’apprentissage automatique qui aideront Pierre à :

- **Explorer** les environs et établir une carte de navigation optimale
- **Apprendre** à utiliser un skateboard et à garder l’équilibre dessus afin de se déplacer plus rapidement.

[![Pierre et le Loup](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Cliquez sur l’image ci-dessus pour écouter Pierre et le Loup de Prokofiev

## Apprentissage par renforcement

Dans les sections précédentes, vous avez découvert deux exemples de problèmes d’apprentissage automatique :

- **Apprentissage supervisé**, où nous disposons de jeux de données proposant des solutions exemples au problème que nous voulons résoudre. [Classification](../4-Classification/README.md) et [régression](../2-Regression/README.md) sont des tâches d’apprentissage supervisé.
- **Apprentissage non supervisé**, dans lequel nous ne disposons pas de données d’entraînement étiquetées. Le principal exemple d’apprentissage non supervisé est le [clustering](../5-Clustering/README.md).

Dans cette section, nous allons vous présenter un nouveau type de problème d’apprentissage qui ne nécessite pas de données d’entraînement étiquetées. Il en existe plusieurs types :

- **[Apprentissage semi-supervisé](https://wikipedia.org/wiki/Semi-supervised_learning)**, où nous disposons de nombreuses données non étiquetées qui peuvent servir à préentraîner le modèle.
- **[Apprentissage par renforcement](https://wikipedia.org/wiki/Reinforcement_learning)**, dans lequel un agent apprend à se comporter en réalisant des expériences dans un environnement simulé.

### Exemple : jeu vidéo

Supposons que vous vouliez apprendre à un ordinateur à jouer à un jeu, comme les échecs ou [Super Mario](https://wikipedia.org/wiki/Super_Mario). Pour que l’ordinateur puisse jouer, nous devons lui faire prédire le coup à jouer dans chacun des états du jeu. Cela peut sembler être un problème de classification, mais ce n’en est pas un, car nous ne disposons pas d’un jeu de données associant des états à des actions. Nous pouvons avoir quelques données, comme des parties d’échecs existantes ou des enregistrements de joueurs jouant à Super Mario, mais il est probable qu’elles ne couvrent pas suffisamment de nombreux états possibles.

Au lieu de rechercher des données de jeu existantes, **l’apprentissage par renforcement** ((RL)) repose sur l’idée de *faire jouer l’ordinateur* à de nombreuses reprises et d’observer le résultat. Ainsi, pour appliquer l’apprentissage par renforcement, nous avons besoin de deux choses :

- **Un environnement** et **un simulateur** qui nous permettent de jouer à un jeu de nombreuses fois. Ce simulateur définirait toutes les règles du jeu, ainsi que les états et les actions possibles.

- **Une fonction de récompense**, qui nous indiquerait dans quelle mesure nous avons réussi chaque coup ou chaque partie.

La principale différence entre les autres types d’apprentissage automatique et le RL est qu’en RL, nous ne savons généralement pas si nous avons gagné ou perdu avant la fin de la partie. Nous ne pouvons donc pas dire si un coup donné, à lui seul, est bon ou non : nous ne recevons une récompense qu’à la fin de la partie. Notre objectif est de concevoir des algorithmes qui nous permettront d’entraîner un modèle dans des conditions incertaines. Nous allons découvrir un algorithme de RL appelé **Q-learning**.

## Leçons

1. [Introduction à l’apprentissage par renforcement et au Q-Learning](1-QLearning/README.md)
2. [Utiliser un environnement de simulation Gymnasium](2-Gym/README.md)

## Crédits

« Introduction à l’apprentissage par renforcement » a été écrit avec ♥️ par [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->