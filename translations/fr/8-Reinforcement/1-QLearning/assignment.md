# Un monde plus réaliste

Dans notre situation, Peter pouvait se déplacer presque sans se fatiguer ni avoir faim. Dans un monde plus réaliste, nous devons nous asseoir et nous reposer de temps en temps, et aussi nous nourrir. Rendons notre monde plus réaliste en mettant en œuvre les règles suivantes :

1. En se déplaçant d’un endroit à un autre, Peter perd de l’ **énergie** et gagne un peu de **fatigue.**.
2. Peter peut regagner de l’énergie en mangeant des pommes.
3. Peter peut se débarrasser de sa fatigue en se reposant sous l’arbre ou sur l’herbe (c’est-à-dire en se déplaçant vers une case du plateau où il y a un arbre ou de l’herbe — un champ vert)
4. Peter doit trouver et tuer le loup
5. Pour tuer le loup, Peter doit avoir un certain niveau d’énergie et de fatigue, sinon il perd le combat.
## Instructions

Utilisez le [notebook.ipynb](notebook.ipynb) d’origine comme point de départ de votre solution.

Modifiez la fonction de récompense ci-dessus selon les règles du jeu, exécutez l’algorithme d’apprentissage par renforcement pour apprendre la meilleure stratégie pour gagner la partie, et comparez les résultats de la marche aléatoire avec ceux de votre algorithme en termes de nombre de parties gagnées et perdues.

> **Remarque**: Dans votre nouveau monde, l’état est plus complexe et, en plus de la position de l’humain, il comprend également les niveaux de fatigue et d’énergie. Vous pouvez choisir de représenter l’état sous la forme d’un tuple (Board,energy,fatigue), ou définir une classe pour l’état (; vous pouvez aussi vouloir la dériver de `Board`), ou même modifier la classe d’origine `Board` dans [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Dans votre solution, veuillez conserver le code responsable de la stratégie de marche aléatoire et comparer à la fin les résultats de votre algorithme à ceux de la marche aléatoire.

> **Remarque**: Vous devrez peut-être ajuster les hyperparamètres pour que cela fonctionne, en particulier le nombre d’époques. Comme la réussite du jeu consistant à (combattre le loup) est un événement rare, prévoyez une durée d’entraînement beaucoup plus longue.
## Barème

| Critères | Excellent                                                                                                                                                                                             | Satisfaisant                                                                                                                                                                                | À améliorer                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Un notebook est présenté avec la définition des nouvelles règles du monde, l’algorithme Q-Learning et quelques explications textuelles. Q-Learning permet d’améliorer considérablement les résultats par rapport à la marche aléatoire. | Le notebook est présenté, Q-Learning est implémenté et améliore les résultats par rapport à la marche aléatoire, mais pas de manière significative ; ou bien le notebook est mal documenté et le code est mal structuré | Une tentative de redéfinition des règles du monde est faite, mais l’algorithme Q-Learning ne fonctionne pas ou la fonction de récompense n’est pas entièrement définie |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->