# Entraîner Mountain Car

[Gymnasium](https://gymnasium.farama.org/) a été conçu de manière à ce que tous les environnements fournissent la même API, c’est-à-dire les mêmes méthodes `reset`, `step` et `render`, ainsi que les mêmes abstractions de **espace d’action** et **espace d’observation**. Plus précisément, `reset()` renvoie `(observation, info)`, `step(action)` renvoie `(observation, reward, terminated, truncated, info)`, et le rendu est configuré via `render_mode` lors de l’appel de `gym.make(...)`. Il devrait donc être possible d’adapter les mêmes algorithmes d’apprentissage par renforcement à différents environnements en apportant un minimum de modifications au code.

## Un environnement Mountain Car

[Environnement Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) contient une voiture coincée dans une vallée :

<img src="../../../../translated_images/fr/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

L’objectif est de sortir de la vallée et d’atteindre le drapeau en effectuant à chaque étape l’une des actions suivantes :

| Valeur | Signification |
|---|---|
| 0 | Accélérer vers la gauche |
| 1 | Ne pas accélérer |
| 2 | Accélérer vers la droite |

La principale difficulté de ce problème est toutefois que le moteur de la voiture n’est pas assez puissant pour gravir la montagne en une seule fois. La seule façon de réussir est donc d’aller et venir afin de prendre de l’élan.

L’espace d’observation se compose de seulement deux valeurs :

| Nº | Observation  | Min | Max |
|-----|--------------|-----|-----|
|  0  | Position de la voiture | -1.2| 0.6 |
|  1  | Vitesse de la voiture | -0.07 | 0.07 |

Le système de récompense de Mountain Car est assez délicat :

 * L’agent reçoit une récompense de `-1` à chaque pas de temps jusqu’à la fin de l’épisode, ce qui l’encourage à atteindre le drapeau en un minimum d’étapes (le seuil de récompense enregistré est de `-110`).

L’épisode se termine lorsque la voiture atteint le drapeau à la position `>= 0.5` (`terminated=True`), ou lorsque la limite de 200 étapes est atteinte (`truncated=True`).
## Instructions

Adaptez notre algorithme d’apprentissage par renforcement pour résoudre le problème de Mountain Car. Commencez par le code existant [notebook.ipynb](notebook.ipynb) code, remplacez l’environnement, modifiez les fonctions de discrétisation des états et essayez d’entraîner l’algorithme existant en apportant le moins de modifications possible au code. Optimisez le résultat en ajustant les hyperparamètres.

> **Remarque**: Un ajustement des hyperparamètres sera probablement nécessaire pour que l’algorithme converge. 
## Barème

| Critères | Excellent | Adéquat | À améliorer |
| -------- | --------- | -------- | ----------------- |
|          | L’algorithme Q-Learning est adapté avec succès à partir de l’exemple CartPole, avec un minimum de modifications au code, et permet de résoudre le problème en atteignant le drapeau en moins de 200 étapes. | Un nouvel algorithme Q-Learning provenant d’Internet a été adopté et est bien documenté ; ou l’algorithme existant a été adapté, mais n’atteint pas les résultats souhaités | L’étudiant n’a pas réussi à adapter un algorithme, mais a fait des progrès substantiels vers la solution (a mis en œuvre la discrétisation des états, la structure de données Q-Table, etc.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->