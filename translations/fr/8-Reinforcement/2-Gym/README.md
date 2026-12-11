# Patinage en CartPole

Le problème que nous avons résolu dans la leçon précédente peut sembler théorique et peu applicable à des situations réelles. Ce n’est pas le cas, car de nombreux problèmes du monde réel suivent également ce schéma, notamment les échecs ou le jeu de Go. Ils sont similaires, car nous avons aussi un plateau avec des règles définies et un **état discret**.

## [Quiz préalable à la leçon](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Introduction

Dans cette leçon, nous appliquerons les mêmes principes du Q-Learning à un problème avec un **état continu**, c’est-à-dire un état représenté par un ou plusieurs nombres réels. Nous allons étudier le problème suivant :

> **Problème**: Si Peter veut échapper au loup, il doit pouvoir se déplacer plus vite. Nous verrons comment Peter peut apprendre à patiner et, plus précisément, à garder l’équilibre en utilisant le Q-Learning.

![La grande évasion!](../../../../translated_images/fr/escape.18862db9930337e3.webp)

> Peter et ses amis font preuve d’ingéniosité pour échapper au loup! Image de [Jen Looper](https://twitter.com/jenlooper)

Nous utiliserons une version simplifiée du problème de l’équilibre, connue sous le nom de problème **CartPole** . Dans le monde de CartPole, nous avons un chariot horizontal qui peut se déplacer vers la gauche ou la droite, et le but est de maintenir un poteau vertical en équilibre sur le chariot.

<img alt="a cartpole" src="../../../../translated_images/fr/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Prérequis

Dans cette leçon, nous utiliserons une bibliothèque appelée **OpenAI Gym** pour simuler différents **environnements**. Vous pouvez exécuter le code de cette leçon localement (par exemple, dans Visual Studio Code), auquel cas la simulation s’ouvrira dans une nouvelle fenêtre. Si vous exécutez le code en ligne, vous devrez peut-être apporter quelques modifications, comme indiqué [ici](https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7).

## OpenAI Gym

Dans la leçon précédente, les règles du jeu et l’état étaient définis par la `Board` classe que nous avions définie nous-mêmes. Ici, nous allons utiliser un environnement de **simulation spécial**, qui simulera la physique du poteau en équilibre. L’un des environnements de simulation les plus populaires pour entraîner des algorithmes d’apprentissage par renforcement s’appelle [Gym](https://gym.openai.com/), qui est géré par [OpenAI](https://openai.com/). En utilisant ce gym, nous pouvons créer différents **environnements** allant d’une simulation de CartPole à des jeux Atari.

> **Remarque**: Vous pouvez consulter les autres environnements disponibles dans OpenAI Gym [ici](https://gym.openai.com/envs/#classic_control). 

Commençons par installer gym et importer les bibliothèques nécessaires (bloc de code 1):

```python
import sys
!{sys.executable} -m pip install gym 

import gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Exercice - initialiser un environnement CartPole

Pour travailler sur un problème d’équilibre CartPole, nous devons initialiser l’environnement correspondant. Chaque environnement est associé à un :

- **espace d’observation** qui définit la structure des informations que nous recevons de l’environnement. Pour le problème CartPole, nous recevons la position du poteau, sa vitesse et quelques autres valeurs.

- **espace d’action** qui définit les actions possibles. Dans notre cas, l’espace d’action est discret et comprend deux actions : **gauche** et **droite**. (bloc de code 2)

1. Pour l’initialiser, saisissez le code suivant :

    ```python
    env = gym.make("CartPole-v1")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Pour voir comment fonctionne l’environnement, exécutons une courte simulation de 100 étapes. À chaque étape, nous fournissons l’une des actions à effectuer ; dans cette simulation, nous choisissons simplement une action au hasard parmi `action_space`. 

1. Exécutez le code ci-dessous et observez le résultat.

    ✅ Il est préférable d’exécuter ce code dans une installation locale de Python! (bloc de code 3)

    ```python
    env.reset()
    
    for i in range(100):
       env.render()
       env.step(env.action_space.sample())
    env.close()
    ```

    Vous devriez voir une image semblable à celle-ci :

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Pendant la simulation, nous devons obtenir des observations afin de décider comment agir. En fait, la fonction step renvoie les observations actuelles, une récompense et l’indicateur done, qui précise s’il est pertinent ou non de poursuivre la simulation : (bloc de code 4)

    ```python
    env.reset()
    
    done = False
    while not done:
       env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       print(f"{obs} -> {rew}")
    env.close()
    ```

    Vous devriez obtenir un résultat semblable à celui-ci dans la sortie du notebook :

    ```text
    [ 0.03403272 -0.24301182  0.02669811  0.2895829 ] -> 1.0
    [ 0.02917248 -0.04828055  0.03248977  0.00543839] -> 1.0
    [ 0.02820687  0.14636075  0.03259854 -0.27681916] -> 1.0
    [ 0.03113408  0.34100283  0.02706215 -0.55904489] -> 1.0
    [ 0.03795414  0.53573468  0.01588125 -0.84308041] -> 1.0
    ...
    [ 0.17299878  0.15868546 -0.20754175 -0.55975453] -> 1.0
    [ 0.17617249  0.35602306 -0.21873684 -0.90998894] -> 1.0
    ```

    Le vecteur d’observation renvoyé à chaque étape de la simulation contient les valeurs suivantes :
    - Position du chariot
    - Vitesse du chariot
    - Angle du poteau
    - Vitesse de rotation du poteau

1. Récupérons les valeurs minimale et maximale de ces nombres : (bloc de code 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Vous remarquerez peut-être aussi que la récompense est toujours égale à 1 à chaque étape de la simulation. Cela s’explique par le fait que notre objectif est de survivre le plus longtemps possible, c’est-à-dire de maintenir le poteau dans une position raisonnablement verticale pendant la plus longue durée possible.

    ✅ In fact, the CartPole simulation is considered solved if we manage to get the average reward of 195 over 100 consecutive trials.

## Discrétisation de l’état

En Q-Learning, nous devons construire une table Q qui définit quoi faire dans chaque état. Pour ce faire, l’état doit être **discret**, plus précisément, il doit contenir un nombre fini de valeurs discrètes. Nous devons donc **discrétiser** nos observations en les associant à un ensemble fini d’états.

Il existe plusieurs façons de procéder :

- **Répartir en intervalles**. Si nous connaissons l’intervalle d’une valeur donnée, nous pouvons le diviser en plusieurs **intervalles**, puis remplacer la valeur par le numéro de l’intervalle auquel elle appartient. Cela peut se faire à l’aide de la méthode [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) de numpy. Dans ce cas, nous connaîtrons précisément la taille de l’état, puisqu’elle dépendra du nombre d’intervalles que nous choisissons pour la discrétisation.
  
✅ Nous pouvons utiliser l’interpolation linéaire pour ramener les valeurs à un intervalle fini (par exemple, de -20 à 20), puis convertir les nombres en entiers en les arrondissant. Cela nous donne un peu moins de contrôle sur la taille de l’état, surtout si nous ne connaissons pas les plages exactes des valeurs d’entrée. Par exemple, dans notre cas, 2 des 4 valeurs n’ont pas de bornes supérieures ni/inférieures, ce qui peut entraîner un nombre infini d’états.

Dans notre exemple, nous allons opter pour la deuxième approche. Comme vous le remarquerez peut-être plus tard, malgré l’absence de bornes supérieures et/inférieures définies, ces valeurs dépassent rarement certaines plages finies ; les états correspondant à des valeurs extrêmes seront donc très rares.

1. Voici la fonction qui récupère l’observation de notre modèle et produit un tuple de 4 valeurs entières : (bloc de code 6)

    ```python
    def discretize(x):
        return tuple((x/np.array([0.25, 0.25, 0.01, 0.1])).astype(np.int))
    ```

1. Explorons également une autre méthode de discrétisation utilisant des intervalles : (bloc de code 7)

    ```python
    def create_bins(i,num):
        return np.arange(num+1)*(i[1]-i[0])/num+i[0]
    
    print("Sample bins for interval (-5,5) with 10 bins\n",create_bins((-5,5),10))
    
    ints = [(-5,5),(-2,2),(-0.5,0.5),(-2,2)] # intervals of values for each parameter
    nbins = [20,20,10,10] # number of bins for each parameter
    bins = [create_bins(ints[i],nbins[i]) for i in range(4)]
    
    def discretize_bins(x):
        return tuple(np.digitize(x[i],bins[i]) for i in range(4))
    ```

1. Exécutons maintenant une courte simulation et observons les valeurs discrètes de l’environnement. N’hésitez pas à essayer les deux méthodes, `discretize` et `discretize_bins` à vérifier s’il y a une différence.

    ✅ discretize_bins renvoie le numéro de l’intervalle, en commençant par 0. Ainsi, pour les valeurs de la variable d’entrée proches de 0, il renvoie le numéro situé au milieu de l’intervalle (10). Avec discretize, nous ne nous sommes pas préoccupés de la plage des valeurs de sortie et les avons autorisées à être négatives ; les valeurs d’état ne sont donc pas décalées, et 0 correspond à 0. (bloc de code 8)

    ```python
    env.reset()
    
    done = False
    while not done:
       #env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       #print(discretize_bins(obs))
       print(discretize(obs))
    env.close()
    ```

    ✅ Décommentez la ligne commençant par env.render si vous voulez voir l’exécution de l’environnement. Sinon, vous pouvez l’exécuter en arrière-plan, ce qui est plus rapide. Nous utiliserons cette exécution « invisible » pendant notre processus de Q-Learning.

## Structure de la table Q

Dans notre leçon précédente, l’état était une simple paire de nombres allant de 0 à 8 ; il était donc pratique de représenter la table Q par un tenseur numpy de forme 8x8x2. Si nous utilisons la discrétisation en intervalles, la taille de notre vecteur d’état est également connue. Nous pouvons donc utiliser la même approche et représenter l’état par un tableau de forme 20x20x10x10x2 (où 2 correspond à la dimension de l’espace d’action, et les premières dimensions correspondent au nombre d’intervalles que nous avons choisi d’utiliser pour chacun des paramètres de l’espace d’observation).

Cependant, les dimensions précises de l’espace d’observation ne sont parfois pas connues. Dans le cas de la fonction `discretize` , nous ne pouvons jamais être sûrs que notre état reste dans certaines limites, car certaines des valeurs d’origine ne sont pas bornées. Nous utiliserons donc une approche légèrement différente et représenterons la table Q sous forme de dictionnaire. 

1. Utilisez la paire *(état, action)* comme clé du dictionnaire ; la valeur correspondra à l’entrée de la table Q. (bloc de code 9)

    ```python
    Q = {}
    actions = (0,1)
    
    def qvalues(state):
        return [Q.get((state,a),0) for a in actions]
    ```

    Ici, nous définissons également une fonction `qvalues()`, qui renvoie une liste des valeurs de la table Q pour un état donné, correspondant à toutes les actions possibles. Si l’entrée ne figure pas dans la table Q, nous renverrons 0 par défaut.

## Commençons le Q-Learning

Nous sommes maintenant prêts à apprendre à Peter à garder l’équilibre!

1. Commençons par définir quelques hyperparamètres : (bloc de code 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Ici, `alpha` est le **taux d’apprentissage** qui définit dans quelle mesure nous devons ajuster les valeurs actuelles de la table Q à chaque étape. Dans la leçon précédente, nous avons commencé par 1, puis nous l’avons réduit `alpha` à des valeurs plus faibles pendant l’entraînement. Dans cet exemple, nous le garderons constant par souci de simplicité. Vous pourrez essayer d’ajuster les valeurs de `alpha` plus tard.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Améliorer l’algorithme

Nous pouvons également apporter deux améliorations à l’algorithme de la leçon précédente :

- **Calculer la récompense cumulée moyenne**, sur plusieurs simulations. Nous afficherons la progression toutes les 5000 itérations et calculerons la moyenne des récompenses cumulées sur cette période. Ainsi, si nous obtenons plus de 195 points, nous pourrons considérer le problème comme résolu, avec un résultat même supérieur à celui requis.
  
- **Calculer la récompense cumulée moyenne maximale**, `Qmax`, et nous enregistrerons la table Q correspondant à ce résultat. Lorsque vous lancerez l’entraînement, vous remarquerez parfois que la récompense cumulée moyenne commence à diminuer ; nous voulons conserver les valeurs de la table Q correspondant au meilleur modèle observé pendant l’entraînement.

1. Récupérez toutes les récompenses cumulées de chaque simulation dans le vecteur `rewards` pour pouvoir les tracer ensuite. (bloc de code 11)

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    
    Qmax = 0
    cum_rewards = []
    rewards = []
    for epoch in range(100000):
        obs = env.reset()
        done = False
        cum_reward=0
        # == do the simulation ==
        while not done:
            s = discretize(obs)
            if random.random()<epsilon:
                # exploitation - chose the action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions,weights=v)[0]
            else:
                # exploration - randomly chose the action
                a = np.random.randint(env.action_space.n)
    
            obs, rew, done, info = env.step(a)
            cum_reward+=rew
            ns = discretize(obs)
            Q[(s,a)] = (1 - alpha) * Q.get((s,a),0) + alpha * (rew + gamma * max(qvalues(ns)))
        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)
        # == Periodically print results and calculate average reward ==
        if epoch%5000==0:
            print(f"{epoch}: {np.average(cum_rewards)}, alpha={alpha}, epsilon={epsilon}")
            if np.average(cum_rewards) > Qmax:
                Qmax = np.average(cum_rewards)
                Qbest = Q
            cum_rewards=[]
    ```

Voici ce que vous pouvez remarquer dans ces résultats :

- **Nous approchons de notre objectif**. Nous sommes tout près d’atteindre l’objectif de 195 récompenses cumulées sur plus de 100 exécutions consécutives de la simulation, ou nous l’avons peut-être déjà atteint! Même si nous obtenons des nombres plus faibles, nous ne pouvons pas encore en être sûrs, car nous calculons la moyenne sur 5000 exécutions, alors que les critères officiels n’en exigent que 100.
  
- **La récompense commence à diminuer**. Parfois, la récompense commence à diminuer, ce qui signifie que nous pouvons « détruire » les valeurs déjà apprises dans la table Q en les remplaçant par d’autres qui aggravent la situation.

Cette observation est plus clairement visible lorsque nous traçons la progression de l’entraînement.

## Tracé de la progression de l’entraînement

Pendant l’entraînement, nous avons recueilli les valeurs des récompenses cumulées à chacune des itérations dans le vecteur `rewards` . Voici à quoi elles ressemblent lorsque nous les traçons en fonction du numéro d’itération :

```python
plt.plot(rewards)
```

![progression brute](../../../../translated_images/fr/train_progress_raw.2adfdf2daea09c59.webp)

Ce graphique ne permet pas de tirer de conclusion, car la durée des sessions d’entraînement varie considérablement en raison de la nature stochastique du processus. Pour mieux interpréter ce graphique, nous pouvons calculer la **moyenne glissante** sur une série d’expériences, par exemple 100. Cela se fait facilement à l’aide de `np.convolve`: (bloc de code 12)

```python
def running_average(x,window):
    return np.convolve(x,np.ones(window)/window,mode='valid')

plt.plot(running_average(rewards,100))
```

![progression de l’entraînement](../../../../translated_images/fr/train_progress_runav.c71694a8fa9ab359.webp)

## Variation des hyperparamètres

Pour stabiliser l’apprentissage, il est judicieux d’ajuster certains de nos hyperparamètres pendant l’entraînement. En particulier :

- **Pour le taux d’apprentissage**, `alpha`, nous pouvons commencer par des valeurs proches de 1, puis réduire progressivement le paramètre. Avec le temps, nous obtiendrons de bonnes valeurs de probabilité dans la table Q ; nous devrons donc les ajuster légèrement, sans les remplacer complètement par de nouvelles valeurs.

- **Augmenter epsilon**. Nous pouvons vouloir augmenter progressivement `epsilon` afin d’explorer moins et d’exploiter davantage. Il est probablement judicieux de commencer par une valeur plus faible de `epsilon`, puis de l’augmenter jusqu’à une valeur proche de 1.

> **Tâche 1**: Jouez avec les valeurs des hyperparamètres et voyez si vous pouvez obtenir une récompense cumulée plus élevée. Dépassez-vous 195 ?

> **Tâche 2**: Pour résoudre formellement le problème, vous devez obtenir une récompense moyenne de 195 sur 100 épisodes consécutifs. Mesurez cette valeur pendant l’entraînement et assurez-vous d’avoir formellement résolu le problème!

## Voir le résultat en action

Il serait intéressant de voir concrètement comment se comporte le modèle entraîné. Exécutons la simulation et suivons la même stratégie de sélection des actions que pendant l’entraînement, en échantillonnant selon la distribution de probabilité de la Q-Table : (bloc de code 13)

```python
obs = env.reset()
done = False
while not done:
   s = discretize(obs)
   env.render()
   v = probs(np.array(qvalues(s)))
   a = random.choices(actions,weights=v)[0]
   obs,_,done,_ = env.step(a)
env.close()
```

Vous devriez voir quelque chose comme ceci :

![un chariot-pendule en équilibre](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀 Défi

> **Tâche 3**: Ici, nous utilisions la copie finale de la Q-Table, qui n’est peut-être pas la meilleure. Rappelez-vous que nous avons enregistré la Q-Table la plus performante dans `Qbest` variable! Essayez le même exemple avec la Q-Table la plus performante en copiant `Qbest` dans `Q` et voyez si vous remarquez la différence.

> **Tâche 4**: Ici, nous ne sélectionnions pas la meilleure action à chaque étape, mais échantillonnions plutôt selon la distribution de probabilité correspondante. Ne serait-il pas plus judicieux de toujours sélectionner la meilleure action, celle qui a la valeur la plus élevée dans la Q-Table ? Pour cela, on peut utiliser `np.argmax` fonction pour trouver le numéro de l’action correspondant à la valeur la plus élevée dans la Q-Table. Mettez en œuvre cette stratégie et voyez si elle améliore l’équilibrage.

## [Quiz de fin de cours](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Devoir
[Entraîner Mountain Car](assignment.md)

## Conclusion

Nous avons maintenant appris à entraîner des agents pour obtenir de bons résultats en leur fournissant simplement une fonction de récompense qui définit l’état souhaité du jeu et en leur donnant la possibilité d’explorer intelligemment l’espace de recherche. Nous avons appliqué avec succès l’algorithme Q-Learning à des environnements discrets et continus, mais avec des actions discrètes.

Il est également important d’étudier les situations où l’espace des actions est lui aussi continu et où l’espace d’observation est beaucoup plus complexe, comme dans le cas d’une image de l’écran d’un jeu Atari. Pour résoudre ces problèmes, nous devons souvent utiliser des techniques d’apprentissage automatique plus puissantes, comme les réseaux de neurones. Ces sujets plus avancés seront abordés dans notre prochain cours avancé sur l’IA.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->