# Introduction à l’apprentissage par renforcement et au Q-Learning

![Résumé de l’apprentissage par renforcement en machine learning sous forme de sketchnote](../../../../translated_images/fr/ml-reinforcement.94024374d63348db.webp)
> Sketchnote par [Tomomi Imura](https://www.twitter.com/girlie_mac)

L’apprentissage par renforcement repose sur trois concepts importants : l’agent, un ensemble d’états et un ensemble d’actions pour chaque état. En exécutant une action dans un état donné, l’agent reçoit une récompense. Imaginez à nouveau le jeu vidéo Super Mario. Vous êtes Mario, dans un niveau du jeu, debout à côté du bord d’une falaise. Au-dessus de vous se trouve une pièce. Le fait que vous soyez Mario, dans un niveau de jeu et à une position précise… voilà votre état. Avancer d’un pas vers la droite (une action) vous fera tomber dans le vide et vous vaudra un faible score numérique. Cependant, appuyer sur le bouton de saut vous permettrait de gagner un point et de rester en vie. C’est un résultat positif, qui devrait donc vous valoir un score numérique positif.

En utilisant l’apprentissage par renforcement et un simulateur (du jeu), vous pouvez apprendre à jouer afin de maximiser la récompense, c’est-à-dire rester en vie et obtenir autant de points que possible.

[![Introduction à l’apprentissage par renforcement](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Cliquez sur l’image ci-dessus pour écouter Dmitry parler de l’apprentissage par renforcement

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Prérequis et configuration

Dans cette leçon, nous allons expérimenter avec du code Python. Vous devriez pouvoir exécuter le code du notebook Jupyter de cette leçon, soit sur votre ordinateur, soit dans le cloud.

Vous pouvez ouvrir [le notebook de la leçon](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) et suivre cette leçon pour la mettre en pratique.

> **Remarque:** Si vous ouvrez ce code depuis le cloud, vous devez également récupérer le [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) fichier, utilisé dans le code du notebook. Ajoutez-le au même répertoire que le notebook. Assurez-vous `numpy`, `matplotlib`, et `opencv-python` sont installés (`pip install numpy matplotlib opencv-python`), car `rlboard.py` utilise OpenCV (`cv2`) pour afficher le plateau.

## Introduction

Dans cette leçon, nous allons explorer l’univers de **[Pierre et le Loup](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, inspiré d’un conte musical d’un compositeur russe, [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Nous utiliserons **l’apprentissage par renforcement** pour permettre à Pierre d’explorer son environnement, de ramasser de délicieuses pommes et d’éviter de rencontrer le loup.

**L’apprentissage par renforcement** (RL) est une technique d’apprentissage qui nous permet d’apprendre le comportement optimal d’un **agent** dans un certain **environnement** en réalisant de nombreuses expériences. Un agent dans cet environnement doit avoir un **objectif**, défini par une **fonction de récompense**.

## L’environnement

Pour simplifier, considérons que le monde de Pierre est un plateau carré de taille `width` x `height`, comme ceci :

![Environnement de Pierre](../../../../translated_images/fr/environment.40ba3cb66256c93f.webp)

Chaque case de ce plateau peut être :

* **du sol**, sur lequel Pierre et les autres créatures peuvent marcher.
* **de l’eau**, sur laquelle, bien sûr, on ne peut pas marcher.
* un **arbre** ou de **l’herbe**, un endroit où l’on peut se reposer.
* une **pomme**, qui représente quelque chose que Pierre serait heureux de trouver pour se nourrir.
* un **loup**, qui est dangereux et qu’il faut éviter.

Il existe un module Python distinct, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), qui contient le code permettant d’interagir avec cet environnement. Comme ce code n’est pas essentiel à la compréhension des concepts, nous allons importer le module et l’utiliser pour créer le plateau d’exemple (bloc de code 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Ce code devrait afficher une image de l’environnement semblable à celle ci-dessus.

## Actions et politique

Dans notre exemple, l’objectif de Pierre serait de trouver une pomme tout en évitant le loup et les autres obstacles. Pour cela, il peut simplement se déplacer jusqu’à trouver une pomme.

Par conséquent, à chaque position, il peut choisir parmi les actions suivantes : haut, bas, gauche et droite.

Nous définirons ces actions sous forme de dictionnaire et les associerons à des paires de changements de coordonnées correspondantes. Par exemple, se déplacer vers la droite (`R`) correspondrait à une paire `(1,0)`. (bloc de code 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Pour résumer, la stratégie et l’objectif de ce scénario sont les suivants :

- **La stratégie**, de notre agent (Pierre) est définie par ce que l’on appelle une **politique**. Une politique est une fonction qui renvoie l’action à effectuer pour un état donné. Dans notre cas, l’état du problème est représenté par le plateau, y compris la position actuelle du joueur.

- **L’objectif**, de l’apprentissage par renforcement est de finir par apprendre une bonne politique qui nous permettra de résoudre efficacement le problème. Toutefois, comme référence, considérons la politique la plus simple, appelée **marche aléatoire**.

## Marche aléatoire

Commençons par résoudre notre problème en mettant en œuvre une stratégie de marche aléatoire. Avec cette stratégie, nous choisirons au hasard l’action suivante parmi les actions autorisées, jusqu’à atteindre la pomme (bloc de code 3).

1. Implémentez la marche aléatoire avec le code ci-dessous :

    ```python
    def random_policy(m):
        return random.choice(list(actions))
    
    def walk(m,policy,start_position=None):
        n = 0 # number of steps
        # set initial position
        if start_position:
            m.human = start_position 
        else:
            m.random_start()
        while True:
            if m.at() == Board.Cell.apple:
                return n # success!
            if m.at() in [Board.Cell.wolf, Board.Cell.water]:
                return -1 # eaten by wolf or drowned
            while True:
                a = actions[policy(m)]
                new_pos = m.move_pos(m.human,a)
                if m.is_valid(new_pos) and m.at(new_pos)!=Board.Cell.water:
                    m.move(a) # do the actual move
                    break
            n+=1
    
    walk(m,random_policy)
    ```

    L’appel à `walk` devrait renvoyer la longueur du chemin correspondant, qui peut varier d’une exécution à l’autre. 

1. Exécutez l’expérience de marche plusieurs fois (par exemple, 100 fois), et affichez les statistiques obtenues (bloc de code 4):

    ```python
    def print_statistics(policy):
        s,w,n = 0,0,0
        for _ in range(100):
            z = walk(m,policy)
            if z<0:
                w+=1
            else:
                s += z
                n += 1
        print(f"Average path length = {s/n}, eaten by wolf: {w} times")
    
    print_statistics(random_policy)
    ```

    Notez que la longueur moyenne d’un chemin est d’environ 30 à 40 étapes, ce qui est considérable, sachant que la distance moyenne jusqu’à la pomme la plus proche est d’environ 5 à 6 étapes.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Fonction de récompense

Pour rendre notre politique plus intelligente, nous devons comprendre quels déplacements sont « meilleurs » que les autres. Pour cela, nous devons définir notre objectif.

L’objectif peut être défini au moyen d’une **fonction de récompense**, qui renverra une valeur de score pour chaque état. Plus le nombre est élevé, meilleure est la récompense. (bloc de code 5)

```python
move_reward = -0.1
goal_reward = 10
end_reward = -10

def reward(m,pos=None):
    pos = pos or m.human
    if not m.is_valid(pos):
        return end_reward
    x = m.at(pos)
    if x==Board.Cell.water or x == Board.Cell.wolf:
        return end_reward
    if x==Board.Cell.apple:
        return goal_reward
    return move_reward
```

Il est intéressant de noter que, dans la plupart des cas, *nous ne recevons une récompense substantielle qu’à la fin du jeu*. Cela signifie que notre algorithme doit d’une manière ou d’une autre mémoriser les bonnes étapes qui mènent à une récompense positive à la fin, et leur accorder davantage d’importance. De même, tous les déplacements qui mènent à de mauvais résultats doivent être découragés.

## Q-Learning

Un algorithme que nous allons présenter ici s’appelle **Q-Learning**. Dans cet algorithme, la politique est définie par une fonction (ou une structure de données) appelée **table Q**. Elle enregistre la « qualité » de chacune des actions pour un état donné.

On l’appelle une table Q, car il est souvent pratique de la représenter sous forme de tableau ou de tableau multidimensionnel. Comme notre plateau a pour dimensions `width` x `height`, nous pouvons représenter la table Q avec un tableau numpy de forme `width` x `height` x `len(actions)`: (bloc de code 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Notez que nous initialisons toutes les valeurs de la table Q avec la même valeur, dans notre cas - 0.25. Cela correspond à la politique de « marche aléatoire », car tous les déplacements sont aussi bons les uns que les autres dans chaque état. Nous pouvons transmettre la table Q à la `plot` fonction afin de visualiser le tableau sur le plateau : `m.plot(Q)`.

![Environnement de Pierre](../../../../translated_images/fr/env_init.04e8f26d2d60089e.webp)

Au centre de chaque case se trouve une « flèche » indiquant la direction de déplacement privilégiée. Comme toutes les directions sont équivalentes, un point s’affiche.

Nous devons maintenant lancer la simulation, explorer notre environnement et apprendre une meilleure répartition des valeurs de la table Q, ce qui nous permettra de trouver beaucoup plus rapidement le chemin jusqu’à la pomme.

## Principe du Q-Learning : équation de Bellman

Lorsque nous commençons à nous déplacer, chaque action reçoit une récompense correspondante ; en théorie, nous pouvons donc choisir l’action suivante en fonction de la récompense immédiate la plus élevée. Cependant, dans la plupart des états, le déplacement ne nous permettra pas d’atteindre notre objectif, qui est de trouver la pomme, et nous ne pouvons donc pas décider immédiatement quelle direction est la meilleure.

> N’oubliez pas que ce n’est pas le résultat immédiat qui compte, mais plutôt le résultat final que nous obtiendrons à la fin de la simulation.

Pour tenir compte de cette récompense différée, nous devons utiliser les principes de la **[programmation dynamique](https://en.wikipedia.org/wiki/Dynamic_programming)**, qui nous permettent de raisonner sur notre problème de manière récursive.

Supposons que nous soyons actuellement dans l’état *s*, et que nous voulions passer à l’état suivant *s'*. Ce faisant, nous recevrons la récompense immédiate *r(s,a)*, définie par la fonction de récompense, ainsi qu’une certaine récompense future. Supposons que notre table Q reflète correctement l’« attrait » de chaque action ; alors, dans l’état *s'* nous choisirons une action *a* correspondant à la valeur maximale de *Q(s',a')*. Ainsi, la meilleure récompense future possible que nous pouvons obtenir dans l’état *s* sera définie comme `max`<sub>a'</sub>*Q(s',a')* (le maximum étant calculé sur toutes les actions possibles *a'* dans l’état *s'*).

Cela nous donne la **formule de Bellman** permettant de calculer la valeur de la table Q dans l’état *s*, pour l’action *a*:

<img src="../../../../translated_images/fr/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Ici, γ est le facteur dit **d’actualisation** qui détermine dans quelle mesure il faut privilégier la récompense actuelle par rapport à la récompense future, et inversement.

## Algorithme d’apprentissage

À partir de l’équation ci-dessus, nous pouvons maintenant écrire le pseudo-code de notre algorithme d’apprentissage :

* Initialiser la table Q avec des nombres identiques pour tous les états et toutes les actions
* Définir le taux d’apprentissage α ← 1
* Répéter la simulation de nombreuses fois
   1. Commencer à une position aléatoire
   1. Répéter
        1. Sélectionner une action *a* dans l’état *s*
        2. Exécuter l’action en se déplaçant vers un nouvel état *s'*
        3. Si nous rencontrons une condition de fin de partie, ou si la récompense totale est trop faible, quitter la simulation  
        4. Calculer la récompense *r* dans le nouvel état
        5. Mettre à jour la fonction Q selon l’équation de Bellman : *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Mettre à jour la récompense totale et diminuer α.

## Exploitation ou exploration

Dans l’algorithme ci-dessus, nous n’avons pas précisé comment choisir exactement une action à l’étape 2.1. Si nous choisissons l’action au hasard, nous allons explorer l’environnement de manière **aléatoire** et nous risquons fort de mourir souvent, tout en explorant des zones où nous n’irions normalement pas. Une autre approche consisterait à **exploiter** les valeurs de la table Q que nous connaissons déjà, et donc à choisir la meilleure action (ayant la valeur de table Q la plus élevée) dans l’état *s*. Cependant, cela nous empêcherait d’explorer d’autres états, et il est probable que nous ne trouvions pas la solution optimale.

La meilleure approche consiste donc à trouver un équilibre entre exploration et exploitation. Pour cela, on peut choisir l’action dans l’état *s* avec des probabilités proportionnelles aux valeurs de la table Q. Au début, lorsque les valeurs de la table Q sont toutes identiques, cela revient à choisir au hasard ; mais à mesure que nous en apprenons davantage sur notre environnement, nous suivrons plus probablement le parcours optimal, tout en permettant à l’agent d’emprunter de temps en temps un chemin encore inexploré.

## Implémentation en Python

Nous sommes maintenant prêts à implémenter l’algorithme d’apprentissage. Avant cela, nous avons également besoin d’une fonction qui convertira les nombres quelconques de la table Q en un vecteur de probabilités correspondant aux actions.

1. Créer une fonction `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Nous ajoutons quelques `eps` à un vecteur initial afin d’éviter une division par zéro dans le cas initial, lorsque toutes les composantes du vecteur sont identiques.

Exécutez l’algorithme d’apprentissage pendant 5 000 expériences, également appelées **époques**: (bloc de code 8)
```python
for epoch in range(5000):

    # Pick initial point
    m.random_start()

    # Start travelling
    n = 0
    cum_reward = 0
    while True:
        x, y = m.human
        v = probs(Q[x, y])
        a = random.choices(list(actions), weights=v)[0]
        dpos = actions[a]
        m.move(dpos, check_correctness=False) # we allow player to move outside the board, which terminates episode
        r = reward(m)
        cum_reward += r
        if r == end_reward or cum_reward < -1000:
            lpath.append(n)
            break
        alpha = np.exp(-n / 10e5)
        gamma = 0.5
        ai = action_idx[a]
        Q[x, y, ai] = (1 - alpha) * Q[x, y, ai] + alpha * (r + gamma * Q[x + dpos[0], y + dpos[1]].max())
        n += 1
```

Après l’exécution de cet algorithme, la table Q devrait être mise à jour avec des valeurs qui définissent l’attrait des différentes actions à chaque étape. Nous pouvons essayer de visualiser la table Q en traçant, dans chaque case, un vecteur qui pointe dans la direction de déplacement souhaitée. Pour simplifier, nous dessinons un petit cercle plutôt que la pointe d’une flèche.

<img src="../../../../translated_images/fr/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Vérification de la politique

Comme la table Q répertorie l’« attrait » de chaque action dans chaque état, il est très facile de l’utiliser pour définir une navigation efficace dans notre monde. Dans le cas le plus simple, nous pouvons sélectionner l’action correspondant à la valeur de table Q la plus élevée : (bloc de code 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Si vous essayez plusieurs fois le code ci-dessus, vous remarquerez peut-être qu’il se « bloque » parfois et que vous devez appuyer sur le bouton STOP du notebook pour l’interrompre. Cela se produit parce qu’il peut arriver que deux états se « pointent » mutuellement en termes de valeur Q optimale ; l’agent finit alors par se déplacer indéfiniment entre ces états.

## 🚀Défi

> **Tâche 1:** Modifiez la `walk` fonction afin de limiter la longueur maximale du chemin à un certain nombre d’étapes (par exemple, 100), et observez le code ci-dessus renvoyer cette valeur de temps à autre.

> **Tâche 2:** Modifiez la `walk` fonction afin qu’elle ne revienne pas aux endroits où elle est déjà passée. Cela empêchera `walk` de tourner en boucle. Cependant, l’agent peut toujours se retrouver « piégé » dans un endroit dont il ne peut pas s’échapper.

## Navigation

Une meilleure politique de navigation serait celle que nous avons utilisée pendant l’entraînement, qui combine l’exploitation et l’exploration. Avec cette politique, nous sélectionnerons chaque action avec une certaine probabilité, proportionnelle aux valeurs de la Q-Table. Cette stratégie peut encore conduire l’agent à revenir à une position qu’il a déjà explorée, mais, comme vous pouvez le voir dans le code ci-dessous, elle permet d’obtenir un chemin moyen très court jusqu’à l’emplacement souhaité (n’oubliez pas que `print_statistics` exécute la simulation 100 fois): (bloc de code 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Après avoir exécuté ce code, vous devriez obtenir une longueur moyenne de chemin bien inférieure à celle d’avant, de l’ordre de 3 à 6.

## Étude du processus d’apprentissage

Comme nous l’avons mentionné, le processus d’apprentissage repose sur un équilibre entre l’exploration et l’exploitation des connaissances acquises sur la structure de l’espace du problème. Nous avons vu que les résultats de l’apprentissage (la capacité à aider un agent à trouver un chemin court jusqu’à l’objectif) se sont améliorés, mais il est également intéressant d’observer l’évolution de la longueur moyenne du chemin au cours du processus d’apprentissage :

<img src="../../../../translated_images/fr/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

On peut résumer les résultats de l’apprentissage ainsi :

- **La longueur moyenne du chemin augmente**. Nous constatons ici que, dans un premier temps, la longueur moyenne du chemin augmente. Cela s’explique probablement par le fait que, lorsque nous ne savons rien de l’environnement, nous risquons de nous retrouver dans de mauvais états : l’eau ou le loup. À mesure que nous en apprenons davantage et commençons à utiliser ces connaissances, nous pouvons explorer l’environnement plus longtemps, mais nous ne savons toujours pas très bien où se trouvent les pommes.

- **La longueur du chemin diminue à mesure que nous en apprenons davantage**. Une fois que nous avons suffisamment appris, l’agent atteint plus facilement l’objectif et la longueur du chemin commence à diminuer. Cependant, nous continuons à explorer ; nous nous écartons donc souvent du meilleur chemin et découvrons de nouvelles possibilités, ce qui allonge le chemin par rapport à l’optimum.

- **La longueur augmente brusquement**. Nous observons également sur ce graphique qu’à un certain moment, la longueur a augmenté brusquement. Cela montre la nature stochastique du processus et le fait que nous pouvons parfois « détériorer » les coefficients de la Q-Table en les remplaçant par de nouvelles valeurs. Il faudrait idéalement réduire cet effet en diminuant le taux d’apprentissage (par exemple, vers la fin de l’entraînement, nous ne modifions les valeurs de la Q-Table que d’une faible quantité).

Dans l’ensemble, il est important de se rappeler que la réussite et la qualité du processus d’apprentissage dépendent fortement de paramètres tels que le taux d’apprentissage, la décroissance du taux d’apprentissage et le facteur d’actualisation. On appelle souvent ces éléments des **hyperparamètres**, pour les distinguer des **paramètres**, que nous optimisons pendant l’entraînement (par exemple, les coefficients de la Q-Table). Le processus de recherche des meilleures valeurs d’hyperparamètres s’appelle l’ **optimisation des hyperparamètres**, et mérite un sujet à part entière.

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Devoir 
[Un monde plus réaliste](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->