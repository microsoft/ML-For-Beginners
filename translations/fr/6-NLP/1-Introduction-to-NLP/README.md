# Introduction au traitement automatique du langage naturel

Cette leçon présente un bref historique et les concepts importants du *traitement automatique du langage naturel*, sous-domaine de la *linguistique informatique*.

## [Quiz avant la leçon](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introduction

Le TAL, comme on l’appelle communément, est l’un des domaines les plus connus où l’apprentissage automatique a été appliqué et utilisé dans des logiciels de production.

✅ Pouvez-vous penser à un logiciel que vous utilisez tous les jours et qui intègre probablement des fonctions de TAL ? Et à vos logiciels de traitement de texte ou aux applications mobiles que vous utilisez régulièrement ?

Vous découvrirez :

- **L’idée des langues**. Comment les langues se sont développées et quels ont été les principaux domaines d’étude.
- **Définition et concepts**. Vous découvrirez également des définitions et des concepts liés au traitement du texte par les ordinateurs, notamment l’analyse syntaxique, la grammaire et l’identification des noms et des verbes. Cette leçon comprend quelques exercices de programmation et présente plusieurs concepts importants que vous apprendrez à programmer dans les leçons suivantes.

## Linguistique informatique

La linguistique informatique est un domaine de recherche et de développement qui existe depuis plusieurs décennies. Elle étudie la façon dont les ordinateurs peuvent traiter les langues, et même les comprendre, les traduire et communiquer dans ces langues. Le traitement automatique du langage naturel (TAL) est un domaine connexe qui se concentre sur la façon dont les ordinateurs peuvent traiter les langues « naturelles », c’est-à-dire humaines.

### Exemple : la dictée sur téléphone

Si vous avez déjà dicté du texte sur votre téléphone au lieu de le saisir, ou posé une question à un assistant virtuel, votre discours a été converti en texte, puis traité ou *analysé syntaxiquement* à partir de la langue que vous aviez parlée. Les mots-clés détectés ont ensuite été convertis dans un format que le téléphone ou l’assistant pouvait comprendre et auquel il pouvait réagir.

![compréhension](../../../../translated_images/fr/comprehension.619708fc5959b0f6.webp)
> La véritable compréhension linguistique est difficile! Image de [Jen Looper](https://twitter.com/jenlooper)

### Comment cette technologie est-elle rendue possible ?

C’est possible parce que quelqu’un a écrit un programme informatique pour le faire. Il y a quelques décennies, des auteurs de science-fiction avaient prédit que les gens parleraient principalement à leurs ordinateurs et que ceux-ci comprendraient toujours exactement ce qu’ils voulaient dire. Malheureusement, le problème s’est révélé plus difficile que beaucoup ne l’imaginaient. Bien qu’il soit aujourd’hui beaucoup mieux compris, parvenir à un traitement « parfait » du langage naturel pose encore des défis importants lorsqu’il s’agit de comprendre le sens d’une phrase. Le problème est particulièrement difficile lorsqu’il faut comprendre l’humour ou détecter des émotions comme le sarcasme dans une phrase.

À ce stade, vous vous souvenez peut-être des cours à l’école où l’enseignant abordait les différentes parties de la grammaire d’une phrase. Dans certains pays, les élèves étudient la grammaire et la linguistique comme des matières à part entière, mais dans beaucoup d’autres, ces sujets sont intégrés à l’apprentissage d’une langue : votre langue maternelle, à l’école primaire, pour (apprendre à lire et à écrire) et peut-être une deuxième langue au collège ou au lycée. Ne vous inquiétez pas si vous ne savez pas distinguer les noms des verbes, ou les adverbes des adjectifs!

Si vous avez du mal à faire la différence entre le *présent simple* et le *présent progressif*, vous n’êtes pas seul. C’est difficile pour beaucoup de gens, même pour les locuteurs natifs. La bonne nouvelle, c’est que les ordinateurs sont très doués pour appliquer des règles formelles, et vous apprendrez à écrire du code capable d’ *analyser syntaxiquement* une phrase aussi bien qu’un humain. Le plus grand défi, que vous étudierez plus tard, consiste à comprendre le *sens*, et le *sentiment*, d’une phrase.

## Prérequis

Pour cette leçon, le principal prérequis est de savoir lire et comprendre la langue dans laquelle elle est rédigée. Il n’y a ni problème de mathématiques ni équation à résoudre. L’auteur d’origine a écrit cette leçon en anglais, mais elle a également été traduite dans d’autres langues : vous pourriez donc lire une traduction. Certains exemples font appel à plusieurs langues différentes (pour comparer les différentes règles de grammaire de ces langues). Ces exemples ne sont *pas* traduits, mais le texte explicatif l’est ; le sens devrait donc être clair.

Pour les exercices de programmation, vous utiliserez Python, et les exemples sont écrits en Python 3.8.

Dans cette section, vous aurez besoin des éléments suivants :

- **Compréhension de Python 3**.  Compréhension de la programmation en Python 3 : cette leçon utilise les entrées, les boucles, la lecture de fichiers et les tableaux.
- **Visual Studio Code et une extension**. Nous utiliserons Visual Studio Code et son extension Python. Vous pouvez également utiliser l’environnement de développement Python de votre choix.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) est une bibliothèque simplifiée de traitement de texte pour Python. Suivez les instructions du site de TextBlob pour l’installer sur votre système (installez également les corpus, comme indiqué ci-dessous):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Conseil : vous pouvez exécuter Python directement dans les environnements VS Code. Consultez la [documentation](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) pour en savoir plus.

## Parler aux machines

Les tentatives visant à faire comprendre le langage humain aux ordinateurs remontent à plusieurs décennies. L’un des premiers scientifiques à s’intéresser au traitement automatique du langage naturel fut *Alan Turing*.

### Le « test de Turing »

Dans les années 1950, alors que Turing étudiait l’ *intelligence artificielle* il s’est demandé si l’on pouvait soumettre un humain et un ordinateur à un test de conversation (par correspondance écrite) dans lequel l’humain ne saurait pas s’il conversait avec un autre humain ou avec un ordinateur.

Si, après une certaine durée de conversation, l’humain ne pouvait pas déterminer si les réponses provenaient d’un ordinateur, pouvait-on alors dire que l’ordinateur *pensait*?

### L’inspiration : « le jeu de l’imitation »

L’idée s’inspirait d’un jeu de société appelé *Le Jeu de l’imitation* où un interrogateur se trouve seul dans une pièce et doit déterminer lequel de deux participants (se trouvant dans une autre pièce) est un homme et laquelle est une femme. L’interrogateur peut envoyer des notes et doit essayer de poser des questions dont les réponses écrites révéleront le genre de la personne mystère. Bien sûr, les participants dans l’autre pièce cherchent à tromper l’interrogateur en répondant de manière à l’induire en erreur ou à le dérouter, tout en donnant l’impression de répondre honnêtement.

### La création d’Eliza

Dans les années 1960, un scientifique du MIT nommé *Joseph Weizenbaum* a créé [*Eliza*](https://wikipedia.org/wiki/ELIZA), un « thérapeute » informatique qui posait des questions à l’humain et donnait l’impression de comprendre ses réponses. Cependant, même si Eliza pouvait analyser une phrase et identifier certaines structures grammaticales et certains mots-clés afin de fournir une réponse plausible, on ne pouvait pas dire qu’elle *comprenait* la phrase. Si on présentait à Eliza une phrase de la forme "**Je suis** <u>triste</u>» elle pouvait réorganiser et remplacer des mots de la phrase pour former la réponse « Depuis combien de temps êtes- **vous** <u>triste</u>". 

Cela donnait l’impression qu’Eliza avait compris l’énoncé et posait une question complémentaire, alors qu’en réalité, elle changeait le temps verbal et ajoutait quelques mots. Si Eliza ne reconnaissait aucun mot-clé auquel elle pouvait répondre, elle donnait à la place une réponse aléatoire qui pouvait convenir à de nombreux énoncés différents. Il était facile de tromper Eliza : par exemple, si un utilisateur écrivait "**Vous êtes** un <u>vélo</u>» elle pourrait répondre : « Depuis combien de temps **suis-je** un <u>vélo</u>? » au lieu de fournir une réponse plus réfléchie.

[![Conversation avec Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Cliquez sur l’image ci-dessus pour voir une vidéo sur le programme ELIZA original

> Remarque : vous pouvez lire la description originale d’ [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) publiée en 1966 si vous avez un compte ACM. Vous pouvez également lire l’article sur Eliza sur [Wikipédia](https://wikipedia.org/wiki/ELIZA)

## Exercice : programmer un robot conversationnel élémentaire

Un robot conversationnel, comme Eliza, est un programme qui sollicite les réponses de l’utilisateur et semble comprendre et répondre intelligemment. Contrairement à Eliza, notre robot ne comportera pas plusieurs règles lui donnant l’apparence d’une conversation intelligente. Il n’aura qu’une seule capacité : poursuivre la conversation à l’aide de réponses aléatoires qui pourraient convenir à presque n’importe quelle conversation banale.

### Le plan

Voici les étapes à suivre pour créer un robot conversationnel :

1. Afficher des instructions expliquant à l’utilisateur comment interagir avec le robot
2. Démarrer une boucle
   1. Demander une réponse à l’utilisateur
   2. Si l’utilisateur a demandé à quitter, sortir de la boucle
   3. Traiter la réponse de l’utilisateur et déterminer quoi répondre (dans ce cas, choisir au hasard une réponse dans une liste de réponses génériques possibles)
   4. Afficher la réponse
3. revenir à l’étape 2

### Créer le robot

Créons maintenant le robot. Nous commencerons par définir quelques phrases.

1. Créez vous-même ce robot en Python à l’aide des réponses aléatoires suivantes :

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Voici un exemple de résultat pour vous guider (la réponse de l’utilisateur figure sur les lignes qui commencent par `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    Une solution possible à l’exercice est disponible [ici](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Défi

Choisissez l’un des éléments « Arrêtez-vous et réfléchissez » ci-dessus et essayez soit de le programmer, soit de rédiger une solution sur papier à l’aide de pseudocode.

Dans la prochaine leçon, vous découvrirez plusieurs autres approches de l’analyse syntaxique du langage naturel et de l’apprentissage automatique.

## [Quiz après la leçon](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Révision et travail personnel

Consultez les références ci-dessous pour approfondir le sujet.

### Références

1. Schubert, Lenhart, « Linguistique informatique », *L’Encyclopédie de philosophie de Stanford* (Édition du printemps 2020), Edward N. Zalta (dir.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Université de Princeton, « À propos de WordNet » [WordNet](https://wordnet.princeton.edu/). Université de Princeton. 2010. 

## Devoir 

[Rechercher un robot conversationnel](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->