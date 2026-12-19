# Introduction au traitement automatique du langage naturel

Cette leçon présente brièvement l’histoire et les concepts importants du *traitement automatique du langage naturel*, un sous-domaine de la *linguistique informatique*.

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introduction

Le TAL, comme on l’appelle couramment, est l’un des domaines les plus connus où l’apprentissage automatique a été appliqué et utilisé dans des logiciels en production.

✅ Pouvez-vous penser à un logiciel que vous utilisez tous les jours et qui intègre probablement du TAL ? Et vos logiciels de traitement de texte ou les applications mobiles que vous utilisez régulièrement ?

Vous découvrirez :

- **L’idée des langues**. Comment les langues se sont développées et quels ont été les principaux domaines d’étude.
- **Définitions et concepts**. Vous découvrirez également des définitions et des concepts portant sur la façon dont les ordinateurs traitent le texte, notamment l’analyse syntaxique, la grammaire et l’identification des noms et des verbes. Cette leçon comprend quelques exercices de programmation et présente plusieurs concepts importants que vous apprendrez à programmer dans les leçons suivantes.

## Linguistique informatique

La linguistique informatique est un domaine de recherche et de développement qui existe depuis plusieurs décennies et qui étudie comment les ordinateurs peuvent traiter les langues, et même les comprendre, les traduire et communiquer avec elles. Le traitement automatique du langage naturel (TAL) est un domaine connexe qui se concentre sur la façon dont les ordinateurs peuvent traiter les langues « naturelles », c’est-à-dire humaines.

### Exemple : dictée sur téléphone

Si vous avez déjà dicté un texte à votre téléphone au lieu de le saisir, ou posé une question à un assistant virtuel, votre parole a été convertie en texte, puis traitée ou *analysée* à partir de la langue que vous avez parlée. Les mots-clés détectés ont ensuite été convertis dans un format que le téléphone ou l’assistant pouvait comprendre et auquel il pouvait réagir.

![compréhension](../../../../translated_images/fr/comprehension.619708fc5959b0f6.webp)
> La véritable compréhension linguistique est difficile! Image de [Jen Looper](https://twitter.com/jenlooper)

### Comment cette technologie est-elle rendue possible ?

C’est possible parce que quelqu’un a écrit un programme informatique pour le faire. Il y a quelques décennies, des auteurs de science-fiction avaient prédit que les gens parleraient surtout à leurs ordinateurs et que ceux-ci comprendraient toujours exactement ce qu’ils voulaient dire. Malheureusement, le problème s’est révélé plus difficile que beaucoup ne l’imaginaient et, même s’il est aujourd’hui bien mieux compris, parvenir à un traitement « parfait » du langage naturel pose d’importants défis lorsqu’il s’agit de comprendre le sens d’une phrase. C’est particulièrement difficile lorsqu’il faut comprendre l’humour ou détecter des émotions comme le sarcasme dans une phrase.

À ce stade, vous vous souvenez peut-être des cours à l’école où l’enseignant expliquait les parties grammaticales d’une phrase. Dans certains pays, les élèves étudient la grammaire et la linguistique dans une matière dédiée, mais dans beaucoup d’autres, ces sujets sont abordés dans le cadre de l’apprentissage d’une langue : soit votre langue maternelle à l’école primaire (apprendre à lire et à écrire) et peut-être une deuxième langue dans le secondaire, au collège ou au lycée. Ne vous inquiétez pas si vous ne savez pas parfaitement distinguer les noms des verbes ou les adverbes des adjectifs!

Si vous avez du mal à faire la différence entre le *présent simple* et le *présent progressif*, vous n’êtes pas seul. C’est difficile pour beaucoup de gens, même pour les locuteurs natifs d’une langue. La bonne nouvelle, c’est que les ordinateurs sont très doués pour appliquer des règles formelles, et vous apprendrez à écrire du code capable d’ *analyser* une phrase aussi bien qu’un être humain. Le défi plus important que vous étudierez plus tard consiste à comprendre le *sens*, et le *sentiment*, d’une phrase.

## Prérequis

Pour cette leçon, le principal prérequis est de pouvoir lire et comprendre la langue dans laquelle elle est rédigée. Il n’y a aucun problème de mathématiques ni aucune équation à résoudre. Bien que l’auteur d’origine ait écrit cette leçon en anglais, elle a aussi été traduite dans d’autres langues ; vous êtes donc peut-être en train de lire une traduction. Des exemples utilisent plusieurs langues différentes (pour comparer les règles grammaticales propres à chacune). Ces exemples ne sont *pas* traduits, contrairement au texte explicatif ; leur sens devrait donc rester clair.

Pour les exercices de programmation, vous utiliserez Python ; les exemples sont écrits en Python 3.8.

Dans cette section, vous aurez besoin des éléments suivants et les utiliserez :

- **Compréhension de Python 3**.  Compréhension du langage de programmation Python 3 : cette leçon utilise les entrées, les boucles, la lecture de fichiers et les tableaux.
- **Visual Studio Code + extension**. Nous utiliserons Visual Studio Code et son extension Python. Vous pouvez également utiliser l’environnement de développement Python de votre choix.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) est une bibliothèque simplifiée de traitement de texte pour Python. Suivez les instructions sur le site de TextBlob pour l’installer sur votre système (installez également les corpus, comme indiqué ci-dessous):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Conseil : vous pouvez exécuter Python directement dans les environnements VS Code. Consultez la [documentation](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) pour en savoir plus.

## Parler aux machines

L’histoire des tentatives visant à faire comprendre le langage humain aux ordinateurs remonte à plusieurs décennies. L’un des premiers scientifiques à s’être intéressé au traitement automatique du langage naturel était *Alan Turing*.

### Le « test de Turing »

Alors que Turing étudiait l’ *intelligence artificielle* dans les années 1950, il s’est demandé si l’on pouvait soumettre un humain et un ordinateur à un test conversationnel (par correspondance écrite) où l’humain participant à la conversation ne savait pas s’il échangeait avec un autre humain ou avec un ordinateur.

Si, au bout d’un certain temps de conversation, l’humain ne pouvait pas déterminer si les réponses venaient d’un ordinateur, pouvait-on alors dire que l’ordinateur *pensait*?

### L’inspiration : le « jeu de l’imitation »

Cette idée lui est venue d’un jeu de société appelé *Le Jeu de l’imitation* où un interrogateur se trouve seul dans une pièce et doit déterminer lequel de deux individus (situés dans une autre pièce) est un homme et laquelle est une femme. L’interrogateur peut envoyer des notes et doit essayer de poser des questions dont les réponses écrites révèleront le genre de la personne mystère. Bien sûr, les joueurs dans l’autre pièce essaient de tromper l’interrogateur en répondant de manière à l’induire en erreur ou à le dérouter, tout en donnant l’impression de répondre honnêtement.

### Le développement d’Eliza

Dans les années 1960, un scientifique du MIT appelé *Joseph Weizenbaum* a développé [*Eliza*](https://wikipedia.org/wiki/ELIZA), un « thérapeute » informatique qui posait des questions à l’humain et donnait l’impression de comprendre ses réponses. Cependant, même si Eliza pouvait analyser une phrase et repérer certaines structures grammaticales et certains mots-clés pour fournir une réponse raisonnable, on ne pouvait pas dire qu’elle *comprenait* la phrase. Si on lui présentait une phrase de la forme "**Je suis** <u>triste</u>», elle pouvait réorganiser et remplacer des mots de la phrase pour formuler la réponse « Depuis combien de temps êtes-vous **triste** <u>? ». Cela donnait l’impression qu’Eliza comprenait l’affirmation et posait une question complémentaire, alors qu’en réalité, elle changeait le temps verbal et ajoutait quelques mots. Si Eliza ne repérait aucun mot-clé auquel elle savait répondre, elle donnait plutôt une réponse aléatoire qui pouvait convenir à de nombreuses affirmations différentes. On pouvait facilement la tromper : par exemple, si un utilisateur écrivait</u>". 

« Vous êtes "**un** vélo <u>», elle pouvait répondre « Depuis combien de temps suis-je</u>un **vélo** ? », au lieu de donner une réponse plus réfléchie. <u>Discuter avec Eliza</u>🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo sur le programme ELIZA original

[![Remarque : vous pouvez lire la description originale d’](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> Eliza

> publiée en 1966 si vous avez un compte ACM. Vous pouvez aussi lire l’article sur Eliza dans [Wikipédia](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) Exercice : programmer un robot conversationnel simple [Un robot conversationnel, comme Eliza, est un programme qui sollicite les réponses de l’utilisateur et semble les comprendre et y répondre intelligemment. Contrairement à Eliza, notre robot ne comportera pas plusieurs règles lui donnant l’apparence d’une conversation intelligente. Il n’aura qu’une seule capacité : poursuivre la conversation grâce à des réponses aléatoires susceptibles de convenir à presque n’importe quelle conversation banale.](https://wikipedia.org/wiki/ELIZA)

## Le plan

Voici les étapes à suivre pour créer un robot conversationnel :

### Afficher des instructions expliquant à l’utilisateur comment interagir avec le robot

Démarrer une boucle

1. Demander une réponse à l’utilisateur
2. Si l’utilisateur a demandé à quitter, quitter le programme
   1. Traiter la réponse de l’utilisateur et déterminer la réponse du robot
   2. dans ce cas, la réponse est choisie au hasard dans une liste de réponses génériques possibles
   3. Afficher la réponse (revenir à l’étape 2)
   4. Créer le robot
3. Créons maintenant le robot. Nous commencerons par définir quelques phrases.

### Créez vous-même ce robot en Python à l’aide des réponses aléatoires suivantes :

Voici un exemple de résultat pour vous guider

1. la saisie de l’utilisateur apparaît sur les lignes commençant par

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Une solution possible à l’exercice se trouve (ici `>`):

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

    🚀Défi [Choisissez l’un des éléments « Arrêtez-vous et réfléchissez » ci-dessus et essayez soit de l’implémenter en code, soit de rédiger une solution sur papier à l’aide de pseudocode.](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## Dans la prochaine leçon, vous découvrirez plusieurs autres approches de l’analyse syntaxique du langage naturel et de l’apprentissage automatique.

Quiz après le cours

Révision et étude autonome

## [Consultez les références ci-dessous pour approfondir le sujet.](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Références

Schubert, Lenhart, « Linguistique informatique »,

### L’Encyclopédie de philosophie de Stanford

1. édition du printemps 2020 *, Edward N. Zalta* (éd.), URL = (Princeton University, « À propos de WordNet ».)WordNet <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. . Princeton University. 2010. [Devoir](https://wordnet.princeton.edu/)Recherchez un robot conversationnel 

## Quiz après le cours 

[Recherchez un robot conversationnel](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->