# Tâches et techniques courantes du traitement automatique du langage naturel

Pour la plupart des tâches de *traitement automatique du langage naturel*, le texte à traiter doit être décomposé, examiné, puis les résultats enregistrés ou recoupés avec des règles et des ensembles de données. Ces tâches permettent au programmeur de déduire le _sens_, l'_intention_ ou simplement la _fréquence_ des termes et des mots d'un texte.

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Découvrons les techniques couramment utilisées pour traiter du texte. Associées à l'apprentissage automatique, ces techniques vous aident à analyser efficacement de grandes quantités de texte. Cependant, avant d'appliquer l'apprentissage automatique à ces tâches, voyons quels problèmes rencontre un spécialiste du TAL.

## Tâches courantes du TAL

Il existe différentes façons d'analyser un texte sur lequel vous travaillez. Vous pouvez effectuer certaines tâches qui vous permettent d'en comprendre le texte et d'en tirer des conclusions. Vous effectuez généralement ces tâches dans un ordre précis.

### Tokenisation

La première chose que la plupart des algorithmes de TAL doivent probablement faire est de découper le texte en jetons, ou en mots. Cela semble simple, mais la prise en compte de la ponctuation et des délimiteurs de mots et de phrases propres aux différentes langues peut compliquer l'opération. Vous devrez peut-être utiliser diverses méthodes pour déterminer les séparations.

![tokenisation](../../../../translated_images/fr/tokenization.1641a160c66cd2d9.webp)
> Tokenisation d'une phrase tirée d'**Orgueil et Préjugés**. Infographie de [Jen Looper](https://twitter.com/jenlooper)

### Plongements lexicaux

Les [plongements lexicaux](https://wikipedia.org/wiki/Word_embedding) permettent de convertir numériquement vos données textuelles. Les plongements sont calculés de sorte que les mots de sens similaire, ou les mots utilisés ensemble, se regroupent.

![plongements lexicaux](../../../../translated_images/fr/embedding.2cf8953c4b3101d1.webp)
> « J'ai le plus grand respect pour vos nerfs, ce sont mes vieux amis. » - Plongements lexicaux d'une phrase tirée d'**Orgueil et Préjugés**. Infographie de [Jen Looper](https://twitter.com/jenlooper)

✅ Essayez [cet outil intéressant](https://projector.tensorflow.org/) pour expérimenter avec les plongements lexicaux. Cliquez sur un mot pour voir des groupes de mots similaires : « toy » se regroupe avec « disney », « lego », « playstation » et « console ».

### Analyse syntaxique et étiquetage morphosyntaxique

Chaque mot tokenisé peut recevoir une étiquette de catégorie grammaticale : nom, verbe ou adjectif. La phrase `the quick red fox jumped over the lazy brown dog` pourrait par exemple être étiquetée comme suit : fox = nom, jumped = verbe.

![analyse syntaxique](../../../../translated_images/fr/parse.d0c5bbe1106eae8f.webp)

> Analyse syntaxique d'une phrase tirée d'**Orgueil et Préjugés**. Infographie de [Jen Looper](https://twitter.com/jenlooper)

L'analyse syntaxique consiste à reconnaître les relations entre les mots d'une phrase. Par exemple, `the quick red fox jumped` est une séquence adjectif-nom-verbe, distincte de la séquence `lazy brown dog`.  

### Fréquences des mots et des expressions

Une méthode utile pour analyser un grand corpus de texte consiste à créer un dictionnaire répertoriant chaque mot ou expression pertinente et sa fréquence d'apparition. La fréquence du mot the dans l'expression `the quick red fox jumped over the lazy brown dog` est de 2.

Prenons un exemple de texte où nous comptons la fréquence des mots. Le poème de Rudyard Kipling, The Winners, contient le vers suivant :

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Comme la fréquence des expressions peut être calculée sans tenir compte des majuscules ou en en tenant compte, selon les besoins, l'expression `a friend` a une fréquence de 2, `the` a une fréquence de 6 et `travels` a une fréquence de 2.

### N-grammes

Un texte peut être découpé en séquences de mots d'une longueur définie : un mot (unigramme), deux mots (bigramme), trois mots (trigramme) ou un nombre quelconque de mots (n-gramme).

Par exemple, `the quick red fox jumped over the lazy brown dog` avec un score de n-gramme de 2 produit les n-grammes suivants :

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Il peut être plus facile de se le représenter comme une fenêtre qui glisse sur la phrase. Voici le résultat pour des n-grammes de 3 mots ; le n-gramme est en gras dans chaque phrase :

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![fenêtre glissante des n-grammes](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Valeur du n-gramme : 3. Infographie de [Jen Looper](https://twitter.com/jenlooper)

### Extraction de groupes nominaux

Dans la plupart des phrases, un nom en est le sujet ou le complément. En anglais, on peut souvent le repérer grâce à un « a », un « an » ou un « the » placé devant. L'identification du sujet ou du complément d'une phrase par « extraction du groupe nominal » est une tâche courante en TAL lorsqu'on cherche à en comprendre le sens.

✅ Dans la phrase « I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun. », pouvez-vous identifier les groupes nominaux ?

Dans la phrase `the quick red fox jumped over the lazy brown dog`, il y a 2 groupes nominaux : **quick red fox** et **lazy brown dog**.

### Analyse des sentiments

Le sentiment exprimé dans une phrase ou un texte peut être analysé pour déterminer s'il est *positif* ou *négatif*. Le sentiment est mesuré en termes de *polarité* et d'*objectivité/subjectivité*. La polarité est mesurée de -1.0 à 1.0 (de négative à positive), et l'objectivité/subjectivité de 0.0 à 1.0 (de la plus objective à la plus subjective).

✅ Vous apprendrez plus tard qu'il existe différentes façons de déterminer le sentiment à l'aide de l'apprentissage automatique. L'une d'elles consiste à utiliser une liste de mots et d'expressions classés comme positifs ou négatifs par un expert humain, puis à appliquer ce modèle au texte pour calculer un score de polarité. Voyez-vous dans quels cas cela fonctionnerait, et dans quels cas cela fonctionnerait moins bien ?

### Flexion

La flexion permet d'obtenir le singulier ou le pluriel d'un mot.

### Lemmatisation

Un *lemme* est la racine ou la forme de référence d'un groupe de mots. Par exemple, *flew*, *flies* et *flying* ont pour lemme le verbe *fly*.

Il existe également des bases de données utiles aux chercheurs en TAL, notamment :

### WordNet

[WordNet](https://wordnet.princeton.edu/) est une base de données qui regroupe des mots, des synonymes, des antonymes et de nombreuses autres informations sur chaque mot dans de nombreuses langues. Elle est extrêmement utile pour créer des traductions, des correcteurs orthographiques ou des outils linguistiques de tout type.

## Bibliothèques de TAL

Heureusement, vous n'avez pas besoin de créer vous-même toutes ces techniques : il existe d'excellentes bibliothèques Python qui les rendent beaucoup plus accessibles aux développeurs qui ne sont pas spécialisés en traitement automatique du langage naturel ou en apprentissage automatique. Les prochaines leçons en présenteront davantage d'exemples, mais vous découvrirez ici quelques exemples utiles pour vous aider dans la tâche suivante.

### Exercice - utiliser la bibliothèque `TextBlob`

Utilisons une bibliothèque appelée TextBlob, qui contient des API utiles pour réaliser ce type de tâches. TextBlob « s'appuie sur les épaules de géants que sont [NLTK](https://nltk.org) et [pattern](https://github.com/clips/pattern), et fonctionne harmonieusement avec les deux ». Son API intègre une quantité considérable d'apprentissage automatique.

> Remarque : un [guide de démarrage rapide](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) utile est disponible pour TextBlob. Il est recommandé aux développeurs Python expérimentés 

Pour identifier les *groupes nominaux*, TextBlob propose plusieurs options d'extracteurs permettant de les trouver. 

1. Examinez `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > Que se passe-t-il ici ? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) est « un extracteur de groupes nominaux qui utilise une analyse par segments entraînée sur le corpus d'entraînement ConLL-2000 ». ConLL-2000 fait référence à la conférence de 2000 sur l'apprentissage computationnel du langage naturel. Chaque année, la conférence accueillait un atelier consacré à un problème épineux du TAL ; en 2000, il s'agissait de l'analyse des groupes nominaux. Un modèle a été entraîné sur le Wall Street Journal, avec « les sections 15-18 comme données d'entraînement (211727 jetons) et la section 20 comme données de test (47377 jetons) ». Vous pouvez consulter [ici](https://www.clips.uantwerpen.be/conll2000/chunking/) les procédures utilisées et les [résultats](https://ifarm.nl/erikt/research/np-chunking.html).

### Défi - améliorer votre bot grâce au TAL

Dans la leçon précédente, vous avez créé un bot de questions-réponses très simple. À présent, vous allez rendre Marvin un peu plus empathique en analysant le sentiment de votre saisie et en affichant une réponse adaptée. Vous devrez également identifier un `noun_phrase` et poser des questions à son sujet.

Voici les étapes à suivre pour créer un meilleur bot conversationnel :

1. Affichez des instructions indiquant à l'utilisateur comment interagir avec le bot
2. Démarrez une boucle 
   1. Acceptez la saisie de l'utilisateur
   2. Si l'utilisateur demande à quitter, quittez
   3. Traitez la saisie de l'utilisateur et déterminez la réponse adaptée au sentiment
   4. Si un groupe nominal est détecté dans le sentiment, mettez-le au pluriel et demandez à l'utilisateur d'en dire plus sur ce sujet
   5. Affichez la réponse
3. Revenez à l'étape 2

Voici l'extrait de code permettant de déterminer le sentiment avec TextBlob. Notez qu'il n'y a que quatre *degrés* de réponse au sentiment (vous pouvez en ajouter si vous le souhaitez) :

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Voici un exemple de résultat pour vous guider (la saisie de l'utilisateur apparaît sur les lignes commençant par >) :

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

Une solution possible à cette tâche est disponible [ici](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Vérification des connaissances

1. Pensez-vous que les réponses empathiques pourraient « tromper » quelqu'un et lui faire croire que le bot l'a vraiment compris ?
2. L'identification du groupe nominal rend-elle le bot plus « crédible » ?
3. Pourquoi serait-il utile d'extraire un « groupe nominal » d'une phrase ?

---

Implémentez le bot dans l'exercice de vérification des connaissances précédent et testez-le sur un ami. Peut-il le tromper ? Pouvez-vous rendre votre bot plus « crédible » ?

## 🚀Défi

Choisissez une tâche de l'exercice de vérification des connaissances précédent et essayez de l'implémenter. Testez le bot sur un ami. Peut-il le tromper ? Pouvez-vous rendre votre bot plus « crédible » ?

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Révision et étude autonome

Dans les prochaines leçons, vous en apprendrez davantage sur l'analyse des sentiments. Faites des recherches sur cette technique intéressante en lisant des articles comme ceux publiés sur [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Devoir 

[Créez un bot qui vous répond](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->