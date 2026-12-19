# Tâches et techniques courantes du traitement automatique du langage naturel

Pour la plupart des *tâches de traitement automatique du langage naturel* , le texte à traiter doit être découpé, examiné, et les résultats doivent être stockés ou recoupés avec des règles et des jeux de données. Ces tâches permettent au programmeur de déduire le _sens_ ou _l’intention_ ou simplement la _fréquence_ des termes et des mots dans un texte.

## [Quiz de pré-conférence](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Découvrons les techniques courantes utilisées pour traiter le texte. Associées à l’apprentissage automatique, elles vous aident à analyser efficacement de grandes quantités de texte. Cependant, avant d’appliquer l’apprentissage automatique à ces tâches, examinons les problèmes auxquels est confronté un spécialiste du TAL.

## Tâches courantes en TAL

Il existe différentes façons d’analyser un texte. Vous pouvez effectuer plusieurs tâches qui vous permettent de mieux comprendre le texte et d’en tirer des conclusions. En général, vous les effectuez dans un ordre donné.

### Tokenisation

La première étape de la plupart des algorithmes de TAL consiste probablement à découper le texte en jetons, ou en mots. Cela semble simple, mais tenir compte de la ponctuation ainsi que des séparateurs de mots et de phrases propres aux différentes langues peut compliquer les choses. Vous devrez peut-être utiliser diverses méthodes pour déterminer les limites.

![tokenisation](../../../../translated_images/fr/tokenization.1641a160c66cd2d9.webp)
> Tokenisation d’une phrase tirée de **Orgueil et Préjugés**. Infographie de [Jen Looper](https://twitter.com/jenlooper)

### Plongements lexicaux

[Les plongements lexicaux](https://wikipedia.org/wiki/Word_embedding) permettent de convertir numériquement vos données textuelles. Ils sont réalisés de manière à ce que les mots de sens similaire, ou les mots utilisés ensemble, se regroupent.

![plongements lexicaux](../../../../translated_images/fr/embedding.2cf8953c4b3101d1.webp)
> « J’ai le plus grand respect pour vos nerfs, ce sont de vieux amis à moi. » — Plongements lexicaux pour une phrase tirée de **Orgueil et Préjugés**. Infographie de [Jen Looper](https://twitter.com/jenlooper)

✅ Essayez [cet outil intéressant](https://projector.tensorflow.org/) pour expérimenter les plongements lexicaux. Cliquez sur un mot pour afficher des groupes de mots similaires : « toy » se regroupe avec « disney », « lego », « playstation » et « console ».

### Analyse syntaxique et étiquetage grammatical

Chaque mot tokenisé peut recevoir une étiquette grammaticale : nom, verbe ou adjectif. La phrase `the quick red fox jumped over the lazy brown dog` pourrait recevoir les étiquettes POS suivantes : fox = nom, jumped = verbe.

![analyse syntaxique](../../../../translated_images/fr/parse.d0c5bbe1106eae8f.webp)

> Analyse syntaxique d’une phrase tirée de **Orgueil et Préjugés**. Infographie de [Jen Looper](https://twitter.com/jenlooper)

L’analyse syntaxique consiste à reconnaître les relations entre les mots d’une phrase — par exemple, `the quick red fox jumped` est une séquence adjectif-nom-verbe, distincte de la `lazy brown dog` séquence.  

### Fréquences des mots et des expressions

Pour analyser un vaste corpus, une méthode utile consiste à créer un dictionnaire de tous les mots ou expressions pertinents et à indiquer leur fréquence. L’expression `the quick red fox jumped over the lazy brown dog` a une fréquence de 2 pour « the ».

Prenons un exemple de texte dans lequel nous comptons la fréquence des mots. Le poème de Rudyard Kipling, The Winners, contient le vers suivant :

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Comme la fréquence des expressions peut, selon les besoins, ne pas tenir compte de la casse ou en tenir compte, l’expression `a friend` a une fréquence de 2 et `the` a une fréquence de 6, et `travels` vaut 2.

### N-grammes

Un texte peut être découpé en séquences de mots d’une longueur donnée : un seul mot (unigramme), deux mots (bigrammes), trois mots (trigrammes) ou un nombre quelconque de mots (n-grammes).

Par exemple, `the quick red fox jumped over the lazy brown dog` avec un score de n-gramme de 2, on obtient les n-grammes suivants :

1. le renard 
2. renard roux 
3. roux rapide
4. rapide sauta 
5. sauta par-dessus 
6. par-dessus le 
7. le chien 
8. chien brun 
9. brun paresseux

On peut plus facilement se le représenter comme une fenêtre qui glisse sur la phrase. Voici le résultat pour des n-grammes de 3 mots ; le n-gramme est en gras dans chaque phrase :

1.   <u>**le renard roux**</u> rapide sauta par-dessus le chien brun paresseux
2.   le **<u>renard roux rapide</u>** sauta par-dessus le chien brun paresseux
3.   le renard **<u>roux rapide sauta</u>** par-dessus le chien brun paresseux
4.   le renard roux **<u>rapide sauta par-dessus</u>** le chien brun paresseux
5.   le renard roux rapide **<u>sauta par-dessus le</u>** chien brun paresseux
6.   le renard roux rapide sauta **<u>par-dessus le chien</u>** brun paresseux
7.   le renard roux rapide sauta par-dessus <u>**le chien brun**</u> paresseux
8.   le renard roux rapide sauta par-dessus le **<u>chien brun paresseux</u>**

![fenêtre glissante des n-grammes](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Valeur du n-gramme : 3. Infographie de [Jen Looper](https://twitter.com/jenlooper)

### Extraction de groupes nominaux

Dans la plupart des phrases, un nom joue le rôle de sujet ou de complément. En anglais, il est souvent identifiable parce qu’il est précédé de « a », « an » ou « the ». Repérer le sujet ou le complément d’une phrase en « extrayant le groupe nominal » est une tâche courante en TAL lorsqu’on cherche à comprendre le sens d’une phrase.

✅ Dans la phrase « Je ne peux pas me souvenir de l’heure, ni du lieu, ni de l’apparence, ni des paroles qui ont posé les fondations. C’était il y a si longtemps. J’étais déjà au beau milieu de l’histoire avant même de m’en rendre compte. », pouvez-vous repérer les groupes nominaux ?

Dans la phrase `the quick red fox jumped over the lazy brown dog` , il y a 2 groupes nominaux : **renard roux rapide** et **chien brun paresseux**.

### Analyse des sentiments

Une phrase ou un texte peut être analysé pour déterminer son sentiment, c’est-à-dire s’il est *positif* ou *négatif* . Le sentiment est mesuré selon la *polarité* et *l’objectivité/la subjectivité*. . La polarité est mesurée de -1,0 à 1,0 (de négatif à positif) et de 0,0 à 1,0 (de très objectif à très subjectif).

✅ Vous apprendrez plus tard qu’il existe différentes façons de déterminer le sentiment à l’aide de l’apprentissage automatique. Une méthode consiste à établir une liste de mots et d’expressions classés comme positifs ou négatifs par un expert humain, puis à appliquer ce modèle au texte pour calculer un score de polarité. Voyez-vous dans quels cas cette méthode pourrait fonctionner et dans quels cas elle serait moins efficace ?

Les outils de TAL apprennent des régularités à partir des textes utilisés pour les créer ; leur fonctionnement peut donc varier selon les langues, les dialectes et les contextes culturels. Un score de sentiment peut passer à côté du sarcasme, des expressions idiomatiques, de la négation ou du contexte de la conversation. Considérez ce score comme une piste à explorer, et non comme un jugement sur une personne.

### Flexion

La flexion permet de partir d’un mot et d’en obtenir la forme singulière ou plurielle.

### Lemmatisation

Un *lemme* est la forme de base ou l’entrée principale d’un ensemble de mots, par exemple *vola*, *vole*, *volant* ont pour lemme le verbe *voler*.

Il existe également des bases de données utiles aux chercheurs en TAL, notamment :

### WordNet

[WordNet](https://wordnet.princeton.edu/) est une base de données qui contient des mots, des synonymes, des antonymes et de nombreuses autres informations sur chaque mot dans plusieurs langues. Elle est extrêmement utile pour créer des outils de traduction, des correcteurs orthographiques ou tout autre outil linguistique.

## Bibliothèques de TAL

Heureusement, vous n’avez pas besoin de créer vous-même toutes ces techniques : d’excellentes bibliothèques Python les rendent beaucoup plus accessibles aux développeurs qui ne sont pas spécialisés en traitement automatique du langage naturel ou en apprentissage automatique. Les prochaines leçons en présenteront d’autres exemples, mais vous découvrirez ici quelques exemples utiles pour la tâche suivante.

### Exercice — utiliser la bibliothèque `TextBlob` library

Utilisons une bibliothèque appelée TextBlob, qui propose des API utiles pour réaliser ce type de tâches. TextBlob « se tient sur les épaules de géants, notamment [NLTK](https://nltk.org) et [pattern](https://github.com/clips/pattern), et fonctionne bien avec les deux. » Son API intègre une quantité considérable de fonctionnalités d’apprentissage automatique.

> Remarque : un guide [de démarrage rapide](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) est disponible pour TextBlob ; il est recommandé aux développeurs Python expérimentés 

Pour repérer les *groupes nominaux,*, TextBlob propose plusieurs options d’extracteurs. 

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

    > ce qui se passe ici [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) est « un extracteur de groupes nominaux qui utilise l’analyse en constituants, entraîné avec le corpus d’entraînement ConLL-2000 ». ConLL-2000 désigne la conférence de 2000 sur l’apprentissage informatique du langage naturel. Chaque année, la conférence organisait un atelier consacré à un problème épineux du TAL ; en 2000, il s’agissait de l’identification des groupes nominaux. Un modèle a été entraîné sur le Wall Street Journal, avec « les sections 15 à 18 comme données d’entraînement (211727 jetons) et la section 20 comme données de test (47377 jetons)». Vous pouvez consulter l’ [article sur la tâche partagée](https://aclanthology.org/W00-0726/) et les [résultats](https://ifarm.nl/erikt/research/np-chunking.html).

### Défi — améliorer votre bot grâce au TAL

Dans la leçon précédente, vous avez créé un bot de questions-réponses très simple. Vous allez maintenant rendre Marvin un peu plus empathique en analysant le sentiment de vos messages et en affichant une réponse adaptée. Vous devrez également identifier un `noun_phrase` et poser une question à son sujet.

Voici les étapes à suivre pour créer un meilleur bot conversationnel :

1. Afficher des instructions expliquant à l’utilisateur comment interagir avec le bot
2. Démarrer une boucle 
   1. Accepter la saisie de l’utilisateur
   2. Si l’utilisateur souhaite quitter, quitter
   3. Traiter la saisie de l’utilisateur et déterminer une réponse adaptée au sentiment
   4. Si un groupe nominal est détecté dans le sentiment, le mettre au pluriel et demander davantage d’informations sur ce sujet
   5. Afficher la réponse
3. Revenir à l’étape 2

Voici un extrait de code permettant de déterminer le sentiment avec TextBlob. Notez qu’il n’y a que quatre *degrés* de réponse selon le sentiment (; vous pouvez en ajouter d’autres si vous le souhaitez):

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

Voici un exemple de sortie pour vous guider (la saisie de l’utilisateur apparaît sur les lignes qui commencent par >):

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

Voici une solution possible à la tâche : [ici](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Vérification des connaissances

1. Pensez-vous que les réponses empathiques pourraient « faire croire » à quelqu’un que le bot l’a vraiment compris ?
2. Le fait de repérer le groupe nominal rend-il le bot plus « crédible » ?
3. Pourquoi serait-il utile d’extraire un « groupe nominal » d’une phrase ?

---

Créez le bot demandé dans la vérification des connaissances précédente et testez-le sur un ami. Peut-il le tromper ? Pouvez-vous rendre votre bot plus « crédible » ?

## 🚀 Défi

Choisissez une tâche de la vérification des connaissances précédente et essayez de la mettre en œuvre. Testez le bot sur un ami. Peut-il le tromper ? Pouvez-vous rendre votre bot plus « crédible » ?

## [Quiz de fin de conférence](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Révision et étude autonome

Dans les prochaines leçons, vous en apprendrez davantage sur l’analyse des sentiments. Faites des recherches sur cette technique intéressante en consultant des articles comme ceux de [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Devoir 

[Faites parler un bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->