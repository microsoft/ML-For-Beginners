# Traduction et analyse des sentiments avec l’apprentissage automatique

Dans les leçons précédentes, vous avez appris à créer un bot de base à l’aide de `TextBlob`, une bibliothèque qui intègre l’apprentissage automatique en coulisses pour effectuer des tâches de base du TAL, comme l’extraction de groupes nominaux. Un autre défi important en linguistique informatique est la _traduction_ précise d’une phrase d’une langue parlée ou écrite vers une autre.

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/35)

La traduction est un problème très difficile, notamment parce qu’il existe des milliers de langues, chacune pouvant avoir des règles de grammaire très différentes. Une approche consiste à convertir les règles de grammaire formelle d’une langue, comme l’anglais, en une structure indépendante de toute langue, puis à traduire cette structure en la convertissant dans une autre langue. Cette approche implique de suivre les étapes suivantes :

1. **Identification**. Identifier ou étiqueter les mots de la langue source en noms, verbes, etc.
2. **Créer la traduction**. Produire une traduction directe de chaque mot au format de la langue cible.

### Exemple de phrase, de l’anglais à l’irlandais

En « anglais », la phrase _I feel happy_ contient trois mots, dans cet ordre :

- **sujet** (I)
- **verbe** (feel)
- **adjectif** (happy)

Cependant, en irlandais, la même phrase a une structure grammaticale très différente : les émotions comme « *heureux* » ou « *triste* » sont exprimées comme étant *sur* vous.

L’expression anglaise `I feel happy` se dit `Tá athas orm` en irlandais. Une traduction *littérale* serait `Happy is upon me`.

Un irlandophone qui traduirait en anglais dirait `I feel happy`, et non `Happy is upon me`, car il comprend le sens de la phrase, même si les mots et la structure de la phrase sont différents.

L’ordre grammatical formel de la phrase en irlandais est le suivant :

- **verbe** (Tá ou is)
- **adjectif** (athas, ou heureux)
- **sujet** (orm, ou sur moi)

## Traduction

Un programme de traduction naïf pourrait ne traduire que les mots, en ignorant la structure de la phrase.

✅ Si vous avez appris une deuxième langue (ou une troisième, voire davantage) à l’âge adulte, vous avez peut-être commencé par penser dans votre langue maternelle, traduire mentalement chaque mot d’un concept dans la deuxième langue, puis exprimer votre traduction à voix haute. C’est comparable au fonctionnement des programmes informatiques de traduction naïfs. Il est important de dépasser cette phase pour atteindre la maîtrise de la langue !

La traduction naïve entraîne de mauvaises traductions (parfois hilarantes) : `I feel happy` se traduit littéralement par `Mise bhraitheann athas` en irlandais. Cela signifie (littéralement) `me feel happy`, ce qui n’est pas une phrase irlandaise correcte. Même si l’anglais et l’irlandais sont parlés sur deux îles très proches l’une de l’autre, ce sont des langues très différentes, avec des structures grammaticales différentes.

> Vous pouvez regarder quelques vidéos sur les traditions linguistiques irlandaises, comme [celle-ci](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Approches d’apprentissage automatique

Jusqu’ici, vous avez découvert l’approche fondée sur les règles formelles du traitement du langage naturel. Une autre approche consiste à ignorer le sens des mots et à _utiliser plutôt l’apprentissage automatique pour détecter des motifs_. Cela peut fonctionner pour la traduction si vous disposez de beaucoup de textes (un *corpus*) ou de plusieurs textes (*corpora*) dans les langues source et cible.

Prenons par exemple *Orgueil et Préjugés*, un célèbre roman anglais écrit par Jane Austen en 1813. Si vous consultez le livre en anglais et une traduction humaine du livre en *français*, vous pourriez repérer des expressions qui sont traduites de façon _idiomatique_ dans l’autre langue. Vous allez le faire dans un instant.

Par exemple, lorsqu’une expression anglaise comme `I have no money` est traduite littéralement en français, elle pourrait devenir `Je n'ai pas de monnaie`. « Monnaie » est un faux ami français piégeux, car « money » et « monnaie » ne sont pas synonymes. Une meilleure traduction, qu’un humain pourrait proposer, serait `Je n'ai pas d'argent`, car elle exprime mieux le fait que vous n’avez pas d’argent (plutôt que de la « monnaie », qui désigne le « loose change »).

![monnaie](../../../../translated_images/fr/monnaie.606c5fa8369d5c3b.webp)

> Image de [Jen Looper](https://twitter.com/jenlooper)

Si un modèle d’apprentissage automatique dispose d’assez de traductions humaines pour être entraîné, il peut améliorer la précision des traductions en repérant des motifs courants dans des textes précédemment traduits par des locuteurs experts des deux langues.

### Exercice - traduction

Vous pouvez utiliser `TextBlob` pour traduire des phrases. Essayez la célèbre première phrase d’**Orgueil et Préjugés** :

```python
from textblob import TextBlob

blob = TextBlob(
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(blob.translate(to="fr"))

```

`TextBlob` fait un assez bon travail de traduction : « C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme ! ».

On pourrait même dire que la traduction de TextBlob est bien plus exacte que la traduction française du livre réalisée en 1932 par V. Leconte et Ch. Pressoir :

« C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles. »

Dans ce cas, la traduction effectuée par l’apprentissage automatique est meilleure que celle du traducteur humain, qui prête inutilement des mots à l’autrice originale au nom de la « clarté ».

> Que se passe-t-il ici ? Et pourquoi TextBlob traduit-il si bien ? En coulisses, il utilise Google Traduction, une IA sophistiquée capable d’analyser des millions d’expressions pour prédire les meilleures chaînes de caractères pour la tâche en cours. Rien n’est fait manuellement et vous avez besoin d’une connexion Internet pour utiliser `blob.translate`.

✅ Essayez quelques autres phrases. Qu’est-ce qui donne les meilleurs résultats : l’apprentissage automatique ou la traduction humaine ? Dans quels cas ?

## Analyse des sentiments

L’analyse des sentiments est un autre domaine où l’apprentissage automatique peut être très efficace. Une approche de l’analyse des sentiments sans apprentissage automatique consiste à repérer les mots et expressions « positifs » et « négatifs ». Ensuite, pour un nouveau texte, on calcule la valeur totale des mots positifs, négatifs et neutres afin de déterminer le sentiment global.

Cette approche est facile à tromper, comme vous l’avez peut-être constaté dans l’exercice Marvin : la phrase `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` exprime un sentiment sarcastique et négatif, mais l’algorithme simple détecte « génial », « merveilleux » et « content » comme positifs, et « gaspillage », « perdu » et « sombre » comme négatifs. Le sentiment global est influencé par ces mots contradictoires.

✅ Arrêtez-vous un instant et réfléchissez à la manière dont nous exprimons le sarcasme lorsque nous parlons. Les intonations jouent un rôle important. Essayez de dire la phrase « Eh bien, ce film était génial » de différentes façons pour découvrir comment votre voix transmet le sens.

### Approches d’apprentissage automatique

L’approche d’apprentissage automatique consisterait à rassembler manuellement des textes positifs et négatifs : des tweets, des critiques de films ou tout autre texte pour lequel une personne a attribué une note *et* exprimé une opinion par écrit. Des techniques de TAL peuvent ensuite être appliquées aux opinions et aux notes afin de faire ressortir des motifs (par exemple, les critiques positives de films contiennent plus souvent l’expression « digne d’un Oscar » que les critiques négatives, ou les critiques positives de restaurants emploient bien plus souvent « gastronomique » que « dégoûtant »).

> ⚖️ **Exemple** : Si vous travailliez dans le bureau d’un politicien et qu’une nouvelle loi était en cours de débat, les électeurs pourraient écrire au bureau pour soutenir ou contester cette loi. Imaginons que vous soyez chargé de lire les courriels et de les répartir en deux piles : *pour* et *contre*. S’il y avait beaucoup de courriels, vous pourriez être débordé à l’idée de tous les lire. Ce ne serait pas formidable si un bot pouvait tous les lire à votre place, les comprendre et vous indiquer dans quelle pile classer chaque courriel ?
>
> Une façon d’y parvenir consiste à utiliser l’apprentissage automatique. Vous entraîneriez le modèle avec une partie des courriels *contre* et une partie des courriels *pour*. Le modèle aurait tendance à associer des expressions et des mots au camp du contre et à celui du pour, *mais il ne comprendrait aucun contenu* ; il saurait seulement que certains mots et motifs sont plus susceptibles d’apparaître dans un courriel *contre* ou *pour*. Vous pourriez le tester avec des courriels que vous n’avez pas utilisés pour entraîner le modèle et voir s’il arrivait à la même conclusion que vous. Ensuite, une fois que vous seriez satisfait de la précision du modèle, vous pourriez traiter les courriels suivants sans avoir à les lire un par un.

✅ Ce processus vous rappelle-t-il des processus utilisés dans les leçons précédentes ?

## Exercice - phrases exprimant des sentiments

Le sentiment est mesuré par une *polarité* comprise entre -1 et 1 : -1 correspond au sentiment le plus négatif et 1 au plus positif. Le sentiment est également mesuré à l’aide d’un score compris entre 0 et 1 pour l’objectivité (0) et la subjectivité (1).

Reprenez le roman *Orgueil et Préjugés* de Jane Austen. Le texte est disponible ici, sur [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). L’exemple ci-dessous présente un court programme qui analyse le sentiment des première et dernière phrases du livre, puis affiche sa polarité et son score de subjectivité/objectivité.

Vous devriez utiliser la bibliothèque `TextBlob` (décrite ci-dessus) pour déterminer `sentiment` (vous n’avez pas à écrire votre propre calculateur de sentiment) dans l’exercice suivant.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Vous obtenez le résultat suivant :

```output
It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want # of a wife. has a sentiment of Sentiment(polarity=0.20952380952380953, subjectivity=0.27142857142857146)

Darcy, as well as Elizabeth, really loved them; and they were
     both ever sensible of the warmest gratitude towards the persons
      who, by bringing her into Derbyshire, had been the means of
      uniting them. has a sentiment of Sentiment(polarity=0.7, subjectivity=0.8)
```

## Défi - vérifier la polarité des sentiments

Votre tâche consiste à déterminer, à l’aide de la polarité des sentiments, si *Orgueil et Préjugés* contient plus de phrases absolument positives que de phrases absolument négatives. Pour cet exercice, vous pouvez supposer qu’un score de polarité de 1 ou de -1 correspond respectivement à un sentiment absolument positif ou négatif.

**Étapes :**

1. Téléchargez une [copie d’Orgueil et Préjugés](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) depuis Project Gutenberg sous forme de fichier .txt. Supprimez les métadonnées au début et à la fin du fichier, afin de ne conserver que le texte original
2. Ouvrez le fichier dans Python et extrayez son contenu sous forme de chaîne
3. Créez un TextBlob à partir de la chaîne contenant le livre
4. Analysez chaque phrase du livre dans une boucle
   1. Si la polarité est de 1 ou de -1, stockez la phrase dans un tableau ou une liste de messages positifs ou négatifs
5. À la fin, affichez toutes les phrases positives et négatives (séparément), ainsi que le nombre de chacune.

Voici un exemple de [solution](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Vérification des connaissances

1. Le sentiment est déterminé à partir des mots utilisés dans la phrase, mais le code *comprend-il* ces mots ?
2. Pensez-vous que la polarité des sentiments est précise ? Autrement dit, êtes-vous *d’accord* avec les scores ?
   1. En particulier, êtes-vous d’accord ou non avec la polarité absolument **positive** des phrases suivantes ?
      * « Quel excellent père vous avez, les filles ! » dit-elle lorsque la porte fut fermée.
      * « Vous avez terminé votre examen de M. Darcy, je présume, dit Mlle Bingley ; et dites-moi, quel en est le résultat ? » « J’en suis parfaitement convaincue : M. Darcy n’a aucun défaut.
      * Comme ce genre de choses arrive merveilleusement !
      * J’ai une aversion profonde pour ce genre de choses.
      * Charlotte est une excellente intendante, je dois dire.
      * « C’est vraiment délicieux !
      * Je suis si heureuse !
      * Votre idée des poneys est délicieuse.
   2. Les trois phrases suivantes ont obtenu un score de sentiment absolument positif, mais, à y regarder de plus près, elles ne sont pas positives. Pourquoi l’analyse des sentiments les a-t-elle considérées comme positives ?
      * Je serai heureuse quand son séjour à Netherfield sera terminé ! » « J’aimerais pouvoir vous dire quelque chose pour vous réconforter, répondit Elizabeth ; mais cela m’est totalement impossible.
      * Si seulement je pouvais vous voir heureux !
      * Notre détresse, ma chère Lizzy, est très grande.
   3. Êtes-vous d’accord ou non avec la polarité absolument **négative** des phrases suivantes ?
      - Tout le monde est dégoûté par son orgueil.
      - « J’aimerais savoir comment il se comporte avec les étrangers. » « Vous l’apprendrez alors, mais préparez-vous à quelque chose de vraiment terrible.
      - La pause fut terrible pour Elizabeth.
      - Ce serait terrible !

✅ Tout admirateur de Jane Austen comprendra qu’elle utilise souvent ses livres pour critiquer les aspects les plus ridicules de la société anglaise de la Régence. Elizabeth Bennett, le personnage principal d’*Orgueil et Préjugés*, est une fine observatrice de la société (tout comme l’autrice), et son langage est souvent lourd de nuances. Même M. Darcy (l’amoureux de l’histoire) remarque l’usage espiègle et taquin du langage d’Elizabeth : « J’ai eu le plaisir de vous connaître assez longtemps pour savoir que vous prenez grand plaisir à professer parfois des opinions qui, en réalité, ne sont pas les vôtres. »

---

## 🚀Défi

Pouvez-vous améliorer encore Marvin en extrayant d’autres caractéristiques des messages saisis par l’utilisateur ?

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Révision et étude autonome

Il existe de nombreuses façons d’extraire le sentiment d’un texte. Pensez aux applications professionnelles susceptibles d’utiliser cette technique. Réfléchissez à la façon dont elle peut mal tourner. Pour en savoir plus sur des systèmes sophistiqués, adaptés aux entreprises, qui analysent le sentiment, consultez [Analyse de texte Azure](https://docs.microsoft.com/azure/cognitive-services/Text-Analytics/how-tos/text-analytics-how-to-sentiment-analysis?tabs=version-3-1?WT.mc_id=academic-77952-leestott). Testez quelques-unes des phrases d’Orgueil et Préjugés ci-dessus et voyez si le système peut détecter les nuances.

## Exercice 

[Licence poétique](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->