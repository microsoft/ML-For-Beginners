# Traduction et analyse des sentiments avec le ML

Dans les leçons précédentes, vous avez appris à créer un bot de base à l’aide de `TextBlob`, une bibliothèque qui intègre le ML en coulisses pour effectuer des tâches élémentaires de TAL, comme l’extraction de groupes nominaux. Un autre défi important en linguistique computationnelle est la précision de la _traduction_ d’une phrase d’une langue parlée ou écrite vers une autre.

## [Quiz préalable au cours](https://ff-quizzes.netlify.app/en/ml/quiz/35)

La traduction est un problème très difficile, auquel s’ajoute le fait qu’il existe des milliers de langues, chacune pouvant avoir des règles grammaticales très différentes. Une approche consiste à convertir les règles de grammaire formelle d’une langue, comme l’anglais, en une structure indépendante de la langue, puis à traduire en convertissant cette structure vers une autre langue. Cette approche implique les étapes suivantes :

1. **Identification**. Identifier ou étiqueter les mots de la langue source comme des noms, des verbes, etc.
2. **Créer la traduction**. Produire une traduction directe de chaque mot dans le format de la langue cible.

### Exemple de phrase, de l’anglais à l’irlandais

En « anglais », la phrase _Je me sens heureux_ comporte trois mots dans l’ordre suivant :

- **sujet** (Je)
- **verbe** (me sens)
- **adjectif** (heureux)

Cependant, en « irlandais », la même phrase a une structure grammaticale très différente : les émotions comme "*heureux*" ou "*triste*" s’expriment en disant qu’elles sont *sur* vous.

L’expression anglaise `I feel happy` se dit en irlandais `Tá athas orm`. Une *littérale* traduction serait `Happy is upon me`.

Un locuteur irlandais traduisant en anglais dirait `I feel happy`, et non `Happy is upon me`, car il comprend le sens de la phrase, même si les mots et la structure de la phrase sont différents.

L’ordre formel de la phrase en irlandais est le suivant :

- **verbe** (Tá, c’est-à-dire « est »)
- **adjectif** (áthas, c’est-à-dire « heureux »)
- **sujet** (orm, c’est-à-dire « sur moi »)

## Traduction

Un programme de traduction naïf pourrait ne traduire que les mots, sans tenir compte de la structure de la phrase.

✅ Si vous avez appris une deuxième (langue, ou une troisième, voire davantage,) à l’âge adulte, vous avez peut-être commencé par réfléchir dans votre langue maternelle, traduire mentalement un concept mot à mot dans la deuxième langue, puis prononcer votre traduction. C’est ce que font les programmes informatiques de traduction naïfs. Il est important de dépasser cette étape pour parvenir à parler couramment!

Une traduction naïve donne de mauvaises (et parfois hilarantes) erreurs de traduction : `I feel happy` se traduit littéralement par `Mise bhraitheann athas` en irlandais. Cela signifie (littéralement) `me feel happy` et ne constitue pas une phrase irlandaise correcte. Bien que l’anglais et l’irlandais soient parlés sur deux îles voisines, ce sont des langues très différentes, avec des structures grammaticales différentes.

> Vous pouvez regarder des vidéos sur les traditions linguistiques irlandaises, comme [celle-ci](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Approches d’apprentissage automatique

Jusqu’à présent, vous avez découvert l’approche du traitement du langage naturel fondée sur les règles formelles. Une autre approche consiste à ignorer le sens des mots et à _utiliser plutôt l’apprentissage automatique pour détecter des tendances_. Cela peut fonctionner pour la traduction si vous disposez de nombreux textes (un *corpus*) ou des textes (*des corpus*) dans les langues source et cible.

Par exemple, considérons le cas de *Orgueil et Préjugés*, un roman anglais célèbre écrit par Jane Austen en 1813. Si vous consultez le livre en anglais et une traduction humaine du livre en *français*, vous pourriez repérer des expressions dans l’un qui sont traduites de manière _idiomatique_ dans l’autre. Vous le ferez dans un instant.

Par exemple, lorsqu’une expression anglaise comme `I have no money` est traduite littéralement en français, elle peut devenir `Je n'ai pas de monnaie`. « Monnaie » est un faux ami français délicat, car « money » et « monnaie » ne sont pas synonymes. Une meilleure traduction, qu’un humain pourrait proposer, serait `Je n'ai pas d'argent`, car elle exprime mieux l’idée que vous n’avez pas d’argent (plutôt que de la « petite monnaie », qui est le sens de « monnaie »).

![monnaie](../../../../translated_images/fr/monnaie.606c5fa8369d5c3b.webp)

> Image de [Jen Looper](https://twitter.com/jenlooper)

Si un modèle de ML dispose d’un nombre suffisant de traductions humaines pour être entraîné, il peut améliorer la précision des traductions en repérant des tendances courantes dans des textes précédemment traduits par des locuteurs experts des deux langues.

### Exercice - traduction

`TextBlob.translate()` a été supprimé dans TextBlob 0.18.0. Utilisez `GoogleTranslator` de la bibliothèque `deep-translator` pour traduire des phrases à la place. Gardez `TextBlob` pour l’exercice d’analyse des sentiments ci-dessous.

Installez les bibliothèques dans votre environnement Python actif :

```bash
python -m pip install deep-translator textblob
```

Essayez la célèbre première phrase d’ **Orgueil et Préjugés**:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Traduction peut produire une traduction comme : « C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!». Le résultat exact peut changer à mesure que le service est mis à jour.

On peut soutenir que cette traduction automatique est en fait bien plus exacte que la traduction française du livre réalisée en 1932 par V. Leconte et Ch. Pressoir :

« C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles. »

Dans ce cas, la traduction assistée par le ML fait mieux que le traducteur humain, qui prête inutilement des mots à l’auteur original au nom de la « clarté ».

> Que se passe-t-il ici ? En coulisses, `GoogleTranslator` utilise Google Traduction, une IA sophistiquée capable d’analyser des millions d’expressions pour prédire les meilleures formulations pour la tâche à accomplir. Cet exemple nécessite une connexion Internet, mais aucune clé d’API. Le texte est envoyé à un service externe ; n’utilisez donc pas de texte sensible ou privé. La disponibilité du service et les limites de débit peuvent affecter l’exercice.

✅ Essayez d’autres phrases. Qu’est-ce qui donne le meilleur résultat : le ML ou la traduction humaine ? Dans quels cas ?

## Analyse des sentiments

L’analyse des sentiments est un autre domaine dans lequel l’apprentissage automatique peut être très efficace. Une approche sans ML consiste à repérer les mots et expressions « positifs » et « négatifs ». Ensuite, à partir d’un nouveau texte, on calcule la valeur totale des mots positifs, négatifs et neutres pour déterminer le sentiment général. 

Cette approche est facile à tromper, comme vous l’avez peut-être constaté dans l’exercice Marvin : la phrase `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` exprime un sentiment sarcastique et négatif, mais l’algorithme simple détecte « formidable », « merveilleux » et « content » comme des mots positifs, et « gaspillage », « perdu » et « sombre » comme des mots négatifs. Ces mots contradictoires influencent le sentiment général.

✅ Arrêtez-vous un instant et réfléchissez à la façon dont nous exprimons le sarcasme. L’intonation joue un rôle important. Essayez de dire la phrase « Eh bien, ce film était génial » de différentes manières pour découvrir comment votre voix transmet le sens.

### Approches de ML

L’approche de ML consisterait à recueillir manuellement des textes négatifs et positifs — des tweets, des critiques de films ou tout autre contenu pour lequel un humain a attribué une note *et* rédigé un avis. Des techniques de TAL peuvent ensuite être appliquées aux avis et aux notes afin de faire ressortir des tendances (par exemple, les critiques positives de films contiennent plus souvent l’expression « digne d’un Oscar » que les critiques négatives, ou les critiques positives de restaurants emploient bien plus souvent le mot « gastronomique » que le mot « dégoûtant »).

> ⚖️ **Exemple**: Si vous travailliez dans le bureau d’un homme politique et qu’une nouvelle loi était en cours de débat, les électeurs pourraient écrire au bureau pour soutenir cette loi ou s’y opposer. Supposons que vous soyez chargé de lire les courriels et de les répartir en deux piles, *en faveur* et *contre*. S’il y avait beaucoup de courriels, vous pourriez être submergé en essayant de tous les lire. Ne serait-il pas pratique qu’un bot les lise tous à votre place, les comprenne et vous indique dans quelle pile ranger chaque courriel ? 
> 
> Pour y parvenir, une solution consiste à utiliser l’apprentissage automatique. Vous entraîneriez le modèle avec une partie des courriels *contre* et une partie des courriels *en faveur* . Le modèle aurait tendance à associer certaines expressions et certains mots au camp opposé et d’autres au camp favorable, *mais il ne comprendrait pas le contenu*, il saurait seulement que certains mots et certaines tournures apparaissent plus souvent dans un courriel *contre* ou *en faveur* . Vous pourriez le tester avec des courriels qui n’ont pas servi à entraîner le modèle et vérifier s’il tire la même conclusion que vous. Ensuite, lorsque vous seriez satisfait de la précision du modèle, vous pourriez traiter les futurs courriels sans avoir à les lire un par un.

✅ Ce processus vous rappelle-t-il des processus utilisés dans les leçons précédentes ?

## Exercice - phrases à analyser

Le sentiment est mesuré sur une échelle de *polarité* de -1 à 1, où -1 correspond au sentiment le plus négatif et 1 au sentiment le plus positif. Le sentiment est également mesuré à l’aide d’un score d’objectivité compris entre 0 et 1 (0) et d’un score de subjectivité. (1).

Revenez à *Orgueil et Préjugés*. de Jane Austen. Le texte est disponible ici, sur le site de [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). L’exemple ci-dessous présente un court programme qui analyse le sentiment des premières et dernières phrases du livre et affiche leur polarité et leur subjectivité/ainsi que leur score d’objectivité.

Vous devez utiliser la `TextBlob` bibliothèque (décrite ci-dessus) pour déterminer le sentiment `sentiment` (vous n’avez pas besoin d’écrire votre propre calculateur de sentiment) pour l’exercice suivant.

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

Votre tâche consiste à déterminer, à l’aide de la polarité des sentiments, si *Orgueil et Préjugés* contient davantage de phrases absolument positives que de phrases absolument négatives. Pour cet exercice, vous pouvez supposer qu’un score de polarité de 1 ou de -1 correspond respectivement à un sentiment absolument positif ou négatif.

**Étapes:**

1. Téléchargez une [copie d’Orgueil et Préjugés](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) depuis Project Gutenberg au format .txt. Supprimez les métadonnées au début et à la fin du fichier, en ne conservant que le texte original
2. Ouvrez le fichier dans Python et extrayez son contenu sous forme de chaîne de caractères
3. Créez un TextBlob à partir de la chaîne de caractères du livre
4. Analysez chaque phrase du livre à l’aide d’une boucle
   1. Si la polarité vaut 1 ou -1, stockez la phrase dans un tableau ou une liste de messages positifs ou négatifs
5. À la fin, affichez toutes les phrases positives et toutes les phrases négatives (séparément) ainsi que leur nombre respectif.

Voici un exemple de [solution](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Vérification des connaissances

1. Le sentiment est déterminé à partir des mots employés dans la phrase, mais le code *comprend-il* les mots ?
2. Pensez-vous que la polarité des sentiments est exacte ? Autrement dit, êtes-vous *d’accord* avec les scores ?
   1. En particulier, êtes-vous d’accord avec la polarité absolument **positive** des phrases suivantes, ou pas ?
      * « Quel excellent père vous avez, mes filles!», dit-elle lorsque la porte fut fermée.
      * « Vous avez terminé votre examen de M. Darcy, je présume », dit Miss Bingley ; « et, dites-moi, quel en est le résultat ? » « Je suis parfaitement convaincue par celui-ci que M. Darcy n’a aucun défaut.
      * Comme ces choses-là arrivent merveilleusement!
      * Je déteste au plus haut point ce genre de choses.
      * Charlotte est une excellente gestionnaire, je dois dire.
      * « C’est vraiment délicieux!
      * Je suis tellement heureuse!
      * Votre idée à propos des poneys est délicieuse.
   2. Les trois phrases suivantes ont reçu un score de sentiment absolument positif, mais, à y regarder de près, elles ne sont pas positives. Pourquoi l’analyse des sentiments les a-t-elle considérées comme positives ?
      * Je serai heureuse quand son séjour à Netherfield sera terminé!» « J’aimerais pouvoir vous dire quelque chose pour vous réconforter », répondit Elizabeth ; « mais cela ne dépend absolument pas de moi.
      * Si seulement je pouvais vous voir aussi heureuse!
      * Notre chagrin, ma chère Lizzy, est très grand.
   3. Êtes-vous d’accord avec la polarité absolument **négative** des phrases suivantes, ou pas ?
      - Tout le monde est dégoûté par son orgueil.
      - « J’aimerais savoir comment il se comporte avec les étrangers. » « Vous le saurez bientôt, mais préparez-vous à quelque chose de très terrible. »
      - Cette pause était terrible pour les sentiments d’Elizabeth.
      - Ce serait terrible!

✅ Tout amateur de Jane Austen sait qu’elle se sert souvent de ses livres pour critiquer les aspects les plus ridicules de la société anglaise de la Régence. Elizabeth Bennett, le personnage principal d’ *Orgueil et Préjugés*, est une observatrice attentive de la société, (tout comme l’autrice,) et son langage est souvent très nuancé. Même M. Darcy, (l’intérêt amoureux de l’histoire,) remarque l’emploi enjoué et taquin du langage par Elizabeth : « J’ai eu le plaisir de vous connaître assez longtemps pour savoir que vous prenez un grand plaisir à professer parfois des opinions qui, en réalité, ne sont pas les vôtres. »

---

## 🚀Défi

Pouvez-vous améliorer encore Marvin en extrayant d’autres caractéristiques des saisies de l’utilisateur ?

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Révision et étude personnelle

Il existe de nombreuses façons d’extraire le sentiment d’un texte&#46; Pensez aux applications commerciales qui pourraient tirer parti de cette technique&#46; Réfléchissez à la façon dont elle peut mal tourner&#46; Pour en savoir plus sur les systèmes sophistiqués, prêts à l’emploi en entreprise, qui analysent le sentiment, tels que [Azure Text Analysis](https://docs.microsoft.com/azure/cognitive-services/Text-Analytics/how-tos/text-analytics-how-to-sentiment-analysis?tabs=version-3-1?WT.mc_id=academic-77952-leestott)&#46; Testez quelques&#45;unes des phrases de &#42;Orgueil et Préjugés&#42; ci&#45;dessus et voyez si le système peut détecter les nuances&#46;

## Devoir 

[Liberté poétique](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->