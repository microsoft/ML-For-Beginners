# Traduction et analyse des sentiments avec le ML

Dans les leçons précédentes, vous avez appris à créer un bot de base à l’aide de `TextBlob`, une bibliothèque qui intègre le ML en coulisses pour effectuer des tâches de TAL de base, comme l’extraction de groupes nominaux. Un autre défi important en linguistique informatique est la précision de la _traduction_ d’une phrase d’une langue parlée ou écrite vers une autre.

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/35)

La traduction est un problème très difficile, auquel s’ajoute le fait qu’il existe des milliers de langues, chacune pouvant avoir des règles grammaticales très différentes. Une approche consiste à convertir les règles de grammaire formelle d’une langue, comme l’anglais, en une structure indépendante de la langue, puis à traduire en convertissant cette structure vers une autre langue. Cette approche implique les étapes suivantes :

1. **Identification**. Identifiez ou étiquetez les mots de la langue source : noms, verbes, etc.
2. **Créer la traduction**. Produisez une traduction directe de chaque mot au format de la langue cible.

### Exemple de phrase : de l’anglais à l’irlandais

En « anglais », la phrase _Je me sens heureux_ comporte trois mots, dans l’ordre suivant :

- **sujet** (Je)
- **verbe** (sens)
- **adjectif** (heureux)

Cependant, en « irlandais », la même phrase a une structure grammaticale très différente : les émotions comme "*heureux*" ou "*triste*" s’expriment comme quelque chose qui est *sur* vous.

L’expression anglaise `I feel happy` se dit en irlandais `Tá athas orm`. Une *traduction littérale* serait `Happy is upon me`.

Un locuteur irlandais qui traduirait en anglais dirait `I feel happy`, et non `Happy is upon me`, car il comprend le sens de la phrase, même si les mots et la structure de la phrase sont différents.

L’ordre formel de la phrase en irlandais est le suivant :

- **verbe** (Tá, ou « est »)
- **adjectif** (áthas, ou « heureux »)
- **sujet** (orm, ou « sur moi »)

## Traduction

Un programme de traduction naïf pourrait se contenter de traduire les mots en ignorant la structure de la phrase.

✅ Si vous avez appris une deuxième (ou une troisième langue, voire davantage,) à l’âge adulte, vous avez peut-être commencé par penser dans votre langue maternelle, en traduisant mentalement chaque concept mot à mot vers la deuxième langue, puis en prononçant votre traduction. C’est ce que font les programmes informatiques de traduction naïfs. Pour parler couramment, il est important de dépasser cette étape!

Une traduction naïve donne lieu à de mauvaises (et parfois hilarantes) traductions erronées : `I feel happy` se traduit littéralement par `Mise bhraitheann athas` en irlandais. Cela signifie (littéralement) `me feel happy` et ne constitue pas une phrase correcte en irlandais. Bien que l’anglais et l’irlandais soient parlés sur deux îles voisines, ces langues sont très différentes et ont des structures grammaticales distinctes.

> Vous pouvez regarder des vidéos sur les traditions linguistiques irlandaises, comme [celle-ci](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Approches d’apprentissage automatique

Jusqu’à présent, vous avez découvert l’approche du traitement automatique du langage naturel fondée sur des règles formelles. Une autre approche consiste à ignorer le sens des mots et à _utiliser plutôt l’apprentissage automatique pour détecter des régularités_. Cela peut fonctionner pour la traduction si vous disposez de beaucoup de textes (un *corpus*) ou de textes (*corpus*) dans les langues source et cible.

Par exemple, considérons le cas de *Orgueil et Préjugés*, un célèbre roman anglais écrit par Jane Austen en 1813. Si vous consultez le livre en anglais et une traduction humaine du livre en *français*, vous pourriez repérer des expressions qui sont _traduites idiomatiquement_ dans l’autre langue. Vous allez le faire dans un instant.

Par exemple, lorsqu’une expression anglaise comme `I have no money` est traduite littéralement en français, elle peut devenir `Je n'ai pas de monnaie`. « Monnaie » est un faux ami délicat du français, car « money » et « monnaie » ne sont pas synonymes. Une personne pourrait proposer une meilleure traduction, par exemple `Je n'ai pas d'argent`, car elle exprime mieux l’idée que vous n’avez pas d’argent (plutôt que de la « monnaie », au sens de pièces de petite valeur).

![monnaie](../../../../translated_images/fr/monnaie.606c5fa8369d5c3b.webp)

> Image de [Jen Looper](https://twitter.com/jenlooper)

Si un modèle de ML dispose d’assez de traductions humaines pour être entraîné, il peut améliorer la précision des traductions en identifiant des régularités courantes dans des textes déjà traduits par des locuteurs experts des deux langues.

### Exercice facultatif : traduction automatique

`TextBlob.translate()` a été supprimé dans TextBlob 0.18.0. Les exercices d’analyse de sentiments locaux ci-dessous utilisent `TextBlob` et ne nécessitent pas de service de traduction. Si vous souhaitez explorer la traduction automatique, vous pouvez éventuellement utiliser `GoogleTranslator` de la bibliothèque `deep-translator` .

La traduction en direct est facultative. Si vous avez accès à Internet et que Google Traduction est disponible, installez les bibliothèques dans votre environnement Python actif :

```bash
python -m pip install deep-translator textblob
```

Essayez la célèbre première phrase d’ **Orgueil et Préjugés**. L’exécution de cet exemple envoie la phrase au service de traduction externe de Google. Utilisez donc uniquement ce texte publié de Jane Austen, jamais de texte personnel, privé ou sensible :

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Traduction peut produire une traduction comme celle-ci : « C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!». Il s’agit d’un exemple illustratif, et non du résultat de votre exécution actuelle ; le résultat exact peut changer à mesure que le service est mis à jour.

Comparez-la à la traduction française de 1932 du livre par V. Leconte et Ch. Pressoir :

« C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles. »

La version de 1932 contient des détails qui ne figurent pas dans la phrase originale. À l’aide de ces exemples, réfléchissez à la manière dont les choix de traduction peuvent influer sur le sens et le contexte ; une traduction automatique n’est pas toujours meilleure qu’une traduction humaine, ni l’inverse.

> Que se passe-t-il ici ? En coulisses, `GoogleTranslator` utilise Google Traduction, une IA sophistiquée capable d’analyser des millions d’expressions pour prédire les formulations les mieux adaptées à la tâche. Cet exemple nécessite une connexion Internet, mais pas de clé API. Le texte est envoyé à un service externe : n’utilisez donc pas de texte sensible ou privé. La disponibilité du service et les limites de débit peuvent influer sur l’exercice.

Si vous ne pouvez pas accéder à Google Traduction, ou si le service est indisponible ou soumis à une limite de débit, ignorez l’exemple en direct et utilisez les deux exemples ci-dessus. Vous n’avez pas besoin de connaître le français ni d’installer une bibliothèque : la phrase anglaise indique qu’on s’attend à ce qu’un homme riche et célibataire veuille une épouse. Le passage de 1932 décrit ensuite des voisins qui le considèrent comme un éventuel mari pour leurs filles. Ce contexte vous aide à discuter du sens, mais la longueur à elle seule ne renseigne ni sur la précision ni sur le ton. Réfléchissez ensuite aux questions suivantes :

- Quelles idées de la phrase anglaise apparaissent dans chaque exemple ? Quelle idée supplémentaire figure dans le passage de 1932 ?
- Quelle incidence ce contexte supplémentaire a-t-il sur le sens et la précision ?
- Que pouvez-vous observer concernant la longueur et la formulation ? Pour quels jugements sur le sens exact ou le ton faudrait-il connaître le français ?
- L’ajout de détails améliore-t-il automatiquement une traduction ? Pourquoi ?

✅ Si la traduction en direct est disponible, essayez d’autres phrases. Comparez les résultats aux exemples fournis et discutez des situations dans lesquelles différents choix de traduction pourraient être utiles.

## Analyse des sentiments

L’analyse des sentiments est un autre domaine où l’apprentissage automatique peut être très efficace. Une approche non fondée sur le ML consiste à repérer les mots et expressions « positifs » et « négatifs ». Ensuite, pour un nouveau texte, on calcule la valeur totale des mots positifs, négatifs et neutres afin de déterminer le sentiment général. 

Cette approche se laisse facilement tromper, comme vous l’avez peut-être constaté dans l’exercice sur Marvin : la phrase `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` exprime un sentiment sarcastique et négatif, mais l’algorithme simple considère « formidable », « merveilleux » et « content » comme positifs, et « gaspillage », « perdu » et « sombre » comme négatifs. Ces mots contradictoires influencent le sentiment global.

✅ Arrêtez-vous un instant et réfléchissez à la manière dont nous exprimons le sarcasme à l’oral. L’intonation joue un rôle important. Essayez de dire « Eh bien, ce film était génial » de différentes façons pour découvrir comment votre voix transmet le sens.

### Approches de ML

L’approche de ML consisterait à recueillir manuellement des textes négatifs et positifs : des tweets, des critiques de films ou tout autre texte auquel une personne a attribué une note *et* une opinion écrite. Des techniques de TAL peuvent ensuite être appliquées aux opinions et aux notes afin de faire ressortir des régularités (par exemple, les critiques de films positives contiennent plus souvent l’expression « digne d’un Oscar » que les critiques négatives, ou les critiques positives de restaurants emploient beaucoup plus souvent « gastronomique » que « dégoûtant »).

> ⚖️ **Exemple**: Si vous travailliez dans le bureau d’un représentant politique et qu’une nouvelle loi était en cours de débat, les électeurs pourraient écrire au bureau pour soutenir cette loi ou s’y opposer. Supposons que vous deviez lire les courriels et les répartir en deux piles, *pour* et *contre*. S’il y avait beaucoup de courriels, vous pourriez être débordé en essayant de tous les lire. Ne serait-il pas pratique qu’un bot les lise tous à votre place, les comprenne et indique dans quelle pile classer chacun ? 
> 
> Pour y parvenir, une solution consiste à utiliser l’apprentissage automatique. Vous entraîneriez le modèle avec une partie des courriels *contre* et une partie des courriels *pour* . Le modèle tendrait à associer certaines expressions et certains mots aux avis contre la loi et d’autres aux avis pour la loi, *mais il ne comprendrait pas le contenu*, il saurait seulement que certains mots et certaines structures ont plus de chances d’apparaître dans un courriel *contre* ou *pour* . Vous pourriez le tester sur des courriels qui n’ont pas servi à l’entraînement et vérifier s’il aboutit à la même conclusion que vous. Ensuite, une fois satisfait de la précision du modèle, vous pourriez traiter les futurs courriels sans avoir à les lire un par un.

✅ Ce processus vous rappelle-t-il des processus utilisés dans les leçons précédentes ?

## Exercice : phrases et sentiments

Le sentiment est mesuré à l’aide d’une *polarité* comprise entre -1 et 1 : -1 correspond au sentiment le plus négatif et 1 au plus positif. Le sentiment est également mesuré par un score d’objectivité compris entre 0 et 1 (0) et de subjectivité (1).

Relisez le roman de Jane Austen, *Orgueil et Préjugés*. Le texte est disponible ici, sur le site de [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). L’exemple ci-dessous présente un court programme qui analyse le sentiment des premières et dernières phrases du livre et affiche leur polarité et leur subjectivité/ainsi que leur score d’objectivité.

Cet exercice s’exécute localement avec TextBlob, inclus dans les [dépendances du cours](../../../../requirements.txt). Si vous faites uniquement cet exercice, installez-le avec `python -m pip install textblob` dans votre environnement actif. Vous n’avez pas besoin de télécharger le livre ni `deep-translator` d’évaluer ces deux phrases.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Lisez les valeurs `polarity` et `subjectivity` affichées à côté de chaque phrase. Quelle phrase TextBlob évalue-t-il comme étant la plus positive ? Comparez son choix à votre interprétation des mots *bonne fortune* et *la plus chaleureuse gratitude*.

## Défi : vérifier la polarité des sentiments

Votre tâche consiste à déterminer, à l’aide de la polarité des sentiments, si *Orgueil et Préjugés* contient plus de phrases absolument positives qu’absolument négatives. Pour cet exercice, vous pouvez considérer qu’un score de polarité de 1 ou de -1 est absolument positif ou négatif, respectivement.

**Étapes:**

1. Choisissez **Texte brut UTF-8** sur la [page du livre sur Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Enregistrez-le sous le nom `pride.txt` à côté du notebook que vous allez exécuter. Supprimez les métadonnées au début et à la fin pour ne conserver que le texte du livre. Pour cet exercice portant sur le livre entier, TextBlob a également besoin du tokenizer de phrases en anglais de NLTK : exécutez `python -m nltk.downloader punkt_tab` une fois dans votre environnement actif.
2. Ouvrez le fichier dans Python et extrayez son contenu sous forme de chaîne
3. Créez un TextBlob à partir de la chaîne contenant le livre
4. Analysez chaque phrase du livre à l’aide d’une boucle
   1. Si la polarité vaut 1 ou -1, stockez la phrase dans un tableau ou une liste de messages positifs ou négatifs
5. À la fin, affichez toutes les phrases positives et négatives (séparément) ainsi que leur nombre.

Voici un exemple de [solution](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Vérification des connaissances

1. Le sentiment est déterminé à partir des mots employés dans la phrase, mais le code *comprend-il* les mots ?
2. Pensez-vous que la polarité des sentiments est exacte ? Autrement dit, êtes-vous *d’accord* avec les scores ?
   1. En particulier, êtes-vous d’accord avec la polarité absolument **positive** des phrases suivantes ?
      * « Quel père excellent vous avez, les filles!», dit-elle lorsque la porte fut fermée.
      * « Votre examen de M. Darcy est terminé, je présume », dit Miss Bingley ; « et, je vous prie, quel en est le résultat ? » « Je suis parfaitement convaincue que M. Darcy n'a aucun défaut.
      * Comme ce genre de choses arrive merveilleusement!
      * J’ai la plus grande aversion au monde pour ce genre de chose.
      * Charlotte est, je le sais, une excellente gestionnaire.
      * « C’est vraiment délicieux »!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Les 3 phrases suivantes ont obtenu un score de sentiment absolument positif, mais après une lecture attentive, elles ne sont pas positives. Pourquoi l’analyse des sentiments les a-t-elle considérées comme positives ?
      * Je serai tellement heureuse quand son séjour à Netherfield sera terminé!» « J’aimerais pouvoir dire quoi que ce soit pour vous réconforter, répondit Elizabeth ; mais cela ne dépend absolument pas de moi.
      * Si seulement je pouvais vous voir aussi heureuse!
      * Notre détresse, ma chère Lizzy, est très grande.
   3. Êtes-vous d’accord ou non avec la polarité absolument **négative** des phrases suivantes ?
      - Tout le monde est dégoûté par son orgueil.
      - « J’aimerais savoir comment il se comporte avec des inconnus. » « Vous allez l’apprendre, mais préparez-vous à quelque chose de vraiment terrible. »
      - La pause fut terrible pour Elizabeth.
      - Ce serait terrible!

✅ Tout amateur de Jane Austen sait qu’elle utilise souvent ses livres pour critiquer les aspects les plus ridicules de la société anglaise de la Régence. Elizabeth Bennett, le personnage principal de *Orgueil et Préjugés*, est une fine observatrice de la société (comme l’autrice) et son langage est souvent très nuancé. Même M. Darcy (l’intérêt amoureux de l’histoire) remarque l’emploi enjoué et taquin du langage par Elizabeth : « Je vous connais depuis assez longtemps pour savoir que vous prenez grand plaisir à exprimer parfois des opinions qui, en réalité, ne sont pas les vôtres. »

---

## 🚀Défi

Pouvez-vous rendre Marvin encore meilleur en extrayant d’autres caractéristiques des entrées utilisateur ?

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Révision et travail personnel

Il existe de nombreuses façons d’estimer le sentiment d’un texte. Pensez aux applications commerciales qui pourraient utiliser cette technique et à la manière dont elles pourraient échouer. Revenez aux exemples d’ *Orgueil et Préjugés* ci-dessus : quel contexte ou quelles nuances un score fondé sur les mots ne prend-il pas en compte ?

## Devoir 

[Licence poétique](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->