# Post-scriptum : l’apprentissage automatique dans le monde réel


![Résumé de l’apprentissage automatique dans le monde réel sous forme de sketchnote](../../../../translated_images/fr/ml-realworld.26ee274671615577.webp)
> Sketchnote de [Tomomi Imura](https://www.twitter.com/girlie_mac)

Dans ce programme, vous avez appris de nombreuses façons de préparer des données pour l’entraînement et de créer des modèles d’apprentissage automatique. Vous avez construit une série de modèles classiques de régression, de regroupement, de classification, de traitement du langage naturel et de séries temporelles. Félicitations! Vous vous demandez peut-être maintenant à quoi tout cela peut bien servir… Quelles sont les applications concrètes de ces modèles ?

L’IA, qui s’appuie généralement sur l’apprentissage profond, suscite beaucoup d’intérêt dans l’industrie, mais les modèles classiques d’apprentissage automatique ont encore des applications précieuses. Vous en utilisez peut-être même certaines aujourd’hui! Dans cette leçon, vous découvrirez comment huit secteurs et domaines d’expertise différents utilisent ces types de modèles pour rendre leurs applications plus performantes, fiables, intelligentes et utiles aux utilisateurs.

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finance

Le secteur financier offre de nombreuses possibilités d’application de l’apprentissage automatique. De nombreux problèmes dans ce domaine se prêtent à la modélisation et à la résolution par l’apprentissage automatique.

### Détection de la fraude à la carte bancaire

Nous avons découvert [le regroupement k-means](../../5-Clustering/2-K-Means/README.md) plus tôt dans le cours, mais comment peut-il être utilisé pour résoudre les problèmes liés à la fraude à la carte bancaire ?

Le regroupement k-means s’avère utile dans une technique de détection de la fraude à la carte bancaire appelée **détection des valeurs aberrantes**. Les valeurs aberrantes, ou les écarts observés dans un ensemble de données, peuvent nous indiquer si une carte bancaire est utilisée normalement ou si quelque chose d’inhabituel se passe. Comme le montre l’article ci-dessous, vous pouvez trier les données de cartes bancaires à l’aide d’un algorithme de regroupement k-means et attribuer chaque transaction à un groupe selon son degré d’anomalie. Vous pouvez ensuite évaluer les groupes les plus risqués afin de distinguer les transactions frauduleuses des transactions légitimes.
[Référence](https://ijariie.com/manuscript/4783)

### Gestion de patrimoine

Dans le domaine de la gestion de patrimoine, une personne ou une entreprise gère les placements de ses clients. Son rôle consiste à préserver et à faire fructifier leur patrimoine à long terme ; il est donc essentiel de choisir des placements performants.

La régression statistique est une façon d’évaluer la performance d’un placement donné. [La régression linéaire](../../2-Regression/1-Tools/README.md) est un outil précieux pour comprendre la performance d’un fonds par rapport à un indice de référence. Nous pouvons aussi déterminer si les résultats de la régression sont statistiquement significatifs, ou dans quelle mesure ils influeraient sur les placements d’un client. Vous pourriez même approfondir votre analyse à l’aide d’une régression multiple, qui permet de prendre en compte des facteurs de risque supplémentaires. Pour voir comment cela fonctionnerait avec un fonds donné, consultez l’article ci-dessous sur l’évaluation de la performance des fonds par la régression.
[Référence](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Éducation

Le secteur de l’éducation est également un domaine très intéressant pour l’application de l’apprentissage automatique. Il existe des problèmes intéressants à résoudre, comme la détection de la triche aux examens ou dans les dissertations, ou la gestion des biais, intentionnels ou non, dans le processus de correction.

### Prédiction du comportement des étudiants

[Coursera](https://www.coursera.org/), une plateforme de cours en ligne ouverts, possède un excellent blogue technique où l’équipe aborde de nombreux choix d’ingénierie. Dans cette étude de cas, elle a tracé une droite de régression pour tenter d’examiner la corrélation entre un faible score NPS (score de recommandation net) et la rétention des étudiants ou leur abandon des cours.
[Référence](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Atténuation des biais

[Grammarly](https://grammarly.com), un assistant de rédaction qui détecte les fautes d’orthographe et de grammaire, utilise des systèmes sophistiqués de [traitement du langage naturel](../../6-NLP/README.md) dans l’ensemble de ses produits. L’entreprise a publié une étude de cas intéressante sur son blogue technique à propos de la façon dont elle a traité les biais liés au genre dans l’apprentissage automatique, un sujet abordé dans notre [leçon d’introduction à l’équité](../../1-Introduction/3-fairness/README.md).
[Référence](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Commerce de détail

Le secteur du commerce de détail peut assurément tirer parti de l’apprentissage automatique, qu’il s’agisse d’améliorer le parcours client ou d’optimiser la gestion des stocks.

### Personnalisation du parcours client

Chez Wayfair, une entreprise qui vend des articles pour la maison comme des meubles, aider les clients à trouver les produits adaptés à leurs goûts et à leurs besoins est primordial. Dans cet article, les ingénieurs de l’entreprise décrivent comment ils utilisent l’apprentissage automatique et le traitement du langage naturel pour « faire apparaître les résultats pertinents pour les clients ». Leur Query Intent Engine, notamment, a été conçu pour extraire des entités, entraîner des classificateurs, extraire des caractéristiques et des opinions et attribuer des étiquettes de sentiment aux avis des clients. C’est un exemple classique du fonctionnement du traitement du langage naturel dans le commerce en ligne.
[Référence](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Gestion des stocks

Des entreprises innovantes et agiles comme [StitchFix](https://stitchfix.com), un service qui expédie des boîtes de vêtements aux consommateurs, s’appuient largement sur l’apprentissage automatique pour les recommandations et la gestion des stocks. En fait, leurs équipes de stylistes travaillent en collaboration avec les équipes de marchandisage : « l’un de nos scientifiques des données a expérimenté un algorithme génétique et l’a appliqué aux vêtements pour prédire quel article inédit pourrait rencontrer le succès. Nous avons présenté cela à l’équipe de marchandisage, qui peut désormais s’en servir comme outil. »
[Référence](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Santé

Le secteur de la santé peut tirer parti de l’apprentissage automatique pour optimiser les tâches de recherche ainsi que les problèmes logistiques, comme les réadmissions de patients ou la prévention de la propagation des maladies.

### Gestion des essais cliniques

La toxicité des traitements au cours des essais cliniques est une préoccupation majeure pour les fabricants de médicaments. Quel niveau de toxicité est acceptable ? Dans cette étude, l’analyse de différentes méthodes d’essais cliniques a conduit à l’élaboration d’une nouvelle approche permettant de prédire les chances de réussite des essais. Plus précisément, les chercheurs ont pu utiliser une forêt aléatoire pour produire un [classificateur](../../4-Classification/README.md) capable de distinguer différents groupes de médicaments.
[Référence](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Gestion des réadmissions à l’hôpital

Les soins hospitaliers coûtent cher, surtout lorsque les patients doivent être réadmis. Cet article présente une entreprise qui utilise l’apprentissage automatique pour prédire le risque de réadmission à l’aide d’algorithmes de [regroupement](../../5-Clustering/README.md) . Ces groupes aident les analystes à « découvrir des groupes de réadmissions qui pourraient avoir une cause commune ».
[Référence](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Gestion des maladies

Pendant la pandémie de COVID-19, des chercheurs ont comparé des modèles SIR, de régression linéaire, de fonction logistique et ARIMA pour prévoir le nombre de cas.
[Référence](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Écologie et technologies vertes

La nature et l’écologie comprennent de nombreux systèmes fragiles où les interactions entre les animaux et leur environnement sont au premier plan. Il est important de pouvoir mesurer ces systèmes avec précision et d’agir de manière appropriée en cas de problème, comme un incendie de forêt ou une diminution de la population animale.

### Gestion des forêts

Vous avez découvert [l’apprentissage par renforcement](../../8-Reinforcement/README.md) dans les leçons précédentes. Il peut s’avérer très utile pour tenter de prédire les phénomènes naturels. Il peut notamment servir à suivre des problèmes écologiques comme les incendies de forêt et la propagation d’espèces envahissantes. Au Canada, un groupe de chercheurs a utilisé l’apprentissage par renforcement pour élaborer des modèles de dynamique des feux de forêt à partir d’images satellite. À l’aide d’un « processus de propagation spatiale (SSP)» novateur, ils ont représenté un feu de forêt comme « l’agent situé dans n’importe quelle cellule du paysage ». « À tout moment, le feu peut se propager vers le nord, le sud, l’est ou l’ouest à partir de sa position, ou ne pas se propager du tout. »

Cette approche inverse la configuration habituelle de l’apprentissage par renforcement, puisque la dynamique du processus décisionnel de Markov correspondant (MDP) est une fonction connue décrivant la propagation immédiate des incendies de forêt. » Pour en savoir plus sur les algorithmes classiques utilisés par ce groupe, consultez le lien ci-dessous.
[Référence](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Détection des mouvements des animaux

Même si l’apprentissage profond a révolutionné le suivi visuel des mouvements des animaux (vous pouvez créer votre propre [suivi d’ours polaires](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) ici), l’apprentissage automatique classique reste utile pour cette tâche.

Les capteurs de suivi des mouvements des animaux d’élevage et l’Internet des objets utilisent ce type de traitement visuel, mais des techniques d’apprentissage automatique plus simples sont utiles pour le prétraitement des données. Par exemple, dans cet article, les postures des moutons ont été surveillées et analysées à l’aide de divers algorithmes de classification. Vous reconnaîtrez peut-être la courbe ROC à la page 335.
[Référence](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Gestion de l’énergie
  
Dans nos leçons sur les [prévisions de séries temporelles](../../7-TimeSeries/README.md), nous avons évoqué le concept de parcmètres intelligents permettant à une ville de générer des revenus en comprenant l’offre et la demande. Cet article explique en détail comment le regroupement, la régression et les prévisions de séries temporelles ont été combinés pour prédire la consommation énergétique future en Irlande à partir des données de compteurs intelligents.
[Référence](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Assurance

Le secteur de l’assurance est un autre domaine qui utilise l’apprentissage automatique pour concevoir et optimiser des modèles financiers et actuariels viables. 

### Gestion de la volatilité

MetLife, un assureur vie, explique ouvertement la manière dont l’entreprise analyse et atténue la volatilité de ses modèles financiers. Dans cet article, vous remarquerez des visualisations de classifications binaires et ordinales. Vous découvrirez également des visualisations de prévisions.
[Référence](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (copie archivée)

## 🎨 Arts, culture et littérature

Dans le domaine des arts, par exemple dans le journalisme, de nombreux problèmes intéressants se posent. La détection des fausses nouvelles est un enjeu majeur, car il a été démontré qu’elles influencent l’opinion publique et peuvent même renverser des démocraties. Les musées peuvent également profiter de l’apprentissage automatique, qu’il s’agisse de trouver des liens entre des artefacts ou de planifier leurs ressources.

### Détection des fausses nouvelles

La détection des fausses nouvelles est devenue un jeu du chat et de la souris dans les médias d’aujourd’hui. Dans cet article, les chercheurs suggèrent de tester un système combinant plusieurs des techniques d’apprentissage automatique que nous avons étudiées, puis de déployer le meilleur modèle : « Ce système s’appuie sur le traitement du langage naturel pour extraire des caractéristiques des données ; celles-ci servent ensuite à entraîner des classificateurs d’apprentissage automatique, tels que Naive Bayes, les machines à vecteurs de support (SVM), les forêts aléatoires (RF), la descente de gradient stochastique (SGD)et la régression logistique(LR)."
[Référence](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Cet article montre que la combinaison de différents domaines de l’apprentissage automatique peut produire des résultats intéressants, susceptibles d’empêcher la propagation des fausses nouvelles et les dommages réels qu’elles causent. Dans ce cas, l’étude a été motivée par la propagation de rumeurs sur les traitements contre la COVID, qui ont provoqué des violences de foule.

### L’apprentissage automatique dans les musées

Les musées sont à l’aube d’une révolution de l’IA : avec les progrès technologiques, il devient plus facile de cataloguer et de numériser les collections et de trouver des liens entre les artefacts. Des projets tels que [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) contribuent à percer les secrets de collections difficilement accessibles, comme les archives du Vatican. Mais les modèles d’apprentissage automatique profitent également aux activités commerciales des musées.

Par exemple, l’Art Institute of Chicago a élaboré des modèles pour prédire ce qui intéresse le public et à quel moment il assistera aux expositions. L’objectif est de créer une expérience de visite personnalisée et optimisée à chaque visite de l’utilisateur. « Au cours de l’exercice 2017, le modèle a prédit la fréquentation et le nombre d’entrées avec une précision de 99 %, explique Andrew Simnick, vice-président principal de l’Art Institute. »
[Référence](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentation de la clientèle

Les stratégies marketing les plus efficaces s’adressent aux clients de différentes manières, en fonction de divers groupes. L’analyse par regroupement peut aider à identifier des segments de clientèle afin de mieux cibler les actions marketing. Pour en savoir plus, consultez cet [aperçu de l’analyse par regroupement en marketing](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Défi

Trouvez un autre secteur qui bénéficie de certaines des techniques abordées dans ce programme et découvrez comment il utilise l’apprentissage automatique.

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Révision et étude personnelle

L’équipe de science des données de Wayfair a publié plusieurs vidéos intéressantes sur son utilisation de l’apprentissage automatique dans l’entreprise. Cela vaut la peine d’y [jeter un coup d’œil](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Devoir

[Une chasse au trésor sur l’apprentissage automatique](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->