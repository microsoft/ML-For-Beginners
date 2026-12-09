# Post-scriptum : L’apprentissage automatique dans le monde réel


![Résumé de l’apprentissage automatique dans le monde réel sous forme de sketchnote](../../../../translated_images/fr/ml-realworld.26ee274671615577.webp)
> Sketchnote par [Tomomi Imura](https://www.twitter.com/girlie_mac)

Dans ce programme, vous avez appris de nombreuses façons de préparer des données pour l’entraînement et de créer des modèles d’apprentissage automatique. Vous avez construit une série de modèles classiques de régression, de regroupement, de classification, de traitement du langage naturel et de séries chronologiques. Félicitations ! Maintenant, vous vous demandez peut-être à quoi tout cela sert... quelles sont les applications concrètes de ces modèles ?

Si l’IA, qui s’appuie généralement sur l’apprentissage profond, suscite beaucoup d’intérêt dans l’industrie, les modèles classiques d’apprentissage automatique ont encore de précieuses applications. Vous en utilisez peut-être même certaines aujourd’hui ! Dans cette leçon, vous découvrirez comment huit secteurs et domaines de spécialité différents utilisent ces types de modèles pour rendre leurs applications plus performantes, fiables, intelligentes et utiles pour les utilisateurs.

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finance

Le secteur financier offre de nombreuses possibilités d’application de l’apprentissage automatique. De nombreux problèmes dans ce domaine se prêtent à une modélisation et à une résolution à l’aide de l’AA.

### Détection de la fraude par carte de crédit

Nous avons découvert le [regroupement k-means](../../5-Clustering/2-K-Means/README.md) plus tôt dans le cours, mais comment peut-il servir à résoudre des problèmes liés à la fraude par carte de crédit ?

Le regroupement k-means est utile dans une technique de détection de la fraude par carte de crédit appelée **détection des valeurs aberrantes**. Les valeurs aberrantes, ou écarts dans les observations d’un ensemble de données, peuvent nous indiquer si une carte de crédit est utilisée normalement ou si quelque chose d’inhabituel se produit. Comme le montre l’article référencé ci-dessous, vous pouvez trier les données de cartes de crédit à l’aide d’un algorithme de regroupement k-means et affecter chaque transaction à un groupe selon son degré d’anomalie. Vous pouvez ensuite évaluer les groupes les plus risqués afin de distinguer les transactions frauduleuses des transactions légitimes.
[Référence](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf)

### Gestion de patrimoine

Dans le domaine de la gestion de patrimoine, une personne ou une entreprise gère des investissements pour le compte de ses clients. Son objectif est de préserver et d’accroître le patrimoine à long terme ; il est donc essentiel de choisir des investissements performants.

Une façon d’évaluer la performance d’un investissement particulier consiste à utiliser la régression statistique. La [régression linéaire](../../2-Regression/1-Tools/README.md) est un outil précieux pour comprendre la performance d’un fonds par rapport à un indice de référence. Nous pouvons également déterminer si les résultats de la régression sont statistiquement significatifs, ou dans quelle mesure ils pourraient influer sur les investissements d’un client. Vous pourriez même approfondir votre analyse en utilisant une régression multiple, qui permet de tenir compte de facteurs de risque supplémentaires. Pour voir comment cela fonctionnerait pour un fonds donné, consultez l’article ci-dessous sur l’évaluation de la performance d’un fonds par régression.
[Référence](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Éducation

Le secteur de l’éducation est également un domaine très intéressant pour l’application de l’AA. Il présente des problèmes intéressants à résoudre, comme la détection de la triche aux examens ou dans les dissertations, ou la gestion des biais, intentionnels ou non, dans le processus de correction.

### Prédiction du comportement des élèves

[Coursera](https://coursera.com), fournisseur de cours ouverts en ligne, possède un excellent blogue technique où sont abordées de nombreuses décisions d’ingénierie. Dans cette étude de cas, l’équipe a tracé une droite de régression pour tenter d’examiner une éventuelle corrélation entre une faible note NPS (Net Promoter Score) et la poursuite ou l’abandon d’un cours.
[Référence](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Atténuation des biais

[Grammarly](https://grammarly.com), un assistant d’écriture qui vérifie les erreurs d’orthographe et de grammaire, utilise des [systèmes sophistiqués de traitement du langage naturel](../../6-NLP/README.md) dans l’ensemble de ses produits. L’entreprise a publié une étude de cas intéressante sur son blogue technique, expliquant comment elle a traité les biais de genre dans l’apprentissage automatique, un sujet que vous avez abordé dans notre [leçon d’introduction à l’équité](../../1-Introduction/3-fairness/README.md).
[Référence](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Commerce de détail

Le secteur du commerce de détail peut sans aucun doute tirer parti de l’AA, que ce soit pour améliorer le parcours client ou pour optimiser la gestion des stocks.

### Personnalisation du parcours client

Chez Wayfair, une entreprise qui vend des articles pour la maison comme des meubles, aider les clients à trouver les bons produits selon leurs goûts et leurs besoins est primordial. Dans cet article, les ingénieurs de l’entreprise décrivent comment ils utilisent l’AA et le traitement automatique du langage naturel pour « faire ressortir les résultats pertinents pour les clients ». Leur moteur d’intention de requête a notamment été conçu pour utiliser l’extraction d’entités, l’entraînement de classificateurs, l’extraction d’attributs et d’opinions, ainsi que l’étiquetage des sentiments dans les avis des clients. C’est un cas d’utilisation classique du traitement automatique du langage naturel dans le commerce en ligne.
[Référence](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Gestion des stocks

Des entreprises innovantes et agiles comme [StitchFix](https://stitchfix.com), un service qui expédie des boîtes de vêtements aux consommateurs, s’appuient fortement sur l’AA pour les recommandations et la gestion des stocks. Leurs équipes de stylisme collaborent d’ailleurs avec leurs équipes de marchandisage : « l’un de nos scientifiques des données a expérimenté un algorithme génétique et l’a appliqué aux vêtements pour prédire quel type de vêtement pourrait avoir du succès, même s’il n’existe pas encore. Nous avons présenté cette idée à l’équipe de marchandisage, qui peut maintenant l’utiliser comme outil. »
[Référence](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Soins de santé

Le secteur des soins de santé peut tirer parti de l’AA pour optimiser les tâches de recherche ainsi que les problèmes logistiques, comme les réadmissions de patients ou la prévention de la propagation des maladies.

### Gestion des essais cliniques

La toxicité des essais cliniques est une préoccupation majeure pour les fabricants de médicaments. Quel niveau de toxicité est tolérable ? Dans cette étude, l’analyse de diverses méthodes d’essais cliniques a conduit à l’élaboration d’une nouvelle approche pour prédire les probabilités d’aboutissement des essais cliniques. Plus précisément, les chercheurs ont pu utiliser une forêt aléatoire pour créer un [classificateur](../../4-Classification/README.md) capable de distinguer différents groupes de médicaments.
[Référence](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Gestion des réadmissions à l’hôpital

Les soins hospitaliers sont coûteux, surtout lorsque les patients doivent être réadmis. Cet article présente une entreprise qui utilise l’AA pour prédire les risques de réadmission à l’aide d’algorithmes de [regroupement](../../5-Clustering/README.md). Ces groupes aident les analystes à « découvrir des groupes de réadmissions susceptibles d’avoir une cause commune ».
[Référence](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Gestion des maladies

La récente pandémie a mis en lumière les façons dont l’apprentissage automatique peut contribuer à enrayer la propagation des maladies. Dans cet article, vous reconnaîtrez l’utilisation d’ARIMA, de courbes logistiques, de la régression linéaire et de SARIMA. « Ce travail vise à calculer le taux de propagation de ce virus et ainsi à prédire les décès, les guérisons et les cas confirmés, afin de nous aider à mieux nous préparer et à survivre. »
[Référence](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7979218/)

## 🌲 Écologie et technologies vertes

La nature et l’écologie sont constituées de nombreux systèmes sensibles où les interactions entre les animaux et la nature sont au centre de l’attention. Il est important de pouvoir mesurer ces systèmes avec précision et d’agir de manière appropriée en cas d’incident, comme un incendie de forêt ou une baisse de la population animale.

### Gestion forestière

Vous avez découvert l’[apprentissage par renforcement](../../8-Reinforcement/README.md) dans les leçons précédentes. Il peut s’avérer très utile pour tenter de prédire des phénomènes naturels. En particulier, il peut servir à suivre des problèmes écologiques comme les feux de forêt et la propagation des espèces envahissantes. Au Canada, un groupe de chercheurs a utilisé l’apprentissage par renforcement pour élaborer des modèles de dynamique des feux de forêt à partir d’images satellites. Grâce à un « processus de propagation spatiale (SSP) » novateur, ils ont conceptualisé un feu de forêt comme « l’agent présent dans chaque cellule du paysage ». « À partir d’un emplacement et à tout moment, les actions possibles du feu comprennent la propagation vers le nord, le sud, l’est ou l’ouest, ou l’absence de propagation.

Cette approche inverse la configuration habituelle de l’apprentissage par renforcement, puisque la dynamique du processus décisionnel de Markov (MDP) correspondant est une fonction connue de la propagation immédiate du feu de forêt. » Pour en savoir plus sur les algorithmes classiques utilisés par ce groupe, consultez le lien ci-dessous.
[Référence](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Détection des mouvements des animaux

Si l’apprentissage profond a révolutionné le suivi visuel des mouvements des animaux (vous pouvez créer votre propre [système de suivi des ours polaires](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) ici), l’apprentissage automatique classique a toujours sa place dans cette tâche.

Les capteurs de suivi des mouvements des animaux d’élevage et l’Internet des objets utilisent ce type de traitement visuel, mais des techniques d’AA plus élémentaires sont utiles pour prétraiter les données. Par exemple, dans cet article, les postures des moutons ont été surveillées et analysées à l’aide de divers algorithmes de classification. Vous reconnaîtrez peut-être la courbe ROC à la page 335.
[Référence](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Gestion de l’énergie
  
Dans nos leçons sur la [prévision des séries chronologiques](../../7-TimeSeries/README.md), nous avons évoqué le concept de parcmètres intelligents permettant à une ville de générer des revenus en fonction de l’offre et de la demande. Cet article explique en détail comment le regroupement, la régression et la prévision des séries chronologiques ont été combinés pour prédire la consommation future d’énergie en Irlande à partir des données de compteurs intelligents.
[Référence](https://www-cdn.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Assurance

Le secteur de l’assurance est un autre secteur qui utilise l’AA pour élaborer et optimiser des modèles financiers et actuariels viables. 

### Gestion de la volatilité

MetLife, un assureur-vie, explique ouvertement la manière dont l’entreprise analyse et atténue la volatilité de ses modèles financiers. Dans cet article, vous remarquerez des visualisations de classifications binaires et ordinales. Vous découvrirez également des visualisations de prévisions.
[Référence](https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf)

## 🎨 Arts, culture et littérature

Dans le domaine des arts, par exemple dans le journalisme, de nombreux problèmes intéressants se posent. La détection des fausses nouvelles est un problème majeur, car il a été démontré qu’elles influencent l’opinion des gens et peuvent même renverser des démocraties. Les musées peuvent également tirer parti de l’AA, qu’il s’agisse de trouver des liens entre des artefacts ou de planifier les ressources.

### Détection des fausses nouvelles

La détection des fausses nouvelles est devenue un jeu du chat et de la souris dans les médias d’aujourd’hui. Dans cet article, les chercheurs proposent de tester un système combinant plusieurs des techniques d’AA que nous avons étudiées, puis de déployer le meilleur modèle : « Ce système s’appuie sur le traitement du langage naturel pour extraire des caractéristiques des données, lesquelles sont ensuite utilisées pour entraîner des classificateurs d’apprentissage automatique tels que Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD) et Logistic Regression (LR). »
[Référence](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Cet article montre que la combinaison de différents domaines de l’AA peut produire des résultats intéressants, susceptibles d’aider à empêcher la propagation des fausses nouvelles et les véritables dommages qu’elles peuvent causer ; dans ce cas, le point de départ était la propagation de rumeurs sur des traitements contre la COVID qui ont provoqué des violences collectives.

### Apprentissage automatique dans les musées

Les musées sont à l’aube d’une révolution de l’IA, qui facilite le catalogage et la numérisation des collections ainsi que la découverte de liens entre les artefacts, à mesure que la technologie progresse. Des projets comme [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) contribuent à percer les mystères de collections inaccessibles telles que les Archives du Vatican. Mais l’AA profite également aux activités commerciales des musées.

Par exemple, l’Art Institute of Chicago a construit des modèles pour prédire ce qui intéresse le public et à quel moment il assistera aux expositions. L’objectif est de créer des expériences personnalisées et optimisées à chaque visite de l’utilisateur au musée. « Au cours de l’exercice 2017, le modèle a prédit la fréquentation et les admissions avec une précision de 1 %, explique Andrew Simnick, vice-président principal à l’Art Institute. »
[Référence](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentation de la clientèle

Les stratégies marketing les plus efficaces ciblent les clients de différentes manières en fonction de divers regroupements. Cet article examine l’utilisation d’algorithmes de regroupement pour soutenir le marketing différencié. Le marketing différencié aide les entreprises à améliorer la reconnaissance de leur marque, à toucher davantage de clients et à gagner plus d’argent.
[Référence](https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/)

## 🚀 Défi

Trouvez un autre secteur qui bénéficie de certaines des techniques apprises dans ce programme, et découvrez comment il utilise l’AA.

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Révision et étude autonome

L’équipe de science des données de Wayfair a publié plusieurs vidéos intéressantes sur son utilisation de l’AA. Cela vaut la peine [d’y jeter un coup d’œil](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos) !

## Devoir

[Une chasse au trésor sur l’AA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->