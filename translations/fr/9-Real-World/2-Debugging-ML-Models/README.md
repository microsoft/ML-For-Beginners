# Post-scriptum : débogage des modèles en apprentissage automatique à l’aide des composants du tableau de bord Responsible AI
 

## [Quiz préalable au cours](https://ff-quizzes.netlify.app/en/ml/)
 
## Introduction

L’apprentissage automatique a des répercussions sur notre quotidien. L’IA s’intègre dans certains des systèmes les plus importants qui nous concernent, individuellement et collectivement, dans des domaines tels que la santé, la finance, l’éducation et l’emploi. Par exemple, des systèmes et des modèles interviennent dans les décisions prises au quotidien, notamment pour établir des diagnostics médicaux ou détecter des fraudes. Par conséquent, les progrès de l’IA et son adoption accélérée s’accompagnent d’attentes sociétales en constante évolution et d’une réglementation qui se développe en réponse. Nous constatons sans cesse que les systèmes d’IA ne répondent pas aux attentes ; ils font apparaître de nouveaux défis ; et les gouvernements commencent à réglementer les solutions d’IA. Il est donc important d’analyser ces modèles afin d’obtenir des résultats équitables, fiables, inclusifs, transparents et responsables pour tous.

Dans ce programme, nous étudierons des outils pratiques qui permettent d’évaluer si un modèle présente des problèmes liés à une IA responsable. Les techniques traditionnelles de débogage de l’apprentissage automatique reposent généralement sur des calculs quantitatifs, comme la précision agrégée ou l’erreur moyenne. Imaginez ce qui peut se produire lorsque les données utilisées pour créer ces modèles ne représentent pas certains groupes démographiques, par exemple selon la race, le genre, les opinions politiques ou la religion, ou lorsqu’elles les représentent de manière disproportionnée. Que se passe-t-il lorsque les résultats du modèle semblent favoriser certains groupes démographiques ? Cela peut entraîner une surreprésentation ou une sous-représentation de ces groupes associés à des caractéristiques sensibles, et ainsi poser des problèmes d’équité, d’inclusivité ou de fiabilité du modèle. Autre facteur : les modèles d’apprentissage automatique sont considérés comme des boîtes noires, ce qui rend difficile la compréhension et l’explication des facteurs qui motivent leurs prédictions. Les spécialistes des données et les développeurs d’IA sont confrontés à tous ces défis lorsqu’ils ne disposent pas d’outils adéquats pour déboguer un modèle et en évaluer l’équité ou la fiabilité.

Dans cette leçon, vous apprendrez à déboguer vos modèles à l’aide des éléments suivants :

-	**Analyse des erreurs**: repérer les parties de la distribution de vos données où le taux d’erreur du modèle est élevé.
-	**Vue d’ensemble du modèle**: effectuer des analyses comparatives entre différentes cohortes de données afin de détecter des disparités dans les indicateurs de performance de votre modèle.
-	**Analyse des données**: déterminer si certaines données sont surreprésentées ou sous-représentées, ce qui pourrait amener votre modèle à favoriser un groupe démographique plutôt qu’un autre.
-	**Importance des caractéristiques**: comprendre quelles caractéristiques déterminent les prédictions de votre modèle, à l’échelle globale ou locale.

## Prérequis

En guise de prérequis, veuillez suivre le cours de révision [Outils d’IA responsable pour les développeurs](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![Gif sur les outils d’IA responsable](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analyse des erreurs

Les indicateurs traditionnels de performance des modèles utilisés pour mesurer la précision sont principalement calculés à partir du nombre de prédictions correctes et incorrectes. Par exemple, on peut considérer qu’un modèle obtient de bons résultats s’il affiche une précision de 89 % et une erreur de 0,001. Les erreurs ne sont souvent pas réparties uniformément dans le jeu de données sous-jacent. Votre modèle peut afficher une précision de 89 %, mais vous pourriez découvrir qu’il échoue dans certaines parties de vos données 42 % du temps. Ces échecs touchant certains groupes de données peuvent entraîner des problèmes d’équité ou de fiabilité. Il est essentiel de comprendre les domaines dans lesquels le modèle fonctionne bien ou non. Les parties de vos données où le modèle commet de nombreuses erreurs peuvent correspondre à un groupe démographique important.  

![Analyser et déboguer les erreurs du modèle](../../../../translated_images/fr/ea-error-distribution.117452e1177c1dd8.webp)

Le composant Analyse des erreurs du tableau de bord RAI illustre, à l’aide d’une visualisation en arbre, la répartition des échecs du modèle entre différentes cohortes. Cela permet de repérer les caractéristiques ou les parties de votre jeu de données où le taux d’erreur est élevé. En voyant d’où provient la majorité des erreurs du modèle, vous pouvez commencer à en rechercher la cause profonde. Vous pouvez également créer des cohortes de données à analyser. Ces cohortes facilitent le débogage en permettant de déterminer pourquoi le modèle fonctionne bien dans une cohorte, mais commet des erreurs dans une autre.   

![Analyse des erreurs](../../../../translated_images/fr/ea-error-cohort.6886209ea5d438c4.webp)

Les indicateurs visuels de la carte arborescente facilitent le repérage des zones problématiques. Par exemple, plus la teinte rouge d’un nœud de l’arbre est foncée, plus le taux d’erreur est élevé.  

La carte thermique est une autre fonctionnalité de visualisation qui permet d’étudier le taux d’erreur à l’aide d’une ou de deux caractéristiques, afin de trouver la cause des erreurs du modèle dans l’ensemble du jeu de données ou dans certaines cohortes.

![Carte thermique de l’analyse des erreurs](../../../../translated_images/fr/ea-heatmap.8d27185e28cee383.webp)

Utilisez l’analyse des erreurs lorsque vous souhaitez :

* comprendre en profondeur la répartition des échecs du modèle dans un jeu de données et selon plusieurs dimensions d’entrée et de caractéristiques.
* décomposer les indicateurs de performance agrégés afin de détecter automatiquement les cohortes comportant des erreurs et de guider les mesures correctives ciblées.

## Vue d’ensemble du modèle

Évaluer les performances d’un modèle d’apprentissage automatique nécessite d’avoir une compréhension globale de son comportement. Pour cela, il faut examiner plusieurs indicateurs, comme le taux d’erreur, la précision, le rappel, la valeur prédictive positive ou l’erreur absolue moyenne (Erreur absolue moyenne) afin de repérer les disparités entre les indicateurs de performance. Un indicateur peut sembler excellent, alors qu’un autre révèle des inexactitudes. En outre, la comparaison des indicateurs entre l’ensemble du jeu de données ou différentes cohortes permet de déterminer où le modèle fonctionne bien ou non. Cela est particulièrement important pour observer les performances du modèle selon que les caractéristiques sont sensibles ou non (par exemple, la race, le genre ou l’âge du patient) et pour mettre au jour d’éventuelles injustices du modèle. Par exemple, découvrir que le modèle commet davantage d’erreurs dans une cohorte caractérisée par des attributs sensibles peut révéler une injustice potentielle.

Le composant Vue d’ensemble du modèle du tableau de bord RAI permet non seulement d’analyser les indicateurs de performance liés à la représentation des données dans une cohorte, mais aussi de comparer le comportement du modèle entre différentes cohortes.

![Cohortes du jeu de données - vue d’ensemble du modèle dans le tableau de bord RAI](../../../../translated_images/fr/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

La fonctionnalité d’analyse fondée sur les caractéristiques de ce composant permet aux utilisateurs d’affiner l’examen des sous-groupes de données au sein d’une caractéristique donnée, afin de repérer des anomalies à un niveau granulaire. Par exemple, le tableau de bord peut générer automatiquement des cohortes pour une caractéristique sélectionnée par l’utilisateur (p. ex., *"time_in_hospital < 3"* ou *"time_in_hospital >= 7"*). L’utilisateur peut ainsi isoler une caractéristique particulière dans un groupe de données plus vaste et déterminer si elle contribue fortement aux résultats erronés du modèle.

![Cohortes de caractéristiques - vue d’ensemble du modèle dans le tableau de bord RAI](../../../../translated_images/fr/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Le composant Vue d’ensemble du modèle prend en charge deux catégories d’indicateurs de disparité :

**Disparité des performances du modèle**: Ces ensembles d’indicateurs calculent la disparité ((l’écart)) entre les valeurs de l’indicateur de performance sélectionné dans différents sous-groupes de données. En voici quelques exemples :

* Disparité du taux de précision
* Disparité du taux d’erreur
* Disparité de la valeur prédictive positive
* Disparité du rappel
* Disparité de l’erreur absolue moyenne (MAE)

**Disparité du taux de sélection**: Cet indicateur mesure l’écart entre les taux de sélection ((prédictions favorables)) dans différents sous-groupes. La disparité des taux d’approbation des prêts en est un exemple. Le taux de sélection désigne la proportion de points de données de chaque classe classés comme 1 (dans le cas d’une classification binaire) ou la répartition des valeurs prédites (dans le cas d’une régression).

## Analyse des données

> « Si vous torturez suffisamment les données, elles finiront par tout avouer » — Ronald Coase

Cette affirmation peut sembler excessive, mais il est vrai que les données peuvent être manipulées pour étayer n’importe quelle conclusion. Une telle manipulation peut parfois se produire involontairement. En tant qu’êtres humains, nous avons tous des biais, et il est souvent difficile de savoir consciemment quand nous introduisons un biais dans les données. Garantir l’équité de l’IA et de l’apprentissage automatique reste un défi complexe. 

Les données constituent un angle mort majeur des indicateurs traditionnels de performance des modèles. Vous pouvez obtenir des scores de précision élevés, mais ceux-ci ne reflètent pas toujours les biais sous-jacents présents dans votre jeu de données. Par exemple, si 27 % des postes de direction d’une entreprise sont occupés par des femmes et 73 % par des hommes, un modèle d’IA de publicité pour l’emploi entraîné sur ces données risque de cibler principalement un public masculin pour les postes de direction. Ce déséquilibre dans les données a biaisé les prédictions du modèle en faveur d’un genre. Cela révèle un problème d’équité : le modèle d’IA présente un biais lié au genre.  

Le composant Analyse des données du tableau de bord RAI permet de repérer les zones de surreprésentation et de sous-représentation dans le jeu de données. Il aide les utilisateurs à diagnostiquer les causes profondes des erreurs et des problèmes d’équité liés aux déséquilibres dans les données ou au manque de représentation d’un groupe particulier. Les utilisateurs peuvent ainsi visualiser les jeux de données selon les résultats prédits et réels, les groupes d’erreurs et des caractéristiques précises. La découverte d’un groupe de données sous-représenté peut parfois aussi révéler que le modèle n’apprend pas correctement, d’où le nombre élevé d’inexactitudes. Un modèle biaisé par les données ne pose pas seulement un problème d’équité : cela montre aussi qu’il n’est ni inclusif ni fiable.

![Composant Analyse des données du tableau de bord RAI](../../../../translated_images/fr/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Utilisez l’analyse des données lorsque vous souhaitez :

* explorer les statistiques de votre jeu de données en sélectionnant différents filtres pour le découper selon diverses dimensions (également appelées cohortes).
* comprendre la répartition de votre jeu de données entre différentes cohortes et différents groupes de caractéristiques.
* déterminer si vos conclusions concernant l’équité, l’analyse des erreurs et la causalité (obtenues à partir d’autres composants du tableau de bord) s’expliquent par la répartition de votre jeu de données.
* décider dans quels domaines recueillir davantage de données afin de réduire les erreurs dues à des problèmes de représentation, au bruit dans les étiquettes ou les caractéristiques, aux biais dans les étiquettes et à des facteurs similaires.

## Interprétabilité du modèle

Les modèles d’apprentissage automatique sont souvent des boîtes noires. Il peut être difficile de comprendre quelles caractéristiques clés des données déterminent les prédictions d’un modèle. Il est important d’expliquer de manière transparente pourquoi un modèle fait une prédiction donnée. Par exemple, si un système d’IA prédit qu’un patient diabétique risque d’être de nouveau hospitalisé dans moins de 30 jours, il devrait pouvoir présenter les éléments ayant motivé sa prédiction. Ces éléments apportent de la transparence et aident les cliniciens ou les hôpitaux à prendre des décisions éclairées. En outre, expliquer pourquoi un modèle a fait une prédiction pour un patient donné permet de garantir la responsabilité au regard de la réglementation sanitaire. Lorsque des modèles d’apprentissage automatique sont utilisés d’une manière qui affecte la vie des gens, il est essentiel de comprendre et d’expliquer les facteurs qui influencent leur comportement. L’explicabilité et l’interprétabilité des modèles aident à répondre à des questions dans des situations telles que :

* Débogage du modèle : Pourquoi mon modèle a-t-il commis cette erreur ? Comment puis-je l’améliorer ?
* Collaboration entre l’humain et l’IA : Comment comprendre les décisions du modèle et leur faire confiance ?
* Conformité réglementaire : Mon modèle respecte-t-il les exigences légales ?

Le composant Importance des caractéristiques du tableau de bord RAI vous aide à déboguer un modèle et à comprendre en détail comment il établit ses prédictions. C’est également un outil utile pour les spécialistes de l’apprentissage automatique et les décisionnaires qui souhaitent expliquer et démontrer quelles caractéristiques influencent le comportement d’un modèle, dans le cadre de la conformité réglementaire. Les utilisateurs peuvent ensuite examiner les explications globales et locales afin de valider les caractéristiques qui déterminent les prédictions du modèle. Les explications globales répertorient les principales caractéristiques ayant influencé les prédictions générales du modèle. Les explications locales indiquent les caractéristiques qui ont conduit le modèle à une prédiction pour un cas particulier. L’évaluation des explications locales est également utile pour déboguer ou auditer un cas précis, afin de mieux comprendre et interpréter pourquoi le modèle a fait une prédiction correcte ou incorrecte. 

![Composant Importance des caractéristiques du tableau de bord RAI](../../../../translated_images/fr/9-feature-importance.cd3193b4bba3fd4b.webp)

* Explications globales : par exemple, quelles caractéristiques influencent le comportement général d’un modèle de réhospitalisation de patients diabétiques ?
* Explications locales : par exemple, pourquoi un patient diabétique de plus de 60 ans ayant déjà été hospitalisé a-t-il été jugé susceptible — ou non — d’être de nouveau hospitalisé dans les 30 jours ?

Lors du débogage, qui consiste à examiner les performances d’un modèle dans différentes cohortes, le composant Importance des caractéristiques montre le degré d’influence d’une caractéristique dans chacune d’elles. Il aide à repérer des anomalies en comparant l’influence de cette caractéristique sur les prédictions erronées du modèle. Le composant peut indiquer quelles valeurs d’une caractéristique ont eu une influence positive ou négative sur le résultat du modèle. Par exemple, si le modèle a fait une prédiction incorrecte, le composant permet d’examiner en détail quelles caractéristiques ou valeurs de caractéristiques l’ont déterminée. Ce niveau de détail facilite le débogage et apporte de la transparence et de la responsabilité lors des audits. Enfin, le composant peut aider à repérer des problèmes d’équité. Par exemple, si une caractéristique sensible, comme l’origine ethnique ou le genre, influence fortement la prédiction du modèle, cela peut indiquer un biais racial ou lié au genre.

![Importance des caractéristiques](../../../../translated_images/fr/9-features-influence.3ead3d3f68a84029.webp)

Utilisez l’interprétabilité lorsque vous souhaitez :

* déterminer dans quelle mesure vous pouvez faire confiance aux prédictions de votre système d’IA, en comprenant quelles caractéristiques sont les plus importantes pour celles-ci.
* aborder le débogage de votre modèle en commençant par le comprendre et en déterminant s’il utilise des caractéristiques pertinentes ou de simples corrélations fallacieuses.
* découvrir les sources potentielles d’injustice en vérifiant si le modèle fonde ses prédictions sur des caractéristiques sensibles ou fortement corrélées à celles-ci.
* renforcer la confiance des utilisateurs dans les décisions de votre modèle en générant des explications locales qui en illustrent les résultats.
* effectuer un audit réglementaire d’un système d’IA pour valider les modèles et surveiller les effets de leurs décisions sur les personnes.

## Conclusion

Tous les composants du tableau de bord RAI sont des outils pratiques qui vous aident à créer des modèles d’apprentissage automatique moins préjudiciables et plus dignes de confiance pour la société. Ils contribuent à prévenir les menaces aux droits humains, la discrimination ou l’exclusion de certains groupes des possibilités offertes, ainsi que les risques de préjudices physiques ou psychologiques. Ils aident également à renforcer la confiance dans les décisions de votre modèle en générant des explications locales qui en illustrent les résultats. Parmi les préjudices potentiels, on peut citer :

- **Attribution**, par exemple, lorsqu’un genre ou une origine ethnique est favorisé par rapport à un autre.
- **Qualité du service**. Si vous entraînez les données pour un scénario particulier alors que la réalité est bien plus complexe, le service risque d’être peu performant.
- **Stéréotypage**. Associer un groupe donné à des attributs qui lui sont attribués d’avance.
- **Dénigrement**. Critiquer et étiqueter injustement une chose ou une personne.
- **Surreprésentation ou sous-représentation**. L’idée est qu’un certain groupe n’est pas représenté dans une profession donnée, et que tout service ou toute fonction qui continue à promouvoir cela contribue à nuire.

### Tableau de bord Azure RAI
 
[Tableau de bord Azure RAI](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) repose sur des outils open source développés par des établissements universitaires et des organisations de premier plan, notamment Microsoft, qui sont essentiels pour aider les scientifiques des données et les développeurs d’IA à mieux comprendre le comportement des modèles, à repérer et à atténuer les problèmes indésirables liés aux modèles d’IA.

- Découvrez comment utiliser les différents composants en consultant la [documentation.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Consultez quelques [notebooks d’exemple](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) pour déboguer des scénarios d’IA plus responsable dans Azure Machine Learning. 
  
---
## 🚀 Défi 
 
Pour éviter l’introduction de biais statistiques ou liés aux données dès le départ, nous devrions : 

- veiller à ce que les personnes travaillant sur les systèmes aient des parcours et des perspectives diversifiés 
- investir dans des jeux de données qui reflètent la diversité de notre société 
- mettre au point de meilleures méthodes pour détecter et corriger les biais lorsqu’ils surviennent 

Pensez à des situations concrètes où l’injustice est manifeste dans la création et l’utilisation des modèles. Quels autres éléments devrions-nous prendre en compte ? 

## [Quiz de fin de cours](https://ff-quizzes.netlify.app/en/ml/)
## Révision et étude autonome 
 
Dans cette leçon, vous avez découvert des outils pratiques pour intégrer l’IA responsable dans l’apprentissage automatique.  

Regardez cet atelier pour approfondir ces sujets : 

- Tableau de bord Responsible AI : une solution tout-en-un pour mettre en pratique l’IA responsable, par Besmira Nushi et Mehrnoosh Sameki

[![Tableau de bord Responsible AI : une solution tout-en-un pour mettre en pratique l’IA responsable](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo : Tableau de bord Responsible AI : une solution tout-en-un pour mettre en pratique l’IA responsable, par Besmira Nushi et Mehrnoosh Sameki
 
Consultez les ressources suivantes pour en savoir plus sur l’IA responsable et sur la manière de créer des modèles plus fiables : 

- Outils du tableau de bord RAI de Microsoft pour déboguer les modèles d’apprentissage automatique : [Ressources sur les outils Responsible AI](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Découvrez la boîte à outils Responsible AI : [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Centre de ressources RAI de Microsoft : [Ressources Responsible AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Groupe de recherche FATE de Microsoft : [FATE : équité, responsabilité, transparence et éthique en IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Devoir

[Découvrez le tableau de bord RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->