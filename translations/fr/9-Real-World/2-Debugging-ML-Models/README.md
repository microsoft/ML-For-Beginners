# Post-scriptum : débogage des modèles en apprentissage automatique à l’aide des composants du tableau de bord Responsible AI
 

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/)
 
## Introduction

L’apprentissage automatique a des répercussions sur notre quotidien. L’IA s’intègre à certains des systèmes les plus importants qui nous concernent en tant qu’individus et qui touchent notre société, dans des domaines comme les soins de santé, la finance, l’éducation et l’emploi. Par exemple, des systèmes et des modèles interviennent dans les décisions prises au quotidien, notamment pour établir des diagnostics médicaux ou détecter des fraudes. Par conséquent, les progrès de l’IA et son adoption accélérée s’accompagnent d’attentes sociétales en évolution et d’une réglementation croissante. Nous constatons régulièrement que les systèmes d’IA ne répondent toujours pas aux attentes ; ils révèlent de nouveaux défis et les gouvernements commencent à réglementer les solutions d’IA. Il est donc important d’analyser ces modèles afin de produire des résultats équitables, fiables, inclusifs, transparents et responsables pour tous.

Dans ce programme, nous examinerons des outils pratiques qui peuvent servir à évaluer si un modèle présente des problèmes d’IA responsable. Les techniques traditionnelles de débogage de l’apprentissage automatique reposent généralement sur des calculs quantitatifs, comme la précision agrégée ou l’erreur moyenne. Imaginez ce qui peut arriver lorsque les données utilisées pour créer ces modèles ne représentent pas certains groupes démographiques, par exemple selon la race, le genre, les opinions politiques ou la religion, ou lorsqu’elles représentent ces groupes de manière disproportionnée. Que se passe-t-il lorsque les résultats du modèle sont interprétés de façon à favoriser un groupe démographique ? Cela peut entraîner une sous-représentation ou une surreprésentation de ces groupes définis par des caractéristiques sensibles, et ainsi engendrer des problèmes d’équité, d’inclusivité ou de fiabilité du modèle. Autre facteur : les modèles d’apprentissage automatique sont considérés comme des boîtes noires, ce qui rend difficile la compréhension et l’explication des facteurs qui déterminent leurs prédictions. Les scientifiques des données et les développeurs d’IA sont confrontés à tous ces défis lorsqu’ils ne disposent pas d’outils adéquats pour déboguer un modèle et évaluer son équité ou sa fiabilité.

Dans cette leçon, vous apprendrez à déboguer vos modèles à l’aide des éléments suivants :

-	**Analyse des erreurs**: repérer les régions de la distribution de vos données où le taux d’erreur du modèle est élevé.
-	**Vue d’ensemble du modèle**: effectuer une analyse comparative de différentes cohortes de données afin de déceler des écarts dans les indicateurs de performance de votre modèle.
-	**Analyse des données**: examiner les cas de sous-représentation ou de surreprésentation de vos données susceptibles d’inciter votre modèle à favoriser un groupe démographique plutôt qu’un autre.
-	**Importance des caractéristiques**: comprendre quelles caractéristiques déterminent les prédictions de votre modèle, à l’échelle globale ou locale.

## Prérequis

En guise de prérequis, veuillez consulter la leçon de révision [Outils d’IA responsable pour les développeurs](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF sur les outils d’IA responsable](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analyse des erreurs

Les indicateurs traditionnels de performance des modèles utilisés pour mesurer la précision sont principalement des calculs fondés sur les prédictions correctes et incorrectes. Par exemple, on peut considérer qu’un modèle offre de bonnes performances s’il atteint une précision de 89 % et une perte d’erreur de 0,001. Les erreurs ne sont souvent pas réparties uniformément dans votre jeu de données sous-jacent. Vous pouvez obtenir un score de précision de 89 % pour le modèle, tout en découvrant que celui-ci échoue dans 42 % des cas dans certaines régions de vos données. Ces schémas d’échec au sein de certains groupes de données peuvent entraîner des problèmes d’équité ou de fiabilité. Il est essentiel de comprendre les domaines dans lesquels le modèle fonctionne bien ou mal. Les régions de données où votre modèle commet de nombreuses erreurs peuvent correspondre à un groupe démographique important.  

![Analyser et déboguer les erreurs du modèle](../../../../translated_images/fr/ea-error-distribution.117452e1177c1dd8.webp)

Le composant Analyse des erreurs du tableau de bord RAI illustre, à l’aide d’une visualisation arborescente, la répartition des échecs du modèle dans différentes cohortes. Cette fonctionnalité est utile pour repérer les caractéristiques ou les domaines de votre jeu de données où le taux d’erreur est élevé. En observant l’origine de la plupart des erreurs du modèle, vous pouvez commencer à en rechercher la cause fondamentale. Vous pouvez également créer des cohortes de données à analyser. Elles facilitent le débogage en aidant à déterminer pourquoi le modèle fonctionne bien dans une cohorte, mais commet des erreurs dans une autre.   

![Analyse des erreurs](../../../../translated_images/fr/ea-error-cohort.6886209ea5d438c4.webp)

Les repères visuels de la carte arborescente aident à localiser plus rapidement les zones problématiques. Par exemple, plus la couleur rouge d’un nœud de l’arbre est foncée, plus son taux d’erreur est élevé.  

La carte thermique est une autre fonctionnalité de visualisation que les utilisateurs peuvent exploiter pour examiner le taux d’erreur à l’aide d’une ou de deux caractéristiques et repérer les facteurs contribuant aux erreurs du modèle dans l’ensemble du jeu de données ou au sein de cohortes.

![Carte thermique de l’analyse des erreurs](../../../../translated_images/fr/ea-heatmap.8d27185e28cee383.webp)

Utilisez l’analyse des erreurs lorsque vous souhaitez :

* comprendre en profondeur la répartition des échecs du modèle dans un jeu de données, selon plusieurs dimensions d’entrée et de caractéristiques.
* décomposer les indicateurs agrégés de performance afin de repérer automatiquement les cohortes présentant des erreurs et d’orienter vos mesures d’atténuation ciblées.

## Vue d’ensemble du modèle

Évaluer les performances d’un modèle d’apprentissage automatique nécessite d’en comprendre le comportement dans son ensemble. Pour cela, on peut examiner plusieurs indicateurs, comme le taux d’erreur, la précision, le rappel, la précision positive ou l’erreur absolue moyenne (Erreur absolue moyenne) afin de repérer les écarts entre les indicateurs de performance. Un indicateur peut sembler excellent, alors qu’un autre révèle des inexactitudes. De plus, comparer les indicateurs pour détecter les écarts dans l’ensemble du jeu de données ou entre les cohortes permet de mieux comprendre les domaines dans lesquels le modèle fonctionne bien ou mal. Cela est particulièrement important pour examiner les performances du modèle selon des caractéristiques sensibles ou non sensibles (par exemple, la race, le genre ou l’âge des patients) et déceler d’éventuels problèmes d’équité du modèle. Par exemple, découvrir que le modèle commet davantage d’erreurs dans une cohorte comportant des caractéristiques sensibles peut révéler des problèmes d’équité potentiels.

Le composant Vue d’ensemble du modèle du tableau de bord RAI ne sert pas seulement à analyser les indicateurs de performance des données représentées dans une cohorte ; il permet aussi aux utilisateurs de comparer le comportement du modèle entre différentes cohortes.

![Cohortes de jeux de données : vue d’ensemble du modèle dans le tableau de bord RAI](../../../../translated_images/fr/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

La fonctionnalité d’analyse fondée sur les caractéristiques du composant permet aux utilisateurs d’examiner des sous-groupes de données au sein d’une caractéristique donnée afin de repérer des anomalies à un niveau détaillé. Par exemple, le tableau de bord peut générer automatiquement des cohortes pour une caractéristique sélectionnée par l’utilisateur (p. ex., *"time_in_hospital < 3"* ou *"time_in_hospital >= 7"*). Cela permet à l’utilisateur d’isoler une caractéristique particulière d’un groupe de données plus vaste pour vérifier si elle contribue de manière déterminante aux résultats erronés du modèle.

![Cohortes de caractéristiques : vue d’ensemble du modèle dans le tableau de bord RAI](../../../../translated_images/fr/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Le composant Vue d’ensemble du modèle prend en charge deux catégories d’indicateurs d’écart :

**Écart de performance du modèle**: Ces ensembles d’indicateurs calculent l’écart (la différence) entre les valeurs de l’indicateur de performance sélectionné pour différents sous-groupes de données. En voici quelques exemples :

* Écart du taux de précision
* Écart du taux d’erreur
* Écart de la précision positive
* Écart du rappel
* Écart de l’erreur absolue moyenne (MAE)

**Écart du taux de sélection**: Cet indicateur correspond à la différence entre les taux de sélection (prédiction favorable) des sous-groupes. L’écart des taux d’approbation des prêts en est un exemple. Le taux de sélection désigne la fraction des points de données de chaque classe classés comme 1 (dans une classification binaire) ou la distribution des valeurs prédites (en régression).

## Analyse des données

> « Si vous torturez suffisamment les données, elles finiront par avouer n’importe quoi. » — Ronald Coase

Cette affirmation semble extrême, mais il est vrai que les données peuvent être manipulées pour étayer n’importe quelle conclusion. Une telle manipulation peut parfois se produire involontairement. En tant qu’êtres humains, nous avons tous des biais, et il est souvent difficile de savoir consciemment quand nous introduisons un biais dans les données. Garantir l’équité de l’IA et de l’apprentissage automatique reste un défi complexe. 

Les données constituent un angle mort majeur des indicateurs traditionnels de performance des modèles. Vous pouvez obtenir des scores de précision élevés, sans que cela reflète nécessairement les biais sous-jacents présents dans votre jeu de données. Par exemple, si les femmes occupent 27 % des postes de direction d’une entreprise et les hommes 73 % de ces postes, un modèle d’IA publicitaire pour l’emploi entraîné sur ces données risque de cibler principalement un public masculin pour les postes de direction. Ce déséquilibre dans les données a biaisé les prédictions du modèle en faveur d’un genre. Cela révèle un problème d’équité : le modèle d’IA présente un biais lié au genre.  

Le composant Analyse des données du tableau de bord RAI permet de repérer les cas de surreprésentation et de sous-représentation dans le jeu de données. Il aide les utilisateurs à diagnostiquer les causes fondamentales des erreurs et des problèmes d’équité dus à des déséquilibres dans les données ou à l’absence de représentation d’un groupe de données particulier. Il permet de visualiser les jeux de données en fonction des résultats prédits et réels, des groupes d’erreurs et de caractéristiques spécifiques. La découverte d’un groupe de données sous-représenté peut aussi révéler que le modèle n’apprend pas correctement, ce qui explique le nombre élevé d’inexactitudes. Les biais dans les données d’un modèle ne constituent pas seulement un problème d’équité : ils montrent aussi que le modèle n’est ni inclusif ni fiable.

![Composant Analyse des données dans le tableau de bord RAI](../../../../translated_images/fr/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Utilisez l’analyse des données lorsque vous souhaitez :

* explorer les statistiques de votre jeu de données en sélectionnant différents filtres pour le répartir selon plusieurs dimensions (également appelées cohortes).
* comprendre la répartition de votre jeu de données entre différentes cohortes et différents groupes de caractéristiques.
* déterminer si les conclusions concernant l’équité, l’analyse des erreurs et la causalité (tirées d’autres composants du tableau de bord) s’expliquent par la répartition de votre jeu de données.
* décider dans quels domaines collecter davantage de données pour atténuer les erreurs liées à des problèmes de représentation, au bruit des étiquettes, au bruit des caractéristiques, aux biais d’étiquetage et à des facteurs similaires.

## Interprétabilité du modèle

Les modèles d’apprentissage automatique sont souvent des boîtes noires. Il peut être difficile de comprendre quelles caractéristiques clés des données déterminent les prédictions d’un modèle. Il est important d’expliquer clairement pourquoi un modèle produit une prédiction donnée. Par exemple, si un système d’IA prédit qu’un patient diabétique risque d’être réadmis à l’hôpital dans moins de 30 jours, il devrait pouvoir fournir les données qui étayent cette prédiction. Ces éléments justificatifs assurent la transparence et aident les cliniciens ou les hôpitaux à prendre des décisions éclairées. De plus, pouvoir expliquer pourquoi un modèle a produit une prédiction pour un patient donné favorise la responsabilisation au regard des réglementations en matière de santé. Lorsque vous utilisez des modèles d’apprentissage automatique d’une manière qui affecte la vie des gens, il est essentiel de comprendre et d’expliquer les facteurs qui influencent le comportement du modèle. L’explicabilité et l’interprétabilité des modèles permettent de répondre à des questions dans des situations telles que les suivantes :

* Débogage du modèle : pourquoi mon modèle a-t-il commis cette erreur ? Comment puis-je l’améliorer ?
* Collaboration entre l’humain et l’IA : comment comprendre les décisions du modèle et leur faire confiance ?
* Conformité réglementaire : mon modèle respecte-t-il les exigences légales ?

Le composant Importance des caractéristiques du tableau de bord RAI vous aide à déboguer un modèle et à comprendre en profondeur comment il produit ses prédictions. C’est aussi un outil utile aux professionnels de l’apprentissage automatique et aux décideurs pour expliquer et démontrer quelles caractéristiques influencent le comportement d’un modèle, notamment dans le cadre de la conformité réglementaire. Les utilisateurs peuvent ensuite examiner des explications globales et locales afin de vérifier quelles caractéristiques déterminent les prédictions du modèle. Les explications globales répertorient les principales caractéristiques qui ont influencé les prédictions générales du modèle. Les explications locales indiquent quelles caractéristiques ont déterminé la prédiction du modèle pour un cas individuel. L’évaluation des explications locales est également utile pour déboguer ou auditer un cas particulier, afin de mieux comprendre et interpréter pourquoi le modèle a produit une prédiction correcte ou incorrecte. 

![Composant Importance des caractéristiques du tableau de bord RAI](../../../../translated_images/fr/9-feature-importance.cd3193b4bba3fd4b.webp)

* Explications globales : par exemple, quelles caractéristiques influencent le comportement général d’un modèle prédisant les réadmissions à l’hôpital de patients diabétiques ?
* Explications locales : par exemple, pourquoi un patient diabétique de plus de 60 ans ayant déjà été hospitalisé risque-t-il, ou non, d’être réadmis à l’hôpital dans les 30 jours ?

Lorsqu’on examine les performances d’un modèle entre différentes cohortes dans le cadre du débogage, Importance des caractéristiques indique le degré d’influence d’une caractéristique dans chacune d’elles. Cela aide à repérer les anomalies en comparant l’influence de la caractéristique sur les prédictions erronées du modèle. Le composant Importance des caractéristiques peut montrer quelles valeurs d’une caractéristique ont influencé positivement ou négativement le résultat du modèle. Par exemple, si un modèle produit une prédiction inexacte, ce composant permet d’approfondir l’analyse et de déterminer quelles caractéristiques ou valeurs de caractéristiques ont conduit à cette prédiction. Ce niveau de détail facilite le débogage et assure la transparence et la responsabilisation lors des audits. Enfin, ce composant peut aider à repérer des problèmes d’équité. Par exemple, si une caractéristique sensible comme l’origine ethnique ou le genre influence fortement les prédictions du modèle, cela peut signaler un biais racial ou sexiste.

![Importance des caractéristiques](../../../../translated_images/fr/9-features-influence.3ead3d3f68a84029.webp)

Utilisez l’interprétabilité lorsque vous souhaitez :

* déterminer la fiabilité des prédictions de votre système d’IA en comprenant quelles caractéristiques sont les plus importantes pour les produire.
* aborder le débogage de votre modèle en commençant par le comprendre et en déterminant s’il s’appuie sur des caractéristiques pertinentes ou simplement sur de fausses corrélations.
* déceler les sources potentielles d’iniquité en vérifiant si le modèle fonde ses prédictions sur des caractéristiques sensibles ou sur des caractéristiques fortement corrélées à celles-ci.
* renforcer la confiance des utilisateurs dans les décisions de votre modèle en générant des explications locales qui illustrent ses résultats.
* réaliser un audit réglementaire d’un système d’IA afin de valider les modèles et de surveiller l’impact de leurs décisions sur les personnes.

## Conclusion

Tous les composants du tableau de bord RAI sont des outils pratiques qui vous aident à créer des modèles d’apprentissage automatique moins préjudiciables et plus dignes de confiance pour la société. Ils contribuent à mieux prévenir les menaces aux droits humains, la discrimination ou l’exclusion de certains groupes des possibilités offertes dans la vie, ainsi que les risques de préjudices physiques ou psychologiques. Ils contribuent également à renforcer la confiance dans les décisions de votre modèle en générant des explications locales qui illustrent ses résultats. Parmi les préjudices potentiels, on peut citer :

- **Attribution**, par exemple, lorsqu’un genre ou un groupe ethnique est favorisé par rapport à un autre.
- **Qualité de service**. Si vous entraînez les données pour un scénario précis alors que la réalité est bien plus complexe, le service obtenu risque d’être peu performant.
- **Stéréotypage**. Associer un groupe donné à des attributs qui lui sont attribués d’avance.
- **Dénigrement**. Critiquer et étiqueter injustement une chose ou une personne.
- **Surreprésentation ou sous-représentation**. L’idée est qu’un groupe donné n’est pas représenté dans une profession donnée, et que tout service ou toute fonction qui contribue à perpétuer cette situation participe à un préjudice.

### Tableau de bord RAI Azure
 
[Tableau de bord RAI Azure](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) est fondé sur des outils open source développés par des établissements universitaires et des organisations de premier plan. Microsoft contribue à rendre ces outils essentiels aux spécialistes des données et aux développeurs d’IA, afin de mieux comprendre le comportement des modèles et de repérer et d’atténuer les problèmes indésirables liés aux modèles d’IA.

- Découvrez comment utiliser les différents composants en consultant la [documentation](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Consultez quelques [notebooks d’exemple du tableau de bord RAI](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) pour déboguer davantage de scénarios d’IA responsable dans Azure Machine Learning. 
  
---
## 🚀 Défi 
 
Pour éviter d’introduire des biais statistiques ou liés aux données dès le départ, nous devrions : 

- veiller à ce que les personnes qui travaillent sur les systèmes aient des parcours et des points de vue diversifiés 
- investir dans des jeux de données qui reflètent la diversité de notre société 
- concevoir de meilleures méthodes pour détecter et corriger les biais lorsqu’ils se produisent 

Réfléchissez à des situations réelles où l’injustice est manifeste dans la création et l’utilisation de modèles. Quels autres éléments devrions-nous prendre en compte ? 

## [Quiz de fin de cours](https://ff-quizzes.netlify.app/en/ml/)
## Révision et étude autonome 
 
Dans cette leçon, vous avez découvert quelques outils pratiques permettant d’intégrer l’IA responsable au machine learning.  

Regardez cet atelier pour approfondir les sujets abordés : 

- Tableau de bord de l’IA responsable : une solution tout-en-un pour mettre en pratique l’IA responsable, par Besmira Nushi et Mehrnoosh Sameki

[![Tableau de bord de l’IA responsable : une solution tout-en-un pour mettre en pratique l’IA responsable](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo : Tableau de bord de l’IA responsable : une solution tout-en-un pour mettre en pratique l’IA responsable, par Besmira Nushi et Mehrnoosh Sameki
 
Consultez les ressources suivantes pour en savoir plus sur l’IA responsable et découvrir comment créer des modèles plus fiables : 

- Outils du tableau de bord RAI de Microsoft pour déboguer les modèles de ML : [Ressources sur les outils d’IA responsable](https://aka.ms/rai-dashboard)

- Découvrez la boîte à outils d’IA responsable : [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Centre de ressources RAI de Microsoft : [Ressources sur l’IA responsable – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Groupe de recherche FATE de Microsoft : [FATE : équité, responsabilité, transparence et éthique de l’IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Devoir

[Découvrez le tableau de bord RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->