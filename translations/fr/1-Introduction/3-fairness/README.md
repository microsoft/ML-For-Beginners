# Créer des solutions d’apprentissage automatique avec une IA responsable
 
![Résumé de l’IA responsable dans l’apprentissage automatique sous forme de sketchnote](../../../../translated_images/fr/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote de [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introduction

Dans ce cursus, vous allez découvrir comment l’apprentissage automatique peut avoir, et a déjà, des répercussions sur notre quotidien. Aujourd’hui même, des systèmes et des modèles participent à des décisions quotidiennes, par exemple pour établir des diagnostics médicaux, approuver des prêts ou détecter des fraudes. Il est donc important que ces modèles fonctionnent correctement et produisent des résultats fiables. Comme toute application logicielle, les systèmes d’IA peuvent ne pas répondre aux attentes ou produire des résultats indésirables. C’est pourquoi il est essentiel de pouvoir comprendre et expliquer le comportement d’un modèle d’IA. 

Imaginez ce qui peut se produire si les données utilisées pour créer ces modèles ne représentent pas certaines catégories démographiques, comme celles définies par la race, le genre, les opinions politiques ou la religion, ou si elles les représentent de façon disproportionnée. Et si les résultats du modèle sont interprétés de manière à favoriser certains groupes démographiques ? Quelles sont les conséquences pour l’application ? Par ailleurs, que se passe-t-il lorsque le modèle produit un résultat préjudiciable et nuit à des personnes ? Qui est responsable du comportement des systèmes d’IA ? Voici quelques-unes des questions que nous allons explorer dans ce cursus. 

Dans cette leçon, vous allez : 

- Prendre conscience de l’importance de l’équité dans l’apprentissage automatique et des préjudices qui y sont liés.
- Vous familiariser avec l’examen des valeurs aberrantes et des situations inhabituelles afin de garantir la fiabilité et la sécurité
- Comprendre la nécessité de donner à chacun les moyens d’agir en concevant des systèmes inclusifs
- Découvrir combien il est essentiel de protéger la confidentialité et la sécurité des données et des personnes
- Comprendre l’importance d’adopter une approche de boîte transparente pour expliquer le comportement des modèles d’IA
- Prendre conscience du rôle essentiel de la responsabilité dans l’établissement de la confiance envers les systèmes d’IA

## Prérequis

En guise de prérequis, suivez le parcours d’apprentissage « Principes de l’IA responsable » et regardez la vidéo ci-dessous sur le sujet :

Pour en savoir plus sur l’IA responsable, suivez ce [parcours d’apprentissage](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![L’approche de Microsoft en matière d’IA responsable](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Cliquez sur l’image ci-dessus pour regarder la vidéo : L’approche de Microsoft en matière d’IA responsable

## Équité

Les systèmes d’IA doivent traiter tout le monde équitablement et éviter d’avoir des effets différents sur des groupes de personnes comparables. Par exemple, lorsque des systèmes d’IA fournissent des recommandations concernant un traitement médical, une demande de prêt ou un emploi, ils doivent formuler les mêmes recommandations pour toutes les personnes présentant des symptômes, une situation financière ou des qualifications professionnelles similaires. Nous portons tous en nous des biais hérités qui influencent nos décisions et nos actions. Ces biais peuvent être présents dans les données utilisées pour entraîner les systèmes d’IA. Une telle manipulation peut parfois se produire involontairement. Il est souvent difficile de savoir consciemment quand on introduit un biais dans les données. 

**“L’iniquité”** englobe les effets négatifs, ou « préjudices », subis par un groupe de personnes, par exemple défini selon la race, le genre, l’âge ou le handicap. Les principaux préjudices liés à l’équité peuvent être classés comme suit : 

- **Répartition**, par exemple, lorsqu’un genre ou un groupe ethnique est favorisé par rapport à un autre.
- **Qualité de service**. Si vous entraînez le modèle sur les données d’un scénario particulier alors que la réalité est bien plus complexe, le service obtenu risque d’être peu performant. Par exemple, un distributeur de savon qui ne semblait pas détecter les personnes à la peau foncée. [Référence](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Dénigrement**. Critiquer et étiqueter injustement quelque chose ou quelqu’un. Par exemple, une technologie d’étiquetage d’images a tristement classé à tort des images de personnes à la peau foncée comme représentant des gorilles.
- **Sous-représentation ou surreprésentation**. L’idée qu’un certain groupe n’exerce pas une profession donnée, et tout service ou toute fonction qui continue à promouvoir cette idée contribue à causer des préjudices.
- **Stéréotypes**. Associer un groupe donné à des caractéristiques prédéfinies. Par exemple, un système de traduction entre l’anglais et le turc peut comporter des inexactitudes en raison de mots associés à des stéréotypes de genre.

![traduction en turc](../../../../translated_images/fr/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> traduction en turc

![retraduction en anglais](../../../../translated_images/fr/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> retraduction en anglais

Lors de la conception et des tests des systèmes d’IA, nous devons nous assurer qu’ils sont équitables et qu’ils ne sont pas programmés pour prendre des décisions biaisées ou discriminatoires, ce qui est également interdit aux êtres humains. Garantir l’équité dans l’IA et l’apprentissage automatique reste un défi sociotechnique complexe. 

### Fiabilité et sécurité

Pour inspirer confiance, les systèmes d’IA doivent être fiables, sûrs et cohérents dans des conditions normales comme imprévues. Il est important de savoir comment les systèmes d’IA se comporteront dans différentes situations, notamment dans les cas atypiques. Lors de la création de solutions d’IA, il faut accorder une attention considérable à la manière de gérer les nombreuses situations auxquelles elles pourraient être confrontées. Par exemple, une voiture autonome doit donner la priorité absolue à la sécurité des personnes. Par conséquent, l’IA qui la pilote doit prendre en compte tous les scénarios possibles auxquels la voiture pourrait être confrontée, comme la conduite de nuit, les orages ou les blizzards, les enfants qui traversent la rue en courant, les animaux domestiques, les travaux routiers, etc. La capacité d’un système d’IA à gérer de manière fiable et sûre un vaste éventail de conditions reflète le degré d’anticipation dont le scientifique des données ou le développeur d’IA a fait preuve lors de la conception ou des tests du système.  

> [🎥 Cliquez ici pour regarder la vidéo : Fiabilité et sécurité de l’IA](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inclusion

Les systèmes d’IA doivent être conçus pour mobiliser et autonomiser tout le monde. Lors de la conception et de la mise en œuvre de systèmes d’IA, les scientifiques des données et les développeurs d’IA repèrent et éliminent les obstacles potentiels susceptibles d’exclure involontairement des personnes. Par exemple, un milliard de personnes vivent avec un handicap dans le monde. Grâce aux progrès de l’IA, elles peuvent accéder plus facilement à un large éventail d’informations et de possibilités dans leur vie quotidienne. En éliminant ces obstacles, on crée des occasions d’innover et de développer des produits d’IA offrant de meilleures expériences et profitant à tout le monde. 

> [🎥 Cliquez ici pour regarder la vidéo : Inclusion dans l’IA](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Sécurité et confidentialité 

Les systèmes d’IA doivent être sûrs et respecter la vie privée des personnes. Les utilisateurs font moins confiance aux systèmes qui mettent en danger leur vie privée, leurs informations ou leur vie. Lors de l’entraînement des modèles d’apprentissage automatique, nous nous appuyons sur des données pour obtenir les meilleurs résultats. Ce faisant, nous devons tenir compte de la provenance et de l’intégrité des données. Par exemple, les données ont-elles été fournies par les utilisateurs ou sont-elles accessibles au public ? Ensuite, lorsque nous travaillons avec ces données, il est essentiel de développer des systèmes d’IA capables de protéger les informations confidentielles et de résister aux attaques. À mesure que l’IA se généralise, la protection de la vie privée et la sécurisation des informations personnelles et professionnelles importantes deviennent de plus en plus cruciales et complexes. Les questions de confidentialité et de sécurité des données exigent une attention particulière dans le domaine de l’IA, car l’accès aux données est essentiel pour permettre aux systèmes d’IA de formuler des prévisions et des décisions précises et éclairées concernant les personnes. 

> [🎥 Cliquez ici pour regarder la vidéo : Sécurité dans l’IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- En tant que secteur, nous avons réalisé des avancées considérables en matière de confidentialité et de sécurité, notamment grâce à des réglementations comme le RGPD (Règlement général sur la protection des données). 
- Toutefois, avec les systèmes d’IA, nous devons reconnaître la tension entre le besoin de disposer de davantage de données personnelles pour rendre les systèmes plus personnalisés et efficaces, et la protection de la vie privée. 
- Tout comme lors de l’apparition des ordinateurs connectés à Internet, nous constatons également une forte hausse du nombre de problèmes de sécurité liés à l’IA. 
- Dans le même temps, nous avons vu l’IA être utilisée pour améliorer la sécurité. Par exemple, la plupart des antivirus modernes s’appuient aujourd’hui sur des heuristiques fondées sur l’IA. 
- Nous devons veiller à ce que nos processus de science des données s’harmonisent avec les pratiques les plus récentes en matière de confidentialité et de sécurité. 


### Transparence
Les systèmes d’IA doivent être compréhensibles. Une composante essentielle de la transparence consiste à expliquer le comportement des systèmes d’IA et de leurs composants. Pour mieux comprendre ces systèmes, les parties prenantes doivent savoir comment et pourquoi ils fonctionnent afin de pouvoir repérer les éventuels problèmes de performance, les préoccupations liées à la sécurité et à la confidentialité, les biais, les pratiques d’exclusion ou les résultats inattendus. Nous pensons également que les utilisateurs de systèmes d’IA doivent indiquer honnêtement et clairement quand, pourquoi et comment ils choisissent de les déployer, ainsi que les limites des systèmes qu’ils utilisent. Par exemple, si une banque utilise un système d’IA pour l’aider à prendre des décisions concernant les prêts à la consommation, il est important d’examiner les résultats et de comprendre quelles données influencent les recommandations du système. Les gouvernements commencent à réglementer l’IA dans différents secteurs. Les scientifiques des données et les organisations doivent donc expliquer si un système d’IA respecte les exigences réglementaires, en particulier lorsqu’un résultat est indésirable. 

> [🎥 Cliquez ici pour regarder la vidéo : Transparence dans l’IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Les systèmes d’IA étant très complexes, il est difficile de comprendre leur fonctionnement et d’interpréter leurs résultats. 
- Ce manque de compréhension influe sur la façon dont ces systèmes sont gérés, exploités et documentés. 
- Plus important encore, ce manque de compréhension influe sur les décisions prises à partir des résultats produits par ces systèmes. 

### Responsabilité 
 
Les personnes qui conçoivent et déploient des systèmes d’IA doivent répondre du fonctionnement de ces systèmes. La responsabilité est particulièrement cruciale pour les technologies utilisées dans des domaines sensibles, comme la reconnaissance faciale. Récemment, la demande en technologies de reconnaissance faciale a augmenté, notamment de la part des forces de l’ordre, qui entrevoient le potentiel de ces technologies pour retrouver des enfants disparus, par exemple. Toutefois, les gouvernements pourraient utiliser ces technologies pour mettre en péril les libertés fondamentales de leurs citoyens, par exemple en permettant la surveillance permanente de personnes ciblées. Les scientifiques des données et les organisations doivent donc assumer la responsabilité des répercussions de leurs systèmes d’IA sur les individus et la société.

[![Un éminent chercheur en IA met en garde contre la surveillance de masse par la reconnaissance faciale](../../../../translated_images/fr/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Cliquez sur l’image ci-dessus pour regarder la vidéo : Mises en garde contre la surveillance de masse par la reconnaissance faciale 

En définitive, l’une des questions les plus importantes pour notre génération — la première à introduire l’IA dans la société — est de savoir comment garantir que les ordinateurs continueront de rendre des comptes aux personnes et que les personnes qui conçoivent les ordinateurs resteront responsables devant tous les autres.

## Évaluation des répercussions 

Avant d’entraîner un modèle d’apprentissage automatique, il est important de réaliser une évaluation des répercussions afin de comprendre l’objectif du système d’IA, son utilisation prévue, les lieux où il sera déployé et les personnes qui interagiront avec lui. Ces informations sont utiles aux évaluateur(s) ou aux testeurs qui évaluent le système pour savoir quels facteurs prendre en compte lorsqu’ils repèrent les risques potentiels et les conséquences prévisibles.

Voici les domaines à examiner lors d’une évaluation des répercussions :

* **Effets négatifs sur les individus**.  Il est essentiel de connaître les restrictions ou les exigences, les utilisations non prises en charge et les limites connues qui nuisent aux performances du système, afin de veiller à ce qu’il ne soit pas utilisé d’une manière susceptible de porter préjudice aux individus.
* **Exigences relatives aux données**.  Comprendre comment et où le système utilisera les données permet aux évaluateurs d’examiner les exigences en matière de données dont vous devrez tenir compte (par exemple, les réglementations sur les données du RGPD ou de l’HIPAA). En outre, vérifiez si la source ou la quantité de données est suffisante pour l’entraînement.
* **Résumé des répercussions**.  Dressez la liste des préjudices potentiels que pourrait entraîner l’utilisation du système. Tout au long du cycle de vie de l’apprentissage automatique, vérifiez si les problèmes identifiés sont atténués ou résolus.
* **Objectifs applicables** pour chacun des six principes fondamentaux. Évaluez si les objectifs de chaque principe sont atteints et s’il existe des lacunes.


## Débogage avec une IA responsable  

Comme pour le débogage d’une application logicielle, le débogage d’un système d’IA est un processus nécessaire pour repérer et résoudre les problèmes du système. De nombreux facteurs peuvent empêcher un modèle de fonctionner comme prévu ou de manière responsable. La plupart des indicateurs traditionnels de performance des modèles sont des agrégats quantitatifs qui ne suffisent pas à analyser les manquements d’un modèle aux principes de l’IA responsable. De plus, un modèle d’apprentissage automatique est une boîte noire, ce qui rend difficile la compréhension des facteurs qui déterminent ses résultats ou l’explication de ses erreurs. Plus loin dans ce cours, nous apprendrons à utiliser le tableau de bord de l’IA responsable pour faciliter le débogage des systèmes d’IA. Ce tableau de bord fournit aux scientifiques des données et aux développeurs d’IA un outil global leur permettant d’effectuer les opérations suivantes :

* **Analyse des erreurs**.  Repérer la répartition des erreurs du modèle susceptibles d’affecter l’équité ou la fiabilité du système.
* **Vue d’ensemble du modèle**. Découvrir où se trouvent les disparités dans les performances du modèle entre les cohortes de données.
* **Analyse des données**.  Comprendre la distribution des données et repérer les biais potentiels dans les données susceptibles d’entraîner des problèmes d’équité, d’inclusion et de fiabilité.
* **Interprétabilité du modèle**. Comprendre ce qui affecte ou influence les prédictions du modèle. Cela permet d’expliquer le comportement du modèle, ce qui est important pour la transparence et la responsabilité.


## 🚀 Défi 
 
Pour éviter dès le départ de causer des préjudices, nous devons : 

- réunir des personnes aux parcours et aux points de vue divers parmi celles qui travaillent sur les systèmes 
- investir dans des jeux de données qui reflètent la diversité de notre société 
- élaborer de meilleures méthodes tout au long du cycle de vie de l’apprentissage automatique pour détecter et corriger les dérives vers une IA irresponsable, lorsqu’elles se produisent 

Réfléchissez à des situations réelles où le manque de fiabilité d’un modèle est manifeste lors de sa création et de son utilisation. Quels autres éléments devrions-nous prendre en compte ? 

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Révision et étude personnelle 
 
Dans cette leçon, vous avez découvert quelques notions fondamentales d’équité et d’iniquité dans l’apprentissage automatique.  
 
Regardez cet atelier pour approfondir ces sujets : 

- Vers une IA responsable : mettre les principes en pratique, par Besmira Nushi, Mehrnoosh Sameki et Amit Sharma

[![Responsible AI Toolbox : un framework open source pour développer une IA responsable](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo : RAI Toolbox : un framework open source pour développer une IA responsable, par Besmira Nushi, Mehrnoosh Sameki et Amit Sharma

À lire également : 

- Centre de ressources de Microsoft sur l’IA responsable : [Ressources sur l’IA responsable – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Groupe de recherche FATE de Microsoft : [FATE : équité, responsabilité, transparence et éthique dans l’IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox : 

- [Dépôt GitHub de Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Découvrez les outils d’Azure Machine Learning pour garantir l’équité :

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Exercice

[Explorez RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->