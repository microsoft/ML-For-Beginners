# Construire des solutions d’apprentissage automatique avec une IA responsable
 
![Résumé de l’IA responsable en apprentissage automatique sous forme de sketchnote](../../../../translated_images/fr/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote de [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introduction

Dans ce programme, vous allez commencer à découvrir comment l’apprentissage automatique a un impact, et peut en avoir, sur notre quotidien. Même aujourd’hui, des systèmes et des modèles interviennent dans les décisions de tous les jours, comme les diagnostics médicaux, l’approbation des prêts ou la détection des fraudes. Il est donc important que ces modèles fonctionnent bien afin de produire des résultats fiables. Comme toute application logicielle, les systèmes d’IA peuvent ne pas répondre aux attentes ou produire des résultats indésirables. C’est pourquoi il est essentiel de pouvoir comprendre et expliquer le comportement d’un modèle d’IA. 

Imaginez ce qui peut arriver lorsque les données que vous utilisez pour construire ces modèles ne représentent pas certains groupes démographiques, comme ceux définis par la race, le genre, les opinions politiques ou la religion, ou représentent ces groupes de manière disproportionnée. Que se passe-t-il lorsque les résultats du modèle sont interprétés de manière à favoriser certains groupes démographiques ? Quelles sont les conséquences pour l’application ? En outre, que se passe-t-il lorsque le modèle produit un résultat préjudiciable et nuit aux personnes ? Qui est responsable du comportement des systèmes d’IA ? Ce sont quelques-unes des questions que nous allons explorer dans ce programme. 

Dans cette leçon, vous allez : 

- Prendre conscience de l’importance de l’équité dans l’apprentissage automatique et des préjudices liés au manque d’équité.
- Vous familiariser avec la pratique consistant à examiner les valeurs aberrantes et les scénarios inhabituels pour garantir la fiabilité et la sécurité
- Comprendre la nécessité de donner à chacun les moyens d’agir en concevant des systèmes inclusifs
- Explorer l’importance vitale de protéger la confidentialité et la sécurité des données et des personnes
- Découvrir l’importance d’une approche en boîte de verre pour expliquer le comportement des modèles d’IA
- Comprendre que la responsabilisation est essentielle pour instaurer la confiance dans les systèmes d’IA

## Prérequis

En guise de prérequis, veuillez suivre le parcours d’apprentissage « Principes de l’IA responsable » et regarder la vidéo ci-dessous sur le sujet :

Pour en savoir plus sur l’IA responsable, suivez ce [parcours d’apprentissage](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![L’approche de Microsoft en matière d’IA responsable](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "L’approche de Microsoft en matière d’IA responsable")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo : L’approche de Microsoft en matière d’IA responsable

## Équité

Les systèmes d’IA doivent traiter tout le monde équitablement et éviter d’avoir des effets différents sur des groupes de personnes similaires. Par exemple, lorsqu’ils fournissent des recommandations concernant un traitement médical, des demandes de prêt ou un emploi, les systèmes d’IA doivent formuler les mêmes recommandations à toutes les personnes présentant des symptômes, une situation financière ou des qualifications professionnelles similaires. En tant qu’êtres humains, nous sommes tous porteurs de biais hérités qui influencent nos décisions et nos actions. Ces biais peuvent se manifester dans les données que nous utilisons pour entraîner les systèmes d’IA. De telles manipulations peuvent parfois se produire involontairement. Il est souvent difficile de savoir consciemment quand on introduit un biais dans les données. 

**« Manque d’équité »** désigne les effets négatifs, ou « préjudices », subis par un groupe de personnes, par exemple celles définies selon la race, le genre, l’âge ou le handicap. Les principaux préjudices liés au manque d’équité peuvent être classés comme suit : 

- **Répartition**, lorsqu’un genre ou une origine ethnique, par exemple, est favorisé par rapport à un autre.
- **Qualité de service**. Si vous entraînez le modèle avec des données correspondant à un scénario spécifique alors que la réalité est beaucoup plus complexe, le service risque de mal fonctionner. Par exemple, un distributeur de savon qui ne semblait pas détecter les personnes à la peau foncée. [Référence](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Dénigrement**. Critiquer et étiqueter injustement quelque chose ou quelqu’un. Par exemple, une technologie d’étiquetage d’images a tristement étiqueté à tort des images de personnes à la peau foncée comme représentant des gorilles.
- **Sous-représentation ou surreprésentation**. Il s’agit du fait qu’un groupe donné ne soit pas représenté dans une profession donnée, et tout service ou toute fonctionnalité qui contribue à perpétuer cette situation participe à causer du tort.
- **Stéréotypage**. Associer un groupe donné à des attributs prédéfinis. Par exemple, un système de traduction entre l’anglais et le turc peut comporter des inexactitudes à cause de mots associés à des stéréotypes de genre.

![traduction en turc](../../../../translated_images/fr/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> traduction en turc

![traduction en anglais](../../../../translated_images/fr/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> traduction en anglais

Lors de la conception et des tests des systèmes d’IA, nous devons veiller à ce que l’IA soit équitable et ne soit pas programmée pour prendre des décisions biaisées ou discriminatoires, ce qui est également interdit aux êtres humains. Garantir l’équité dans l’IA et l’apprentissage automatique reste un défi sociotechnique complexe. 

### Fiabilité et sécurité

Pour instaurer la confiance, les systèmes d’IA doivent être fiables, sûrs et cohérents dans des conditions normales comme inattendues. Il est important de savoir comment les systèmes d’IA se comporteront dans diverses situations, en particulier lorsqu’elles sont inhabituelles. Lors de la création de solutions d’IA, il faut accorder une attention considérable à la manière de gérer une grande variété de circonstances auxquelles ces solutions pourraient être confrontées. Par exemple, une voiture autonome doit placer la sécurité des personnes au premier plan. L’IA qui pilote la voiture doit donc tenir compte de tous les scénarios possibles auxquels elle pourrait être confrontée, comme la nuit, les orages ou les blizzards, des enfants qui traversent la rue en courant, des animaux domestiques, des travaux routiers, etc. La capacité d’un système d’IA à gérer de manière fiable et sûre un large éventail de conditions reflète le niveau d’anticipation dont le scientifique des données ou le développeur d’IA a fait preuve lors de la conception ou des tests du système.  

> [🎥 Cliquez ici pour regarder une vidéo : Fiabilité et sécurité de l’IA](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inclusivité

Les systèmes d’IA doivent être conçus pour mobiliser et donner à chacun les moyens d’agir. Lorsqu’ils conçoivent et mettent en œuvre des systèmes d’IA, les scientifiques des données et les développeurs d’IA repèrent et prennent en compte les obstacles potentiels du système qui pourraient exclure des personnes involontairement. Par exemple, un milliard de personnes en situation de handicap vivent dans le monde. Grâce aux progrès de l’IA, elles peuvent accéder plus facilement à un large éventail d’informations et de possibilités dans leur vie quotidienne. En éliminant ces obstacles, on crée des occasions d’innover et de développer des produits d’IA offrant de meilleures expériences et profitant à tout le monde. 

> [🎥 Cliquez ici pour regarder une vidéo : Inclusivité de l’IA](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Sécurité et confidentialité 

Les systèmes d’IA doivent être sûrs et respecter la vie privée des personnes. Les gens font moins confiance aux systèmes qui mettent en danger leur vie privée, leurs informations ou leur vie. Lors de l’entraînement de modèles d’apprentissage automatique, nous nous appuyons sur des données pour obtenir les meilleurs résultats. Ce faisant, il faut tenir compte de l’origine et de l’intégrité des données. Par exemple, les données ont-elles été fournies par l’utilisateur ou sont-elles accessibles au public ? Ensuite, lorsque l’on travaille avec les données, il est essentiel de développer des systèmes d’IA capables de protéger les informations confidentielles et de résister aux attaques. À mesure que l’IA se généralise, la protection de la vie privée et la sécurisation des informations personnelles et professionnelles importantes deviennent de plus en plus cruciales et complexes. Les questions de confidentialité et de sécurité des données exigent une attention toute particulière dans le domaine de l’IA, car l’accès aux données est essentiel pour permettre aux systèmes d’IA de formuler des prédictions et des décisions exactes et éclairées concernant les personnes. 

> [🎥 Cliquez ici pour regarder une vidéo : Sécurité de l’IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- En tant que secteur, nous avons réalisé des progrès considérables en matière de confidentialité et de sécurité, notamment grâce à des réglementations comme le RGPD (Règlement général sur la protection des données). 
- Pourtant, avec les systèmes d’IA, nous devons reconnaître la tension entre le besoin de disposer de davantage de données personnelles pour rendre les systèmes plus personnalisés et efficaces, et la protection de la vie privée. 
- Tout comme avec l’apparition des ordinateurs connectés à Internet, nous constatons également une forte augmentation du nombre de problèmes de sécurité liés à l’IA. 
- Dans le même temps, nous avons vu l’IA utilisée pour améliorer la sécurité. Par exemple, la plupart des antivirus modernes s’appuient aujourd’hui sur des heuristiques basées sur l’IA. 
- Nous devons veiller à ce que nos processus de science des données s’accordent harmonieusement avec les pratiques les plus récentes en matière de confidentialité et de sécurité. 


### Transparence
Les systèmes d’IA doivent être compréhensibles. Expliquer le comportement des systèmes d’IA et de leurs composants est un aspect essentiel de la transparence. Pour mieux comprendre les systèmes d’IA, les parties prenantes doivent saisir comment et pourquoi ils fonctionnent, afin de pouvoir repérer d’éventuels problèmes de performance, des problèmes de sécurité ou de confidentialité, des biais, des pratiques d’exclusion ou des résultats inattendus. Nous pensons également que les personnes qui utilisent des systèmes d’IA doivent faire preuve d’honnêteté et de transparence quant aux raisons et aux modalités de leur utilisation, ainsi qu’au moment où elles choisissent de les déployer. Elles doivent aussi être transparentes au sujet des limites des systèmes qu’elles utilisent. Par exemple, si une banque utilise un système d’IA pour faciliter ses décisions d’octroi de crédit à la clientèle, il est important d’examiner les résultats et de comprendre quelles données influencent les recommandations du système. Les gouvernements commencent à réglementer l’IA dans différents secteurs. Les scientifiques des données et les organisations doivent donc expliquer si un système d’IA respecte les exigences réglementaires, en particulier lorsqu’il produit un résultat indésirable. 

> [🎥 Cliquez ici pour regarder une vidéo : Transparence de l’IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Les systèmes d’IA étant si complexes, il est difficile de comprendre leur fonctionnement et d’interpréter leurs résultats. 
- Ce manque de compréhension a des répercussions sur la manière dont ces systèmes sont gérés, mis en œuvre et documentés. 
- Plus important encore, ce manque de compréhension a des répercussions sur les décisions prises à partir des résultats produits par ces systèmes. 

### Responsabilisation 
 
Les personnes qui conçoivent et déploient des systèmes d’IA doivent répondre du fonctionnement de ces systèmes. La responsabilisation est particulièrement cruciale pour les technologies utilisées dans des contextes sensibles, comme la reconnaissance faciale. Récemment, la demande de technologies de reconnaissance faciale a augmenté, notamment de la part des forces de l’ordre, qui voient le potentiel de cette technologie dans des usages comme la recherche d’enfants disparus. Toutefois, ces technologies pourraient être utilisées par un gouvernement pour mettre en danger les libertés fondamentales de ses citoyens, par exemple en permettant la surveillance continue de personnes données. Les scientifiques des données et les organisations doivent donc assumer la responsabilité des effets de leurs systèmes d’IA sur les individus ou la société.

[![Un éminent chercheur en IA met en garde contre la surveillance de masse par la reconnaissance faciale](../../../../translated_images/fr/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "L’approche de Microsoft en matière d’IA responsable")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo : Mises en garde contre la surveillance de masse par la reconnaissance faciale 

En définitive, l’une des principales questions pour notre génération, la première à introduire l’IA dans la société, est de savoir comment garantir que les ordinateurs continueront de rendre des comptes aux personnes, et que celles et ceux qui les conçoivent resteront responsables devant tout le monde.

## Évaluation de l’impact 

Avant d’entraîner un modèle d’apprentissage automatique, il est important de réaliser une évaluation de l’impact afin de comprendre l’objectif du système d’IA, l’utilisation prévue, le lieu de son déploiement et les personnes qui interagiront avec lui. Ces informations aident les évaluateurs ou les testeurs du système à savoir quels facteurs prendre en compte pour repérer les risques potentiels et les conséquences prévisibles.

Voici les domaines à examiner lors d’une évaluation de l’impact :

* **Effets néfastes sur les individus**. Il est essentiel de connaître toute restriction ou exigence, toute utilisation non prise en charge ou toute limite connue qui nuit aux performances du système, afin de s’assurer que celui-ci ne soit pas utilisé d’une manière susceptible de causer du tort aux individus.
* **Exigences relatives aux données**. Comprendre comment et où le système utilisera les données permet aux évaluateurs d’examiner les exigences relatives aux données dont vous devez tenir compte (par exemple, les réglementations du RGPD ou de la HIPAA). Il convient également de vérifier si la source ou la quantité de données est suffisante pour l’entraînement.
* **Résumé de l’impact**. Dresser la liste des préjudices potentiels susceptibles de découler de l’utilisation du système. Tout au long du cycle de vie de l’apprentissage automatique, vérifier si les problèmes identifiés sont atténués ou résolus.
* **Objectifs applicables** à chacun des six principes fondamentaux. Évaluer si les objectifs de chacun des principes sont atteints et s’il existe des lacunes.


## Débogage avec l’IA responsable  

Comme pour le débogage d’une application logicielle, déboguer un système d’IA consiste nécessairement à repérer et à résoudre les problèmes du système. De nombreux facteurs peuvent empêcher un modèle de fonctionner comme prévu ou de manière responsable. La plupart des métriques traditionnelles de performance des modèles sont des agrégats quantitatifs de leurs performances, qui ne suffisent pas à analyser la manière dont un modèle enfreint les principes de l’IA responsable. En outre, un modèle d’apprentissage automatique est une boîte noire, ce qui rend difficile de comprendre les facteurs qui déterminent ses résultats ou d’expliquer ses erreurs. Plus loin dans ce cours, nous verrons comment utiliser le tableau de bord de l’IA responsable pour aider à déboguer les systèmes d’IA. Ce tableau de bord fournit aux scientifiques des données et aux développeurs d’IA un outil global leur permettant d’effectuer les tâches suivantes :

* **Analyse des erreurs**. Repérer la répartition des erreurs du modèle susceptibles d’avoir une incidence sur l’équité ou la fiabilité du système.
* **Vue d’ensemble du modèle**. Déterminer dans quels domaines les performances du modèle présentent des disparités entre les cohortes de données.
* **Analyse des données**. Comprendre la répartition des données et repérer tout biais potentiel dans les données susceptible d’entraîner des problèmes d’équité, d’inclusivité et de fiabilité.
* **Interprétabilité du modèle**. Comprendre ce qui affecte ou influence les prédictions du modèle. Cela aide à expliquer le comportement du modèle, ce qui est important pour la transparence et la responsabilisation.


## 🚀 Défi 
 
Pour éviter que des préjudices ne se produisent dès le départ, nous devrions : 

- veiller à ce que les personnes qui travaillent sur les systèmes aient des parcours et des perspectives variés 
- investir dans des jeux de données qui reflètent la diversité de notre société 
- élaborer de meilleures méthodes pour détecter et corriger les pratiques irresponsables en matière d’IA lorsqu’elles se produisent, tout au long du cycle de vie de l’apprentissage automatique 

Pensez à des situations réelles où le manque de fiabilité d’un modèle est manifeste lors de sa création et de son utilisation. Quels autres éléments devons-nous prendre en compte ? 

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Révision et étude personnelle 
 
Dans cette leçon, vous avez découvert quelques notions de base sur l’équité et le manque d’équité dans l’apprentissage automatique.  
 
Regardez cet atelier pour approfondir ces sujets : 

- Vers une IA responsable : mettre les principes en pratique, par Besmira Nushi, Mehrnoosh Sameki et Amit Sharma

[![Boîte à outils d’IA responsable : un cadre open source pour créer une IA responsable](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "Boîte à outils d’IA responsable : un cadre open source pour créer une IA responsable")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo : Boîte à outils d’IA responsable : un cadre open source pour créer une IA responsable, par Besmira Nushi, Mehrnoosh Sameki et Amit Sharma

À lire également : 

- Centre de ressources RAI de Microsoft : [Ressources sur l’IA responsable – Microsoft AI](https://www.microsoft.com/ai/responsible-ai-resources?activetab=pivot1%3aprimaryr4) 

- Groupe de recherche FATE de Microsoft : [FATE : équité, responsabilité, transparence et éthique dans l’IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

Boîte à outils RAI : 

- [Dépôt GitHub de la boîte à outils RAI](https://github.com/microsoft/responsible-ai-toolbox)

Découvrez les outils d’Azure Machine Learning pour garantir l’équité :

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Exercice

[Explorer la boîte à outils RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->