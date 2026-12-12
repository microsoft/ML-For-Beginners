# Créer des solutions d’apprentissage automatique avec une IA responsable
 
![Résumé de l’IA responsable dans l’apprentissage automatique, sous forme de sketchnote](../../../../translated_images/fr/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote par [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introduction

Dans ce programme, vous allez découvrir comment l’apprentissage automatique a un impact sur notre quotidien et peut en avoir. Aujourd’hui déjà, des systèmes et des modèles interviennent dans les décisions prises au quotidien, par exemple pour établir des diagnostics médicaux, approuver des prêts ou détecter des fraudes. Il est donc important que ces modèles fonctionnent bien et produisent des résultats fiables. Comme n’importe quelle application logicielle, les systèmes d’IA peuvent ne pas répondre aux attentes ou produire des résultats indésirables. C’est pourquoi il est essentiel de pouvoir comprendre et expliquer le comportement d’un modèle d’IA. 

Imaginez ce qui peut arriver si les données utilisées pour créer ces modèles ne représentent pas certains groupes démographiques, comme les personnes d’une certaine origine raciale, d’un certain genre, d’une certaine opinion politique ou d’une certaine religion, ou si elles représentent ces groupes de façon disproportionnée. Que se passe-t-il lorsque les résultats du modèle favorisent un groupe démographique ? Quelles en sont les conséquences pour l’application ? Et que se passe-t-il lorsque le modèle produit un résultat néfaste qui nuit aux personnes ? Qui est responsable du comportement des systèmes d’IA ? Nous étudierons certaines de ces questions dans ce programme. 

Dans cette leçon, vous allez : 

- Prendre conscience de l’importance de l’équité dans l’apprentissage automatique et des préjudices liés à l’iniquité.
- Vous familiariser avec la pratique consistant à explorer les valeurs aberrantes et les situations inhabituelles afin de garantir la fiabilité et la sécurité.
- Comprendre la nécessité de donner à chacun les moyens d’agir en concevant des systèmes inclusifs.
- Découvrir à quel point il est essentiel de protéger la confidentialité et la sécurité des données et des personnes.
- Voir l’importance d’adopter une approche de boîte transparente pour expliquer le comportement des modèles d’IA.
- Comprendre que la responsabilisation est essentielle pour instaurer la confiance dans les systèmes d’IA.

## Prérequis

En guise de prérequis, veuillez suivre le parcours d’apprentissage « Principes de l’IA responsable » et regarder la vidéo ci-dessous sur le sujet :

Pour en savoir plus sur l’IA responsable, suivez ce [parcours d’apprentissage](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![L’approche de Microsoft en matière d’IA responsable](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo : L’approche de Microsoft en matière d’IA responsable

## Équité

Les systèmes d’IA devraient traiter tout le monde de manière équitable et éviter d’avoir des effets différents sur des groupes de personnes similaires. Par exemple, lorsqu’ils fournissent des conseils sur un traitement médical, une demande de prêt ou un emploi, les systèmes d’IA devraient formuler les mêmes recommandations pour toutes les personnes présentant des symptômes, une situation financière ou des qualifications professionnelles similaires. En tant qu’êtres humains, nous avons tous des biais hérités qui influencent nos décisions et nos actions. Ces biais peuvent se retrouver dans les données que nous utilisons pour entraîner les systèmes d’IA. De telles distorsions peuvent parfois se produire sans le vouloir. Il est souvent difficile de se rendre compte que l’on introduit des biais dans les données. 

**“Iniquité”** désigne les effets négatifs, ou « préjudices », subis par un groupe de personnes, par exemple un groupe défini selon l’origine raciale, le genre, l’âge ou le handicap. Les principaux préjudices liés à l’équité peuvent être classés comme suit : 

- **Attribution**, si, par exemple, un genre ou une origine ethnique est favorisé au détriment d’un autre.
- **Qualité de service**. Si vous entraînez le modèle avec des données correspondant à un seul scénario, alors que la réalité est beaucoup plus complexe, le service obtenu sera peu performant. Par exemple, un distributeur de savon automatique qui ne semblait pas détecter les personnes à la peau foncée. [Référence](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Dénigrement**. Critiquer et étiqueter injustement quelque chose ou quelqu’un. Par exemple, une technologie d’étiquetage d’images a tristement classé à tort des images de personnes à la peau foncée comme représentant des gorilles.
- **Sous- ou surreprésentation**. L’idée qu’un groupe donné n’exerce pas un certain métier, et tout service ou toute fonction qui contribue à perpétuer cette idée cause un préjudice.
- **Stéréotypes**. Associer un groupe donné à des attributs prédéfinis. Par exemple, un système de traduction entre l’anglais et le turc peut comporter des inexactitudes en raison de mots associés à des stéréotypes de genre.

![traduction en turc](../../../../translated_images/fr/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> traduction en turc

![traduction de nouveau en anglais](../../../../translated_images/fr/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> traduction de nouveau en anglais

Lors de la conception et des tests de systèmes d’IA, nous devons veiller à ce qu’ils soient équitables et programmés de manière à ne pas prendre de décisions biaisées ou discriminatoires, décisions qu’il est également interdit aux êtres humains de prendre. Garantir l’équité dans l’IA et l’apprentissage automatique demeure un défi sociotechnique complexe. 

### Fiabilité et sécurité

Pour instaurer la confiance, les systèmes d’IA doivent être fiables, sûrs et cohérents dans des conditions normales comme inattendues. Il est important de savoir comment ils se comporteront dans diverses situations, en particulier dans les cas inhabituels. Lors de la création de solutions d’IA, il faut accorder une attention particulière à la manière de gérer une grande variété de situations susceptibles de se présenter. Par exemple, une voiture autonome doit donner la priorité absolue à la sécurité des personnes. L’IA qui pilote la voiture doit donc prendre en compte tous les scénarios possibles, comme la conduite de nuit, les orages ou les tempêtes de neige, les enfants qui traversent la rue en courant, les animaux domestiques, les travaux routiers, etc. La capacité d’un système d’IA à gérer de manière fiable et sûre une grande diversité de conditions reflète le degré d’anticipation dont le scientifique des données ou le développeur d’IA a fait preuve lors de la conception ou des tests du système.  

> [🎥 Cliquez ici pour regarder une vidéo : Fiabilité et sécurité de l’IA](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inclusion

Les systèmes d’IA devraient être conçus pour mobiliser et donner à chacun les moyens d’agir. Lors de la conception et de la mise en œuvre de systèmes d’IA, les scientifiques des données et les développeurs d’IA repèrent et éliminent les obstacles potentiels du système qui pourraient exclure involontairement certaines personnes. Par exemple, un milliard de personnes vivent avec un handicap dans le monde. Grâce aux progrès de l’IA, elles peuvent accéder plus facilement à un large éventail d’informations et de possibilités dans leur vie quotidienne. En éliminant les obstacles, on crée des possibilités d’innovation et de développement de produits d’IA offrant une meilleure expérience et profitant à tout le monde. 

> [🎥 Cliquez ici pour regarder une vidéo : Inclusion dans l’IA](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Sécurité et confidentialité 

Les systèmes d’IA devraient être sûrs et respecter la confidentialité des personnes. Les utilisateurs font moins confiance aux systèmes qui mettent en danger leur vie privée, leurs informations ou leur vie. Pour entraîner des modèles d’apprentissage automatique, nous nous appuyons sur des données afin d’obtenir les meilleurs résultats. Pour ce faire, il faut tenir compte de l’origine et de l’intégrité des données. Par exemple, les données ont-elles été fournies par les utilisateurs ou sont-elles accessibles au public ? Ensuite, lors du traitement des données, il est essentiel de développer des systèmes d’IA capables de protéger les informations confidentielles et de résister aux attaques. À mesure que l’IA se répand, la protection de la vie privée et la sécurisation des informations personnelles et professionnelles importantes deviennent plus essentielles et plus complexes. Les questions de confidentialité et de sécurité des données exigent une attention toute particulière dans le domaine de l’IA, car l’accès aux données est indispensable pour que les systèmes d’IA produisent des prévisions et des décisions exactes et éclairées concernant les personnes. 

> [🎥 Cliquez ici pour regarder une vidéo : Sécurité de l’IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- En tant que secteur, nous avons réalisé d’importants progrès en matière de confidentialité et de sécurité, notamment grâce à des réglementations comme le RGPD (Règlement général sur la protection des données). 
- Cependant, avec les systèmes d’IA, nous devons reconnaître la tension entre la nécessité de disposer de davantage de données personnelles pour rendre les systèmes plus personnalisés et efficaces, et le respect de la vie privée. 
- Tout comme lors de l’apparition des ordinateurs connectés à Internet, nous constatons également une forte augmentation du nombre de problèmes de sécurité liés à l’IA. 
- Dans le même temps, nous avons vu l’IA être utilisée pour améliorer la sécurité. Par exemple, la plupart des antivirus modernes s’appuient aujourd’hui sur des heuristiques fondées sur l’IA. 
- Nous devons veiller à ce que nos processus de science des données s’harmonisent avec les pratiques les plus récentes en matière de confidentialité et de sécurité. 


### Transparence
Les systèmes d’IA devraient être compréhensibles. Expliquer le comportement des systèmes d’IA et de leurs composants est un aspect essentiel de la transparence. Pour mieux comprendre ces systèmes, les parties prenantes doivent saisir comment et pourquoi ils fonctionnent afin de pouvoir repérer les problèmes de performance potentiels, les préoccupations liées à la sécurité et à la confidentialité, les biais, les pratiques d’exclusion ou les résultats involontaires. Nous estimons également que les personnes qui utilisent des systèmes d’IA devraient indiquer honnêtement et clairement quand, pourquoi et comment elles choisissent de les déployer, ainsi que leurs limites. Par exemple, si une banque utilise un système d’IA pour l’aider à prendre des décisions de crédit à la consommation, il est important d’examiner les résultats et de comprendre quelles données influencent les recommandations du système. Les gouvernements commencent à réglementer l’IA dans tous les secteurs ; les scientifiques des données et les organisations doivent donc expliquer si un système d’IA respecte les exigences réglementaires, en particulier lorsqu’un résultat est indésirable. 

> [🎥 Cliquez ici pour regarder une vidéo : Transparence de l’IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Les systèmes d’IA étant très complexes, il est difficile de comprendre leur fonctionnement et d’interpréter leurs résultats. 
- Ce manque de compréhension influe sur la façon dont ces systèmes sont gérés, exploités et documentés. 
- Plus important encore, ce manque de compréhension influe sur les décisions prises à partir des résultats produits par ces systèmes. 

### Responsabilisation 
 
Les personnes qui conçoivent et déploient des systèmes d’IA doivent être responsables du fonctionnement de ces systèmes. Cette responsabilité est particulièrement cruciale pour les technologies utilisées dans des domaines sensibles, comme la reconnaissance faciale. Récemment, la demande en technologies de reconnaissance faciale a augmenté, en particulier de la part des forces de l’ordre, qui voient dans ces technologies un moyen de retrouver des enfants disparus. Cependant, les gouvernements pourraient utiliser ces technologies pour mettre en péril les libertés fondamentales de leurs citoyens, par exemple en permettant la surveillance continue de personnes précises. Les scientifiques des données et les organisations doivent donc assumer la responsabilité des effets de leurs systèmes d’IA sur les individus et la société.

[![Un éminent chercheur en IA met en garde contre la surveillance de masse par reconnaissance faciale](../../../../translated_images/fr/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo : Mises en garde contre la surveillance de masse par reconnaissance faciale 

En définitive, l’une des grandes questions qui se posent à notre génération, la première à introduire l’IA dans la société, est de savoir comment faire en sorte que les ordinateurs restent responsables devant les personnes et que celles et ceux qui les conçoivent rendent des comptes à tous les autres.

## Évaluation d’impact 

Avant d’entraîner un modèle d’apprentissage automatique, il est important de réaliser une évaluation d’impact afin de comprendre l’objectif du système d’IA, son utilisation prévue, les lieux où il sera déployé et les personnes qui interagiront avec lui. Ces éléments sont utiles aux évaluateur(s) ou aux testeurs qui évaluent le système, afin de savoir quels facteurs prendre en compte pour repérer les risques potentiels et les conséquences attendues.

Voici les domaines à examiner lors d’une évaluation d’impact :

* **Effets négatifs sur les individus**.  Il est essentiel de connaître les restrictions ou les exigences, les utilisations non prises en charge et les limites connues qui nuisent aux performances du système, afin de veiller à ce qu’il ne soit pas utilisé d’une manière susceptible de nuire aux individus.
* **Exigences relatives aux données**.  Comprendre comment et où le système utilisera les données permet aux évaluateurs de déterminer les exigences relatives aux données dont il faut tenir compte (par exemple, les réglementations sur les données du RGPD ou de HIPAA). Il faut également vérifier que la source ou la quantité de données est suffisante pour l’entraînement.
* **Résumé de l’impact**.  Dresser la liste des préjudices potentiels susceptibles de résulter de l’utilisation du système. Tout au long du cycle de vie de l’apprentissage automatique, vérifier si les problèmes relevés sont atténués ou résolus.
* **Objectifs applicables** pour chacun des six principes fondamentaux. Évaluer si les objectifs de chaque principe sont atteints et s’il existe des lacunes.


## Débogage responsable de l’IA  

Tout comme le débogage d’une application logicielle, le débogage d’un système d’IA est un processus nécessaire pour repérer et résoudre les problèmes du système. De nombreux facteurs peuvent empêcher un modèle de fonctionner comme prévu ou de manière responsable. La plupart des mesures traditionnelles de performance des modèles sont des agrégats quantitatifs de leurs performances, qui ne suffisent pas pour analyser de quelle manière un modèle enfreint les principes de l’IA responsable. De plus, un modèle d’apprentissage automatique est une boîte noire, ce qui rend difficile la compréhension des facteurs à l’origine de ses résultats ou l’explication de ses erreurs. Plus loin dans ce cours, nous apprendrons à utiliser le tableau de bord de l’IA responsable pour faciliter le débogage des systèmes d’IA. Ce tableau de bord fournit aux scientifiques des données et aux développeurs d’IA un outil global leur permettant d’effectuer les opérations suivantes :

* **Analyse des erreurs**.  Repérer la répartition des erreurs du modèle susceptibles d’affecter l’équité ou la fiabilité du système.
* **Vue d’ensemble du modèle**. Repérer les écarts de performance du modèle entre différentes cohortes de données.
* **Analyse des données**.  Comprendre la répartition des données et repérer les biais potentiels dans les données susceptibles d’entraîner des problèmes d’équité, d’inclusion et de fiabilité.
* **Interprétabilité du modèle**. Comprendre les facteurs qui influent sur les prédictions du modèle. Cela permet d’expliquer le comportement du modèle, ce qui est important pour la transparence et la responsabilisation.


## 🚀 Défi 
 
Pour éviter dès le départ l’apparition de préjudices, nous devrions : 

- veiller à ce que les personnes travaillant sur les systèmes aient des parcours et des points de vue diversifiés 
- investir dans des jeux de données qui reflètent la diversité de notre société 
- développer de meilleures méthodes à toutes les étapes du cycle de vie de l’apprentissage automatique pour détecter et corriger les pratiques irresponsables en matière d’IA lorsqu’elles surviennent 

Réfléchissez à des situations réelles où le manque de fiabilité d’un modèle est manifeste lors de sa création et de son utilisation. Quels autres éléments devrions-nous prendre en compte ? 

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Révision et étude autonome 
 
Dans cette leçon, vous avez découvert quelques notions de base sur l’équité et l’iniquité dans l’apprentissage automatique.  
 
Regardez cet atelier pour approfondir ces sujets : 

- Vers une IA responsable : mettre les principes en pratique, par Besmira Nushi, Mehrnoosh Sameki et Amit Sharma

[![Boîte à outils d’IA responsable : un framework open source pour créer une IA responsable](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo : « Boîte à outils d’IA responsable : un framework open source pour créer une IA responsable », par Besmira Nushi, Mehrnoosh Sameki et Amit Sharma

À lire également : 

- Centre de ressources de Microsoft sur l’IA responsable : [Ressources sur l’IA responsable – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Groupe de recherche FATE de Microsoft : [FATE : équité, responsabilité, transparence et éthique en IA – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox : 

- [Dépôt GitHub de Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Découvrez les outils d’Azure Machine Learning pour garantir l’équité :

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Exercice

[Explorer RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->