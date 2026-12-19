# Modèles de regroupement pour l’apprentissage automatique

Le regroupement est une tâche d’apprentissage automatique qui consiste à trouver des objets qui se ressemblent et à les réunir en groupes appelés clusters. Ce qui distingue le regroupement des autres approches d’apprentissage automatique, c’est qu’il se fait automatiquement. En fait, on peut dire que c’est le contraire de l’apprentissage supervisé.

## Thème régional : les modèles de regroupement appliqués aux goûts musicaux du public nigérian 🎧

Le public nigérian est diversifié et ses goûts musicaux le sont tout autant. À partir de données extraites de Spotify (inspiré de [cet article](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), examinons quelques morceaux populaires au Nigeria. Cet ensemble de données comprend des informations sur le score de « dansabilité » de différentes chansons, leur « acoustique », leur volume sonore, leur « caractère parlé », leur popularité et leur énergie. Il sera intéressant de découvrir les tendances qui se dégagent de ces données!

![Une platine](../../../translated_images/fr/turntable.f2b86b13c53302dc.webp)

> Photo de <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> sur <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
Dans cette série de leçons, vous découvrirez de nouvelles façons d’analyser des données à l’aide de techniques de regroupement. Le regroupement est particulièrement utile lorsque votre ensemble de données ne comporte pas d’étiquettes. S’il en comporte, les techniques de classification, comme celles que vous avez découvertes dans les leçons précédentes, peuvent être plus utiles. Mais lorsqu’il s’agit de regrouper des données non étiquetées, le regroupement est un excellent moyen de découvrir des tendances.

> Il existe des outils low-code utiles qui peuvent vous aider à apprendre à travailler avec des modèles de regroupement. Essayez [Azure ML pour cette tâche](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Leçons

1. [Introduction au regroupement](1-Visualize/README.md)
2. [Regroupement K-Means](2-K-Means/README.md)

## Crédits

Ces leçons ont été rédigées avec 🎶 par [Jen Looper](https://www.twitter.com/jenlooper) et relues avec soin par [Rishit Dagli](https://twitter.com/rishit_dagli) et [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

Le jeu de données [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) a été obtenu sur Kaggle à partir de données extraites de Spotify.

Parmi les exemples utiles de K-Means qui ont contribué à la création de cette leçon, on trouve cette [exploration des iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), ce [notebook d’introduction](https://www.kaggle.com/prashant111/k-means-clustering-with-python), ainsi qu’un exemple hypothétique d’ONG proposé par l’utilisateur Kaggle ankandash, qui n’est plus disponible.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->