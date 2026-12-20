# Modelos de agrupamento para aprendizagem automática

O agrupamento é uma tarefa de aprendizagem automática que procura encontrar objetos semelhantes entre si e reuni-los em grupos chamados agrupamentos. O que distingue o agrupamento de outras abordagens de aprendizagem automática é o facto de tudo acontecer automaticamente; na verdade, é justo dizer que é o oposto da aprendizagem supervisionada.

## Tema regional: modelos de agrupamento para os gostos musicais do público nigeriano 🎧

O público nigeriano tem gostos musicais diversificados. Utilizando dados extraídos do Spotify (inspirados em [este artigo](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), vamos analisar algumas músicas populares na Nigéria. Este conjunto de dados inclui informações sobre a pontuação de «dançabilidade» de várias músicas, a «acusticidade», o volume, a «oralidade», a popularidade e a energia. Será interessante descobrir padrões nestes dados!

![Um gira-discos](../../../translated_images/pt-PT/turntable.f2b86b13c53302dc.webp)

> Fotografia de <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> no <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
Nesta série de lições, irá descobrir novas formas de analisar dados utilizando técnicas de agrupamento. O agrupamento é particularmente útil quando o conjunto de dados não tem etiquetas. Se tiver etiquetas, as técnicas de classificação, como as que aprendeu em lições anteriores, poderão ser mais úteis. Mas, nos casos em que pretende agrupar dados sem etiquetas, o agrupamento é uma excelente forma de descobrir padrões.

> Existem ferramentas úteis de baixo código que podem ajudar a aprender a trabalhar com modelos de agrupamento. Experimente [o Azure ML para esta tarefa](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Lições

1. [Introdução ao agrupamento](1-Visualize/README.md)
2. [Agrupamento K-Means](2-K-Means/README.md)

## Créditos

Estas lições foram escritas com 🎶 por [Jen Looper](https://www.twitter.com/jenlooper) com revisões úteis de [Rishit Dagli](https://twitter.com/rishit_dagli) e [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

O [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) conjunto de dados foi obtido no Kaggle, a partir de dados extraídos do Spotify.

Entre os exemplos úteis de K-Means que ajudaram a criar esta lição incluem-se esta [exploração de íris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), este [caderno introdutório](https://www.kaggle.com/prashant111/k-means-clustering-with-python), e um exemplo hipotético de uma ONG, criado pelo utilizador do Kaggle ankandash, que já não está disponível.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->