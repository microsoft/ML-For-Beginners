# Modelos de agrupamento para aprendizado de máquina

O agrupamento é uma tarefa de aprendizado de máquina que busca encontrar objetos semelhantes entre si e reuni-los em grupos chamados clusters. O que diferencia o agrupamento de outras abordagens de aprendizado de máquina é que tudo acontece automaticamente; na verdade, podemos dizer que ele é o oposto do aprendizado supervisionado.

## Tema regional: modelos de agrupamento para os gostos musicais do público nigeriano 🎧

O público diversificado da Nigéria tem gostos musicais variados. Usando dados extraídos do Spotify, inspirados por (inspirado por [este artigo](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), vamos conferir algumas músicas populares na Nigéria. Este conjunto de dados inclui informações sobre a pontuação de “dançabilidade” de várias músicas, “acusticidade”, volume, “presença de fala”, popularidade e energia. Será interessante descobrir padrões nesses dados!

![Uma vitrola](../../../translated_images/pt-BR/turntable.f2b86b13c53302dc.webp)

> Foto de <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> no <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
Nesta série de aulas, você vai descobrir novas maneiras de analisar dados usando técnicas de agrupamento. O agrupamento é particularmente útil quando seu conjunto de dados não tem rótulos. Se ele tiver rótulos, técnicas de classificação, como as que você aprendeu em aulas anteriores, podem ser mais úteis. Mas, quando você quiser agrupar dados sem rótulos, o agrupamento é uma ótima maneira de descobrir padrões.

> Há ferramentas úteis de baixo código que podem ajudar você a aprender a trabalhar com modelos de agrupamento. Experimente [o Azure ML para esta tarefa](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Aulas

1. [Introdução ao agrupamento](1-Visualize/README.md)
2. [Agrupamento K-Means](2-K-Means/README.md)

## Créditos

Estas aulas foram escritas com 🎶 por [Jen Looper](https://www.twitter.com/jenlooper) com revisões úteis de [Rishit Dagli](https://twitter.com/rishit_dagli) e [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

O conjunto de dados [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) foi obtido no Kaggle e extraído do Spotify.

Entre os exemplos úteis de K-Means que ajudaram na criação desta aula estão esta [exploração do conjunto de dados iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), este [notebook introdutório](https://www.kaggle.com/prashant111/k-means-clustering-with-python)e um exemplo hipotético de ONG, criado pelo usuário do Kaggle ankandash, que não está mais disponível.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->