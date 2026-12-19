# Klyngemodeller til maskinlæring

Klyngedannelse er en maskinlæringsopgave, hvor man forsøger at finde objekter, der ligner hinanden, og gruppere dem i grupper, der kaldes klynger. Det, der adskiller klyngedannelse fra andre tilgange inden for maskinlæring, er, at tingene foregår automatisk. Faktisk er det rimeligt at sige, at det er det modsatte af superviseret læring.

## Regionalt emne: klyngemodeller til et nigeriansk publikums musiksmag 🎧

Nigerias mangfoldige publikum har en mangfoldig musiksmag. Med data indsamlet fra Spotify (inspireret af [denne artikel](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), lad os se på noget musik, der er populær i Nigeria. Dette datasæt indeholder data om forskellige sanges score for 'danceability', 'acousticness', lydstyrke, 'speechiness', popularitet og energi. Det bliver interessant at finde mønstre i disse data!

![En grammofon](../../../translated_images/da/turntable.f2b86b13c53302dc.webp)

> Foto af <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> på <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
I denne serie af lektioner lærer du nye måder at analysere data på ved hjælp af klyngeteknikker. Klyngedannelse er særligt nyttig, når dit datasæt mangler etiketter. Hvis det har etiketter, kan klassifikationsteknikker som dem, du lærte om i tidligere lektioner, være mere nyttige. Men når du vil gruppere data uden etiketter, er klyngedannelse en god måde at finde mønstre på.

> Der findes nyttige værktøjer med lidt eller ingen kode, som kan hjælpe dig med at lære at arbejde med klyngemodeller. Prøv [Azure ML til denne opgave](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Lektioner

1. [Introduktion til klyngedannelse](1-Visualize/README.md)
2. [K-means-klyngedannelse](2-K-Means/README.md)

## Bidragydere

Disse lektioner er skrevet med 🎶 af [Jen Looper](https://www.twitter.com/jenlooper) med nyttige anmeldelser fra [Rishit Dagli](https://twitter.com/rishit_dagli) og [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

Datasættet [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) blev hentet fra Kaggle og består af data indsamlet fra Spotify.

Nyttige K-means-eksempler, der hjalp med at udarbejde denne lektion, omfatter dette [iris-undersøgelseseksempel](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), denne [introducerende notesbog](https://www.kaggle.com/prashant111/k-means-clustering-with-python), og et hypotetisk NGO-eksempel fra Kaggle-brugeren ankandash, som ikke længere er tilgængeligt.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->