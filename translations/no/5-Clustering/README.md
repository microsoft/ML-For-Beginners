# Klyngemodeller for maskinlæring

Klynging er en maskinlæringsoppgave der man prøver å finne objekter som ligner på hverandre, og gruppere dem i grupper kalt klynger. Det som skiller klynging fra andre tilnærminger innen maskinlæring, er at ting skjer automatisk. Faktisk er det rimelig å si at det er det motsatte av veiledet læring.

## Regionalt tema: klyngemodeller for en nigeriansk målgruppes musikksmak 🎧

Nigerias mangfoldige publikum har mangfoldig musikksmak. Ved hjelp av data hentet fra Spotify (inspirert av [denne artikkelen](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), la oss se på noe av musikken som er populær i Nigeria. Dette datasettet inneholder data om ulike låters poengsum for «dansbarhet», «akustiskhet», lydstyrke, «talelikhet», popularitet og energi. Det blir interessant å oppdage mønstre i disse dataene!

![En platespiller](../../../translated_images/no/turntable.f2b86b13c53302dc.webp)

> Foto av <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> på <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
I denne leksjonsserien vil du oppdage nye måter å analysere data på ved hjelp av klyngeteknikker. Klynging er spesielt nyttig når datasettet ditt mangler etiketter. Hvis det har etiketter, kan klassifiseringsteknikker som dem du lærte om i tidligere leksjoner, være mer nyttige. Men når du ønsker å gruppere data uten etiketter, er klynging en flott måte å oppdage mønstre på.

> Det finnes nyttige verktøy med lite kode som kan hjelpe deg med å lære om bruk av klyngemodeller. Prøv [Azure ML til denne oppgaven](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Leksjoner

1. [Introduksjon til klynging](1-Visualize/README.md)
2. [Klynging med K-Means](2-K-Means/README.md)

## Bidragsytere

Disse leksjonene ble skrevet med 🎶 av [Jen Looper](https://www.twitter.com/jenlooper) med nyttige gjennomlesninger av [Rishit Dagli](https://twitter.com/rishit_dagli) og [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

Datasettet [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) ble hentet fra Kaggle og består av data skrapet fra Spotify.

Nyttige K-Means-eksempler som bidro til å lage denne leksjonen, omfatter denne [utforskningen av irisdata](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), denne [innledende notatboken](https://www.kaggle.com/prashant111/k-means-clustering-with-python), og et hypotetisk eksempel på en NGO laget av Kaggle-brukeren ankandash, som ikke lenger er tilgjengelig.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->