# Clusteringmodellen voor machine learning

Clustering is een machine-learningtaak waarbij wordt gezocht naar objecten die op elkaar lijken, om ze vervolgens in groepen, clusters genoemd, in te delen. Wat clustering onderscheidt van andere benaderingen in machine learning, is dat alles automatisch gebeurt; je zou zelfs kunnen zeggen dat het het tegenovergestelde is van supervised learning.

## Regionaal onderwerp: clusteringmodellen voor de muzieksmaak van een Nigeriaans publiek 🎧

Het diverse publiek van Nigeria heeft uiteenlopende muzieksmaken. Met gegevens die van Spotify zijn geschraapt (geïnspireerd door [dit artikel](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), bekijken we enkele muziekstukken die populair zijn in Nigeria. Deze dataset bevat gegevens over de 'danceability'-score, 'acousticness', luidheid, 'speechiness', populariteit en energie van verschillende nummers. Het wordt interessant om patronen in deze gegevens te ontdekken!

![Een platenspeler](../../../translated_images/nl/turntable.f2b86b13c53302dc.webp)

> Foto van <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> op <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
In deze lessenreeks ontdek je nieuwe manieren om gegevens te analyseren met behulp van clusteringtechnieken. Clustering is vooral nuttig wanneer je dataset geen labels bevat. Als er wel labels zijn, zijn classificatietechnieken zoals je die in eerdere lessen hebt geleerd mogelijk nuttiger. Maar als je gegevens zonder labels wilt groeperen, is clustering een uitstekende manier om patronen te ontdekken.

> Er zijn handige low-codehulpmiddelen waarmee je kunt leren werken met clusteringmodellen. Probeer [Azure ML voor deze taak](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Lessen

1. [Inleiding tot clustering](1-Visualize/README.md)
2. [K-Means-clustering](2-K-Means/README.md)

## Colofon

Deze lessen zijn met 🎶 geschreven door [Jen Looper](https://www.twitter.com/jenlooper) met nuttige beoordelingen van [Rishit Dagli](https://twitter.com/rishit_dagli) en [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

De [dataset Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) is afkomstig van Kaggle en is samengesteld uit gegevens die van Spotify zijn geschraapt.

Nuttige K-Means-voorbeelden die hebben geholpen bij het maken van deze les zijn onder andere deze [verkenning van irisgegevens](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), dit [inleidende notebook](https://www.kaggle.com/prashant111/k-means-clustering-with-python), en een hypothetisch voorbeeld van een ngo door Kaggle-gebruiker ankandash dat niet langer beschikbaar is.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->