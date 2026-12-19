# Bouw een webapp om je ML-model te gebruiken

In dit deel van het curriculum maak je kennis met een toegepast ML-onderwerp: hoe je je Scikit-learn-model opslaat als een bestand dat kan worden gebruikt om voorspellingen te doen in een webapplicatie. Nadat het model is opgeslagen, leer je hoe je het gebruikt in een webapp die is gebouwd met Flask. Eerst maak je een model met gegevens die volledig over UFO-waarnemingen gaan! Vervolgens bouw je een webapp waarin je een aantal seconden en een breedte- en lengtegraad kunt invoeren om te voorspellen welk land melding heeft gemaakt van een UFO-waarneming.

![UFO-parkeerplaats](../../../translated_images/nl/ufo.9e787f5161da9d4d.webp)

Foto van <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> op <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Lessen

1. [Een webapp bouwen](1-Web-App/README.md)

## Met dank aan

‘Een webapp bouwen’ is geschreven met ♥️ door [Jen Looper](https://twitter.com/jenlooper).

♥️ De quizzen zijn geschreven door Rohan Raj.

De dataset bevat UFO-waarnemingen die zijn gemeld bij het National UFO Reporting Center (NUFORC). De dataset werd oorspronkelijk gepubliceerd op [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (gearchiveerde kopie), en deze repository bevat de dataset als [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

De architectuur van de webapp is deels geïnspireerd door het werk van [Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->