# Bygg en nettapp for å bruke ML-modellen din

I denne delen av læreplanen blir du introdusert for et anvendt ML-emne: hvordan du lagrer Scikit-learn-modellen din som en fil som kan brukes til å lage prediksjoner i en nettapplikasjon. Når modellen er lagret, lærer du hvordan du bruker den i en nettapp bygget med Flask. Først lager du en modell med data om UFO-observasjoner! Deretter bygger du en nettapp som lar deg angi et antall sekunder, en breddegrad og en lengdegrad for å forutsi hvilket land som rapporterte at de hadde sett en UFO.

![UFO-parkering](../../../translated_images/no/ufo.9e787f5161da9d4d.webp)

Foto av <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> på <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Leksjoner

1. [Bygg en nettapp](1-Web-App/README.md)

## Krediteringer

«Bygg en nettapp» ble skrevet med ♥️ av [Jen Looper](https://twitter.com/jenlooper).

♥️ Spørreoppgavene ble skrevet av Rohan Raj.

Datasettet inneholder UFO-observasjoner rapportert til (NUFORC). Det ble opprinnelig publisert på [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (arkivert kopi), og dette repositoriet inneholder det som [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Nettappens arkitektur er delvis basert på arbeidet til [Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->