# Byg en webapp, der bruger din ML-model

I dette afsnit af pensum bliver du introduceret til et anvendt ML-emne: hvordan du gemmer din Scikit-learn-model som en fil, der kan bruges til at lave forudsigelser i en webapplikation. Når modellen er gemt, lærer du at bruge den i en webapp, der er bygget med Flask. Først opretter du en model med data om UFO-observationer! Derefter bygger du en webapp, hvor du kan indtaste et antal sekunder samt en bredde- og længdegrad for at forudsige, hvilket land der har indberettet en UFO-observation.

![UFO-parkering](../../../translated_images/da/ufo.9e787f5161da9d4d.webp)

Foto af <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> på <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Lektioner

1. [Byg en webapp](1-Web-App/README.md)

## Bidragydere

»Byg en webapp« er skrevet med ♥️ af [Jen Looper](https://twitter.com/jenlooper).

♥️ Quizzerne er skrevet af Rohan Raj.

Datasættet indeholder UFO-observationer indberettet til National UFO Reporting Center (NUFORC). Det blev oprindeligt offentliggjort på [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (arkiveret kopi), og dette repository indeholder det som [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Webappens arkitektur er delvist inspireret af [Abhinav Sagars arbejde](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->