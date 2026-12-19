# Bygg en webbapp för att använda din ML-modell

I det här avsnittet av kursplanen får du en introduktion till ett tillämpat ML-ämne: hur du sparar din Scikit-learn-modell som en fil som kan användas för att göra förutsägelser i en webbapplikation. När modellen har sparats får du lära dig hur du använder den i en webbapp byggd med Flask. Först skapar du en modell med hjälp av data om UFO-observationer! Sedan bygger du en webbapp där du kan ange ett antal sekunder samt latitud och longitud för att förutsäga vilket land som rapporterade en UFO-observation.

![UFO-parkering](../../../translated_images/sv/ufo.9e787f5161da9d4d.webp)

Foto av <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> på <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Lektioner

1. [Bygg en webbapp](1-Web-App/README.md)

## Erkännanden

”Bygg en webbapp” skrevs med ♥️ av [Jen Looper](https://twitter.com/jenlooper).

♥️ Frågorna skrevs av Rohan Raj.

Datamängden innehåller UFO-observationer som rapporterats till National UFO Reporting Center (NUFORC). Den publicerades ursprungligen på [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (arkiverad kopia), och det här kodförrådet innehåller den som [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Webbappens arkitektur föreslogs delvis av [Abhinav Sagars arbete](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->