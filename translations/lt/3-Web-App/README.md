# Sukurkite žiniatinklio programą savo ML modeliui naudoti

Šioje mokymo programos dalyje susipažinsite su praktine mašininio mokymosi tema: kaip išsaugoti Scikit-learn modelį faile, kurį galima naudoti prognozėms žiniatinklio programoje. Išsaugoję modelį, išmoksite jį naudoti Flask sukurtoje žiniatinklio programoje. Pirmiausia sukursite modelį naudodami duomenis apie NSO stebėjimus! Tada sukursite žiniatinklio programą, kurioje galėsite įvesti sekundžių skaičių, platumos ir ilgumos reikšmes, kad būtų galima nuspėti, kuri šalis pranešė apie pastebėtą NSO.

![NSO stovėjimo aikštelė](../../../translated_images/lt/ufo.9e787f5161da9d4d.webp)

Nuotraukos autorius <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> svetainėje <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Pamokos

1. [Sukurkite žiniatinklio programą](1-Web-App/README.md)

## Padėka

„Sukurkite žiniatinklio programą“ parašė su ♥️ [Jen Looper](https://twitter.com/jenlooper).

♥️ Viktorinas parašė Rohan Raj.

Duomenų rinkinyje pateikiami Nacionaliniam NSO pranešimų centrui pateikti pranešimai apie NSO stebėjimus (NUFORC). Iš pradžių jis buvo paskelbtas svetainėje [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (archyvuota kopija), o šiame saugyklos projekte jis pateikiamas kaip [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Žiniatinklio programos architektūra iš dalies pasiūlyta remiantis [Abhinav Sagar darbu](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->