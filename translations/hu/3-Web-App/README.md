# Készíts webalkalmazást ML-modelled használatához

A tananyag ezen részében egy alkalmazott gépi tanulási témával ismerkedhetsz meg: hogyan mentsd el a Scikit-learn-modelledet olyan fájlként, amely webalkalmazásban előrejelzések készítésére használható. Miután elmentetted a modellt, megtanulod, hogyan használhatod egy Flaskkel készített webalkalmazásban. Először egy, az UFO-észlelésekről szóló adatok felhasználásával modellt készítesz! Ezután olyan webalkalmazást készítesz, amelybe megadhatod a másodpercek számát, valamint egy földrajzi szélességi és hosszúsági értéket, hogy előrejelezze, melyik országból jelentettek UFO-észlelést.

![UFO-parkoló](../../../translated_images/hu/ufo.9e787f5161da9d4d.webp)

A fénykép készítője <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> az <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Tananyagok

1. [Webalkalmazás készítése](1-Web-App/README.md)

## Köszönetnyilvánítás

A „Webalkalmazás készítése” című leckét ♥️ írta [Jen Looper](https://twitter.com/jenlooper).

♥️ A kvízeket Rohan Raj készítette.

Az adatkészlet a National UFO Reporting Centernek bejelentett UFO-észleléseket tartalmazza (NUFORC). Eredetileg a következő oldalon tették közzé: [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (archivált példány), és ez a tároló is tartalmazza a következő néven: [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

A webalkalmazás architektúráját részben az ő munkája ihlette: [Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->