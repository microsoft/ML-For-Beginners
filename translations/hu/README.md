[![GitHub-licenc](https://img.shields.io/github/license/microsoft/ML-For-Beginners.svg)](https://github.com/microsoft/ML-For-Beginners/blob/master/LICENSE)
[![GitHub-közreműködők](https://img.shields.io/github/contributors/microsoft/ML-For-Beginners.svg)](https://GitHub.com/microsoft/ML-For-Beginners/graphs/contributors/)
[![GitHub-problémák](https://img.shields.io/github/issues/microsoft/ML-For-Beginners.svg)](https://GitHub.com/microsoft/ML-For-Beginners/issues/)
[![GitHub-pull requestek](https://img.shields.io/github/issues-pr/microsoft/ML-For-Beginners.svg)](https://GitHub.com/microsoft/ML-For-Beginners/pulls/)
[![Várjuk a pull requesteket](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square)](http://makeapullrequest.com)

[![GitHub-megfigyelők](https://img.shields.io/github/watchers/microsoft/ML-For-Beginners.svg?style=social&label=Watch)](https://GitHub.com/microsoft/ML-For-Beginners/watchers/)
[![GitHub-forkok](https://img.shields.io/github/forks/microsoft/ML-For-Beginners.svg?style=social&label=Fork)](https://GitHub.com/microsoft/ML-For-Beginners/network/)
[![GitHub-csillagok](https://img.shields.io/github/stars/microsoft/ML-For-Beginners.svg?style=social&label=Star)](https://GitHub.com/microsoft/ML-For-Beginners/stargazers/)

### 🌐 Többnyelvű támogatás

#### A fordításokat karbantartja: [Co-op Translator](https://github.com/Azure/co-op-translator)

<!-- CO-OP TRANSLATOR LANGUAGES TABLE START -->
[arab](../ar/README.md) | [bengáli](../bn/README.md) | [bolgár](../bg/README.md) | [burmai (mianmari)](../my/README.md) | [kínai (egyszerűsített)](../zh-CN/README.md) | [kínai (hagyományos, hongkongi)](../zh-HK/README.md) | [kínai (hagyományos, makaói)](../zh-MO/README.md) | [kínai (hagyományos, tajvani)](../zh-TW/README.md) | [horvát](../hr/README.md) | [cseh](../cs/README.md) | [dán](../da/README.md) | [holland](../nl/README.md) | [észt](../et/README.md) | [finn](../fi/README.md) | [francia](../fr/README.md) | [német](../de/README.md) | [görög](../el/README.md) | [héber](../he/README.md) | [hindi](../hi/README.md) | [magyar](./README.md) | [indonéz](../id/README.md) | [olasz](../it/README.md) | [japán](../ja/README.md) | [kannada](../kn/README.md) | [khmer](../km/README.md) | [koreai](../ko/README.md) | [litván](../lt/README.md) | [maláj](../ms/README.md) | [malajálam](../ml/README.md) | [maráthi](../mr/README.md) | [nepáli](../ne/README.md) | [nigériai pidzsin](../pcm/README.md) | [norvég](../no/README.md) | [perzsa (fárszi)](../fa/README.md) | [lengyel](../pl/README.md) | [portugál (brazíliai)](../pt-BR/README.md) | [portugál (portugáliai)](../pt-PT/README.md) | [pandzsábi (gurmukhi)](../pa/README.md) | [román](../ro/README.md) | [orosz](../ru/README.md) | [szerb (cirill)](../sr/README.md) | [szlovák](../sk/README.md) | [szlovén](../sl/README.md) | [spanyol](../es/README.md) | [szuahéli](../sw/README.md) | [svéd](../sv/README.md) | [tagalog (filippínó)](../tl/README.md) | [tamil](../ta/README.md) | [telugu](../te/README.md) | [thai](../th/README.md) | [török](../tr/README.md) | [ukrán](../uk/README.md) | [urdu](../ur/README.md) | [vietnámi](../vi/README.md)

> **Helyi klónozás előnyben?**
>
> Ez a tárház több mint 50 nyelvű fordítást tartalmaz, ami jelentősen növeli a letöltés méretét. A fordítások nélküli klónozáshoz használjon sparse checkoutot:
>
> **Bash / macOS / Linux:**
> ```bash
> git clone --filter=blob:none --sparse https://github.com/microsoft/ML-For-Beginners.git
> cd ML-For-Beginners
> git sparse-checkout set --no-cone '/*' '!translations' '!translated_images'
> ```
>
> **CMD (Windows):**
> ```cmd
> git clone --filter=blob:none --sparse https://github.com/microsoft/ML-For-Beginners.git
> cd ML-For-Beginners
> git sparse-checkout set --no-cone "/*" "!translations" "!translated_images"
> ```
>
> Így mindent megkap, amire a kurzus elvégzéséhez szüksége van, és sokkal gyorsabban letöltheti.
<!-- CO-OP TRANSLATOR LANGUAGES TABLE END -->

#### Csatlakozzon közösségünkhöz

[![Microsoft Foundry Discord](https://dcbadge.limes.pink/api/server/nTYy5BXMWG)](https://discord.gg/nTYy5BXMWG)

Folyamatban van a Discordon az AI-val való tanulásról szóló sorozatunk. Tudjon meg többet, és csatlakozzon hozzánk a [Tanulás AI-val sorozathoz](https://aka.ms/learnwithai/discord) 2025. szeptember 18. és 30. között. Tippeket és trükköket kaphat a GitHub Copilot adattudományi használatához.

![Tanulás AI-val sorozat](../../translated_images/hu/3.9b58fd8d6c373c20.webp)

# Gépi tanulás kezdőknek – tanterv

> 🌍 Utazzon velünk körbe a világon, miközben a gépi tanulást a világ kultúráin keresztül fedezzük fel 🌍

A Microsoft felhőszakértői örömmel kínálnak egy 12 hetes, 26 leckéből álló tantervet, amely teljes egészében a **gépi tanulásról**. Ebben a tantervben megismerheti azt, amit olykor **klasszikus gépi tanulásnak**, neveznek, elsősorban a Scikit-learn könyvtár használatával, a mélytanulás kihagyásával, amelyet a következő tantervünk mutat be: [AI kezdőknek tanterv](https://aka.ms/ai4beginners). Ezeket a leckéket egészítse ki a [Adattudomány kezdőknek tantervünkkel](https://aka.ms/ds4beginners)is!

Utazzon velünk a világ körül, miközben ezeket a klasszikus módszereket a világ számos területéről származó adatokra alkalmazzuk. Minden lecke előzetes és utólagos kvízt, a lecke elvégzését segítő írásos útmutatót, megoldást, feladatot és még sok mást tartalmaz. Projektalapú pedagógiánk révén alkotás közben tanulhat, ami bizonyítottan segít az új ismeretek tartós elsajátításában.

**✍️ Szívből köszönjük szerzőinknek** Jen Loopernek, Stephen Howellnek, Francesca Lazzerinek, Tomomi Imurának, Cassie Breviunak, Dmitry Soshnikovnak, Chris Noringnak, Anirban Mukherjeenek, Ornella Altunyannak, Ruth Yakubunak és Amy Boydnak

**🎨 Köszönjük illusztrátorainknak is** Tomomi Imurának, Dasani Madipallinak és Jen Loopernek

**🙏 Külön köszönet illeti a Microsoft Student Ambassador szerzőit, lektorait és tartalomkészítőit**, különösen Rishit Daglit, Muhammad Sakib Khan Inant, Rohan Rajt, Alexandru Petrescut, Abhishek Jaiswalt, Nawrin Tabassumot, Ioan Samuilát és Snigdha Agarwalt

**🤩 Külön köszönet a Microsoft Student Ambassadoroknak, Eric Wanjau-nak, Jasleen Sondhinak és Vidushi Guptának az R-leckékért!**

# Kezdő lépések

Kövesse az alábbi lépéseket:
1. **Forkolja a tárházat**: Kattintson az oldal jobb felső sarkában található „Fork” gombra.
2. **Klónozza a tárházat**:   `git clone https://github.com/microsoft/ML-For-Beginners.git`

> 💡 **Gyors kezdési tipp:** Szeretne böngészőben nekikezdeni, helyi Python-telepítés nélkül? Használja a [GitHub Codespaces szolgáltatást](https://github.com/features/codespaces) felhőalapú fejlesztői környezet létrehozásához a forkjához. Nyissa meg a zöld **Code** menüt, válassza a **Codespaces**, lehetőséget, majd hozzon létre egy codespace-t; szükség szerint telepítse benne az egyes leckékhez szükséges függőségeket.

> [a kurzus összes további segédanyagát a Microsoft Learn gyűjteményünkben találja](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)

> 🔧 **Segítségre van szüksége??** Tekintse meg a [hibaelhárítási útmutatónkat](TROUBLESHOOTING.md) a telepítéssel, beállítással és a leckék futtatásával kapcsolatos gyakori problémák megoldásához.


**[Diákok](https://aka.ms/student-page)**, a tanterv használatához forkold az egész tárházat a saját GitHub-fiókodba, és végezd el a gyakorlatokat önállóan vagy csoportban:

- Kezdd az előadás előtti kvízzel.
- Olvasd el az előadást, és végezd el a tevékenységeket; minden tudásellenőrző pontnál állj meg, és gondold át a tanultakat.
- Próbáld meg a leckék megértésével létrehozni a projekteket, ne a megoldáskód futtatásával; a kód azonban elérhető a `/solution` mappákban, minden projektközpontú leckében.
- Töltsd ki az előadás utáni kvízt.
- Teljesítsd a kihívást.
- Végezd el a feladatot.
- Egy leckecsoport befejezése után keresd fel a [vitafórumot](https://github.com/microsoft/ML-For-Beginners/discussions) és „tanulj hangosan” a megfelelő PAT-rubrika kitöltésével. A PAT (Progress Assessment Tool) egy rubrika, amelynek kitöltésével tovább mélyítheted a tanulásodat. Mások PAT-jeire is reagálhatsz, hogy együtt tanulhassunk.

> További tanuláshoz javasoljuk az alábbi [Microsoft Learn](https://docs.microsoft.com/en-us/users/jenlooper-2911/collections/k7o7tg1gp306q4?WT.mc_id=academic-77952-leestott) modulok és tanulási útvonalak követését.

**Oktatók**, számára [néhány javaslatot is mellékeltünk](for-teachers.md) a tanterv felhasználásához.

---

## Videós bemutatók

Néhány lecke rövid videóként is elérhető. Ezeket megtalálja a leckékbe ágyazva, vagy a [Microsoft Developer YouTube-csatornájának ML for Beginners lejátszási listáján](https://aka.ms/ml-beginners-videos) az alábbi képre kattintva.

[![ML for Beginners banner](../../translated_images/hu/ml-for-beginners-video-banner.63f694a100034bc6.webp)](https://aka.ms/ml-beginners-videos)

---

## Ismerje meg a csapatot

[![Promóciós videó](../../images/ml.gif)](https://youtu.be/Tj1XWrDSYJU)

**GIF készítője:** [Mohit Jaisal](https://linkedin.com/in/mohitjaisal)

> 🎥 Kattintson a fenti képre, ha videót szeretne nézni a projektről és az alkotóiról!

---

## Pedagógia

A tanterv összeállításakor két pedagógiai alapelvet választottunk: legyen gyakorlati **projektalapú** és tartalmazzon **gyakori kvízeket.**. Emellett a tantervnek közös **témája** is van, amely összefogja azt.

Ha a tartalom összhangban van a projektekkel, a tanulási folyamat érdekesebbé válik a diákok számára, és az ismeretek tartósabban megmaradnak. Emellett az óra előtti, alacsony téttel járó kvíz ráhangolja a diákokat a téma tanulására, míg az óra utáni második kvíz segíti a tanultak további megőrzését. Ezt a tantervet rugalmasra és szórakoztatóra terveztük, ezért teljes egészében vagy részleteiben is elvégezhető. A projektek egyszerűek, majd a 12 hetes ciklus végére egyre összetettebbé válnak. A tanterv a gépi tanulás valós alkalmazásait bemutató utószót is tartalmaz, amely használható extra kredit megszerzéséhez vagy vitaindítóként.

> Tekintse meg [magatartási kódexünket](CODE_OF_CONDUCT.md), [a közreműködésről szóló útmutatót](CONTRIBUTING.md), [a fordításokat](..)és [a hibaelhárítási útmutatót](TROUBLESHOOTING.md) tartalmazó irányelveinket. Örömmel fogadjuk építő jellegű visszajelzését!

## Minden lecke tartalmaz

- opcionális jegyzetvázlatot
- opcionális kiegészítő videót
- videós bemutatót (csak egyes leckékhez)
- [előadás előtti ráhangoló kvízt](https://ff-quizzes.netlify.app/en/ml/)
- írásos leckét
- projektalapú leckék esetén lépésről lépésre szóló útmutatót a projekt elkészítéséhez
- tudásellenőrző kérdéseket
- kihívást
- kiegészítő olvasnivalót
- feladatot
- [előadás utáni kvízt](https://ff-quizzes.netlify.app/en/ml/)

> **Megjegyzés a nyelvekről**: Ezek a leckék főként Pythonban készültek, de sok R-ben is elérhető. Egy R-lecke elvégzéséhez lépjen a `/solution` mappába, és keresse az R-leckéket. Ezek .rmd kiterjesztésűek, ami egy **R Markdown** fájlt jelöl, amely egyszerűen úgy határozható meg, mint `code chunks` (R vagy más nyelvek kódjának beágyazása) és egy `YAML header` (olyan elem, amely meghatározza a kimenetek, például a PDF formázását) egy `Markdown document`. Ez kiváló adat-tudományi szerzői keretrendszer, mivel lehetővé teszi a kód, annak kimenete és a gondolatok egyesítését azáltal, hogy Markdownban leírhatja őket. Az R Markdown-dokumentumok olyan kimeneti formátumokba is renderelhetők, mint a PDF, a HTML vagy a Word.

> **Megjegyzés a kvízekről**: Az összes kvíz a [Quiz App mappában](../../quiz-app)található, összesen 52, egyenként három kérdésből álló kvíz. A leckékből hivatkozások vezetnek hozzájuk, de a kvízalkalmazás helyben is futtatható; a helyi üzemeltetéshez vagy az Azure-ba való telepítéshez kövesse a `quiz-app` mappában található útmutatót.

| Lecke száma |                             Téma                              |                   Leckecsoport                   | Tanulási célok                                                                                                             |                                                              Hivatkozott lecke                                                               |                        Szerző                        |
| :-----------: | :------------------------------------------------------------: | :-------------------------------------------------: | ------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------: | :--------------------------------------------------: |
|      01       |                Bevezetés a gépi tanulásba                |      [Bevezetés](1-Introduction/README.md)       | Ismerd meg a gépi tanulás alapfogalmait                                                                                |                                             [Lecke](1-Introduction/1-intro-to-ML/README.md)                                             |                       Muhammad                       |
|      02       |                A gépi tanulás története                 |      [Bevezetés](1-Introduction/README.md)       | Ismerd meg a terület történetét                                                                                         |                                            [Lecke](1-Introduction/2-history-of-ML/README.md)                                            |                     Jen és Amy                      |
|      03       |                 Méltányosság a gépi tanulásban                  |      [Bevezetés](1-Introduction/README.md)       | Milyen fontos filozófiai kérdéseket kell mérlegelniük a diákoknak a méltányossággal kapcsolatban, amikor ML-modelleket készítenek és alkalmaznak? |                                              [Lecke](1-Introduction/3-fairness/README.md)                                               |                        Tomomi                        |
|      04       |                Gépi tanulási technikák                 |      [Bevezetés](1-Introduction/README.md)       | Milyen technikákat használnak az ML-kutatók az ML-modellek létrehozásához?                                                                       |                                          [Lecke](1-Introduction/4-techniques-of-ML/README.md)                                           |                    Chris és Jen                     |
|      05       |                   Bevezetés a regresszióba                   |        [Regresszió](2-Regression/README.md)         | Kezdj ismerkedni a Pythonnal és a Scikit-learnnel a regressziós modellekhez                                                                  |         [Python](2-Regression/1-Tools/README.md) • [R](../../2-Regression/1-Tools/solution/R/lesson_1.html)         |      Jen • Eric Wanjau       |
|      06       |                Észak-amerikai tökárak 🎃                |        [Regresszió](2-Regression/README.md)         | Adatok ábrázolása és tisztítása az ML-re való előkészítéshez                                                                                  |          [Python](2-Regression/2-Data/README.md) • [R](../../2-Regression/2-Data/solution/R/lesson_2.html)          |      Jen • Eric Wanjau       |
|      07       |                Észak-amerikai tökárak 🎃                |        [Regresszió](2-Regression/README.md)         | Lineáris és polinomiális regressziós modellek létrehozása                                                                                   |        [Python](2-Regression/3-Linear/README.md) • [R](../../2-Regression/3-Linear/solution/R/lesson_3.html)        |      Jen és Dmitry • Eric Wanjau       |
|      08       |                Észak-amerikai tökárak 🎃                |        [Regresszió](2-Regression/README.md)         | Logisztikus regressziós modell létrehozása                                                                                               |     [Python](2-Regression/4-Logistic/README.md) • [R](../../2-Regression/4-Logistic/solution/R/lesson_4.html)      |      Jen • Eric Wanjau       |
|      09       |                          Webalkalmazás 🔌                          |           [Webalkalmazás](3-Web-App/README.md)            | Webalkalmazás létrehozása a betanított modell használatához                                                                                       |                                                 [Python](3-Web-App/1-Web-App/README.md)                                                  |                         Jen                          |
|      10       |                 Bevezetés az osztályozásba                 |    [Osztályozás](4-Classification/README.md)     | Adatok tisztítása, előkészítése és ábrázolása; bevezetés az osztályozásba                                                            | [Python](4-Classification/1-Introduction/README.md) • [R](../../4-Classification/1-Introduction/solution/R/lesson_10.html)  | Jen és Cassie • Eric Wanjau |
|      11       |             Ízletes ázsiai és indiai konyha 🍜             |    [Osztályozás](4-Classification/README.md)     | Bevezetés az osztályozókba                                                                                                     | [Python](4-Classification/2-Classifiers-1/README.md) • [R](../../4-Classification/2-Classifiers-1/solution/R/lesson_11.html) | Jen és Cassie • Eric Wanjau |
|      12       |             Ízletes ázsiai és indiai konyha 🍜             |    [Osztályozás](4-Classification/README.md)     | További osztályozók                                                                                                                | [Python](4-Classification/3-Classifiers-2/README.md) • [R](../../4-Classification/3-Classifiers-2/solution/R/lesson_12.html) | Jen és Cassie • Eric Wanjau |
|      13       |             Ízletes ázsiai és indiai konyha 🍜             |    [Osztályozás](4-Classification/README.md)     | Ajánló webalkalmazás létrehozása a modell segítségével                                                                                    |                                              [Python](4-Classification/4-Applied/README.md)                                              |                         Jen                          |
|      14       |                   Bevezetés a klaszterezésbe                   |        [Klaszterezés](5-Clustering/README.md)         | Adatok tisztítása, előkészítése és ábrázolása; bevezetés a klaszterezésbe                                                                |         [Python](5-Clustering/1-Visualize/README.md) • [R](../../5-Clustering/1-Visualize/solution/R/lesson_14.html)         |      Jen • Eric Wanjau       |
|      15       |              A nigériai zenei ízlés felfedezése 🎧              |        [Klaszterezés](5-Clustering/README.md)         | A K-Means klaszterezési módszer megismerése                                                                                           |           [Python](5-Clustering/2-K-Means/README.md) • [R](../../5-Clustering/2-K-Means/solution/R/lesson_15.html)           |      Jen • Eric Wanjau       |
|      16       |        Bevezetés a természetesnyelv-feldolgozásba ☕️         |   [Természetesnyelv-feldolgozás](6-NLP/README.md)    | Ismerd meg az NLP alapjait egy egyszerű bot létrehozásával                                                                             |                                             [Python](6-NLP/1-Introduction-to-NLP/README.md)                                              |                       Stephen                        |
|      17       |                      Gyakori NLP-feladatok ☕️                      |   [Természetesnyelv-feldolgozás](6-NLP/README.md)    | Bővítsd NLP-ismereteidet a nyelvi struktúrák kezeléséhez szükséges gyakori feladatok megismerésével                          |                                                    [Python](6-NLP/2-Tasks/README.md)                                                     |                       Stephen                        |
|      18       |             Fordítás és hangulatelemzés ♥️              |   [Természetesnyelv-feldolgozás](6-NLP/README.md)    | Fordítás és hangulatelemzés Jane Austen műveivel                                                                             |                                            [Python](6-NLP/3-Translation-Sentiment/README.md)                                             |                       Stephen                        |
|      19       |                  Európa romantikus szállodái ♥️                  |   [Természetesnyelv-feldolgozás](6-NLP/README.md)    | Hangulatelemzés szállodai értékelések alapján 1                                                                                         |                                               [Python](6-NLP/4-Hotel-Reviews-1/README.md)                                                |                       Stephen                        |
|      20       |                  Európa romantikus szállodái ♥️                  |   [Természetesnyelv-feldolgozás](6-NLP/README.md)    | Hangulatelemzés szállodai értékelések alapján 2                                                                                         |                                               [Python](6-NLP/5-Hotel-Reviews-2/README.md)                                                |                       Stephen                        |
|      21       |            Bevezetés az idősorelemzésbe és -előrejelzésbe             |        [Idősorok](7-TimeSeries/README.md)        | Bevezetés az idősorelemzésbe és -előrejelzésbe                                                                                         |                                             [Python](7-TimeSeries/1-Introduction/README.md)                                              |                      Francesca                       |
|      22       | ⚡️ A világ energiafelhasználása ⚡️ – idősorelemzés és -előrejelzés ARIMA-val |        [Idősorok](7-TimeSeries/README.md)        | Idősorelemzés és -előrejelzés ARIMA-val                                                                                              |                                                 [Python](7-TimeSeries/2-ARIMA/README.md)                                                 |                      Francesca                       |
|      23       |  ⚡️ A világ energiafelhasználása ⚡️ – idősorelemzés és -előrejelzés SVR-rel  |        [Idősorok](7-TimeSeries/README.md)        | Idősorelemzés és -előrejelzés Support Vector Regressorral                                                                           |                                                  [Python](7-TimeSeries/3-SVR/README.md)                                                  |                       Anirban                        |
|      24       |             Bevezetés a megerősítéses tanulásba             | [Megerősítéses tanulás](8-Reinforcement/README.md) | Bevezetés a megerősítéses tanulásba Q-Learninggel                                                                          |                                             [Python](8-Reinforcement/1-QLearning/README.md)                                              |                        Dmitry                        |
|      25       |                 Segíts Peternek elkerülni a farkast! 🐺                  | [Megerősítéses tanulás](8-Reinforcement/README.md) | Megerősítéses tanulás a Gymmel                                                                                                      |                                                [Python](8-Reinforcement/2-Gym/README.md)                                                 |                        Dmitry                        |
|  Utóirat   |            Gépi tanulás a gyakorlatban: valós forgatókönyvek és alkalmazások            |      [ML a gyakorlatban](9-Real-World/README.md)       | A klasszikus ML érdekes és tanulságos, valós alkalmazásai                                                               |                                             [Lecke](9-Real-World/1-Applications/README.md)                                              |                         Csapat                         |
|  Utóirat   |            Modellek hibakeresése ML-ben a RAI-irányítópult használatával            |      [ML a gyakorlatban](9-Real-World/README.md)       | Modellek hibakeresése a gépi tanulásban a Responsible AI irányítópult-összetevőivel                                                              |                                             [Lecke](9-Real-World/2-Debugging-ML-Models/README.md)                                              |                     Ruth Yakubu                      |

> [a kurzus összes további segédanyagát megtalálod a Microsoft Learn gyűjteményünkben](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)

## Offline hozzáférés

A dokumentáció offline is használható a következővel: [Docsify](https://docsify.js.org/#/). Forkold ezt a repót, [telepítsd a Docsify-t](https://docsify.js.org/#/quickstart) a helyi gépedre, majd a repó gyökérmappájában írd be a következőt: `docsify serve`. A webhely a localhost 3000-es portján lesz elérhető: `localhost:3000`.

## PDF-ek

A tananyag hivatkozásokat tartalmazó PDF-változatát [itt](https://microsoft.github.io/ML-For-Beginners/pdf/readme.pdf).


## 🎒 További kurzusok 

Csapatunk további kurzusokat is készít! Nézd meg ezeket:

<!-- CO-OP TRANSLATOR OTHER COURSES START -->
### LangChain
[![LangChain4j kezdőknek](https://img.shields.io/badge/LangChain4j%20for%20Beginners-22C55E?style=for-the-badge&&labelColor=E5E7EB&color=0553D6)](https://aka.ms/langchain4j-for-beginners)
[![LangChain.js kezdőknek](https://img.shields.io/badge/LangChain.js%20for%20Beginners-22C55E?style=for-the-badge&labelColor=E5E7EB&color=0553D6)](https://aka.ms/langchainjs-for-beginners?WT.mc_id=m365-94501-dwahlin)
[![LangChain kezdőknek](https://img.shields.io/badge/LangChain%20for%20Beginners-22C55E?style=for-the-badge&labelColor=E5E7EB&color=0553D6)](https://github.com/microsoft/langchain-for-beginners?WT.mc_id=m365-94501-dwahlin)
---

### Azure / Edge / MCP / Ügynökök
[![AZD kezdőknek](https://img.shields.io/badge/AZD%20for%20Beginners-0078D4?style=for-the-badge&labelColor=E5E7EB&color=0078D4)](https://github.com/microsoft/AZD-for-beginners?WT.mc_id=academic-105485-koreyst)
[![Edge AI kezdőknek](https://img.shields.io/badge/Edge%20AI%20for%20Beginners-00B8E4?style=for-the-badge&labelColor=E5E7EB&color=00B8E4)](https://github.com/microsoft/edgeai-for-beginners?WT.mc_id=academic-105485-koreyst)
[![MCP kezdőknek](https://img.shields.io/badge/MCP%20for%20Beginners-009688?style=for-the-badge&labelColor=E5E7EB&color=009688)](https://github.com/microsoft/mcp-for-beginners?WT.mc_id=academic-105485-koreyst)
[![AI-ügynökök kezdőknek](https://img.shields.io/badge/AI%20Agents%20for%20Beginners-00C49A?style=for-the-badge&labelColor=E5E7EB&color=00C49A)](https://github.com/microsoft/ai-agents-for-beginners?WT.mc_id=academic-105485-koreyst)

---
 
### Generatív MI-sorozat
[![Generatív MI kezdőknek](https://img.shields.io/badge/Generative%20AI%20for%20Beginners-8B5CF6?style=for-the-badge&labelColor=E5E7EB&color=8B5CF6)](https://github.com/microsoft/generative-ai-for-beginners?WT.mc_id=academic-105485-koreyst)
[![Generatív MI (.NET)](https://img.shields.io/badge/Generative%20AI%20(.NET)-9333EA?style=for-the-badge&labelColor=E5E7EB&color=9333EA)](https://github.com/microsoft/Generative-AI-for-beginners-dotnet?WT.mc_id=academic-105485-koreyst)
[![Generatív MI (Java)](https://img.shields.io/badge/Generative%20AI%20(Java)-C084FC?style=for-the-badge&labelColor=E5E7EB&color=C084FC)](https://github.com/microsoft/generative-ai-for-beginners-java?WT.mc_id=academic-105485-koreyst)
[![Generatív MI (JavaScript)](https://img.shields.io/badge/Generative%20AI%20(JavaScript)-E879F9?style=for-the-badge&labelColor=E5E7EB&color=E879F9)](https://github.com/microsoft/generative-ai-with-javascript?WT.mc_id=academic-105485-koreyst)

---
 
### Alapozó tananyagok
[![Gépi tanulás kezdőknek](https://img.shields.io/badge/ML%20for%20Beginners-22C55E?style=for-the-badge&labelColor=E5E7EB&color=22C55E)](https://aka.ms/ml-beginners?WT.mc_id=academic-105485-koreyst)
[![Adattudomány kezdőknek](https://img.shields.io/badge/Data%20Science%20for%20Beginners-84CC16?style=for-the-badge&labelColor=E5E7EB&color=84CC16)](https://aka.ms/datascience-beginners?WT.mc_id=academic-105485-koreyst)
[![MI kezdőknek](https://img.shields.io/badge/AI%20for%20Beginners-A3E635?style=for-the-badge&labelColor=E5E7EB&color=A3E635)](https://aka.ms/ai-beginners?WT.mc_id=academic-105485-koreyst)
[![Kiberbiztonság kezdőknek](https://img.shields.io/badge/Cybersecurity%20for%20Beginners-F97316?style=for-the-badge&labelColor=E5E7EB&color=F97316)](https://github.com/microsoft/Security-101?WT.mc_id=academic-96948-sayoung)
[![Webfejlesztés kezdőknek](https://img.shields.io/badge/Web%20Dev%20for%20Beginners-EC4899?style=for-the-badge&labelColor=E5E7EB&color=EC4899)](https://aka.ms/webdev-beginners?WT.mc_id=academic-105485-koreyst)
[![IoT kezdőknek](https://img.shields.io/badge/IoT%20for%20Beginners-14B8A6?style=for-the-badge&labelColor=E5E7EB&color=14B8A6)](https://aka.ms/iot-beginners?WT.mc_id=academic-105485-koreyst)
[![XR-fejlesztés kezdőknek](https://img.shields.io/badge/XR%20Development%20for%20Beginners-38BDF8?style=for-the-badge&labelColor=E5E7EB&color=38BDF8)](https://github.com/microsoft/xr-development-for-beginners?WT.mc_id=academic-105485-koreyst)

---
 
### Copilot-sorozat
[![Copilot a mesterséges intelligenciával támogatott páros programozáshoz](https://img.shields.io/badge/Copilot%20for%20AI%20Paired%20Programming-FACC15?style=for-the-badge&labelColor=E5E7EB&color=FACC15)](https://aka.ms/GitHubCopilotAI?WT.mc_id=academic-105485-koreyst)
[![Copilot C-hez#/.NET](https://img.shields.io/badge/Copilot%20for%20C%23/.NET-FBBF24?style=for-the-badge&labelColor=E5E7EB&color=FBBF24)](https://github.com/microsoft/mastering-github-copilot-for-dotnet-csharp-developers?WT.mc_id=academic-105485-koreyst)
[![Copilot-kaland](https://img.shields.io/badge/Copilot%20Adventure-FDE68A?style=for-the-badge&labelColor=E5E7EB&color=FDE68A)](https://github.com/microsoft/CopilotAdventures?WT.mc_id=academic-105485-koreyst)
<!-- CO-OP TRANSLATOR OTHER COURSES END -->

## Segítség kérése

Ha elakadsz, vagy kérdésed merül fel a gépi tanulás tanulása vagy MI-alkalmazások készítése közben, ne aggódj — van segítség.

Csatlakozhatsz a többi tanulóval és fejlesztővel folytatott beszélgetésekhez, kérdezhetsz, és megoszthatod ötleteidet a közösséggel.

- Csatlakozz a közösséghez, tegyél fel kérdéseket, és tanulj másokkal együtt
- Beszélgess a gépi tanulás fogalmairól és a projektötletekről
- Kérj útmutatást tapasztalt fejlesztőktől

A támogató közösség remek lehetőséget nyújt a készségeid fejlesztésére és a problémák gyorsabb megoldására.

[Microsoft Foundry Discord-közösség](https://discord.gg/nTYy5BXMWG)

Ha hibát vagy működési problémát találsz, illetve fejlesztési javaslatod van, a probléma bejelentéséhez **problémát** is nyithatsz ebben a repóban.

Termékkel kapcsolatos visszajelzésért vagy a közösség korábbi bejegyzéseinek kereséséhez látogass el a fejlesztői fórumra:

[![Microsoft Foundry fejlesztői fórum](https://img.shields.io/badge/GitHub-Microsoft_Foundry_Developer_Forum-blue?style=for-the-badge&logo=github&color=000000&logoColor=fff)](https://aka.ms/foundry/forum)

## További tanulási tippek

- A jobb megértés érdekében minden lecke után nézd át a jegyzetfüzeteket.
- Gyakorold az algoritmusok önálló megvalósítását.
- A tanult fogalmak segítségével fedezz fel valós adathalmazokat.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->