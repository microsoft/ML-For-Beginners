# A gépi tanulás technikái

A gépi tanulási modellek és az általuk használt adatok létrehozásának, használatának és karbantartásának folyamata jelentősen különbözik sok más fejlesztési munkafolyamattól. Ebben a leckében érthetővé tesszük ezt a folyamatot, és áttekintjük a legfontosabb technikákat, amelyeket ismerned kell. A lecke végére:

- Magas szinten megérted a gépi tanulás alapjául szolgáló folyamatokat.
- Megismerkedsz az olyan alapfogalmakkal, mint a „modellek”, az „előrejelzések” és a „tanítóadatok”.

## [Előzetes kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Gépi tanulás kezdőknek – A gépi tanulás technikái](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 A lecke rövid videós áttekintéséhez kattints a fenti képre.

## Bevezetés

Magas szinten a gépi tanulási (ML-) folyamatok számos lépésből állnak:

1. **A kérdés meghatározása**. A legtöbb ML-folyamat egy olyan kérdés feltevésével kezdődik, amelyre nem lehet egyszerű feltételes programmal vagy szabályalapú motorral választ adni. Ezek a kérdések gyakran adatok együttesén alapuló előrejelzésekre vonatkoznak.
2. **Adatok gyűjtése és előkészítése**. A kérdésed megválaszolásához adatokra van szükséged. Az adatok minősége, és olykor a mennyisége is, meghatározza, mennyire jól tudsz válaszolni az eredeti kérdésedre. Az adatok vizualizálása fontos része ennek a szakasznak. Itt az adatokat tanító- és tesztcsoportra is bontjuk, hogy modellt építhessünk.
3. **Tanítási módszer kiválasztása**. A kérdésedtől és az adataid jellegétől függően ki kell választanod, hogyan tanítod be a modellt, hogy az a lehető legjobban tükrözze az adataidat, és pontos előrejelzéseket adjon rájuk. Az ML-folyamatnak ez az a része, amelyhez speciális szakértelemre és gyakran jelentős mennyiségű kísérletezésre van szükség.
4. **A modell betanítása**. A tanítóadatok segítségével különféle algoritmusokkal tanítod be a modellt, hogy felismerje az adatokban rejlő mintázatokat. A modell belső súlyokat is használhat, amelyek úgy módosíthatók, hogy az adatok bizonyos részeit másoknál jobban vegyék figyelembe, és ezáltal jobb modell jöjjön létre.
5. **A modell kiértékelése**. Korábban nem látott adatokat használsz (a tesztadataidat) az összegyűjtött adathalmazból, hogy lásd, hogyan teljesít a modell.
6. **Paraméterhangolás**. A modell teljesítménye alapján megismételheted a folyamatot más paraméterekkel vagy változókkal, amelyek szabályozzák a modell betanításához használt algoritmusok működését.
7. **Előrejelzés**. Új bemenetekkel teszteld a modelled pontosságát.

## Milyen kérdést tegyünk fel?

A számítógépek különösen jól fedezik fel az adatokban rejlő rejtett mintázatokat. Ez a képesség nagyon hasznos azoknak a kutatóknak, akik egy adott területtel kapcsolatban olyan kérdéseket vizsgálnak, amelyekre nem lehet egyszerűen feltételes szabályokra épülő motort készíteni. Például egy biztosításmatematikai feladat esetén egy adattudós kézzel megalkotott szabályokat állíthat fel a dohányzók és nem dohányzók halálozási arányára vonatkozóan.

Ha azonban sok más változó is bekerül a képletbe, az ML-modell hatékonyabban jelezheti előre a jövőbeli halálozási arányokat a korábbi egészségügyi adatok alapján. Egy derűsebb példa lehet az áprilisi időjárás előrejelzése egy adott helyen olyan adatok alapján, amelyek többek között a földrajzi szélességet és hosszúságot, az éghajlatváltozást, az óceán közelségét és a futóáramlás mintázatait is tartalmazzák.

✅ Ez a [diavetítés](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) az időjárási modellekről történeti áttekintést nyújt arról, hogyan használják az ML-t az időjárás elemzésére.  

## Előkészítő feladatok

Mielőtt elkezdenéd a modelled felépítését, több feladatot is el kell végezned. Ahhoz, hogy teszteld a kérdésedet, és a modell előrejelzései alapján hipotézist alkoss, több elemet is meg kell határoznod és be kell állítanod.

### Adatok

Ahhoz, hogy kellő bizonyossággal válaszolhass a kérdésedre, megfelelő típusú és elegendő mennyiségű adatra van szükséged. Ezen a ponton két dolgot kell tenned:

- **Adatok gyűjtése**. Az adatelemzés méltányosságáról szóló előző leckére gondolva körültekintően gyűjtsd össze az adatokat. Vedd figyelembe az adatok forrásait, az esetleges bennük rejlő torzításokat, és dokumentáld az eredetüket.
- **Adatok előkészítése**. Az adatok előkészítése több lépésből áll. Előfordulhat, hogy különböző forrásokból származó adatokat kell összefésülnöd és normalizálnod. Különféle módszerekkel javíthatod az adatok minőségét és mennyiségét, például a karakterláncok számokká alakításával (ahogyan a [Klaszterezés](../../5-Clustering/1-Visualize/README.md))leckében tesszük. Az eredeti adatok alapján új adatokat is létrehozhatsz, (ahogyan a [Osztályozás](../../4-Classification/1-Introduction/README.md))leckében tesszük. Az adatokat meg is tisztíthatod és szerkesztheted, (ahogyan a [Webalkalmazás](../../3-Web-App/README.md) leckéje előtt tesszük). Végül a tanítási technikádtól függően az adatokat véletlenszerű sorrendbe is rendezheted, illetve megkeverheted.

✅ Az adatok összegyűjtése és feldolgozása után szánj időt annak ellenőrzésére, hogy az adatok szerkezete lehetővé teszi-e a kitűzött kérdés megválaszolását. Előfordulhat, hogy az adatok nem lesznek megfelelőek az adott feladathoz, ahogy ezt a [Klaszterezés](../../5-Clustering/1-Visualize/README.md) leckéinkben is látni fogjuk!!

### Jellemzők és célváltozó

A [jellemző](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) az adataid mérhető tulajdonsága. Sok adathalmazban oszlopfejlécként jelenik meg, például „dátum”, „méret” vagy „szín” formájában. A jellemzőváltozó, amelyet általában `X` kódban jelölünk, az a bemeneti változó, amelyet a modell betanításához használunk.

A célváltozó az, amit megpróbálsz előre jelezni. A célváltozó, amelyet általában `y` kódban jelölünk, az adatokat érintő kérdésedre adott válasz: decemberben melyik **színű** tök lesz a legolcsóbb? San Franciscóban mely városrészekben lesz a legjobb az ingatlanok **ára**? A célváltozót néha címkeattribútumnak is nevezik.

### A jellemzőváltozó kiválasztása

🎓 **Jellemzők kiválasztása és kinyerése** Honnan tudhatod, hogy melyik változót válaszd a modell építésekor? Valószínűleg jellemzőkiválasztást vagy jellemzőkinyerést végzel, hogy megtaláld a legjobban teljesítő modellhez megfelelő változókat. A kettő azonban nem ugyanaz: „A jellemzőkinyerés az eredeti jellemzőkből származó függvények alapján új jellemzőket hoz létre, míg a jellemzőkiválasztás a jellemzők egy részhalmazát adja vissza.” ([forrás](https://wikipedia.org/wiki/Feature_selection))

### Az adatok vizualizálása

Az adattudós eszköztárának fontos része az adatok vizualizálásának képessége olyan kiváló könyvtárak segítségével, mint a Seaborn vagy a MatPlotLib. Az adatok vizuális megjelenítése rejtett összefüggések feltárásában segíthet, amelyeket aztán hasznosíthatsz. A vizualizációk a torzítások vagy az adatok kiegyensúlyozatlanságának felismerését is segíthetik, (ahogyan azt a [Osztályozás](../../4-Classification/2-Classifiers-1/README.md)).

### leckében látni fogjuk.

Az adathalmaz felosztása

- **Tanítóadatok**. Az adathalmaznak ezt a részét illesztjük a modellhez, hogy betanítsuk. Ez a rész teszi ki az eredeti adathalmaz nagyobbik részét.
- **Tesztadatok**. A tesztadatkészlet egy független adathalmaz, amelyet gyakran az eredeti adatokból állítunk össze, és a betanított modell teljesítményének ellenőrzésére használunk.
- **Validáció**. A validációs adatkészlet kisebb, független példahalmaz, amelyet a modell hiperparamétereinek vagy architektúrájának hangolására és a modell javítására használunk. Az adataid mennyiségétől és a feltett kérdéstől függően lehet, hogy erre a harmadik adathalmazra nincs szükséged, (ahogyan azt a [Idősor-előrejelzés](../../7-TimeSeries/1-Introduction/README.md)).

## lecke is említi.

A tanítóadatok felhasználásával az a célod, hogy különféle algoritmusokkal modellt, vagyis az adataid statisztikai reprezentációját építsd, és **betanítsd** azt. A modell betanítása során adatokat mutatunk a modellnek, amely ezek alapján feltételezéseket alkothat a felismert mintázatokról, majd ellenőrzi, elfogadja vagy elutasítja azokat.

### Tanítási módszer kiválasztása

A kérdésedtől és az adataid jellegétől függően választod ki a betanítási módszert. A [Scikit-learn dokumentációját](https://scikit-learn.org/stable/user_guide.html) – amelyet ebben a kurzusban használunk – tanulmányozva számos módszert ismerhetsz meg a modellek betanítására. A tapasztalatodtól függően több különböző módszert is kipróbálhatsz, hogy megtaláld a legjobb modellt. Valószínűleg végigmész azon a folyamaton, amelyben az adattudósok korábban nem látott adatokkal mérik fel a modell teljesítményét, ellenőrzik a pontosságot, a torzítást és más, a minőséget rontó problémákat, majd kiválasztják az adott feladathoz legmegfelelőbb tanítási módszert.

### Modell betanítása

Ha már rendelkezésedre állnak a tanítóadatok, készen állsz arra, hogy „illeszd” őket a modell létrehozásához. Sok ML-könyvtárban találkozhatsz a „model.fit” kóddal – ekkor adod meg a jellemzőváltozót értékek tömbjeként, (általában „X”-ként,) valamint a célváltozót, (általában „y”-ként.).

### A modell kiértékelése

A betanítási folyamat befejeztével, (amely egy nagy modell esetében sok iterációt vagy „epochot” is igénybe vehet,)tesztadatokkal felmérheted a modell teljesítményét, és kiértékelheted a minőségét. Ez az adatok egy olyan részhalmaza, amelyet a modell korábban még nem elemzett. A modell minőségéről különféle mérőszámokat tartalmazó táblázatot is kiírathatsz.

🎓 **Modellillesztés**

A gépi tanulásban a modellillesztés arra utal, mennyire pontos a modell alapjául szolgáló függvény, amikor olyan adatokat próbál elemezni, amelyekkel még nem találkozott.

🎓 **Alultanulás** és **túltanulás** gyakori, a modell minőségét rontó problémák. Ilyenkor a modell vagy nem eléggé, vagy túlságosan jól illeszkedik. Emiatt a modell előrejelzései vagy túl szorosan, vagy túl lazán igazodnak a tanítóadatokhoz. A túltanult modell azért jelez előre túl jól a tanítóadatokon, mert túlságosan megtanulta azok részleteit és zaját. Az alultanult modell pontatlan, mivel sem a tanítóadatait, sem a korábban még nem „látott” adatokat nem tudja megfelelően elemezni.

![túltanult modell](../../../../translated_images/hu/overfitting.1c132d92bfd93cb6.webp)
> Infografika: [Jen Looper](https://twitter.com/jenlooper)

## Paraméterhangolás

Az első betanítás befejezése után vizsgáld meg a modell minőségét, és fontold meg a javítását a „hiperparaméterek” módosításával. A folyamatról bővebben olvashatsz [a dokumentációban](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Előrejelzés

Ekkor teljesen új adatokkal tesztelheted a modelled pontosságát. „Alkalmazott” ML-környezetben, ahol a modellt élesben használó webes eszközöket fejlesztesz, ez a folyamat felhasználói bemenetek gyűjtését is jelentheti, (például egy gombnyomást,) amellyel beállítasz egy változót, majd elküldöd a modellnek következtetés vagy kiértékelés céljából.

Ezekben a leckékben megtanulod, hogyan használd ezeket a lépéseket az adatok előkészítésére, a modell felépítésére, tesztelésére és kiértékelésére, valamint az előrejelzésre – és még sok másra is. Ezek mind az adattudós munkájának részei, amelyekkel a „full stack” ML-mérnökké válás útján ismerkedhetsz meg.

---

## 🚀 Kihívás

Rajzolj folyamatábrát, amely bemutatja egy ML-szakember munkájának lépéseit. Hol tartasz most a folyamatban? Hol számítasz nehézségekre? Mi tűnik könnyűnek?

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Ismétlés és önálló tanulás

Keress online olyan interjúkat, amelyekben adattudósok beszélnek a mindennapi munkájukról. Itt van [egy](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Feladat

[Készíts interjút egy adattudóssal](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->