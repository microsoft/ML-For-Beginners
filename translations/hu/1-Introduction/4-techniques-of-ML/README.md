# A gépi tanulás technikái

A gépi tanulási modellek, valamint az általuk használt adatok létrehozásának, használatának és karbantartásának folyamata jelentősen eltér sok más fejlesztési munkafolyamattól. Ebben a leckében közérthetően bemutatjuk a folyamatot, és ismertetjük a legfontosabb technikákat. A lecke végére képes leszel:

- Átfogó képet kapni a gépi tanulás alapjául szolgáló folyamatokról.
- Megismerni az olyan alapfogalmakat, mint a „modellek”, az „előrejelzések” és a „tanítóadatok”.

## [Előzetes kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Gépi tanulás kezdőknek – A gépi tanulás technikái](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Kattints a fenti képre a lecke rövid videós bemutatójához.

## Bevezetés

Átfogóan nézve a gépi tanulás (ML) folyamata több lépésből áll:

1. **Döntsd el, mire keresel választ**. A legtöbb gépi tanulási folyamat egy olyan kérdéssel kezdődik, amelyre nem lehet egyszerű feltételes programmal vagy szabályalapú rendszerrel választ adni. Ezek a kérdések gyakran adathalmaz alapján készített előrejelzésekre vonatkoznak.
2. **Gyűjtsd össze és készítsd elő az adatokat**. Ahhoz, hogy választ adhass a kérdésedre, adatokra van szükséged. Az adatok minősége és néha mennyisége határozza meg, mennyire jól tudsz választ adni az eredeti kérdésedre. Az adatok vizualizálása fontos része ennek a szakasznak. Ide tartozik az adatok tanító- és tesztcsoportra való felosztása is, amelynek segítségével modellt építhetsz.
3. **Válassz tanítási módszert**. A kérdésedtől és az adataid jellegétől függően ki kell választanod, hogyan tanítod be a modellt, hogy az a lehető legjobban tükrözze az adataidat, és pontos előrejelzéseket készítsen rájuk. A gépi tanulási folyamatnak ez a része speciális szakértelmet, és gyakran jelentős mennyiségű kísérletezést igényel.
4. **Tanítsd be a modellt**. A tanítóadatok felhasználásával különféle algoritmusok segítségével tanítod be a modellt, hogy felismerje az adatokban rejlő mintázatokat. A modell belső súlyokat is használhat, amelyek módosításával bizonyos adatrészek nagyobb hangsúlyt kaphatnak, így jobb modell építhető.
5. **Értékeld a modellt**. Korábban még nem látott adatokat használsz (a tesztadataidat) az összegyűjtött adathalmazból, hogy lásd, hogyan teljesít a modell.
6. **Paraméterek hangolása**. A modell teljesítménye alapján megismételheted a folyamatot más paraméterekkel, vagyis a modell betanításához használt algoritmusok viselkedését szabályozó változókkal.
7. **Készíts előrejelzést**. Használj új bemeneteket a modelled pontosságának tesztelésére.

## Milyen kérdést tegyünk fel?

A számítógépek különösen ügyesen fedezik fel az adatokban rejlő, rejtett mintázatokat. Ez nagyon hasznos azoknak a kutatóknak, akiknek olyan kérdéseik vannak egy adott területtel kapcsolatban, amelyekre nem lehet könnyen választ adni feltételes szabályokra épülő rendszer létrehozásával. Egy aktuáriusi feladat esetén például egy adatelemző kézzel alkothat szabályokat a dohányzók és a nem dohányzók halálozási arányának összehasonlítására.

Ha azonban sok más változót is figyelembe veszünk, egy gépi tanulási modell hatékonyabban jelezheti előre a jövőbeli halálozási arányokat a korábbi egészségügyi adatok alapján. Egy vidámabb példa lehet az áprilisi időjárás előrejelzése egy adott helyen olyan adatok alapján, mint a földrajzi szélesség és hosszúság, az éghajlatváltozás, az óceán közelsége, a futóáramlások mintázatai és még sok más.

✅ Ez a [diacsomag](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) az időjárási modellekről történelmi áttekintést nyújt a gépi tanulás időjárás-elemzésben való alkalmazásáról.  

## Előkészítő feladatok

Mielőtt elkezdenéd a modell építését, több feladatot is el kell végezned. Ahhoz, hogy teszteld a kérdésedet, és a modell előrejelzései alapján hipotézist alkoss, több elemet is meg kell határoznod és be kell állítanod.

### Adatok

Ahhoz, hogy kellő bizonyossággal válaszolhass a kérdésedre, megfelelő típusú és elegendő mennyiségű adatra van szükséged. Ebben a szakaszban két dolgot kell tenned:

- **Adatok gyűjtése**. Az adatelemzés méltányosságáról szóló előző leckére gondolva körültekintően gyűjtsd össze az adatokat. Vedd figyelembe az adatok forrásait, az esetleges bennük rejlő torzításokat, és dokumentáld az eredetüket.
- **Adatok előkészítése**. Az adatok előkészítése több lépésből áll. Előfordulhat, hogy össze kell fésülnöd és normalizálnod kell a különböző forrásokból származó adatokat. Különféle módszerekkel javíthatod az adatok minőségét és növelheted a mennyiségüket, például a karakterláncok számokká alakításával (ahogyan a [Klaszterezés](../../5-Clustering/1-Visualize/README.md))leckében tesszük. Az eredeti adatok alapján új adatokat is létrehozhatsz, (ahogyan a [Osztályozás](../../4-Classification/1-Introduction/README.md))leckében tesszük. Az adatokat meg is tisztíthatod és szerkesztheted, (ahogyan a [Webalkalmazás](../../3-Web-App/README.md) leckét megelőzően tesszük). Végül a tanítási technikáidtól függően az adatokat véletlenszerű sorrendbe is rendezheted, illetve megkeverheted.

✅ Az adatok összegyűjtése és feldolgozása után szánj egy kis időt annak ellenőrzésére, hogy az adatok szerkezete alkalmas-e a tervezett kérdés megválaszolására. Lehet, hogy az adatok nem felelnek meg jól a feladatodnak, ahogyan azt a [Klaszterezés](../../5-Clustering/1-Visualize/README.md) leckéiben látni fogjuk!!

### Jellemzők és célváltozó

Egy [jellemző](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) az adataid mérhető tulajdonsága. Sok adathalmazban oszlopfejlécként jelenik meg, például „dátum”, „méret” vagy „szín” formájában. A jellemzőváltozód, amelyet általában így jelölünk: `X` a kódban, azt a bemeneti változót jelöli, amelyet a modell betanításához használunk.

A célváltozó az, amit meg szeretnél jósolni. A célváltozó, amelyet általában így jelölünk: `y` a kódban, az adataidból megválaszolandó kérdésre adott választ jelöli: decemberben melyik **színű** tök lesz a legolcsóbb? San Franciscóban mely városrészekben lesz a legkedvezőbb az ingatlanok **ára**? A célváltozót néha címkeattribútumnak is nevezik.

### A jellemzőváltozó kiválasztása

🎓 **Jellemzők kiválasztása és kinyerése** Honnan tudhatod, melyik változót válaszd a modell építésekor? Valószínűleg jellemzőkiválasztással vagy jellemzőkinyeréssel választod ki a legjobb teljesítményű modellhez szükséges változókat. A kettő azonban nem ugyanaz: „A jellemzőkinyerés az eredeti jellemzők függvényeiből hoz létre új jellemzőket, míg a jellemzőkiválasztás a jellemzők egy részhalmazát adja vissza.” ([forrás](https://wikipedia.org/wiki/Feature_selection))

### Az adatok vizualizálása

Az adatelemző eszköztárának fontos része az adatok vizualizálásának lehetősége, amelyhez olyan kiváló könyvtárak használhatók, mint a Seaborn vagy a MatPlotLib. Az adatok vizuális megjelenítése segíthet olyan rejtett összefüggések feltárásában, amelyeket hasznosíthatsz. A vizualizációk a torzítások vagy az adatok kiegyensúlyozatlanságának feltárásában is segíthetnek, (ahogyan azt a [Osztályozás](../../4-Classification/2-Classifiers-1/README.md)).

### leckében látjuk.

Az adathalmaz felosztása

- **Tanítóhalmaz**. Az adathalmaznak ezt a részét illesztjük a modellhez a betanítás során. Ez a rész alkotja az eredeti adathalmaz többségét.
- **Tesztelés**. A tesztadatkészlet egy független adatcsoport, amelyet gyakran az eredeti adatokból gyűjtünk össze, és amelyet a létrehozott modell teljesítményének ellenőrzésére használunk.
- **Validálás**. A validációs halmaz a példák egy kisebb, független csoportja, amelyet a modell hiperparamétereinek vagy architektúrájának hangolására, és ezáltal a modell javítására használsz. Az adataid méretétől és a feltett kérdéstől függően előfordulhat, hogy nincs szükséged erre a harmadik adathalmazra, (ahogyan a [Idősor-előrejelzés](../../7-TimeSeries/1-Introduction/README.md)).

## leckében megjegyezzük.

A tanítóadatok felhasználásával az a célod, hogy különféle algoritmusok segítségével olyan modellt, vagyis az adataid statisztikai reprezentációját hozd létre, amelyet **betanítasz** . A modell betanítása során a modell adatokat kap, és lehetősége nyílik feltételezéseket alkotni az általa felfedezett mintázatokról, amelyeket ellenőriz, majd elfogad vagy elvet.

### Válassz tanítási módszert

A kérdésedtől és az adataid jellegétől függően választasz egy betanítási módszert. Ha végigböngészed a [Scikit-learn dokumentációját](https://scikit-learn.org/stable/user_guide.html) – amelyet ebben a kurzusban használunk –, számos módszert megismerhetsz a modell betanítására. A tapasztalatodtól függően előfordulhat, hogy több különböző módszert is ki kell próbálnod a legjobb modell létrehozásához. Valószínűleg végigmész azon a folyamaton, amelyben az adatelemzők nem látott adatokkal tesztelik a modell teljesítményét, ellenőrzik a pontosságot, a torzításokat és a minőséget rontó egyéb problémákat, majd kiválasztják az adott feladathoz legmegfelelőbb tanítási módszert.

### Taníts be egy modellt

A tanítóadatok birtokában készen állsz arra, hogy az adatokhoz „illeszd” a modellt. Számos gépi tanulási könyvtárban megtalálod a „model.fit” kódot – ekkor adod meg a jellemzőváltozó értéktömbjét, (általában „X”-et,) valamint a célváltozót, (általában „y”-t.).

### Értékeld a modellt

Miután befejeződött a tanítási folyamat, (amely egy nagy modell betanításához sok iterációt vagy „korszakot” is igényelhet,)tesztadatokkal értékelheted a modell minőségét és mérheted fel a teljesítményét. Ez az eredeti adatok egy olyan részhalmaza, amelyet a modell korábban még nem elemzett. Kiírathatsz egy táblázatot is a modell minőségét leíró mérőszámokról.

🎓 **Modellillesztés**

A gépi tanulásban a modellillesztés azt jelenti, mennyire pontos a modell mögöttes függvénye, amikor olyan adatokat próbál elemezni, amelyekkel korábban még nem találkozott.

🎓 **Az alulillesztés** és a **túlillesztés** gyakori problémák, amelyek rontják a modell minőségét: ilyenkor a modell vagy nem illeszkedik eléggé, vagy túlságosan jól illeszkedik az adatokhoz. Emiatt a modell előrejelzései vagy túl szorosan, vagy túl lazán követik a tanítóadatokat. A túlillesztett modell túl jól jelez előre a tanítóadatokon, mert túlságosan megtanulta azok részleteit és zaját. Az alulillesztett modell pontatlan, mivel sem a tanítóadatait, sem a még „nem látott” adatokat nem tudja pontosan elemezni.

![túlillesztett modell](../../../../translated_images/hu/overfitting.1c132d92bfd93cb6.webp)
> Az infografikát készítette: [Jen Looper](https://twitter.com/jenlooper)

## Paraméterek hangolása

Az első tanítási szakasz befejezése után vizsgáld meg a modell minőségét, és fontold meg a javítását a „hiperparaméterek” finomhangolásával. A folyamatról bővebben olvashatsz [a dokumentációban](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Előrejelzés

Ekkor használhatsz teljesen új adatokat a modell pontosságának tesztelésére. „Alkalmazott” gépi tanulási környezetben, ahol a modellt élesben használó webes eszközöket készítesz, ez a folyamat magában foglalhatja a felhasználói bemenetek gyűjtését, (például egy gombnyomást,) amely beállít egy változót, majd elküldi a modellnek következtetés vagy értékelés céljából.

Ezekben a leckékben megtudhatod, hogyan használhatod ezeket a lépéseket az adatok előkészítésére, a modell felépítésére és tesztelésére, az értékelésére, valamint az előrejelzésre – mindarra, amit egy adatelemző végez, és még többre is, miközben haladsz afelé, hogy „full stack” gépi tanulási mérnökké válj.

---

## 🚀Kihívás

Rajzolj folyamatábrát, amely bemutatja egy gépi tanulással foglalkozó szakember munkafolyamatát. Szerinted hol tartasz most a folyamatban? Hol számítasz nehézségekre? Mi tűnik könnyűnek?

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Ismétlés és önálló tanulás

Keress az interneten olyan interjúkat adatelemzőkkel, akik a mindennapi munkájukról beszélnek. Itt van [egy](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Feladat

[Készíts interjút egy adatelemzővel](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->