# A tárház állapotának áttekintése

Az áttekintés dátuma: **2026. december 9.**. Eredeti kiinduló állapot: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. A későbbi javítások és jelöltverziók ellenőrzése az alább egyedileg azonosított ágakon történt; ez **nem** az összes oktatóanyag egyetlen, javítások utáni, teljes körű tanúsítása.

Az áttekintés a `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`folyamatát követte, valamint `TROUBLESHOOTING.md`folyamatát. A ritka klónozás kihagyta a generált `translations/` és a `translated_images/`fájlokat. A javítások kizárólag az angol forrásokat érintik; a generált tananyagfordításokat újra kell szinkronizálni a Co-op Translator segítségével. A meglévő szerzők, köszönetnyilvánítások, licencelési adatok és tanulói feladatok helyőrzői változatlanok maradtak.

## 1. Vezetői összefoglaló

**Általános állapot: 5/10, előzetes.** Ez a karbantartó megítélése, nem statisztikai minőségi pontszám. A végrehajtás, a műszaki pontosság, a hivatkozások, a biztonsági ellenőrzés és a karbantartási automatizálás külön-külön 1/2 pontot kap: érdemi javulásokat ellenőriztünk, de egyik terület sem tekinthető teljesen rendben lévőnek. A pontszámot nem szabad kiadási jóváhagyásként értelmezni.

A kezdeti végrehajtási napló szerint **51 jegyzetfüzetből 20 sikeresen lefutott, 22 hibát jelzett, 9 pedig azért maradt ellenőrizetlen, mert az R nem állt rendelkezésre**. A 42 Python-jegyzetfüzetből kezdetben 20 futott le; a nyers számok az üres feladatokat is tartalmazzák. A célzott újrafuttatások később igazolták a javított megoldásokat, a helyreállított kezdőstruktúrát, a Flask tényleges előrejelzéseit, az ONNX-inferenciát, a kvízalkalmazást és a Docsify-navigációt. Az üres kezdőfájl sikeres futása csak elemzési/végrehajtási füstteszt, nem pedig a leckék elvégzése.

Kilenc célzott javítási PR készült. A GitHub később mind a kilencet egyesítettnek jelezte; ezek az egyesítések a jelen munkamenet egyesítési parancsain kívül történtek. Mind a 25 korábban nyitott PR átnézése megtörtént az ágfej-ellenőrzés védelmével; két futásidejű ellenőrzést a hosszú futások befejeződése után frissítettünk. Az eredeti hét issue továbbra is nyitott; az alábbiakban megtalálhatók az állapotuk és a megírt hozzászólások.

### A 10 legfontosabb fennmaradó kockázat és döntés

1. **Adatszivárgás az értékelés során:** az osztályozási adatokat az eredeti forrásban újramintavételezik a tanító-/tesztfelosztás előtt. #Az érdemi javítást az 1069 tartalmazza; az #1070-nel végzett együttes Python-ellenőrzés sikeres volt, de karbantartói áttekintésre még szükség van.
2. **A több nyelvre kiterjedő minősítés hiányos:** kilenc R-jegyzetfüzetet és kilenc Rmd-forrást nem futtattunk le/és nem rendereltünk. Az R-csomagok kompatibilitása és az R által generált HTML Python-futtatások alapján nem tanúsítható.
3. **Elavult megerősítéses tanulási API-k:** #Az 1087 Gymnasium-megoldása lefut, de a migráció továbbra is egy meglévő, áttekintésre váró funkcionális PR. Egy sztochasztikus futás átlagos jutalma 190,17 volt; ez nem bizonyítja, hogy a CartPole-v1 feladatot megoldotta.
4. **Fennmaradó biztonsági teendők:** a kiinduló állapotban 26 Dependabot- és 60 kódellenőrzési riasztás volt. A kiválasztott környezetek helyi, tiszta ellenőrzései nem zárják le ezeket a riasztásokat, és nem igazolják a teljes tárház biztonságát.
5. **Generált R-HTML:** 57 kódellenőrzési riasztás vonatkozik a generált R-HTML/szállítói tartalmaira. Támogatott R-eszközlánccal generálja újra, majd futtassa le ismét az ellenőrzést; ne szerkessze kézzel a csomagolt/minifikált könyvtárakat.
6. **Külső adatok előfeltételei:** A szállodai értékelésekkel kapcsolatos megoldásokhoz szükség van a külön beszerzett Kaggle-adatkészletre és a belőle származtatott fájlokra. Nem kerültük meg a hitelesítési, licencelési vagy adatkészlet-letöltési előfeltételeket.
7. **ARIMA-szemantika:** Óránkénti/tenzor-kompatibilitása javítva lett, de az README előrejelzési horizontjának/tengelyeire vonatkozó javítások az #1072-ben külön áttekintési döntést igényelnek. Ne egyesítse a kiegészítő célértékeket tartalmazó táblázatot az #1065.
8. **Fennmaradó hivatkozási adósság:** kezdetben 29 egyedi külső cél 404-es/410-es hibakódot adott, 32 cél pedig nem volt ellenőrizhető. A 11 megszűnt R-kvíz-végpontot lecseréltük, de a teljes hivatkozás-ellenőrzést nem futtattuk le újra egyetlen végleges, egyesített verzión.
9. **Hiányos automatizált ellenőrzőkapuk:** a jelenlegi build-munkafolyamatok nem minősítik minden PR esetén az összes Python-/és R-megoldást, adatkészlet-előfeltételt és hivatkozást. A tárház automatikus egyesítése ki van kapcsolva; ezt nem kerültük meg.
10. **A kiadás eredetigazolása továbbra is sablonösszetevőket használ:** az SLSA-kimenet kapcsolata javítva lett, de a munkafolyamat továbbra is helyőrző összetevőket hoz létre. A karbantartónak valódi kiadási célpontokat kell kiválasztania, vagy meg kell szüntetnie a nem használt sablont.

### Környezet és lefedettség

| Terület | Mért eredmény |
|---|---|
| Python | Elkülönített Python 3.11.14-es környezet; a forrás futtatása eldobható másolatokban |
| Tesztelt alapvető csomagkészlet | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Egyéb tesztelt futtatókörnyezetek | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / konténer | `Rscript` nem érhető el; a Docker Linux-motorja nem elérhető. Nem állítjuk, hogy az R 4.x vagy a devcontainer buildje ellenőrizve lett |
| Kvízek épsége | 52 angol kvízazonosító, 156 kérdés, kérdésenként pontosan egy válaszkulcs |
| Hivatkozásleltár | 1409 kinyert hivatkozás-előfordulás; 570 egyedi külső URL: 509 sikeres, 29 HTTP 404-es/410-es hibakódot adott, 32 letiltott/ellenőrizetlen; négy valóban hiányzó belső cél |
| Docsify | A 4.13.1-es verzió renderelve; a gyökér oldalsávján 19 hivatkozás volt; a regression-tools lecke navigációja 15 oldalsáv-hivatkozással és a 9-es kvízazonosítóval jelent meg/10 |
| Tartalmi áttekintés | A hibák, API-k, értékelési sorrend, előrejelzési szemantika és kvízek célzott műszaki áttekintése; nem minden prózai állítás, ábra vagy szerzői attribúció teljes körű, független ellenőrzése |

Függőségek/az importleltár magában foglalja a Python-segédprogramokat és jegyzetfüzet-cellákat, a Python-követelményjegyzéket, mindkét npm-jegyzéket/és zárolási fájljaikat, valamint az R-könyvtárak deklarációit. Az alábbi darabszámok és elavult API-k megbízhatóbbak annál a feltételezésnél, hogy minden deklarált függőség külön rögzített vagy tesztelt.

## 2. Eredmények leckénként

A táblázat megkülönbözteti a lefuttatott megoldást a feladatokat tartalmazó kezdőfájltól. **R blokkolva** azt jelenti, hogy sem az R-jegyzetfüzetet, sem a megfelelő Rmd-t nem minősítettük. **N/A** azt jelenti, hogy az adott leckéhez nincs megfelelő jegyzetfüzet, nem pedig azt, hogy a prózai tartalmat külön tanúsítottuk.

A hibás hivatkozásokat tartalmazó oszlop az adott lecke fájafájában szereplő, eredeti pillanatképben 404-es/410-es hibakódot adó egyedi külső célokat számolja. A nulla érték nem zárja ki a letiltott kéréseket, a látszólagos 404-es tartalmakat, az általános kvízfőoldalakra mutató hivatkozásokat vagy a hiányzó belső célokat. Mind a 26 vizsgált angol lecke README-fájljában szereplő kvízhivatkozást kijavítottuk, és összevetettük az élő címekkel itt: #1097.

| Lecke | Futtatások (Python/R) | Pontossági problémák / Korlátok | Elavult API-k | Hibás hivatkozások, kiinduló állapot | Teendő |
|---|---|---|---|---:|---|
| 1. Bevezetés a gépi tanulásba | N/A / N/A | Három kvízfogalmat pontosabb megfogalmazásra javítottunk; nincs olyan állítás, hogy minden gépi tanulás az agyat utánozza | A célzott prózai áttekintés nem azonosított ilyet | 0 | #Az 1104 négy angol kvízszöveget módosít |
| 2. A gépi tanulás története | N/A / N/A | Célzott műszaki hiba nem került megállapításra; a történeti állítások forrásait nem ellenőriztük teljes körűen | N/A | 0 | A kvízhivatkozásokat javítottuk; a tartalom áttekintése továbbra is esedékes |
| 3. Méltányosság | N/A / N/A | A felelős MI-vel foglalkozó források cseréi külön ellenőrzéssel megoldódtak | Megszűnt forráscélok | 0 | #Az 1046-os ellenőrizve; az automatikus egyesítést a tárház szabályzata elutasította |
| 4. Gépi tanulási módszerek | N/A / N/A | Célzott hiba nem került megállapításra; ez nem teljes körű pontossági tanúsítás | N/A | 0 | A kvízhivatkozásokat javítottuk |
| 5. Regressziós eszközök | A megoldás sikeresen lefutott; a helyreállított kezdőfájl füsttesztje is sikeres volt / R blokkolva | Az üres kezdőfájlnak feladatot kell tartalmaznia, nem a megoldás másolatának lennie | A Python-megoldást blokkoló hiba nem maradt | 1 | #Az 1096 egyesítve; az R-ellenőrzés továbbra is szükséges |
| 6. Regressziós adatok | Python-kezdőfájl/megoldása sikeresen lefutott / R blokkolva | Új végrehajtási hibát nem állapítottunk meg | Python-API-val kapcsolatos blokkoló hibát nem találtunk | 0 | Őrizzük meg a megoldás kimenete és a kezdő feladat közötti különbséget |
| 7. Lineáris / polinomiális regresszió | A Python-sikeres / R blokkolva | A javasolt csere az #1057-ben a logaritmikus transzformáció szakaszára mutat | Erőforrás-hivatkozás, nem modell-API | 3 | A polinomikus szakaszra mutató javaslat bekerült a megjegyzésbe; az #1048 több R-hivatkozást érint/képeket |
| 8. Logisztikus regresszió | A Python-sikeres / R blokkolva | Új végrehajtási hibát nem állapítottunk meg | Az eltávolított pandas dokumentációs célt megfelelően illeszkedő hivatkozásra kell cserélni | 1 | Őrizzük meg a modell szemantikáját; fejezzük be az R/és a hivatkozások ellenőrzését |
| 9. UFO webalkalmazás | A megoldás sikeresen lefutott; a kezdőfájl füsttesztje is sikeres volt / N/A | A valós előrejelzésre vonatkozó/jellemzők sorrendjét ellenőrző tesztek a/beállítási javítások után sikeresek; pontossági állítást nem teszünk | A változatlan tanító jegyzetfüzetben továbbra is vannak figyelmeztetések | 0 | #Az 1096 és #az 1100 egyesítve |
| 10. Bevezetés az osztályozásba | A megoldás sikeresen lefutott; a jelölt javításokkal is újrafuttattuk / R blokkolva | Az SMOTE-t az eredeti adatok felosztása után kell alkalmazni; a régi, kiegyensúlyozott CSV-fájlt újra kell generálni | Az értékelési sorrend javítása, nem pusztán szintaktikai módosítás | 2 | #Az 1069-et áttekintettük; a kombinált futtatás mind a négy Python-megoldás esetén sikeres volt |
| 11. Első osztályozók | Az alapváltozat hibát jelzett; a jelölt megoldás sikeresen lefutott / R blokkolva | Őrizzük meg az egy-az-összes-többi ellenében szándékát a már elavult argumentum eltávolítása mellett | Eltávolítva `multi_class` | 3 | #1070 + #Az 1069 kombinált futtatása sikeres volt; ez nem független CI-futtatás a PR-ágon |
| 12. További osztályozók | A megoldás és a jelölttel végzett újrafuttatás is sikeres volt / R blokkolva | Az osztályozási adatoktól örökli az/értékelési sorrenddel kapcsolatos problémát | Külön blokkoló API-hibát nem állapítottunk meg | 2 | #Az 1069; az R-t és a forráshivatkozásokat még minősíteni kell |
| 13. Alkalmazott osztályozás | A megoldás sikeresen lefutott; a natív és a böngészős ONNX-inferencia is sikeres volt / N/A | Ugyanaz az adatszivárgási aggály; az inferencia füsttesztje nem igazolja a pontosságot | A meglévő böngészős CDN-futtatókörnyezet is betöltötte a modellt | 0 | #Az 1069 ellenőrizve; a szójaszósz-vektor eredménye `japanese` mindkét futtatókörnyezetben azonos volt |
| 14. Klaszterezés vizualizálása | Az alapváltozat hibát jelzett; a teljes javított megoldás sikeresen lefutott / R blokkolva | A korrelációt korlátozza a numerikus jellemzőkre | `corr` vegyes típusok; seaborn `FacetGrid(size=...)` | 3 | #Az 1098 egyesítve; a numerikus/diagram invariánsai sikeresen ellenőrizve |
| 15. K-közép | Az alapváltozat hibát jelzett; a teljes javított megoldás sikeresen lefutott / R blokkolva | A tesztelő jegyzetfüzet tévesen folytonos célértékként osztályozza; szándékosan nem terveztük át | Pozicionális seaborn `lineplot`; a prózai cella Python-kódként van megjelölve | 2 | #Az 1098 egyesítve; a könyökpont/klaszterellenőrzések sikeresek; a tesztelő jegyzetfüzet modellezési döntést igényel |
| 16. Bevezetés a természetes nyelvfeldolgozásba | N/A / N/A | A Python-csomagokon kívül az NLTK-erőforrásokat is telepíteni kell | Korpusz/erőforrás-előfeltételek | 0 | Ne tekintse a csomagok telepítését a korpusz telepítésének |
| 17. NLP-feladatok | N/A / N/A | A kizárólag prózai példákra nem teszünk célzott végrehajtási állítást | Megszűnt külső korpusz/erőforráscél | 1 | Gondoskodjon az erőforrás helyettesítéséről |
| 18. Fordítás / hangulatelemzés | Az alapváltozatból hiányzott a helyi szöveg; az előfeltételek teljesítése után mind a hat megoldáscella sikeresen lefutott / N/A | Nyilvánosan hozzáférhető könyv + `punkt_tab` szükséges; a helyettesítő fordítási szolgáltatás korlátozta a kérések gyakoriságát | Eltávolítva `TextBlob.translate()` a prózai szövegből | 0 | #1071/#Az 1062 áttekintve; a függőség jóváhagyása bizalmasan még rendezetlen |
| 19. Szállodai értékelések 1 | A kezdőfájl füsttesztje sikeres volt; a megoldást az előfeltétel hiánya blokkolta / N/A | A Kaggle-adatkészlet szükséges; a teljes megoldás minősítése nem történt meg | Az adatblokkolón túli API-következtetést nem vontunk le | 0 | #Az 1096 egyesítve; szerezze be az engedélyezett adatkészletet, majd futtassa újra |
| 20. Szállodai értékelések 2 | A kezdőfájl füsttesztje sikeres volt; három megoldást blokkolt az előfeltétel hiánya / N/A | Forrásból/szűrt szállodai adatok szükségesek; a kimenet pontossága nincs ellenőrizve | Az adatblokkolón túli API-következtetést nem vontunk le | 0 | #Az 1096 egyesítve; az engedélyezett adatelőkészítés után hajtsa végre az összes szakaszt |
| 21. Bevezetés az idősorokba | Az alapváltozat hibát jelzett; a teljes javított megoldás 46,25 másodperc alatt sikeresen lefutott / N/A | A pontosan 26 304 soros bemenet megőrzése ellenőrizve | Nagybetűs, óránkénti gyakoriság | 0 | #Az 1101 egyesítve; az összes segédpéldányt lefedi |
| 22. ARIMA | Az alapváltozat hibát jelzett; a teljes kompatibilitási megoldás 581,67 másodperc alatt sikeresen lefutott / N/A | Horizont/prózai szöveg/a tengelyek problémája továbbra is különálló; a közölt MAPE értéke futásfüggő | `H` gyakoriság, eltávolítva `as_matrix` | 0 | #Az 1101 egyesítve; #az 1072 áttekintve, #az 1065 módosításokat kér |
| 23. SVR | Az alapváltozat hibát jelzett; a megoldás 45,81 másodperc alatt sikeresen lefutott / N/A | A működő jegyzetfüzet szándékosan itt áll meg: `x_train, y_train = None`; ez nem befejezetlen megoldásból eredő hiba | Eltávolítva `as_matrix`, óránkénti alapértelmezések | 0 | #Az 1101 egyesítve; a jellemzőnevekre vonatkozó figyelmeztetés továbbra is fennáll |
| 24. Q-tanulás | Az alapváltozat hibát jelzett; mindkét jelölt megoldás sikeresen lefutott / N/A | A főfeladat 78,5, a feladat 156,9 másodpercig futott; a sztochasztikus időzítés és kimenetek nem garantáltan determinisztikusak | Eltávolítva `np.float`; a README behúzása | 0 | #Az 1088-at a teljes végső futás eredményével együtt áttekintettük |
| 25. Gym | Az alapváltozat hibát jelzett; a teljes jelölt megoldás 1207,9 másodperc alatt sikeresen lefutott / N/A | 100 000 tanítási epizód; az értékelési átlagos jutalom 190,17/100 epizód, nem pedig annak állítása, hogy a feladat megoldódott | Átállás Gymről Gymnasiumra; reset/step/render API-k | 1 | #Az 1087 áttekintve; az 1082 összevonása #az asztali felületet nem ellenőriztük |
| 26. Valós alkalmazások | N/A / N/A | Célzott műszaki hibát nem állapítottunk meg | Megszűnt telepítési/szegmentálási erőforrások | 2 | A kvízhivatkozásokat javítottuk; az erőforrások összeállítása továbbra is teendő |
| Kiegészítő hibakeresési utószó | N/A / N/A | Nincs meghatározott angol kvízpár; ne találjon ki és ne használjon fel újra oda nem illő értékelési azonosítókat | N/A | 0 | A tananyag felelősének kell eldöntenie, hogy értékelt lecke vagy nem értékelt utószó legyen |
| Kiegészítés: a PyTorch alapjai | A teljes notebook 18,6 másodperc alatt sikeresen lefutott / N/A | A végrehajtás nem jelent teljes pedagógiai/tartalmi tanúsítást | A tesztelt PyTorch-verzióban nincs blokkoló API | Lásd a gyökérkönyvtár leltárát | A 26 klasszikus ML-felméréstől elkülönítve tartandó |

Mind a 27 lecke/utószavának README-fájljaiban szerepelt feladat/kihívás/áttekintésre vagy tudásellenőrzésre utaló jelölés. Ez a strukturális ellenőrzés nem bizonyítja az egyes gyakorlatok minőségét vagy teljességét. A gyökérszintű navigáció 25 számozott leckét és két utószót sorol fel, miközben a tároló 26 felmért leckét említ; ezt a megjelenítést tisztázni kell, a szerzői kreditek módosítása és felmérések kitalálása nélkül.

### Alkalmazásszintű ellenőrzések

A Flask-javításhoz tíz célzott teszt tartozik, amelyek az ideiglenes adatkönyvtárban található, tényleges megoldásjegyzetfüzetből betanított modellt használnak. Ezek a következőket fedik le: érvényes/átrendezett/decimális jellemzők, pontos elemszám, hiányzó/többlet/duplikált/nem numerikus/nem véges/tartományon kívüli bemenetek, zárt határok, a modell elérési útja egy másik munkakönyvtárból, a modell hiányára vonatkozó útmutatás, valamint közvetlen indítás nem hibakeresési módban. A korábban követett pickle-fájlt nem cseréltük le, és nem állítottuk be hordozható modellként.

Az alkalmazott osztályozási ONNX-modell betöltődött az ONNX Runtime 1.32.0-ban, és eredményt adott `thai` egy float32 nullvektoros próbabemenetre, amelynek alakja `(1, 380)`. A tényleges böngészős alkalmazás is betöltötte a CDN-es futtatókörnyezetét/a modell: a szójaszósz kiválasztásakor az eredmény `japanese`lett, ami egyezett a natív következtetéssel, ahol a 327-es jellemző értéke 1 volt. Üres kiválasztás esetén megjelent a várt érvényesítési üzenet, és nem rögzítettünk következtetési hibát. Ezek betöltési/bemeneti/kimeneti és felületi alapellenőrzések, nem pedig pontossági vagy az összes bemenetkombinációra kiterjedő ellenőrzések.

## 3. Hibajegyek áttekintése

Mind a hét nyitott hibajegyet lekértük a következőkkel: `gh issue list --state open --limit 500` valamint strukturált mezőkkel. Mind a hét érvényes az adott eredeti kiindulási állapotban; egyiket sem zártuk le csendben elavultként, és egyiket sem jelöltük javítottnak pusztán azért, mert van hozzá lehetséges PR.

Az alábbi hozzászólások piszkozatok, nem közzétett hibajegy-kommentek. A címkejavaslatok ajánlások, nem annak állításai, hogy a címkéket alkalmazták. Ezekbe a nyilvános hibajegy-kommentekbe nem való biztonsági résre vonatkozó információ.

| # | Cím | Kategória | Reprodukció / állapota | Javasolt intézkedés |
|---|---|---|---|---|
| #1084 | A feladat adatkészletére mutató hivatkozás nem működik (Poetic license / Emily Dickinson) | Hibás hivatkozás / adat-előfeltétel | Érvényes; a PoetryDB helyettesítő végpontja 446 versrekordot adott vissza, és a helyi hangulatelemzési próba sikeres volt | Hivatkozás #1085; karbantartói ellenőrzés, majd egyesítés után lezárás/megerősítve |
| #1081 | 8-Megerősítéses tanulás/2-A Gym elavult | Hiba / függőség | Érvényes, örökölt API-hiba; #az 1087-es jelölt teljesen lefut | Összevonás #1087/#1082; a migrációt ne egyesítsék automatikusan |
| #1063 | 7-Idősorok/2-ARIMA-hibák | Tartalom / előrejelzési helyesség | Érvényes horizont-/és ábrahiba, a pandas-kompatibilitás javításától függetlenül | Ellenőrzés #1072 előnyben részesítése az #1065-tel szemben; maradjon nyitva, amíg a szemantikai javítást nem ellenőrzik |
| #1061 | a translate függvény nem található a textblobban | Hiba / eltávolított API | A jelenlegi TextBlob-verzióval érvényes; a javasolt csere korlátozásba ütközött | Összevonás #1071/#1062; a függőségről szóló döntés maradjon privát |
| #1059 | multi_class az oktatóanyagban használt, sklearn 1.5-ben elavult | Hiba / eltávolított API | A jelenlegi megoldás meghiúsult; az explicit OvR-jelölt sikeres volt | Ellenőrzés #1070 a #1069-cel; az utóbbit részesítsük előnyben az #1060 |
| #1056 | Elavult hivatkozás a polinomiális regressziós példához | Hibás hivatkozás | Érvényes; a javasolt új oldal megoldja a problémát, de rossz alfejezetre mutat | Alkalmazd a beágyazott javaslatot a #1057-esben; megfelelő kisebb dokumentációs feladat, már van aktív PR |
| #1055 | SMOTE a train_test_split értékelés előtt beszennyezi az értékelést | Tartalom / az értékelés helyessége | Érvényes; a szintetikus minták nem kerülhetnek a teszteloszlásba | Ellenőrzés #1069: az adatok újragenerálása és a metrikák ellenőrzése; modellezési módosításként nem jó első hibajegy |

**Piszkozat ehhez: #1084:** „Köszönjük, hogy jelezted. A feladathoz használt korpusz hivatkozását le kell cserélni. Ellenőriztem a #1085-ben javasolt PoetryDB-végpontot: a JSON címeket és verssorokat tartalmaz, a mentett fájlt használó/TextBlob-hangulatelemzési példa pedig lefut. Kérjük, ellenőrizd ezt a célzott cserét; a hibajegyet hagyjuk nyitva, amíg a feladat frissítését be nem olvasztották és meg nem erősítették.”

**Piszkozat ehhez: #1081:** „A jelenlegi függőségekkel megerősítve. A teljes #1087-es megoldás most már a Gymnasiummal fut, beleértve a 100 000 tanítási epizódot és a GIF-kimenetet fej nélküli környezetben. Ez a végrehajtást igazolja, nem a feladat megoldottságát vagy az asztali megjelenítést. Kérjük, vond össze az átfedő #1082-es módosításokkal, és csak a migráció ellenőrzése és beolvasztása után zárd le ezt a hibajegyet.”

**Piszkozat ehhez: #1063:** „Megerősítve. A kompatibilitási javítások az #1101-ben önmagukban nem oldják meg az előrejelzési célváltozó és az ábrázolás szemantikájával kapcsolatos README-problémákat. #A 1072-es ezeket a problémákat kezeli; az #1065-ös viszont háromlépéses horizont esetén további célváltozót ad hozzá. Kérjük, ellenőrizd az 1-es és a 3-as horizontot, és lezárás előtt gondoskodj a README és a megoldás összhangjáról.”

**Piszkozat ehhez: #1061:** „Megerősítve: a jelenlegi TextBlob már nem teszi elérhetővé a translate függvényt(). #1071 külön fordítási függőséget kínál, míg az #1062 a korábbi hívást futtathatatlanná teszi. Az élő helyettesítő szolgáltatásra irányuló kérést az ellenőrzés során korlátozták, ezért nem állítjuk, hogy teljes körűen minősítettük. Lezárás előtt kérjük, döntsetek egy támogatott, opcionális szolgáltatási megoldásról.”

**Piszkozat ehhez: #1059:** „A jelenlegi scikit-learn-környezetben megerősítve. A #1070-es és a különálló értékelési sorrendjavítás, a #1069-es együttes alkalmazásával mind a négy Python-osztályozási megoldás lefut. Ez az egyesített javításcsomagra vonatkozó bizonyíték, nem különálló PR-fej CI-eredménye. Kérjük, az elavult elsődleges hívás megtartása helyett ellenőrizzétek az explicit OneVsRestClassifier-módosítást.”

**Piszkozat ehhez: #1056:** „Megerősítve. A #1057-ben javasolt helyettesítő oldal létezik, de a hivatkozott rész a polinomiális példák helyett a logaritmikus transzformációhoz vezet. Egy beágyazott javaslat most az élő polinomiális regressziós példák szakaszára mutat. Kérjük, alkalmazd ezt a célzott javítást, majd hagyd, hogy a generált fordítások újraszinkronizálódjanak az angol forrásból.”

**Piszkozat ehhez: #1055:** „Az újramintavételezés utáni adatok szétválasztása veszélyezteti az értékelési eloszlást. #Az 1069-es az újramintavételezést a tanítóadatokra korlátozza; mind a négy Python-megoldásjegyzetfüzet lefut vele és az #1070-essel. Kérjük, a korábban kiegyensúlyozott adatállomány újrafelhasználása helyett generáld újra az eredeti, kiegyensúlyozatlan, tisztított CSV-fájlt, és lezárás előtt ellenőrizd az elkülönített adatokon kapott metrikákat.”

## 4. Pull requestek áttekintése

Az eredeti leltár a következőket használta: `gh pr list --state open --limit 200`. Mind a 25 meglévő PR-t ellenőriztük hatókör, fejverzió, ellenőrzések, CLA, ütközések,/egyesítési állapot, generált fordítások és kor alapján. Véleményt csak annak megerősítése után küldtünk be, hogy a PR még nyitva volt az ellenőrzött fejverzión; a hibás polinomiális hivatkozás tényleges, beágyazott GitHub-javaslatot kapott.

Az alábbi CI-oszlop azokat az ellenőrzéseket tartalmazza, amelyeket a GitHub a rögzített pillanatképben jelzett. A sikeres CLA- vagy CodeQL-ellenőrzés nem jelenti a notebook végrehajtását. Az eredeti egyesítési metaadatok szerint a PR egyesíthető volt, de blokkolta a kötelező/ellenőrzés; a későbbi listaválaszok időnként `UNKNOWN`értéket adtak vissza, ami nem bizonyítja, hogy megszűnt volna az ütközés vagy az ellenőrzési akadály.

A kort és az inaktivitást 2026. december 9-ig, UTC szerinti naptári napokban számoltuk, a létrehozási és/frissítési időpontokból, amelyeket az ellenőrzések beküldése előtt rögzítettünk. Ezek nem elteltórában mért értékek, és nem indokolják egy egyébként érvényes javítás automatikus lezárását.

<!-- PR_TABLE -->

| # | Cím | Kor / inaktív napok | CI-pillanatkép | Kockázat | Döntés / tényleges vélemény |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] A np.float eltávolítása és a behúzási hiba javítása az 1-QLearningben | 8 / 8 | licenc/cla: SUCCESS | A lecke működését érintő változtatás | A teljes jelölt sikeresen lefutott; emberi ellenőrzés; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] A 2-Gym lecke átállítása a régi Gymről Gymnasiumra | 8 / 8 | licenc/cla: SUCCESS | Működést érintő migráció; nem determinisztikus tanulás | A teljes jelölt sikeresen lefutott; összevonás #1082-vel; emberi ellenőrzés; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Az óránkénti adatok betöltésének javítása pandas 3 alatt | 8 / 8 | licenc/cla: SUCCESS | Részleges kompatibilitási lefedettség | Lezárás javasolt; az összevont változat felülírja #1101; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Letölthető verskorpusz visszaállítása az NLP-hangulatelemzési feladathoz | 13 / 13 | licenc/cla: SUCCESS | Kis adaterőforrás-dokumentációs módosítás | Végpont/helyi hangulatelemzés ellenőrizve; karbantartói döntés; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] A klaszterezési README kódjának frissítése | 19 / 19 | licenc/cla: SUCCESS | Vegyes munkafolyamat-hatókör; érvénytelen notebook | Változtatások kérése; bontsd szét/távolítsd el a felülírt módosításokat; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Gym-példák migrálása Gymnasiumra | 31 / 18 | licenc/cla: QUEUED | Átfedő, működést érintő migráció | Összevonás ezzel: #1087; különálló fej nincs futtatva; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | karbantartási(i18n): fordítások szinkronizálása a legújabb forrásmódosításokkal | 33 / 32 | Elemzés (műveletek): SUCCESS; Elemzés (javascript-typescript): SUCCESS; Elemzés (python): SUCCESS; licenc/cla: QUEUED; CodeQL: SUCCESS | Generált fordítások; kívül esik a szerkesztési hatókörön | Fordítási karbantartói ellenőrzés; automatikus egyesítés nélkül; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Az ARIMA-előrejelzési célváltozók és az ábratengelyek javítása | 33 / 0 | Elemzés (műveletek): SUCCESS; Elemzés (javascript-typescript): SUCCESS; Elemzés (python): SUCCESS; CodeQL: SUCCESS; licenc/cla: SUCCESS | Előrejelzés helyessége | Javasolt horizont-/és ábraellenőrzés; emberi ellenőrzés; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Az eltávolított TextBlob-fordítási API cseréje | 33 / 0 | Elemzés (műveletek): SUCCESS; Elemzés (javascript-typescript): SUCCESS; Elemzés (python): SUCCESS; CodeQL: SUCCESS; licenc/cla: SUCCESS | Új szolgáltatás/függőség; futásidejű korlátozás | Javasolt változtatások; a privát függőségi döntés még függőben; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Az elavult LogisticRegression-paraméter cseréje multi_class paraméter | 33 / 0 | Elemzés (műveletek): SUCCESS; Elemzés (javascript-typescript): SUCCESS; Elemzés (python): SUCCESS; CodeQL: SUCCESS; licenc/cla: SUCCESS | Eltávolított API; az OvR-szemantika megőrzése | Az együttes Python-futtatások sikeresek; emberi ellenőrzés; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] A SMOTE alkalmazása csak a tanító- és tesztadatok szétválasztása után | 33 / 0 | Elemzés (műveletek): SUCCESS; Elemzés (javascript-typescript): SUCCESS; Elemzés (python): SUCCESS; CodeQL: SUCCESS; licenc/cla: SUCCESS | Adatszivárgás az értékelésbe / metrikák | Az együttes Python-futtatások sikeresek; emberi/ellenőrzés; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Az ARIMA-lecke kimeneti táblázatának és ábrázolásának javítása | 33 / 33 | licenc/cla: SUCCESS | Hibás negyedik célváltozó | Változtatások kérése; részesítsd előnyben #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] A TextBlob translate-példa javítása a 3-Translation-Sentimentben | 35 / 33 | licenc/cla: SUCCESS | A feladat továbbra sem futtatható | Támogatott megoldás összevonása ezzel: #1071; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Javítás: multi_class elavult paraméterhiba | 38 / 32 | licenc/cla: SUCCESS | Az elavult fő hívás megmaradt | Változtatások kérése; részesítsd előnyben #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | A polinomiális regressziós példák hibás hivatkozásának javítása (#1056) | 41 / 33 | licenc/cla: SUCCESS | Rossz alfejezetre mutató hivatkozás | Változtatások kérése; beágyazott cserejavaslat közzétéve; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licenc/cla: QUEUED | Nem integrált, a gyökérprojektet nem érintő változtatás | Lezárás vagy különálló, célzott javaslat készítése ajánlott; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Az üres notebook javítása az érvényes JSON-struktúra visszaállításával (#1010) | 62 / 33 | licenc/cla: QUEUED | A kidolgozott megoldás felváltja a tanulói gyakorlatot | Lezárás javasolt; felülírta a következő: #1096; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] A képutak és hivatkozások javítása az R-es megoldásjegyzetfüzetekben | 63 / 33 | licenc/cla: SUCCESS | Dokumentációs hivatkozások az R-forrásokban | Újrabázisra helyezés javasolt; az R-renderelés nem érhető el; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | A STAT 501 polinomiális regressziós példáihoz tartozó hivatkozás átirányítása a jelenlegi oldalra | 72 / 33 | licenc/cla: SUCCESS | Generált fordítások; rossz alfejezet | Változtatások kérése; az angol javítás összevonása; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] A már nem elérhető Microsoft Responsible AI-hivatkozás cseréje | 72 / 26 | licenc/cla: SUCCESS | Egyszerű forráshivatkozás-módosítás | A feltételes automatikus egyesítés elutasítva; karbantartói döntés; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | elavult pandas-használat as_matrix javítása | 88 / 33 | licenc/cla: SUCCESS | Részleges/duplikált segédfüggvény-módosítás | Lezárás javasolt; felülírta a következő: #1101; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] A GitHub Codespaces gyorstalpaló és a tantervi útvonalak ütemtervének hozzáadása a README-hez | 88 / 33 | licenc/cla: SIKERES | Jelentős beállítási/ütemterv-kiegészítés | Javasolt szétválasztás/követelmények pontosítása; felelősi felülvizsgálat; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | javítás(dokumentáció): a szövegformázás frissítése a 2-Regression tools notebookban | 90 / 33 | licenc/cla: SORBAN ÁLL | A kezdőpéldát felváltja a kidolgozott példa | Lezárás javasolt; ezt felváltotta: #1096; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Cserélje le a as_matrix() helyére ezt: to_numpy() tömbök esetén | 121 / 33 | licenc/cla: SIKERES | A központi segédfüggvény módosításának másolata | Lezárás javasolt; ezt felváltotta: #1101; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Cserélje le a as_matrix() helyére ezt: to_numpy() a kompatibilitás érdekében | 121 / 33 | licenc/cla: SIKERES | Csak egy helyi segédfüggvény | Lezárás javasolt; ezt felváltotta: #1101; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Összevonási műveletek

Az egyetlen összevonási kísérletet a következő feltétel védte: `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, miután ellenőriztük annak szűk hatókörét és a helyettesítő célpontokat. A GitHub elutasította, mert ebben a tárolóban nincs engedélyezve az automatikus összevonás. Ezt nem követte azonnali összevonás, másik összevonási API használata, kényszerített push vagy a védelmi szabály megkerülése.

Ez a munkamenet nem vont össze automatikusan főverziós migrációt, munkafolyamat-módosítást, generált fordítási PR-t vagy érdemi modellezési módosítást. A GitHub később az újonnan megnyitott javítási PR-ek összevonásáról számolt be; ezek aktuális állapotai alább szerepelnek, anélkül hogy ezeket a külső összevonásokat ennek a felülvizsgálatnak tulajdonítanánk.

## 5. Biztonsági megállapítások és korlátok

Az érzékeny szkennerrekordokat és az alkalmazhatósági kutatást privát munkamenet-artifaktumokban tartottuk. Nyilvános issue-kban nem tettünk közzé sebezhetőségi részleteket. A privát, MSRC-központú triázstervezet **nem** benyújtott biztonsági figyelmeztetés, és nem állítja, hogy a szkenner által jelzett problémák kihasználható sebezhetőségeknek bizonyultak.

Az alapállapotban **26 nyitott Dependabot-riasztás** (3 kritikus, 8 magas, 13 közepes, 2 alacsony), **60 nyitott kódvizsgálati riasztás** (43 magas, 17 közepes)volt, és a rögzített API-válasz nem tartalmazott titokszkennelési riasztásrekordot. A különböző szkennerek számai átfednek, ezért nem adhatók össze a kihasználható sebezhetőségek egyedi számává. Az üres titokszkennelési válasz nem bizonyítja, hogy az előzményekben nincs titok.

| Súlyosság | Terület | Megállapítás / bizonyíték állapota | Javítás vagy következő lépés | PR |
|---|---|---|---|---|
| KRITIKUS / MAGAS / KÖZEPES / ALACSONY, a szkenner besorolása szerint | Függőségi riasztások | 26 riasztás az alapállapotban; a tároló egészére vonatkozó érintettség és a lezárás nem igazolt | A beolvasztott függőségi gráfok újbóli vizsgálata; a fennmaradó, jegyzékfájl-specifikus riasztások privát triázsa | #A 1102-es PR a kvíz függőségi gráfját cseréli le, nem a tároló összes függőségét |
| MAGAS / KÖZEPES, a szkenner besorolása szerint | Kódvizsgálat | 60 riasztás az alapállapotban; 57 generált R HTML-re vonatkozik/szállítói tartalom | Újragenerálás támogatott R-eszközlánccal és újbóli vizsgálat; a fennmaradó saját forrású rekordok privát értékelése | Nincs általános elutasítás vagy kézi javítás a tömörített könyvtárakban |
| Függőségi auditmegállapítás, nem állítás kihasználhatóságról | A kvíz npm-függőségi gráfja | Eredeti audit: 41 találat; az új, zárolt gráfban nincs jelentett találat | A tiszta telepítés, build, lint, célzott tesztek és a teljes böngészős ellenőrzés sikeres volt | #1102 |
| ALACSONY, megerősítés | Meglévő munkafolyamat-token hatókörei | A zárolási/SLSA-buildben nem voltak kifejezetten megadva a minimális hatókörök | Az issue-zárolási feladat csak issue-írásra kapott jogosultságot; a build alapértelmezése csak olvasási jogosultságra változott; a meglévő eredetigazolási hatókörök megmaradtak | #1103 |
| ALACSONY, helyesség / integritás | Az eredetigazolási munkafolyamat kimenete | A hash-lépés a feladat kimenetét felhasználótól eltérő kulcsot adott ki | Kapcsolja össze a kiadott `digests` kulcsot, és ellenőrizze a fájlok tényleges hashértékeit | #1103; a tényleges kiadási objektumokról még dönteni kell |
| Megerősítés, távoli kihasználás nem igazolt | Helyi Flask-oktatóanyag | Bemeneti/beállítási/hibakeresési viselkedése sérülékeny volt; csak megbízható helyi modellbetöltést figyeltünk meg | Megadott, véges/tartomány-ellenőrzött jellemzők, kifejezett hibák, determinisztikus modellútvonal és hibakeresés nélküli indítás | #1100 |
| Nem megerősített alkalmazhatóság | Opcionális, csak ellenőrzéshez használt függőség | Egy korábbi biztonsági figyelmeztetés nyitott végű verziótartománya további jelzést eredményezett; a későbbi verziók kártékony volta nem igazolódott | A hozzáadott függőséget eltávolítottuk a figyelmeztetés elrejtése nélkül; a visszaállított környezet auditja nulla találatot jelent; a privát utánkövetés megmaradt | A felülvizsgálat során ebből a kísérletből nem került be új függőség |
| Nem ellenőrzött | Gyökérszintű PDF-eszközök | A gyökérszintű npm audit mindkét konfigurált és közvetlen registry-próbálkozás során „must provide string spec” hibával meghiúsult | A javítás/az audit reprodukálása/külön eszközfüggőségi gráfban; ez nem tekinthető tiszta eredménynek | Karbantartói utánkövetés |

Mind az öt megvizsgált, aktuális munkafolyamat már commit-SHA-ra hivatkozó actionöket használt. Nem igazolódott `pull_request_target` használat vagy nem megbízható eseménykifejezés közvetlen beillesztése shell-parancsokba a korlátozott forráskód-áttekintésben. Ez nem jelent teljes körű biztosítékot a jövőbeli munkafolyamat-módosításokra vagy a harmadik féltől származó actionök belső működésére.

Az elkülönített környezet végső `pip-audit` jelentése szerint nincs ismert sebezhetőség **az opcionális, csak ellenőrzéshez használt függőség eltávolítása után**. Ez nem bizonyítja, hogy a korábbi futtatás biztonságos volt, nem igazolja az artifaktumok eredetét, nem auditál minden lehetséges tanulói telepítést, és nem helyettesíti a GitHub-riasztások triázsát. A további, nem megbízható függőségekkel végzett munka előtt hozza létre újra az eldobható ellenőrzési környezeteket.

### A biztonsági felülvizsgálat összefoglalójának formátuma

Az alábbi megerősített megerősítési megállapítás alacsony súlyosságú; nem egy újonnan kimutatott, kihasználható sebezhetőség. A kizárólag szkenner által jelzett rekordokat külön kell kezelni ettől a forráskódszintű megállapítástól.

| # | Súlyosság | Fájl | Sorok | Sebezhetőség | Bizonyosság |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ ALACSONY | `.github/workflows/lock.yml` | 10–11, rögzített hatókör | Nem volt kifejezetten megadva a token minimális hatóköre; javítva | 10/10 a konfigurációs megfigyeléshez |

A karbantartó a felülvizsgálat során a „Minden probléma javítása” lehetőséget választotta. A fent leírt, meghatározott hatókörű javítások elkészültek; a szkenner által jelzett, még nem tisztázott alkalmazhatóság, az R újragenerálása és a környezet minősítése kifejezetten nyitott maradt, és nem tüntettük fel őket javított sebezhetőségként.

## 6. Megnyitott javítási PR-ek

Minden javítás külön ágat használ/témája, és megtartja a tároló teljes fordítási PR-sablonját N/A kontextus. Az angol kvízforrás a következő alatt található: `quiz-app/src/assets/translations/en.json` nem generált gyökérszintű fordítás. A nem angol kvízforrásfájlokat nem módosítottuk.

Az alábbi állapotok aktuális pillanatképek, nem jövőbeli állapotra vonatkozó ígéretek. A teljes bizonyítékok és a fennmaradó korlátozások az egyes PR-ek törzsében találhatók; a jelentést frissíteni kell, nem pedig hallgatólagosan a felülvizsgálat részének tekinteni minden későbbi tárolómódosítást.

<!-- FIX_PR_TABLE -->

| PR | Téma | Aktuális állapot | Ellenőrzés |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Négy érvényes, üres kezdő notebook visszaállítása | BEOLVASZTVA | Négy nbformat-/hivatkozási/nbconvert-füstteszt |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | 26 angol README-kvízpár összekapcsolása | BEOLVASZTVA | 52 aktuális cím/azonosító; pontos, csak tartalmat érintő engedélyezőlista |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | pandas klaszterezési/seaborn-kompatibilitás | BEOLVASZTVA | Két teljes megoldás és ábra/klaszterinvariánsok |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Régi kvízhivatkozások javítása az angol R-forrásokban | BEOLVASZTVA | 14 fájl / 22 csere; 11 aktuális végpontcím |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask-bemenetek és helyi beállítás | BEOLVASZTVA | 10 teszt tényleges modellel |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Idősor-segédfüggvény/betöltőkompatibilitás | BEOLVASZTVA | Öt segédfüggvény, három célzott teszt, három teljes megoldás |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Kvíz Vue-/futásidejű/build-összehangolás | BEOLVASZTVA | Tiszta telepítés, audit, tesztek/lint/build és teljes DOM-ellenőrzés |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Munkafolyamat-hatókörök és eredetigazolási kimenet | BEOLVASZTVA | Tényleges Bash-hashfolyamat és YAML-/rögzítési invariánsok |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Bevezető angol kvíz helyessége | BEOLVASZTVA | Csak négy szövegkarakterlánc; kvízintegritás/lint/build |

Fő eredményellenőrzések:

- Négy nulla bájtos kezdőfájlból érvényes, üres, 4-es formátumú notebook lett. Mind a négy megfelelt az nbformat- és nbconvert-füstteszteknek; nem másoltunk kész megoldásokat vagy külső adatkészleteket a feladatokba.
- Mind az 52 vizsgált, angol README-kvízvégpont HTTP 200 választ adott **és a várt kvíz-H1-et**, jelenítette meg, nem pusztán SPA-tartalékoldalt. Az R-források utólagos javítása 14 fájlban 22 cserét végzett, és ellenőrizte mind a 11 különálló végpontcímet; nem állította, hogy az R-kód futtatása megtörtént.
- Mindkét klaszterezési megoldás lefutott a numerikus korreláció, a modern seaborn és a cellatípusok javítása után. Ellenőriztük, hogy a könyökmódszer tíz értéke nem növekszik, és a három klaszterhez történő hozzárendelés teljes.
- Mind az öt idősor-betöltő/segédfüggvény megőrizte a pontos óránkénti értékeket és a tenzorinvariánsokat, több időhorizonttal együtt. A három teljes megoldás sikeres volt; a meglévő jellemzőnév-/kovariancia-/figyelmeztetésszűrési korlátokat a következő helyen rögzítettük: #1101.
- A kvízek végső, éles környezetű DOM-ellenőrzése mind az 52 angol kvízt, 156 helyes válaszra kattintást, 52 helytelen válaszhoz kapcsolódó visszajelzést, mind a hét lokalizációban egy-egy kvízt, útvonal-visszaállításokat, közvetlen francia nyelvi inicializálást, örököltkulcs-alapú lokalizációs tartalékot és ismeretlen útvonal megjelenítését ellenőrizte. Az alkönyvtáras telepítés is helyesen jelenítette meg a francia tartalmat, a megfelelő router-/eszközalappal.
- A kvíz helyességének későbbi, négy szövegkarakterláncot érintő javítása megfelelt az integritásteszteknek, a lintnek és a buildnek. Nem szabad azt állítani, hogy az előző, 52 kvízre kiterjedő böngészős ellenőrzés ezek után a későbbi szövegmódosítások után futott le.

## 7. Emberi karbantartói döntések és utánkövetés

Ez a felülvizsgálat nem zárt le hallgatólagosan issue-kat, nem törölte más közreműködők ágait, és nem módosította a szerzőséget/vagy a licencelést, továbbá nem szerkesztett kézzel generált fordításokat. A fennmaradó tételek valódi ellenőrzési és/felelősségi korlátok, nem pedig annak állításai, hogy egy hiányzó előfeltétel szükségképpen kódhibát jelent.

A következő minősítést a felülvizsgált javítások beolvadása utáni, egyetlen egyesített verzióval kell elvégezni. Ne állítson elő új, teljesen sikeres összesítést különböző ágakon, környezetekben, adatkészleteken és végrehajtási szabályokkal lefuttatott ellenőrzések összeadásával.

| Döntés / munka | Elvárt eredmény |
|---|---|
| Osztályozási modellezés | Felülvizsgálat #1069/#1070 együtt; a kiegyensúlyozatlan forrás-CSV újragenerálása, a Python és az R újbóli futtatása, valamint a visszatartott adatokon mért mutatók értékelése |
| ARIMA-szemantika | Felülvizsgálat #1072 a #1101 után; 1-es/és 3-as időhorizont, valamint az ábrák tesztelése; a hibás, extra célváltozót használó alternatíva csak egyeztetés után zárható le |
| Megerősítéses tanulási migráció | Összevonás #1087/#1082, az asztali megjelenítés ellenőrzése, a nem determinisztikus tanulási teljesítmény dokumentálása; a #1088 külön mérlegelendő |
| Fordítási gyakorlat | Támogatott opcionális szolgáltatás/függőség kiválasztása privát függőségvizsgálat és sebességkorlátozás kezelése után; összevonás #1071/#1062 |
| R-eszközlánc | R 4.x, CRAN-csomagok és R Jupyter-kernel biztosítása; kilenc R-notebook futtatása és mind a kilenc Rmd-forrás renderelése |
| Generált R HTML | Újragenerálás és újbóli vizsgálat; a szkenner alkalmazhatóságára vonatkozó bizonyítékok privát megőrzése |
| Szállodai adatkészletek | Az adatok beszerzése a használati feltételeik betartásával, az előfeltételként szükséges szűrt fájlok előállítása, majd a szállodai értékelés minden szakaszának futtatása |
| Hiányzó belső/erőforráshivatkozások | Felülvizsgálat #1048, a #1057-es PR soron belüli javításának alkalmazása, valamint a függelékben felsorolt fennmaradó külső források kiválogatása |
| Értékelési struktúra | Döntés arról, hogy a hibakeresés része-e az értékelésnek; a 25 számozott lecke és utóiratok összehangolása a 26 értékeléses bemutatóval; a lokalizált kvízforrás tudatos szinkronizálása |
| Kiadás/PDF-eszközök | Az SLSA helyőrző tárgyainak lecserélése tényleges artifaktumokra vagy a nem használt sablon eltávolítása; a gyökérszintű PDF-build auditjának reprodukálása/mielőtt támogatottnak nyilvánítanánk |
| Összevonási szabályzat | A jelenlegi tiltás fenntartása vagy az automatikus összevonás kifejezett engedélyezése a tároló szokásos szabályzata alapján; soha ne kerülje meg a szabályzatot |
| A tartalom teljessége | A független ábra-/magyarázó szöveg-/szerzői/Python–R-elérhetőségi felülvizsgálat befejezése; a szerkezeti jelölők vizsgálata és a végrehajtás nem igazolja minden magyarázat helyességét |

### Javasolt CI, nincs megvalósítva vagy beolvasztva

Javaslat egy külön PR-re/heti minősítési munkafolyamathoz a következőn: `pull_request` és heti ütemezéshez, alapértelmezés szerint csak olvasási jogosultsággal, SHA-ra rögzített actionökkel, korlátozott párhuzamossággal/időkorlátokkal és feltöltött hibabizonyítékokkal. Ennek futtatnia kell a kvíz tiszta telepítését,/tesztjeit,/lintjét,/buildjét és a generált eszközök ellenőrzését, a hivatkozások vizsgálatát, a kész Python-megoldásokat nbconvert segítségével, valamint az R-notebookokat/és az Rmd-fájlokat egy konfigurált R 4.x feladatban.

A kezdőfeladatok helyőrzőit különítse el a kész megoldásoktól. A külső adatkészletek követelményeit tegye egyértelművé, és használjon engedélyezett gyorsítótárazott tesztadatokat vagy külön, adatokhoz hozzáférő feladatokat; soha ne tegyen zölddé egy ellenőrzést sikertelen kódcellák kihagyásával, figyelmeztetések globális elnyomásával vagy másik adatkészlet hallgatólagos használatával. Ne tegye elérhetővé a hitelesítő adatokat és a hozzáférés-korlátozott adatkészleteket forkból indított PR-ek futtatásakor. Ez az átfogó munkafolyamat csak javaslat; #az 1103 két meglévő munkafolyamatot módosít, nem ezt a javasolt új ellenőrzési kaput.

## Bizonyítékok és függelék a függőségekről

A géppel olvasható bizonyítékokat privát munkamenet-artifaktumok őrzik: az alapállapot leltára, mind az 51 notebook eredményei,/időmérései,/naplói, a kinyert hivatkozási eredmények, a végső böngészős eredmények, a jelölt PR-ek futtatásai, a munkafolyamat hash-ellenőrzései, a függőségek verziói,/elavult eredményei és a közzétett felülvizsgálati azonosítók. A nyers biztonságiriasztás-JSON, a privát biztonsági figyelmeztetési jegyzetek és a letöltött korpuszadatok **nincsenek** a jelentéshez beadva.

Az alább generált szakaszok csak nem érzékeny végrehajtási,/függőségi/és hivatkozási bizonyítékokat tesznek közzé. A blokkolt vagy sikertelen ellenőrzéseket szándékosan megőrizzük, nem helyettesítjük őket sikeresnek látszó összefoglalóval.

<!-- GENERATED_EVIDENCE -->

### A. Függőségi leltár és verziókkal kapcsolatos döntések

Az alábbi Python-importok adott esetben disztribúciókhoz vannak rendelve. A standard könyvtár és a tároló helyi moduljai külön szerepelnek; a lexikai importleltár nem képes minden dinamikusan betöltött függőséget felderíteni. A telepített verziók az elkülönített felülvizsgálati környezetet írják le, nem egy mindenki számára érvényes, a tárolóban rögzített zárolási fájlt.

A géppel olvasható [függőségi leltár](../../REVIEW_DEPENDENCIES.json) forrásonkénti import-/és R-csomag-hozzárendeléseket, a két npm zárolási fájl összes bejegyzését (registry-hitelesítő adatok nélkül/URL-eket)tartalmazza, továbbá a közvetlen jegyzékeket, követelményfájlokat és az elkülönített ellenőrzési környezetet. A zárolási fájlok SHA-256 értékei az ellenőrzött fájlokhoz kötik ezt a leltárt.

| Importált gyökérmodul | Disztribúció / telepített verzió | Forrásfájlok |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Python szabványos könyvtár | 1 |
| `collections` | Python szabványos könyvtár | 5 |
| `common` | a tárolóban található modul | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Python szabványos könyvtár | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Python szabványos könyvtár | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Python szabványos könyvtár | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Python szabványos könyvtár | 2 |
| `random` | Python szabványos könyvtár | 8 |
| `rlboard` | a tárolóban található modul | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Python szabványos könyvtár | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Python szabványos könyvtár | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Python szabványos könyvtár | 4 |
| `zipfile` | Python szabványos könyvtár | 4 |

A hatókörben talált egyetlen nyomon követett Python-követelményfájl a következő: `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, és egyik függőség verziója sincs rögzítve. A többi lecke utasításokra/támaszkodik az importáláskor, nem pedig egy teljes, közös zárolási fájlra.

**R közvetlen csomagleltára:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. A verziókat/és az elavult állapotot R nélkül nem ellenőriztük; az ezekkel a metacsomagokkal telepített tranzitív csomagok verziója itt nincs külön rögzítve.

| npm-jegyzék | Közvetlen függőség | Megadott verziótartomány |
|---|---|---|
| `package.json` (fejlesztői függőségek) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (függőségek) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (függőségek) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (függőségek) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (fejlesztői függőségek) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (fejlesztői függőségek) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (fejlesztői függőségek) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (fejlesztői függőségek) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (fejlesztői függőségek) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (fejlesztői függőségek) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (fejlesztői függőségek) | `vue-eslint-parser` | `^10.0.0` |

A gyökérkönyvtár és a kvíz zárolási fájljait is leltárba vettük. A gyökérkönyvtár PDF-jegyzéke a docsify-to-pdf 0.0.5 verzióját deklarálja; a csomagnyilvántartás szerint szintén a 0.0.5 a legújabb, ez azonban nem bizonyítja, hogy a tranzitív függőségi gráfja vagy a PDF-futtatás biztonságos. Az audit hibája továbbra sincs megoldva.

| Az npm outdated által jelzett kvízfüggőség | Jelenlegi | Kívánt | A nyilvántartásban legújabb |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

A Vue/3.6-os RC fordítóverzióját és a Vue I18n 12 alfaverzióját nem vettük át. A Router 5 és az ESLint 10 további, főverzió-váltásra jelölt jelölt; ezeket nem frissítettük észrevétlenül, és nem tüntettük fel úgy, mintha a Router 4 / és az ESLint 9 ellenőrzésével teszteltük volna őket. Minden meglévő deklarált verziótartomány teljesült. Az egyetlen elavultnak jelzett telepített Python-csomag az mpmath 1.3.0 volt, szemben az 1.4.1-es verzióval; a telepített SymPy megköveteli a `mpmath>=1.1.0,<1.4`verziót, ezért a vak frissítés megsértené ezt a korlátozást.

**Elavult/és eltávolított interfészek reprodukálva:** sklearn `multi_class`; a pandas óránkénti `H` és `as_matrix`; a NumPy `np.float`; vegyes típusú `corr`; a seaborn `FacetGrid(size=...)` és a pozicionális `lineplot`; a TextBlob `translate`; a régi Gym reset/step/render szerződései. Nem `mean_squared_error(squared=...)` volt ilyen hívás az ellenőrzött angol nyelvű idősoros forrásokban, ezért nem készült találgatáson alapuló helyettesítés.

**Böngészőbeli/CDN-függőségek:** A futás során a Docsify 4.13.1-es verzióját észleltük. A cuisine HTML-fájl ONNX Runtime Web 1.9.0-re hivatkozik. A tényleges böngészős alkalmazás betöltötte ezt a futtatókörnyezetet/és a modellt, elutasította az üres kiválasztást, majd a natív ONNX-inferenciával egyezően a japanese értéket adta vissza szójaszósz esetén. Ezek a gyors ellenőrzések nem bizonyítják az összes kombináció helyességét, a pontosságot, a CDN integritását vagy a böngésző jövőbeli verzióinak támogatását.

### B. Az eredeti notebookok futtatási naplója

Ezek az eredeti alapállapot eredményei, nem pedig a különálló javítások utáni frissített összesítések. Az időtartamok notebookonkénti folyamatmérések, nem összeadódó falióra-idők.

| Notebook | Alapállapot eredménye | Másodperc |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | sikertelen | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | R hiánya miatt blokkolva | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | sikeres | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | sikeres | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | R hiánya miatt blokkolva | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | sikeres | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | sikeres | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | R hiánya miatt blokkolva | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | sikeres | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | sikeres | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | R hiánya miatt blokkolva | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | sikeres | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | sikertelen | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | sikeres | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | sikeres | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | R hiánya miatt blokkolva | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | sikeres | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | sikeres | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | R hiánya miatt blokkolva | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | sikertelen | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | sikeres | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | R hiánya miatt blokkolva | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | sikeres | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | sikeres | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | sikeres | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | sikeres | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | R hiánya miatt blokkolva | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | sikertelen | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | sikeres | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | R hiánya miatt blokkolva | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | sikertelen | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | sikertelen | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | sikertelen | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | sikertelen | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | sikertelen | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | sikertelen | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | sikertelen | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | sikertelen | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | sikertelen | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | sikertelen | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | sikeres | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | sikertelen | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | sikeres | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | sikertelen | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | sikertelen | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | sikertelen | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | sikertelen | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | sikertelen | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | sikertelen | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | sikertelen | 41.7 |
| `PyTorch_Fundamentals.ipynb` | sikeres | 18.6 |

A kilenc Rmd-forrást is leltárba vettük, de nem rendereltük. A nyers hibák, figyelmeztetések és végrehajtott másolatok nem nyilvánosak. Néhány eredeti notebook belsőleg elnyomja a figyelmeztetéseket, ezért a figyelmeztetések rögzítése nem teljes körű. A Windows/Jupyter-eseményhurokkal kapcsolatos értesítéseit és a nem végzetes modellfigyelmeztetéseket nem minősítettük át sikeres elavuláskezelésnek.

### C. 404-es hibával visszatérő külső céloldalak/Az alapállapotban 410-es hibával

A HTTP-állapotkód pillanatfelvétel, nem bizonyíték a végleges megszűnésre. Az URL-ek kódformában szerepelnek, így ez a bizonyítékokat tartalmazó függelék nem tünteti fel ajánlott tanulási hivatkozásként az ismerten hibás céloldalakat. A tizenegy megszűnt R-kvíz céloldalát lecseréltük a #1099-es számban; a többi alapállapotbeli céloldal még válogatást és/újraellenőrzést igényel.

| Állapot | Eredeti céloldal |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Négy hiányzó belső hivatkozás volt: a két regressziós R notebook képfájl-útvonala (`../images/slope.png`, `../images/calculation.png`) és a hiányzó `https://` a janitor URL-nél az R notebookban és az Rmd-ben. #a 1048-as számú PR ezeket és a korábbi leckékhez kapcsolódó hasonló útvonalakat is lefedi; nem tekintettük már egyesítettnek.

### D. Megismételhető parancscsaládok és korlátaik

A megőrzött munkamenet-szkriptek rögzítik a pontos argumentumokat és az eldobható másolatok előkészítését. Az alábbiak parancscsaládok, nem pedig annak állítása, hogy minden opcionális hívás sikeres volt.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

A fenti kvízparancsok az új gráfon sikeresen lefutottak; az éles környezet eszköztesztje kétszer is sikeres volt. A dokumentált `/ml-test/` alapútvonalas build és a böngészős útvonal is sikeres volt. A régi, rögzített PR-1089 proxyteszt-környezet nem a Vite általános tesztje, és nem állítottuk róla, hogy az új alkalmazással sikeresen lefutott volna.

A jelöltek besorolása/megerősítéses futtatások eldobható másolatokat használtak. A telepítési parancsokat kihagytuk, hogy ne módosítsuk a közös validációs környezetet; a telepítést/és importálást vegyesen végző cellák importjai megmaradtak. Az oktatási ciklusokat nem rövidítettük le. A kezdeti, kihagyott import miatt fellépő Gym-hiba és a rövid futáskeret miatt bekövetkező Q-learning-időtúllépés a tesztkeret/futáskeretének hibái voltak; a végső, teljes futások eredményeit külön rögzítettük, nem tüntettük el.

Az érzelemelemzési megoldás később mind a hat cellán sikeresen lefutott, miután előkészítettük a közkincsnek minősülő Project Gutenberg 1342-es könyv helyi példányát, és telepítettük az NLTK `punkt_tab` erőforrását. Ezt a helyi tesztpéldányt nem véglegesítettük, és nem azonos a külső fordítási szolgáltatáshoz intézett sikeres kéréssel, amelyet korlátozott a szolgáltatás sebességkorlátja.

A gyökérkönyvtári npm audit sikertelen volt; az R renderelési/kernel-futtatások, a konténerbuild, a teljes hotelértékelési megoldások és az összes tartalomra kiterjedő, javítás utáni egységes újrafuttatás még nem készült el. Ezek a hiányosságok nem teszik lehetővé annak általános kijelentését, hogy minden zöld, vagy hogy minden biztonsági problémát kijavítottunk.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->