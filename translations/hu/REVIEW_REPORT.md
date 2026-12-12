# A repository állapotának áttekintése

Áttekintés dátuma: **2026. december 9.**. Eredeti kiindulási állapot: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. A későbbi javítások és jelölt-ellenőrzések az alább egyenként azonosított ágakon történtek; ez **nem** az összes oktatóanyag egyetlen, javítás utáni, tiszta tanúsítása.

Az áttekintés a következőket követte: `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, valamint `TROUBLESHOOTING.md`. A részleges klónozás kizárta a generált `translations/` és `translated_images/`elemeket. A javítások csak az angol nyelvű forrásokat érintik; a generált tananyagfordításokat újra kell szinkronizálni a Co-op Translator segítségével. A meglévő szerzőket, köszönetnyilvánításokat, licencelést és tanulói feladatokra fenntartott helyőrzőket megőriztük.

## 1. Vezetői összefoglaló

**Általános állapot: 5/10-ből, előzetes.** Ez a karbantartó megítélése, nem statisztikai minőségi pontszám. A végrehajtás, a műszaki pontosság, a hivatkozások, a biztonsági ellenőrzés és a karbantartás automatizálása egyaránt 1/2 pontot kap: jelentős javulásokat ellenőriztünk, de egyik terület sem tekinthető teljesen rendezettnek. A pontszám nem értelmezhető kiadási jóváhagyásként.

A kezdeti végrehajtási naplóban **51 jegyzetfüzet szerepel: 20 sikeres, 22 sikertelen, 9 pedig blokkolva volt, mert az R nem állt rendelkezésre**. A 42 Python-jegyzetfüzet közül kezdetben 20 futott le; az üres feladatok is beleszámítanak ezekbe a nyers adatokba. A célzott újrafuttatások később igazolták a javított megoldásokat, a visszaállított kezdőstruktúrát, a tényleges Flask-előrejelzéseket, az ONNX-következtetést, a kvízalkalmazást és a Docsify-navigációt. Egy üres kezdőfájl sikeres futása csak elemző/végrehajtási füstteszt, nem jelenti a leckéhez tartozó feladat elvégzését.

Kilenc célzott javító PR nyílt. A GitHub később mind a kilencet összevontként jelezte; ezek az összevonások a munkameneten kívül történtek, nem az itt használt összevonási parancsokkal. Mind a 25 korábban nyitott PR-hez fejellenőrzéssel védett felülvizsgálat készült; két futásidejű értékelést frissítettünk, miután a hosszú futtatások befejeződtek. Az eredeti hét issue továbbra is nyitott, az alábbiakban szereplő állásfoglalásokkal és megfogalmazott megjegyzésekkel.

### A 10 legfontosabb fennmaradó kockázat és döntés

1. **Adatszivárgás az értékelés során:** az osztályozási adatokat az eredeti forrásban az adatok tanító-/és teszthalmazra osztása előtt mintavételezik újra. #Az 1069 tartalmazza az érdemi javítást; az #1070-zel közös Python-ellenőrzés sikeres volt, de karbantartói felülvizsgálat még szükséges.
2. **A több nyelvre kiterjedő minősítés hiányos:** kilenc R-jegyzetfüzetet és kilenc Rmd-forrást nem futtattak le/és nem rendereltek. Az R-csomagok kompatibilitása és az R által generált HTML nem tanúsítható Python-futtatások alapján.
3. **Elavult megerősítéses tanulási API-k:** #Az 1087 Gymnasium-megoldása lefut, de a migráció egy meglévő, felülvizsgálatra váró funkcionális PR része. Egy sztochasztikus futtatás átlagos jutalma 190,17 volt; ez nem bizonyította, hogy a CartPole-v1 feladatot megoldották.
4. **Feloldatlan biztonsági hátralék:** az alapállapotban 26 Dependabot- és 60 kódellenőrzési riasztás szerepelt. A kiválasztott környezetek helyi, tiszta auditjai nem zárják le ezeket a riasztásokat, és nem igazolják a teljes repository biztonságát.
5. **Generált R HTML:** 57 kódellenőrzési riasztás vonatkozik a generált R HTML-re/és a szállított tartalomra. Generálja újra támogatott R-eszközkészlettel, majd futtassa ismét az ellenőrzést; ne szerkessze kézzel a csomagolt/minifikált könyvtárakat.
6. **Külső adatokra vonatkozó előfeltételek:** A szállodai értékelésekkel foglalkozó megoldásokhoz külön beszerzett Kaggle-adatkészlet és származtatott fájlok szükségesek. Nem kerülték meg a hitelesítési, licencelési vagy adatkészlet-letöltési előfeltételeket.
7. **Az ARIMA szemantikája:** Az óránkénti/tenzorkompatibilitás javítva van, de a README előrejelzési időtávjának/tengelyeire vonatkozó javítások az #1072-ben külön felülvizsgálati döntést igényelnek. Ne vonja össze a további célértékeket tartalmazó táblázatot a #1065.
8. **Fennmaradó hivatkozási hátralék:** Kezdetben 29 egyedi külső céloldal adott 404-es választ/vagy 410-es választ, 32 pedig nem volt ellenőrizhető. Tizenegy megszűnt R-kvízvégpontot lecseréltek, de a teljes hivatkozás-ellenőrzést nem futtatták újra egyetlen, végleges, egyesített verzión.
9. **Hiányos automatizált kapuk:** a jelenlegi build-munkafolyamatok nem minősítenek minden Python-/és R-megoldást, adatkészlet-előfeltételt és hivatkozást minden PR-ben. A repository automatikus összevonása le van tiltva; ezt nem kerülték meg.
10. **A kiadási eredetigazolás továbbra is sablonartefaktumokat használ:** az SLSA-kimenet kapcsolata javítva van, de a munkafolyamat továbbra is helyőrző artefaktumokat hoz létre. A karbantartónak valódi kiadási tárgyakat kell kiválasztania, vagy meg kell szüntetnie a nem használt sablont.

### Környezet és lefedettség

| Terület | Mért eredmény |
|---|---|
| Python | Elkülönített Python 3.11.14-környezet; forrásfuttatás eldobható másolatokban |
| A tesztelt alapkészlet | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Egyéb tesztelt futtatókörnyezetek | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / konténer | `Rscript` nem érhető el; a Docker Linux-motorja nem áll rendelkezésre. Nem állítjuk, hogy az R 4.x vagy a devcontainer buildje működik |
| A kvízek integritása | 52 angol kvízazonosító, 156 kérdés, kérdésenként pontosan egy válaszkulcs |
| Hivatkozásleltár | 1 409 kinyert hivatkozás-előfordulás; 570 egyedi külső URL: 509 sikeres, 29 HTTP 404-es/410-es, 32 blokkolt/nem ellenőrizhető; négy valóban hiányzó belső céloldal |
| Docsify | A 4.13.1-es verzió renderelve; a gyökérszintű oldalsávban 19 hivatkozás; a regressziós eszközökről szóló lecke navigációja 15 oldalsáv-hivatkozással és 9-es kvízazonosítókkal renderelve/10 |
| Tartalmi áttekintés | A hibák, API-k, értékelési sorrend, előrejelzési szemantika és kvízek célzott műszaki áttekintése; nem minden szöveges állítás, diagram vagy szerzői attribúció kimerítő, független ellenőrzése |

Függőségek/Az importleltár tartalmazza a Python-segédeszközöket és jegyzetfüzet-cellákat, a Python-követelményjegyzéket, mindkét npm-jegyzéket/és zárolási fájlokat, valamint az R-könyvtárak deklarációit. A darabszámok és az elavult API-k megbízhatóbbak annál a feltételezésnél, hogy minden deklarált függőség külön rögzítve vagy tesztelve van.

## 2. Leckénkénti eredmények

A táblázat megkülönbözteti a lefuttatott megoldást a feladatokat tartalmazó kezdőfájltól. **Az R blokkolva** azt jelenti, hogy sem az R-jegyzetfüzetet, sem a megfelelő Rmd-fájlt nem minősítették. **N/A** azt jelenti, hogy az adott leckéhez nincs megfelelő jegyzetfüzet; nem jelenti azt, hogy a prózai tartalmat függetlenül tanúsították.

A hibás hivatkozások oszlopa az adott lecke fájlfájában az eredeti pillanatfelvételkor 404-es/vagy 410-es választ adó egyedi külső céloldalakat számolja. A nulla nem zárja ki a blokkolt kéréseket, a lágy 404-es tartalmakat, az általános kvízfőoldalakra mutató hivatkozásokat vagy a hiányzó belső céloldalakat. Mind a 26 vizsgált angol nyelvű lecke-README-kvízpárt kijavították, és ellenőrizték az élő címekkel a következőben: #1097.

| Lecke | Futtatások (Python/R) | Pontossági problémák / Korlátok | Elavult API-k | Hibás hivatkozások, alapállapot | Teendő |
|---|---|---|---|---:|---|
| 1. Bevezetés a gépi tanulásba | N/A / N/A | Három kvízfogalmat pontosabban kellett megfogalmazni; nem állítjuk, hogy minden gépi tanulás az agyat utánozza | A célzott szöveges ellenőrzés során nem állapítottunk meg ilyet | 0 | #Az 1104 négy angol kvízszöveget módosít |
| 2. A gépi tanulás története | N/A / N/A | Nem állapítottunk meg célzott műszaki hibát; a történeti állításokat nem forrásoltuk újra kimerítően | N/A | 0 | A kvízhivatkozások javítva; a tartalmi felülvizsgálatot folytatni kell |
| 3. Méltányosság | N/A / N/A | A felelős MI-vel kapcsolatos források cseréjét külön elvégeztük | Megszűnt forrásoldalak | 0 | #Az 1046 felülvizsgálva; az automatikus összevonást a repository szabályzata elutasította |
| 4. Gépi tanulási technikák | N/A / N/A | Nem állapítottunk meg célzott hibát; ez nem teljes pontossági tanúsítás | N/A | 0 | A kvízhivatkozások javítva |
| 5. Regressziós eszközök | A megoldás sikeres; a visszaállított kezdőfájl füsttesztje sikeres / R blokkolva | Az üres kezdőfájlnak feladatnak kell maradnia, nem lemásolt megoldásnak | Nincs olyan hiba, amely blokkolná a Python-megoldást | 1 | #Az 1096 összevonva; az R ellenőrzése továbbra is szükséges |
| 6. Regressziós adatok | A Python-kezdőfájl/megoldása sikeres / R blokkolva | Nem állapítottunk meg új végrehajtási hibát | Nem találtunk blokkoló Python API-t | 0 | Őrizze meg a megoldás kimenete és a kezdő szintű feladat közötti különbséget |
| 7. Lineáris / polinomiális regresszió | A Python-futtatás sikeres / R blokkolva | A javasolt csere az #1057-ben a logaritmikus transzformációt bemutató szakaszra mutat | Forráshivatkozás, nem modell-API | 3 | Javaslat került a megjegyzésbe a polinomiális horgonyra; az #1048 több R-hivatkozást érint/és képet |
| 8. Logisztikus regresszió | A Python-futtatás sikeres / R blokkolva | Nem állapítottunk meg új végrehajtási hibát | Az eltávolított pandas-dokumentációs céloldal helyett megfelelően illeszkedő hivatkozás szükséges | 1 | Őrizze meg a modell szemantikáját; fejezze be az R-/és hivatkozások minősítését |
| 9. UFO webalkalmazás | A megoldás sikeres; a kezdőfájl füsttesztje sikeres / N/A | A tényleges előrejelzésre és/a jellemzők sorrendjére vonatkozó tesztek a/beállítási javítások után sikeresek; pontossági állítást nem teszünk | A változatlan tanító jegyzetfüzetben figyelmeztetések maradtak | 0 | #Az 1096 és az #1100 összevonva |
| 10. Bevezetés az osztályozásba | A megoldás sikeres; a jelölt javításaival is újrafuttatva / R blokkolva | Az SMOTE-t az eredeti adatok szétosztása után kell alkalmazni; a régi, kiegyensúlyozott CSV-t újra kell generálni | Az értékelési sorrend javítása, nem pusztán szintaktikai korrekció | 2 | #Az 1069 felülvizsgálva; négy közös Python-megoldásfuttatás sikeres |
| 11. Első osztályozók | Az alapváltozat sikertelen; a jelölt megoldása sikeres / R blokkolva | Őrizze meg a kifejezett OvR-szándékot az elavult argumentum eltávolításával | Eltávolítva `multi_class` | 3 | #1070 + #Az 1069 kombinált futtatása sikeres; nem független PR-fejű CI |
| 12. További osztályozók | A megoldás sikeres; a jelölt újrafuttatása is sikeres / R blokkolva | Örökli az osztályozási adatok/értékelési sorrenddel kapcsolatos problémáját | Nem állapítottunk meg külön blokkoló API-problémát | 2 | #Az 1069; az R-t és a forráshivatkozásokat még minősíteni kell |
| 13. Alkalmazott osztályozás | A megoldás sikeres; a natív és böngészős ONNX-következtetés is sikeres / N/A | Ugyanaz az adatszivárgási aggály; a következtetési füstteszt nem igazolja a pontosságot | A meglévő böngészős CDN-futtatókörnyezet szintén betöltötte a modellt | 0 | #Az 1069 felülvizsgálva; a szójaszósz-vektor eredményt adott `japanese` mindkét futtatókörnyezetben |
| 14. Klaszterezés vizualizálása | Az alapváltozat sikertelen; a teljes javított megoldás sikeres / R blokkolva | A korrelációt csak numerikus jellemzőkre kell korlátozni | `corr` vegyes típusok; seaborn `FacetGrid(size=...)` | 3 | #Az 1098 összevonva; a numerikus/diagraminvariánsok ellenőrzése sikeres |
| 15. K-közép | Az alapváltozat sikertelen; a teljes javított megoldás sikeres / R blokkolva | A tesztelő jegyzetfüzet tévesen folytonos célváltozót osztályoz; szándékosan nem alakítottuk át | Pozicionális seaborn- `lineplot`argumentum; egy prózai cella Python-kódként megjelölve | 2 | #Az 1098 összevonva; a könyök-/és klaszterellenőrzések sikeresek; a tesztelő modellezési döntést igényel |
| 16. Bevezetés az NLP-be | N/A / N/A | A Python-csomagok mellett az NLTK-erőforrásokat is telepíteni kell | Korpusz-/erőforrás-előfeltételek | 0 | Ne tekintse a csomagok telepítését a korpusz telepítésének |
| 17. NLP-feladatok | N/A / N/A | A kizárólag prózai példákra nem tettünk célzott végrehajtási állítást | Megszűnt külső korpusz-/erőforrás-hivatkozás | 1 | Gondoskodjon a helyettesítő erőforrás kiválasztásáról |
| 18. Fordítás / hangulatelemzés | Az alapváltozatban nem volt helyi szöveg; az összes előfeltétel teljesítése után mind a hat megoldáscella sikeresen lefutott / N/A | Közkincsnek minősülő könyv + `punkt_tab` szükséges; a helyettesítő fordítási szolgáltatás korlátozta a kérések gyakoriságát | Eltávolítva `TextBlob.translate()` a prózai szövegből | 0 | #1071/#Az 1062 felülvizsgálva; a függőség jóváhagyása privát egyeztetést igényel |
| 19. Szállodai értékelések 1 | A kezdőfájl füsttesztje sikeres; a megoldást előfeltétel blokkolja / N/A | Kaggle-adatkészlet szükséges; a teljes megoldást nem minősítették | Az adatok blokkolásán túl nem vonható le következtetés az API-ról | 0 | #Az 1096 összevonva; szerezze be az engedélyezett adatkészletet, majd futtassa újra |
| 20. Szállodai értékelések 2 | A kezdőfájl füsttesztje sikeres; három megoldást előfeltétel blokkolt / N/A | Forrásból származó/szűrt szállodai adatok szükségesek; a kimenet pontossága nem ellenőrzött | Az adatok blokkolásán túl nem vonható le következtetés az API-ról | 0 | #Az 1096 összevonva; az engedélyezett adat-előkészítés után futtassa le az összes szakaszt |
| 21. Bevezetés az idősorokba | Az alapváltozat sikertelen; a teljes javított megoldás 46,25 másodperc alatt sikeres / N/A | A pontos, 26 304 soros bemenet megőrzését ellenőriztük | Nagybetűs óránkénti gyakoriság | 0 | #Az 1101 összevonva; az összes segédmásolat lefedve |
| 22. ARIMA | Az alapváltozat sikertelen; a teljes kompatibilitási megoldás 581,67 másodperc alatt sikeres / N/A | Az előrejelzési időtáv/szöveges leírásának/tengelyproblémája külön továbbra is fennáll; a közölt MAPE futtatásfüggő | `H` gyakoriság, eltávolítva `as_matrix` | 0 | #Az 1101 összevonva; az #1072 felülvizsgálva, az #1065 módosítást kért |
| 23. SVR | Az alapváltozat sikertelen; a megoldás 45,81 másodperc alatt sikeres / N/A | A működő jegyzetfüzet szándékosan itt áll meg: `x_train, y_train = None`; ez nem a befejezett megoldás hibája | Eltávolítva `as_matrix`, óránkénti alapértelmezések | 0 | #Az 1101 összevonva; a jellemzőnevekre vonatkozó figyelmeztetés továbbra is fennáll |
| 24. Q-tanulás | Az alapváltozat sikertelen; mindkét jelölt megoldása sikeres / N/A | A fő feladat 78,5 másodperc, a feladat 156,9 másodperc; a sztochasztikus időtartam és kimenetek nem determinisztikus garanciák | Eltávolítva `np.float`; README-behúzás | 0 | #Az 1088 felülvizsgálva, a végső teljes futtatás bizonyítékaival |
| 25. Gym | Az alapváltozat sikertelen; a teljes jelölt megoldása 1 207,9 másodperc alatt sikeres / N/A | 100 000 tanítási epizód; az értékelési átlagos jutalom 190,17/100 epizód, nem állítás arról, hogy a feladat megoldódott | Gymről Gymnasiumra; reset-/step-/és render-API-k | 1 | #Az 1087 felülvizsgálva; a #1082 összevonandó; az asztali felület nincs ellenőrizve |
| 26. Valós alkalmazások | N/A / N/A | Nem állapítottunk meg célzott műszaki hibát | Megszűnt üzembe helyezési és/szegmentálási erőforrások | 2 | A kvízhivatkozások javítva; az erőforrások kiválasztása továbbra is szükséges |
| További hibakeresési utóirat | N/A / N/A | Nincs meghatározott angol kvízpár; ne találjon ki, és ne használjon fel újra nem kapcsolódó értékelési azonosítókat | N/A | 0 | A tananyag felelősének kell eldöntenie, hogy értékelt lecke vagy nem értékelt utóirat legyen-e. |
| Kiegészítés: a PyTorch alapjai | A teljes notebook 18,6 másodperc alatt sikeresen lefutott / N/A | A végrehajtás nem jelent teljes pedagógiai/tartalmi tanúsítást | A tesztelt PyTorchban nincs blokkoló API-probléma | Lásd a gyökérkönyvtár leltárát | Maradjon külön a 26 klasszikus gépi tanulási felméréstől |

Mind a 27 lecke/utószavának README-fájljában volt feladat/kihívás/áttekintésre vagy tudásellenőrzésre utaló jelölés. Ez a szerkezeti ellenőrzés nem bizonyítja az egyes gyakorlatok minőségét vagy teljességét. A gyökérkönyvtár navigációja 25 számozott leckét és két utószót sorol fel, miközben a tárház 26 értékelt leckét ír le; ezt a megjelenítést tisztázni kell a szerzői kreditek módosítása és felmérések kitalálása nélkül.

### Alkalmazásszintű ellenőrzések

A Flask-javításhoz tíz célzott teszt tartozik, amelyek az eredeti megoldási notebookból, ideiglenes adatkönyvtárban betanított modellt használnak. A tesztek lefedik az érvényes/átrendezett/tizedes jellemzőket, a pontos számosságot, a hiányzó/többlet/duplikált/nem numerikus/nem véges/és tartományon kívüli bemeneteket, a zárt intervallum határait, a modell helyének meghatározását egy másik munkakönyvtárból, a modell hiányára vonatkozó útmutatást, valamint a közvetlen, nem hibakeresési módban történő indítást. A régi, követett pickle-fájlt nem cserélték le, és nem tüntették fel hordozható modellként.

Az alkalmazott osztályozási ONNX-modell betöltődött az ONNX Runtime 1.32.0 alatt, és a következőt adta vissza: `thai` egy float32 típusú, nulla értékű, alakú bemenethez: `(1, 380)`. A valódi böngészős alkalmazás CDN-ről betöltött futtatókörnyezete is betöltötte a/modellt: a szójaszósz kiválasztása ezt eredményezte: `japanese`, ami egyezik a natív következtetéssel, ahol a 327-es jellemző be van állítva. Az üres kiválasztás a várt érvényesítési üzenetet adta, és nem rögzítettünk következtetési hibát. Ezek betöltési,/bemeneti/kimeneti és felhasználói felületi füsttesztek, nem pedig pontossági vagy az összes bemenetkombinációra kiterjedő ellenőrzések.

## 3. Hibajegyek triázsa

Mind a hét nyitott hibajegyet lekértük a `gh issue list --state open --limit 500` strukturált mezőkkel együtt. Mind a hét érvényes az adott eredeti állapot szerint; egyiket sem zártuk le észrevétlenül elavultként, és egyiket sem jelöltük javítottnak pusztán azért, mert létezhet hozzá egy jelölt PR.

Az alábbi megjegyzések piszkozatok, nem közzétett hibajegy-hozzászólások. A címkék ajánlások, nem annak állításai, hogy a címkéket ténylegesen alkalmazták. Ezekbe a nyilvános hibajegy-hozzászólásokba nem való sebezhetőségi információ.

| # | Cím | Kategória | Reprodukció / állapota | Javasolt intézkedés |
|---|---|---|---|---|
| #1084 | A feladat adatkészletére mutató hivatkozás nem működik (Poetry-licenc / Emily Dickinson) | Hibás hivatkozás / adat-előfeltétel | Érvényes; a PoetryDB helyettesítő végpontja 446 versrekordot adott vissza, a helyi hangulatelemzési füstteszt sikeres volt | Hivatkozás #1085; karbantartói felülvizsgálat, majd az összevonás után lezárás/megerősítve |
| #1081 | 8-Reinforcement/2-Gym elavult | Hiba / függőség | Érvényes régi API-hiba; a #1087-es jelölt teljesen lefut | Összevonás #1087/#1082; a migrációt ne vonjuk össze automatikusan |
| #1063 | 7-TimeSeries/2-ARIMA-hibák | Tartalom / előrejelzés helyessége | Érvényes horizont/ábrázolási probléma, független a pandas-kompatibilitás javításától | Ellenőrzés #1072-t részesítsük előnyben #1065-tel szemben; maradjon nyitva a szemantikai javítás ellenőrzéséig |
| #1061 | a translate függvény nem található a textblob modulban | Hiba / eltávolított API | A jelenlegi TextBlobbal érvényes; a javasolt helyettesítő lekérése korlátozásba ütközött | Összevonás #1071/#1062; a függőségekről szóló döntés maradjon nem nyilvános |
| #1059 | multi_class az oktatóanyagban használt elavult az sklearn 1.5-ben | Hiba / eltávolított API | A jelenlegi megoldás nem működött; a kifejezett OvR-jelölt sikeres volt | Ellenőrzés #1070-es verzióval #1069-cel szemben; az előbbit részesítsük előnyben #1060 |
| #1056 | A polinomiális regressziós példa hivatkozása elavult | Hibás hivatkozás | Érvényes; a javasolt új oldal megoldja a problémát, de rossz alfejezetre mutat | Alkalmazzuk a soron belüli javaslatot a #1057-esben; megfelelő kisebb dokumentációs feladat, már van aktív PR |
| #1055 | A SMOTE a train_test_split értékelés előtt torzítja az eredményt | Tartalom / az értékelés helyessége | Érvényes; a szintetikus minták nem kerülhetnek a teszteloszlásba | Ellenőrzés #1069, az adatok újragenerálása és a metrikák ellenőrzése; nem megfelelő modellezési módosítás kezdőknek szóló hibajegyhez |

**Piszkozat ehhez: #1084:** „Köszönjük a bejelentést. A feladat korpuszára mutató hivatkozást le kell cserélni. Ellenőriztem a javasolt PoetryDB-végpontot a #1085-ösben: a JSON címeket és verssorokat tartalmaz, és az elmentett fájl/TextBlob-hangulatelemzési példája lefut. Kérjük, ellenőrizzétek ezt a célzott cserét; a hibajegy maradjon nyitva, amíg a feladat frissítését össze nem vonták és meg nem erősítették.”

**Piszkozat ehhez: #1081:** „A jelenlegi függőségekkel megerősítve. A teljes #1087-es megoldás már lefut Gymnasiummal, beleértve a 100 000 tanítási epizódot és a GIF-kimenetet fej nélküli környezetben. Ez a végrehajtást igazolja, nem a feladat megoldásának pontszámát vagy az asztali megjelenítést. Kérjük, vonjátok össze az átfedő #1082-es módosításokkal, és csak a migráció felülvizsgálata és összevonása után zárjátok le ezt.”

**Piszkozat ehhez: #1063:** „Megerősítve. A kompatibilitási javítások a #1101-esben önmagukban nem oldják meg a README előrejelzési célváltozójával és ábrázolásával kapcsolatos szemantikai problémákat. #A 1072-es ezeket az aggályokat kezeli; a #1065-ös viszont háromlépéses horizont esetén egy további célváltozót ad hozzá. Kérjük, ellenőrizzétek az 1-es és 3-as horizontot, és a lezárás előtt biztosítsátok, hogy a README és a megoldás összhangban legyen.”

**Piszkozat ehhez: #1061:** „Megerősítve: a jelenlegi TextBlob már nem teszi elérhetővé a translate függvényt(). #1071 külön fordítási függőséget kínál, míg a #1062-es miatt a régi hívás nem futtatható. Az élő helyettesítőre irányuló kérés a felülvizsgálat során korlátozásba ütközött, ezért nem állítjuk, hogy teljes körűen minősítettük. Kérjük, a hibajegy lezárása előtt döntsetek egy támogatott, opcionális szolgáltatási megoldásról.”

**Piszkozat ehhez: #1059:** „A jelenlegi scikit-learn-környezetben megerősítve. A #1070-es és az értékelési sorrend külön javítása a #1069-esben együtt alkalmazva mind a négy Python-osztályozási megoldás lefut. Ez az együttes javítócsomag bizonyítéka, nem az egyes PR-fejeken futtatott CI-é. Kérjük, a már elavult fő hívás megtartása helyett vizsgáljátok felül a kifejezett OneVsRestClassifier-módosítást.”

**Piszkozat ehhez: #1056:** „Megerősítve. A #1057-esben javasolt helyettesítő oldal létezik, de a hivatkozás részlete a polinomiális példák helyett a logaritmikus transzformációra mutat. Egy soron belüli javaslat már az élő, polinomiális regressziós példákat tartalmazó szakaszra mutat. Kérjük, alkalmazzátok ezt a célzott javítást, majd hagyjátok, hogy a generált fordítások újraszinkronizálódjanak az angol forrásból.”

**Piszkozat ehhez: #1055:** „Megerősítve. Az újramintavételezés utáni felosztás veszélyezteti az értékelési eloszlást. #A 1069-es az újramintavételezést a tanítóadatokra helyezi át; mind a négy Python-megoldási notebook lefut vele és a #1070-essel együtt. Kérjük, a korábban kiegyensúlyozott artefaktum újrafelhasználása helyett generáljátok újra az eredeti, kiegyensúlyozatlan és tisztított CSV-fájlt, majd a lezárás előtt ellenőrizzétek a visszatartott adatokon kapott metrikákat.”

## 4. Pull requestek felülvizsgálata

Az eredeti leltár a következőt használta: `gh pr list --state open --limit 200`. Mind a 25 meglévő PR-t áttekintettük a hatókör, a fejrevízió, az ellenőrzések, a CLA, az ütközések, az összevonási állapot, a generált fordítások és az életkor szempontjából. Csak azután küldtünk felülvizsgálatot, hogy megerősítettük: a PR az ellenőrzött fejrevíziónál még nyitva volt; a hibás polinomiális hivatkozás tényleges, soron belüli GitHub-javaslatot kapott./A lenti CI-oszlop azokat az ellenőrzéseket tartalmazza, amelyeket a GitHub a rögzített pillanatképben jelentett. A sikeres CLA- vagy CodeQL-ellenőrzés nem jelenti a notebook végrehajtását. Az eredeti összevonási metaadatok szerint az összevonás lehetséges, de a szükséges felülvizsgálat blokkolja; a későbbi listalekérdezések néha

értéket adtak vissza, ami nem bizonyítja, hogy megszűnt volna az ütközés vagy a felülvizsgálati akadály./Az életkor és az inaktivitás UTC szerinti naptári napokban értendő, 2026. december 9-ig számítva, a létrehozási `UNKNOWN`és frissítési időpontok alapján, amelyeket a felülvizsgálatok közzététele előtt rögzítettek. Ezek nem eltelt órákat jelölnek, és önmagukban nem indokolják egy egyébként érvényes javítás automatikus lezárását.

Kor/inaktív napok

<!-- PR_TABLE -->

| # | Cím | Kor / inaktív napok | CI-pillanatkép | Kockázat | Döntés / tényleges felülvizsgálat |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Az np.float elavult használatának és az 1-QLearning behúzási hibájának javítása | 8 / 8 | licenc/CLA: SIKERES | A lecke működését érintő módosítás | A teljes jelölt sikeres; emberi felülvizsgálat; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] A 2-Gym lecke migrálása a régi Gymről Gymnasiumra | 8 / 8 | licenc/CLA: SIKERES | Működésbeli migráció; nem determinisztikus tanulás | A teljes jelölt sikeres; összevonás #1082-vel; emberi felülvizsgálat; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Az óránkénti adatbetöltés javítása pandas 3 alatt | 8 / 8 | licenc/CLA: SIKERES | Részleges kompatibilitási lefedettség | Lezárást javaslunk; a már összevont #1101; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Letölthető korpusz visszaállítása az NLP-hangulatelemzési feladathoz | 13 / 13 | licenc/CLA: SIKERES | Kis méretű, adatforrást érintő dokumentációs módosítás | Végpont/a helyi hangulatelemzés ellenőrizve; karbantartói döntés; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] A klaszterezési README kódjának frissítése | 19 / 19 | licenc/CLA: SIKERES | Vegyes munkafolyamat-hatókör; érvénytelen notebook | Kért módosítások; bontsuk szét/és távolítsuk el az elavult módosításokat; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | A Gym-példák migrálása Gymnasiumra | 31 / 18 | licenc/CLA: VÁRAKOZÓ | Átfedő működésbeli migráció | Vonjuk össze a #1087-essel; a különálló fej nincs végrehajtva; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | karbantartási(i18n): fordítások szinkronizálása a legfrissebb forrásmódosításokkal | 33 / 32 | Elemzés (műveletek): SIKERES; elemzés (JavaScript–TypeScript): SIKERES; elemzés (Python): SIKERES; licenc/CLA: VÁRAKOZÓ; CodeQL: SIKERES | Generált fordítások; kívül esik a szerkesztési hatókörön | Fordítási karbantartói felülvizsgálat; ne történjen automatikus összevonás; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Az ARIMA előrejelzési célváltozóinak és ábrázolási tengelyeinek javítása | 33 / 0 | Elemzés (műveletek): SIKERES; elemzés (JavaScript–TypeScript): SIKERES; elemzés (Python): SIKERES; CodeQL: SIKERES; licenc/CLA: SIKERES | Az előrejelzés helyessége | Javasolt horizont/az ábrázolás ellenőrzése; emberi felülvizsgálat; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Az eltávolított TextBlob-fordító API lecserélése | 33 / 0 | Elemzés (műveletek): SIKERES; elemzés (JavaScript–TypeScript): SIKERES; elemzés (Python): SIKERES; CodeQL: SIKERES; licenc/CLA: SIKERES | Új szolgáltatás/függőség; futásidejű korlátozás | Javasolt módosítások; a függőségről szóló nem nyilvános döntés függőben; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Az elavult LogisticRegression-paraméter cseréje multi_class paraméter | 33 / 0 | Elemzés (műveletek): SIKERES; elemzés (JavaScript–TypeScript): SIKERES; elemzés (Python): SIKERES; CodeQL: SIKERES; licenc/CLA: SIKERES | Eltávolított API; az OvR-szemantika megőrzése | Az együttes Python-futtatások sikeresek; emberi felülvizsgálat; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] A SMOTE alkalmazása csak a tanító- és tesztadatok szétválasztása után | 33 / 0 | Elemzés (műveletek): SIKERES; elemzés (JavaScript–TypeScript): SIKERES; elemzés (Python): SIKERES; CodeQL: SIKERES; licenc/CLA: SIKERES | Értékelési adatszivárgás / metrikák | Az együttes Python-futtatások sikeresek; emberi/R-felülvizsgálat; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Az ARIMA-lecke kimeneti táblázatának és ábrázolásának javítása | 33 / 33 | licenc/CLA: SIKERES | Hibás negyedik célváltozó | Módosításokat kértünk; részesítsük előnyben a #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] A TextBlob translate példájának javítása a 3-Translation-Sentiment leckében | 35 / 33 | licenc/CLA: SIKERES | A gyakorlat továbbra sem futtatható | A támogatott megközelítést vonjuk össze a #1071; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Javítás: multi_class elavult paraméter miatti hiba | 38 / 32 | licenc/CLA: SIKERES | Az elavult fő hívás megmaradt | Módosításokat kértünk; részesítsük előnyben a #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | A polinomiális regressziós példák hibás hivatkozásának javítása (#1056) | 41 / 33 | licenc/CLA: SIKERES | Hibás alfejezetre mutató cél | Módosításokat kértünk; soron belüli csere közzétéve; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licenc/CLA: VÁRAKOZÓ | Nem integrált, a gyökérprojektet érintő, nem kapcsolódó módosítás | Lezárást vagy külön, szűkebb hatókörű javaslatot ajánlunk; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Üres notebook javítása az érvényes JSON-struktúra visszaállításával (#1010) | 62 / 33 | licenc/CLA: VÁRAKOZÓ | A kidolgozott megoldás felváltja a tanulói feladatot | Lezárást javaslunk; az elavulttá vált #1096; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] A hibás képfájl-útvonalak és hivatkozások javítása az R-megoldási notebookokban | 63 / 33 | licenc/CLA: SIKERES | Dokumentációs hivatkozások az R-forrásokban | Újraalapozást javaslunk; az R-megjelenítés nem érhető el; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | A STAT 501 polinomiális regressziós példáira mutató hivatkozás átirányítása az aktuális oldalra | 72 / 33 | licenc/CLA: SIKERES | Generált fordítások; hibás alfejezet | Módosításokat kértünk; az angol javítás összevonása; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] A megszűnt Microsoft Responsible AI-hivatkozás cseréje | 72 / 26 | licenc/CLA: SIKERES | Egyszerű forráshivatkozás-módosítás | Az automatikus összevonást védelmi feltétel elutasította; karbantartói döntés; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | elavult pandas-használat javítása as_matrix használat | 88 / 33 | licenc/CLA: SIKERES | Részleges/duplikált segédfüggvény-módosítás | Lezárást javaslunk; az elavulttá vált #1101; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] GitHub Codespaces-gyorsindítás és tantervi tanulási útvonalak ütemtervének hozzáadása a README-hez | 88 / 33 | licenc/cla: SUCCESS | Jelentős beállítási/ütemterv-kiegészítés | Javasolt szétválasztás/követelmények pontosítása; felelősi felülvizsgálat; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | javítás(dokumentáció): a 2-Regression tools jegyzetfüzet szövegformázásának frissítése | 90 / 33 | licenc/cla: QUEUED | A kezdőpélda helyére kidolgozott példa kerül | Lezárásra javasolt; felváltotta: #1096; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Cserélje le a as_matrix() elemet erre: to_numpy() tömbök esetén | 121 / 33 | licenc/cla: SUCCESS | Duplikált központi segédfüggvény-módosítás | Lezárásra javasolt; felváltotta: #1101; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Cserélje le a as_matrix() elemet erre: to_numpy() a kompatibilitás érdekében | 121 / 33 | licenc/cla: SUCCESS | Csak egyetlen helyi segédfüggvény | Lezárásra javasolt; felváltotta: #1101; [MEGJEGYZÉS](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Összevonási műveletek

Az egyetlen összevonási kísérletet korlátoztuk `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, miután ellenőriztük a szűk hatókörét és a helyettesítő célpontokat. A GitHub elutasította, mert ebben a tárolóban nincs engedélyezve az automatikus összevonás. Ezt nem követte azonnali összevonás, másik összevonási API használata, kényszerített push vagy a védelmi szabályok megkerülése.

Ez a munkamenet nem olvasztott be automatikusan jelentős verziójú migrációt, munkafolyamat-módosítást, generált fordítási PR-t vagy érdemi modellezési változtatást. A GitHub később jelentette az újonnan megnyitott javító PR-ek összevonását; ezek aktuális állapotát alább soroljuk fel, anélkül hogy ezeket a külső összevonási műveleteket a felülvizsgálatnak tulajdonítanánk.

## 5. Biztonsági megállapítások és korlátozások

Az érzékeny szkennerrekordokat és az alkalmazhatóság vizsgálatát privát munkamenet-artefaktumokban tároltuk. Nyilvános issue-kban nem tettünk közzé sebezhetőségi részleteket. A privát, MSRC-re összpontosító triázstervezet **nem** benyújtott biztonsági közlemény, és nem állítja, hogy a szkenner által talált problémákról igazoltuk volna, hogy kihasználható sebezhetőségek.

Az alapállapotban **26 nyitott Dependabot-riasztás** (3 kritikus, 8 magas, 13 közepes, 2 alacsony), **60 nyitott kódellenőrzési riasztás** (43 magas, 17 közepes)volt, a rögzített API-válaszban pedig nem érkezett titokszkennelési riasztásrekord. A különböző szkennerek számai átfedhetnek, ezért nem adhatók össze a kihasználható sebezhetőségek egyedi számává. Az üres titokszkennelési válasz nem bizonyítja, hogy az előzményekben nincs titok.

| Súlyosság | Terület | Megállapítás / bizonyíték állapota | Javítás vagy következő lépés | PR |
|---|---|---|---|---|
| KRITIKUS / MAGAS / KÖZEPES / ALACSONY, a szkenner besorolása szerint | Függőségi riasztások | 26 riasztás az alapállapotban; a teljes tárolóra kiterjedő érintettséget és lezárást nem állapítottuk meg | A beolvasztott függőségi gráfok újbóli vizsgálata; a fennmaradó, jegyzékfájlonkénti riasztások privát triázsa | #Az 1102-es PR a kvíz függőségi gráfját cseréli le, nem a tároló összes függőségét |
| MAGAS / KÖZEPES, a szkenner besorolása szerint | Kódellenőrzés | 60 riasztás az alapállapotban; közülük 57 generált R HTML-tartalomra/szállítói tartalomra vonatkozik | Újragenerálás támogatott R-eszközkészlettel és újraszkennelés; a fennmaradó első félhez tartozó rekordok privát értékelése | Nincs általános elutasítás vagy minifikált könyvtár kézi javítása |
| Függőségi auditmegállapítás, nem állítás kihasználásról | A kvíz npm-függőségi gráfja | Eredeti audit: 41 megállapítás; az új, zárolt gráfban nincs jelentett találat | A tiszta telepítés, a build, a lintelés, a célzott tesztek és a teljes böngészős ellenőrzés sikeres volt | #1102 |
| ALACSONY, megerősítés | Meglévő munkafolyamat-tokenhatókörök | A zárolási/SLSA-buildhez nem volt megadva kifejezett minimális hatókör | Az issue-zároló feladat csak issue-k írására jogosult; a build alapértelmezett jogosultsága csak olvasásra korlátozott; a meglévő eredetigazolási hatókörök megmaradtak | #1103 |
| ALACSONY, helyesség / integritás | Az eredetigazolási munkafolyamat kimenete | A hash-lépés a feladat kimenetét használó résztől eltérő kulcsot bocsátott ki | Kapcsolja össze a kibocsátott `digests` kulcsot, és ellenőrizze a tényleges fájlhash-eket | #1103; a tényleges kiadási objektumokról még dönteni kell |
| Megerősítés, távoli kihasználás nem igazolódott | Helyi Flask-oktatóanyag | A bemenet/beállítási/és hibakeresési működés sérülékeny volt; csak megbízható helyi modellbetöltést figyeltünk meg | Megnevezett, véges/tartomány-ellenőrzött jellemzők, kifejezett hibák, determinisztikus modellútvonal és nem hibakeresési indítás | #1100 |
| Nem megerősített alkalmazhatóság | Opcionális, csak ellenőrzéshez használt függőség | Egy korábbi biztonsági közlemény nyitott végű tartománya további jelzést eredményezett; a későbbi verziók rosszindulatúságát nem állapítottuk meg | A kiegészítést eltávolítottuk a biztonsági közlemény elnyomása nélkül; a visszaállított környezet auditja nulla találatot jelez; a privát utánkövetést megtartottuk | A felülvizsgálat során ebből a kísérletből nem került be új függőség |
| Nem ellenőrzött | Gyökérszintű PDF-eszközök | A gyökérszintű npm audit a „must provide string spec” hibával bukott el mind a beállított, mind a közvetlen registry-próbálkozás során | Javítás/az auditot/külön eszközfüggőségi gráfon reprodukálni; ez nem tekinthető tiszta eredménynek | Karbantartói utánkövetés |

Mind az öt vizsgált aktuális munkafolyamat commit-SHA-val rögzített action-hivatkozásokat használt. Nem igazolódott `pull_request_target` nem megbízható eseménykifejezések shell-parancsokba történő felhasználása vagy közvetlen interpolálása a korlátozott forrásellenőrzésben. Ez nem jelent átfogó biztosítékot a jövőbeli munkafolyamat-módosításokra vagy a harmadik féltől származó actionök belső működésére.

A végső, elkülönített környezet `pip-audit` jelentése nem jelez ismert sebezhetőséget **az opcionális, csak ellenőrzéshez használt függőség eltávolítása után**. Ez nem bizonyítja, hogy a korábbi végrehajtás biztonságos volt, nem igazolja az artefaktumok eredetét, nem auditálja az összes lehetséges tanulói telepítést, és nem helyettesíti a GitHub-riasztások triázsát. A nem megbízható függőségekkel végzett további munka előtt hozza létre újra az eldobható ellenőrzési környezeteket.

### A biztonsági felülvizsgálat összefoglalójának formátuma

Az alábbi megerősített megerősítési megfigyelés súlyossága alacsony; nem újonnan feltárt, kihasználható sebezhetőség. A kizárólag szkennerből származó rekordokat külön kezeljük ettől a forrásszintű megfigyeléstől.

| # | Súlyosság | Fájl | Sorok | Sebezhetőség | Bizonyosság |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ ALACSONY | `.github/workflows/lock.yml` | 10–11, a hatókör javítva | Hiányzó kifejezett minimális tokenhatókör; javítva | 10/10 a konfigurációs megfigyeléshez |

A karbantartó a felülvizsgálat során az „Összes probléma javítása” lehetőséget választotta. A fenti, hatókörhöz igazított javítások megvalósultak; a még tisztázatlan szkenner-alkalmazhatóság, az R újragenerálása és a környezet minősítése továbbra is nyitott kérdés, és nem tüntetjük fel őket kijavított sebezhetőségként.

## 6. Megnyitott javító PR-ek

Mindegyik javításhoz külön ág tartozik/téma szerint, és megőrzi a tároló teljes fordítási PR-sablonját, az N/A kontextussal együtt. Az angol kvízforrás a `quiz-app/src/assets/translations/en.json` alatt nem generált gyökérszintű fordítás. A nem angol kvízforrásfájlokat nem módosítottuk.

Az alábbi állapotok aktuális pillanatfelvételek, nem jövőbeli állapotra tett ígéretek. A teljes bizonyíték és a fennmaradó korlátozások az egyes PR-ek leírásában találhatók; a jelentést frissíteni kell, nem pedig hallgatólagosan a felülvizsgálat részének tekinteni a tároló minden későbbi módosítását.

<!-- FIX_PR_TABLE -->

| PR | Téma | Aktuális állapot | Ellenőrzés |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Négy érvényes, üres kezdő jegyzetfüzet visszaállítása | ÖSSZEVONVA | Négy nbformat-/hivatkozás/nbconvert-füstteszt |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | A README 26 angol kvízpárjának összekapcsolása | ÖSSZEVONVA | 52 élő cím/azonosító; pontos, tartalomra korlátozott engedélyezőlista |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | A pandas csoportosítási/és seaborn-kompatibilitás | ÖSSZEVONVA | Két teljes megoldás, valamint ábra/klaszterinvariánsok |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Régi kvízhivatkozások javítása az angol R-forrásokban | ÖSSZEVONVA | 14 fájl / 22 csere; 11 élő végpontcím |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask-predikciós bemenetek és helyi beállítás | ÖSSZEVONVA | 10 regressziós teszt tényleges modellel |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Idősorelemzési segédfüggvény/betöltőkompatibilitás | ÖSSZEVONVA | Öt segédfüggvény, három célzott teszt, három teljes megoldás |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | A kvíz Vue-/futási környezetének/buildhez igazítása | ÖSSZEVONVA | Tiszta telepítés, audit, tesztek/lintelés/build és teljes DOM-ellenőrzés |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Munkafolyamat-hatókörök és eredetigazolási kimenet | ÖSSZEVONVA | Tényleges Bash hash-folyamat és YAML-/rögzítési invariánsok |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Bevezető angol kvíz pontossága | ÖSSZEVONVA | Csak négy szövegrész; a kvíz épsége/lintelés/build |

Főbb eredményellenőrzések:

- Négy nulla bájtos kezdőfájlból érvényes, üres, 4-es formátumú jegyzetfüzet lett. Mind a négy átment az nbformat- és nbconvert-füstteszteken; a gyakorlatokba nem másoltunk kész megoldásokat vagy külső adatkészleteket.
- Mind az 52 vizsgált angol README-kvízvégpont HTTP 200-as választ adott **és a várt kvíz-H1-et**, adta vissza, nem csupán az SPA tartalékoldalát. Az R-forrásokat érintő utánkövetés 14 fájlban 22 cserét javított, és ellenőrizte mind a 11 különböző végpontcímet; R-kód végrehajtását nem állította.
- Mindkét csoportosítási megoldás lefutott a numerikus korreláció, a modern seaborn és a cellatípusok javítása után. Ellenőriztük, hogy a könyökpont-értékek száma tíz, és nem növekvő sorozatot alkotnak, továbbá hogy mindhárom klaszterhez tartozik hozzárendelés.
- Mind az öt idősorbetöltő/segédfüggvény megtartotta a pontos óránkénti értékeket és tenzorinvariánsokat, több időhorizont esetén is. Mindhárom teljes megoldás sikeres volt; a meglévő jellemzőnév-/kovariancia-/figyelmeztetésszűrő korlátait a #1101.
- A végső kvízprodukció DOM-ellenőrzése mind az 52 angol kvízt, 156 helyes válaszra kattintást, 52 helytelen válaszra adott visszajelzés-ellenőrzést, mind a hét nyelvterület egy-egy kvízét, az útvonal-visszaállításokat, a közvetlen francia nyelvterületi inicializálást, az örökölt kulcsú nyelvterület-tartalékot és az ismeretlen útvonalak megjelenítését végigellenőrizte. Az alkönyvtárból történő telepítés francia tartalmat jelenített meg a megfelelő útválasztóval/és eszközök alapútvonalával.
- A kvíz pontosságának későbbi, négy szövegrészt érintő javítása átment az integritásteszten, a lintelésen és a builden. Nem szabad azt a látszatot kelteni, hogy az előző, 52 kvízt érintő böngészős ellenőrzés a későbbi szövegmódosítások után futott le.

## 7. Emberi karbantartói döntések és utánkövetés

A felülvizsgálat során nem zártunk le hallgatólagosan issue-kat, nem töröltük más közreműködők ágait, nem módosítottuk a szerzőségi/vagy licencelési adatokat, és nem szerkesztettünk kézzel generált fordításokat. A fennmaradó tételek valódi ellenőrzési és/felelősségi korlátok, nem pedig annak állításai, hogy egy hiányzó előfeltétel szükségszerűen kódhiba.

A következő minősítő ellenőrzést egyetlen, egyesített revízión kell elvégezni, miután a felülvizsgált javítások bekerültek. Ne állítson elő új, minden szempontból sikeres összesített eredményt különböző ágakból, környezetekből, adatkészletekből és végrehajtási szabályzatokból származó futások összeadásával.

| Döntés / feladat | Elvárt eredmény |
|---|---|
| Osztályozási modellezés | Felülvizsgálat #1069/#1070 együttes értékelése, a kiegyensúlyozatlan forrás-CSV újragenerálása, Python és R újbóli futtatása, valamint a visszatartott adatokon mért mutatók értékelése |
| ARIMA-szemantika | Felülvizsgálat #1072 az #1101 után; az 1-es/és 3-as időhorizont, valamint az ábrák tesztelése; a hibás, extra célváltozós alternatívát csak egyeztetés után szabad lezárni |
| Megerősítésitanulás-migráció | Összevonás #1087/#1082, asztali megjelenítés ellenőrzése, a nem determinisztikus tanulási teljesítmény dokumentálása; #1088 külön mérlegelése |
| Fordítási gyakorlat | Támogatott opcionális szolgáltatás/függőség kiválasztása a privát függőségvizsgálat és a sebességkorlátozás kezelése után; összevonás #1071/#1062 |
| R-eszközkészlet | R 4.x, CRAN-csomagok és R Jupyter-kernel biztosítása; kilenc R-jegyzetfüzet végrehajtása és mind a kilenc Rmd-forrás renderelése |
| Generált R HTML | Újragenerálás és újraszkennelés; a szkenner alkalmazhatóságára vonatkozó bizonyíték privát megőrzése |
| Szállodai adatkészletek | Adatok beszerzése a felhasználási feltételeik szerint, az előfeltételként szükséges szűrt fájlok előállítása, majd a szállodai értékelés minden szakaszának végrehajtása |
| Hiányzó belső/erőforrás-hivatkozások | Felülvizsgálat #1048, #1057 soron belüli javításának alkalmazása, valamint a függelékben felsorolt fennmaradó külső erőforrások válogatása |
| Értékelési struktúra | Döntés arról, hogy értékeljük-e a hibakeresést; a 25 számozott lecke és az utóiratok összeegyeztetése a 26 értékelést bemutató szerkezettel; a honosított kvízforrás tudatos szinkronizálása |
| Kiadás/PDF-eszközök | Az SLSA helyőrző objektumainak cseréje valódi artefaktumokra vagy a használaton kívüli sablon eltávolítása; a gyökérszintű PDF-build/auditjának reprodukálása, mielőtt támogatottnak állítanánk |
| Összevonási szabályzat | A jelenlegi tiltás fenntartása, vagy az automatikus összevonás kifejezett engedélyezése a tároló szokásos szabályzatával; a szabályzatot soha ne kerüljük meg |
| A tartalom teljessége | Független ábrák/és próza/szerzői/Python- és R-elérhetőségi felülvizsgálatának befejezése; a szerkezeti jelölők vizsgálata és a végrehajtás nem igazolja minden magyarázat helyességét |

### Javasolt CI, még nincs megvalósítva vagy beolvasztva

Külön PR javaslata/heti minősítő munkafolyamatra a `pull_request` és heti ütemezéssel, alapértelmezés szerint csak olvasási jogosultságokkal, SHA-val rögzített actionökkel, korlátozott párhuzamossággal/időkorlátokkal és feltöltött hibabizonyítékokkal. Futtatnia kell a kvíz tiszta telepítését,/tesztjeit,/lintelését,/buildjét és a generált eszközök ellenőrzését, a hivatkozások ellenőrzését, a kész Python-megoldásokat nbconvert segítségével, valamint az R-jegyzetfüzeteket és/Rmd-fájlokat egy konfigurált R 4.x-feladatban.

A kezdőfeladatok helyőrzőit külön kell kezelni a kész megoldásoktól. A külső adatkészletek követelményeit egyértelművé kell tenni, és engedélyezett gyorsítótárazott tesztadatokat vagy dedikált, adathozzáféréssel rendelkező feladatokat kell használni; soha ne állítsunk elő sikeres eredményt hibás kódcellák kihagyásával, figyelmeztetések globális elnyomásával vagy másik adatkészlet hallgatólagos használatával. A hitelesítő adatokat és a hozzáféréskorlátozott adatkészleteket ne használjuk forkból érkező PR-ek futtatásakor. Ez az átfogó munkafolyamat csak javaslat; #az 1103 két meglévő munkafolyamatot módosít, nem ezt a javasolt új ellenőrzést.

## Bizonyítékok és függelék a függőségekről

A géppel olvasható bizonyítékokat privát munkamenet-artefaktumokban őrizzük: az alapleltárt, mind az 51 jegyzetfüzet eredményeit,/időzítéseit,/naplóit, a kinyert hivatkozási eredményeket, a végső böngészőeredményeket, a jelölt PR-ek futásait, a munkafolyamatok hash-ellenőrzéseit, a függőségi verziókat,/az elavult eredményeket és a közzétett felülvizsgálati azonosítókat. A biztonsági riasztások nyers JSON-adatai, a privát tanácsadói megjegyzések és a letöltött korpuszadatok **nincsenek** a jelentéssel együtt commitolva.

Az alább generált szakaszok csak nem érzékeny végrehajtási/függőségi/és hivatkozási bizonyítékokat tartalmaznak. A blokkolt vagy sikertelen ellenőrzéseket szándékosan megőrizzük, nem cseréljük sikeresnek tűnő összefoglalóra.

<!-- GENERATED_EVIDENCE -->

### A. Függőségleltár és verziódöntések

Az alábbi Python-importok adott esetben a megfelelő disztribúciókhoz vannak rendelve. A standard könyvtári és a tárolón belüli modulokat különválasztottuk; a lexikai importleltár nem képes minden lehetséges dinamikusan betöltött függőség felderítésére. A telepített verziók az elkülönített felülvizsgálati környezetet írják le, nem pedig egy mindenki számára rögzített univerzális függőségzárolási fájlt.

A géppel olvasható [függőségleltár](../../REVIEW_DEPENDENCIES.json) forrásonkénti import-/és R-csomag-hozzárendeléseket, mindkét npm-zárolófájl összes bejegyzését tartalmazza, (registry-hitelesítő adatok nélkül/URL-ekkel)közvetlen jegyzékfájlokkal, követelményfájlokkal és az elkülönített ellenőrzési környezettel együtt. A zárolófájlok SHA-256 hash-értékei az ellenőrzött fájlokhoz kötik ezt a leltárt.

| Importált gyökércsomag | Disztribúció / telepített verzió | Forrásfájlok |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Python szabványos könyvtár | 1 |
| `collections` | Python szabványos könyvtár | 5 |
| `common` | adattárban található modul | 4 |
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
| `rlboard` | adattárban található modul | 2 |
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

A vizsgált körben talált egyetlen nyomon követett Python-követelményfájl a `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`; egyik sincs verzióhoz kötve. A többi lecke az útmutatókban szereplő/importokra támaszkodik, nem pedig egy teljes, közös zárolási fájlra.

**Az R közvetlen csomagleltára:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`A verziókat és/az elavultság állapotát R nélkül nem ellenőriztük; az ezekkel a meta-csomagokkal telepített függőségi csomagok verziója nincs külön rögzítve.

| npm-manifest | Közvetlen függőség | Megadott verziótartomány |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

A gyökérkönyvtár és a kvíz zárolási fájljait is leltárba vettük. A gyökérkönyvtár PDF-manifestje a docsify-to-pdf 0.0.5-öt deklarálja; a nyilvántartás szerint a legújabb verzió szintén 0.0.5, ami nem bizonyítja, hogy a tranzitív függőségi gráfja vagy a PDF-futtatás biztonságos. Az audit során feltárt hiba továbbra is megoldatlan.

| Az npm outdated által jelzett kvízfüggőség | Jelenlegi | Kívánt | A nyilvántartás szerinti legújabb |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/A compiler 3.6 RC és a Vue I18n 12 alpha verziót nem vezettük be. A Router 5 és az ESLint 10 további főverzió-jelöltek; ezeket nem frissítettük észrevétlenül, és nem állítjuk róluk, hogy a Router 4 / ESLint 9 validációjával teszteltük volna. Az összes meglévő, deklarált verziótartomány teljesült. Az egyetlen elavultnak jelzett telepített Python-csomag az mpmath 1.3.0 volt az 1.4.1-gyel szemben; a telepített SymPy a következőt igényli: `mpmath>=1.1.0,<1.4`, ezért a vak frissítés megsértené ezt a megkötést.

**Elavult/eltávolított interfészek reprodukálva:** sklearn `multi_class`; pandas óránkénti `H` és `as_matrix`NumPy `np.float`; vegyes típusú `corr`; seaborn `FacetGrid(size=...)` és pozicionális `lineplot`; TextBlob `translate`; a régi Gym reset-,/step- és/render-szerződései. Az átvizsgált angol nyelvű idősoros forrásokban nem volt ilyen `mean_squared_error(squared=...)` hívás, ezért nem vezettünk be spekulatív helyettesítést.

**Böngészőbeli/CDN-függőségek:** Futás közben a Docsify 4.13.1-et figyeltük meg. A konyha HTML-fájlja az ONNX Runtime Web 1.9.0-ra hivatkozik. A tényleges böngészőalkalmazás betöltötte ezt a futtatókörnyezetet/modellt, elutasította az üres kiválasztást, és a szójaszószhoz a japanese értéket adta vissza, összhangban a natív ONNX-következtetéssel. Ezek a gyors ellenőrzések nem bizonyítják az összes kombináció helyességét, a pontosságot, a CDN integritását vagy a jövőbeli böngészőverziók támogatását.

### B. Az eredeti notebookok végrehajtási naplója

Ezek az eredeti alaperedmények, nem az egyedi javítások utáni frissített összesítések. Az időtartamok notebookonkénti folyamatmérések, nem összeadandó falióraidők.

| Notebook | Alaperedmény | Másodperc |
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

A kilenc Rmd-forrást is leltárba vettük, de nem rendereltük. A nyers hibák, figyelmeztetések és végrehajtott másolatok nem nyilvánosak. Néhány eredeti notebook belsőleg elnyomja a figyelmeztetéseket, ezért a figyelmeztetések rögzítése nem teljes körű. A Windows/Jupyter eseményhurok-értesítéseit és a nem végzetes modellfigyelmeztetéseket nem minősítettük át sikeres elavultfunkció-javításként.

### C. 404-es hibát visszaadó külső céloldalak/A kiindulási állapotban 410

A HTTP-állapot pillanatfelvétel, nem bizonyítja a cél végleges megszűnését. Az URL-ek kódformában szerepelnek, hogy ez a bizonyítékokat tartalmazó függelék ne tüntesse fel ajánlott tanulási hivatkozásként az ismerten hibás célokat. A megszűnt R-kvízcélok közül tizenegyet lecseréltünk a #1099-ben; a fennmaradó, kiindulási állapotban is hibás célokat még ellenőrizni és felülvizsgálni kell/.

| Állapot | Eredeti cél |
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

A négy hiányzó belső hivatkozás között volt a két regressziós R-notebook képfájlútvonala (`../images/slope.png`, `../images/calculation.png`) valamint a hiányzó `https://` a janitor URL-jén az R-notebookban és az Rmd-ben. #Az 1048-as számú feladat ezeket és a kapcsolódó korábbi leckék útvonalait fedi le; nem tekintettük már beolvasztottnak.

### D. Reprodukálható parancscsaládok és korlátok

A megőrzött munkamenet-parancsfájlok rögzítik a pontos argumentumokat és az eldobható másolat előkészítését. Az alábbiak parancscsaládok, nem pedig annak állítása, hogy minden opcionális futtatás sikeres volt.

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

A fenti kvízparancsok az új gráfon sikeresen lefutottak; az éles környezet eszköztesztje kétszer is sikeres volt. A dokumentált `/ml-test/` alapútvonalas build és böngészős útvonal szintén sikeres volt. A régi, befagyasztott PR-1089 proxyteszt-hám nem általános Vite-teszt, és nem állítottuk róla, hogy az új alkalmazáson sikeres volt.

Jelöltbesorolás/A megerősítő futtatások eldobható másolatokat használtak. A telepítési parancsokat kihagytuk, hogy ne módosítsuk a közös validációs környezetet; a vegyes telepítési/importcellák megtartották az importjaikat. A tanítási ciklusokat nem rövidítettük le. A kezdeti, importkihagyás miatti Gym-hiba és a rövid időkeret miatt fellépő Q-learning-időtúllépés a teszthám/időkeretének problémája volt; a végső, teljes futtatások eredményeit külön rögzítettük, nem töröltük el.

Az érzelemelemzési megoldás később mind a hat cellán sikeresen végigfutott, miután előkészítették a Project Gutenberg 1342-es, közkincsnek minősülő könyvének helyi példányát, és telepítették az NLTK `punkt_tab` erőforrást. Ezt a helyi tesztadatot nem commitoltuk, és különbözik a külső fordítószolgáltatás sikeres használatától, amelyet a szolgáltatás sebességkorlátozása akadályozott.

A gyökérkönyvtár npm auditja sikertelen volt; az R renderelése/kernel-futtatások, a konténer buildelése, a teljes hotelértékelés-megoldások és a javítás utáni, egységes, teljes tartalomra kiterjedő újrafuttatás még nem készültek el. Ezek a hiányosságok nem teszik lehetővé, hogy mindent hibátlannak vagy minden biztonsági problémát megoldottnak állítsunk.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->