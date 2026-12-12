# A generált R-leckék HTML-kimenetének megerősítése

A verziókezelőben tárolt `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
és `lesson_12.html` a Bootstrap 3.3.5-öt és a jQuery UI 1.11.4-et ágyazza be (az 1–2. leckékbe) vagy
1.13.2 (a 4., 11–12. leckékbe). Ezek helyi, célzott szállítói javítások, nem pedig
felsőbb szintű könyvtárfrissítések. A meglévő licencmegjelölések megmaradnak.

Bármelyikük közvetlenül kapcsolódó `.Rmd` fájljaival történő renderelése után `rmarkdown::render`, futtasd
ezeket a parancsokat a repository gyökérkönyvtárából (Node.js 18-as vagy újabb verziójával):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

A parancs a szkriptben felsorolt öt konkrét útvonalat dolgozza fel. Megőrzi a
sortöréseket, a lecke tartalmát, a stílusokat, a navigációt és a beágyazott forrásletöltési
adatot. Ismételt futtatáskor nem végez módosításokat. Írás előtt ellenőrzi az összes bemenetet,
elutasítja a váratlan Bootstrap-kódot, illetve a hiányzó/vagy ismétlődő UI-javítási mintákat,
és sikertelenül lép ki ahelyett, hogy csendben kihagyna egy megváltozott szállítói csomagot.
Ha a renderelőeszközök megváltoztatják ezeket a csomagokat, az elvárt hash vagy javítási minták frissítése előtt vizsgáld át az új kódot. A Bootstrap SHA-256-ujjlenyomat ellenőrzése
a CRLF LF-re normalizálása után történik, így a renderelési és a checkout során használt sortörések egyaránt működnek.
A javítások helyi szabályzata

## Helyi javítási szabályzat

- A UI-lapfülek a fordított perjeleket escape-elik, **megelőzve** az írásjeleket. A régi UI rádiógomb-csoportosítás
  a DOM-neveket szó szerint hasonlítja össze, nem pedig szelektorokba illeszti őket,
  megőrizve a meglévő űrlap- és űrlap nélküli hatókört.
- A Bootstrap alert-, carousel-, collapse-, dropdown-, modal- és tab-célpontjai
  HTML-t kezelni képes jQuery-karakterlánc-összeállítás helyett kizárólag szelektoros keresést használnak.
  A lapfülek továbbra is elfogadják a meglévő DOM-/és jQuery-célpontokat.
- Az eszköztippek/és felugró ablakok nézetablakai, valamint az affix-célpontok a karakterláncokat szelektorként kezelik, miközben
  megőrzik a DOM-, jQuery- és alapértelmezett window-célpontokat. A nézetablak-visszahívások továbbra is egyszer futnak le, az eredeti kontextussal és argumentummal; a karakterlánc-eredményeket is kizárólag szelektorként keresik meg.
  A karakterlánc-eredményeket is kizárólag szelektorként keresik meg.
  azt is kizárólag szelektorként keresik meg.
- A régi UI pozicionálása a karakterlánc- `of` célpontokat szelektorként kezeli, összhangban az
  újabb beágyazott UI-verzióval. Mindkét UI-verzió kizárólag szelektoros keresést alkalmaz a
  karakterlánc- `within` konténerek esetén is, megőrizve az elem-, window- és document-
  konténereket. A régi pozicionálás nulla eltolást használ a window-/és document-
  konténerekhez, így elkerüli az elemeken használható jQuery- `offset()` metódus meghívását ezeken az objektumokon.
- Az eszköztippek címei és a felugró ablakok címei/és tartalma **kizárólag szöveg**, — beleértve azokat az értékeket is,
  amelyek DOM-attribútumokból vagy visszahívásokból származnak, még akkor is, ha `html: true` vagy `data-html="true"`
  van megadva. A jelölőkód szó szerint jelenik meg. A Bootstrap alapértelmezett tooltip-/és popover-
  sablon-összeállítása megmarad; az egyéni sablonok továbbra is megbízható kódnak számítanak.

Ezek védelmi mélységben alkalmazott módosítások a hét, hiányos escape-eléssel kapcsolatos és a harminc
Bootstrap DOM-kezelési, súlyos besorolású találat, valamint tizenkét közepes súlyosságú
nézetablak-, affix- és régi pozicionálási találat ellen. A szorosan kapcsolódó `within`
konténerkezelést is megerősítettük. Ezeken a statikus oldalakon nem igazoltunk támadó által vezérelhető bemeneti útvonalat.
A már védett modern UI- `of` kezelés és a
csak töredékeket érintő helyalapú navigáció változatlan; a nyolc riasztás téves pozitívnak tűnik, nem indokolja a védelmi kód eltávolítását. Ezen ellenőrzések sikeres lefutása
nem igazolja a CodeQL-riasztások megoldását; ennek külön ellenőrzéséhez futtasd újra a CodeQL-t.
Ezt külön kell megerősíteni a CodeQL újrafuttatásával.
Ez a parancs egyetlen riasztást sem zár ki.

## Ellenőrzés

A külső függőségeket nem igénylő Node-tesztek szintaktikailag ellenőrzik a tényleges inline JavaScriptet, összehasonlítják
a nem szállítói tartalmat a Gittel, `HEAD`és ellenőrzik az ismételt alkalmazást, valamint a váratlan bemenetek elutasítását.
Ha telepítve van a Chrome vagy az Edge, a tesztek az **tényleges
beágyazott szállítói szkripteket is futtatják** fej nélküli Chromiumban: veszélyes karakterláncokat, szó szerinti
szelektor-/rádiógombneveket, szokásos célpontnavigációt, lebegő tartalomjegyzéket,
az eszköztippek/és felugró ablakok szövegszabályát, a nézetablak-visszahívásokat, az affix-beállításokat, a pozicionálási
célpontokat,/konténereket és a forrásletöltési fájlnév/adatát.

A tesztek megkeresik a szokásos Windowsos Chrome-/és Edge-telepítéseket, vagy az alábbi végrehajtható fájl
útvonalát használják: `R_HTML_BROWSER`. A böngészőteszteket kifejezetten kihagyják, ha egyik sem található;
a kihagyás nem számít böngészőben végzett ellenőrzésnek. A böngészőteszt-környezetek és az elkülönített profilok
alatt jönnek létre, `.github\tests` majd utána törlődnek. A futtató legfeljebb 40 másodpercet vár a
böngészőjelentés elkészültére, és csak az elkülönített profilt használó folyamatokat állítja le, így a háttérben futó böngésző-
összeomláskezelő folyamatok nem tarthatják/végtelen ideig várakozásban a tesztet.
Ezt a tesztcsomagot az R, az R Markdown-renderelés és a CodeQL nem hívja meg.
.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->