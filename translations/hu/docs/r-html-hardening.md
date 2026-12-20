# A generált R-leckék HTML-kódjának megerősítése

A verziókezelőben tárolt `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
és `lesson_12.html` a Bootstrap 3.3.5-öt és a jQuery UI 1.11.4-et ágyazzák be (az 1–2. leckék) illetve
1.13.2 (a 4., 11–12. leckék). Ezek helyi, célzott gyártói javítások, nem pedig
felsőbb szintű könyvtárfrissítések. A meglévő licencmegjelölések megmaradnak.

Miután renderelted a mellettük lévő valamelyik `.Rmd` fájlt a következővel: `rmarkdown::render`, futtasd
ezeket a parancsokat a tároló gyökérkönyvtárából (Node.js 18 vagy újabb verzióval):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

A parancs a szkriptben felsorolt öt konkrét útvonalat dolgozza fel. Megőrzi a
soremeléseket, a leckék tartalmát, a stílusokat, a navigációt és a beágyazott forrásletöltési
adatokat. Ismételt futtatáskor nem végez módosításokat. Írás előtt ellenőrzi az összes bemenetet,
elutasítja a váratlan Bootstrap-kódot vagy a hiányzó/duplikált UI-javítási mintákat,
és sikertelenül lép ki ahelyett, hogy csendben kihagyna egy megváltozott gyártói csomagot.
Ha a renderelőeszközök módosítják ezeket a csomagokat, vizsgáld meg az új kódot, mielőtt frissíted
az elvárt hash-t vagy javítási mintákat. A Bootstrap SHA-256-ujjlenyomat ellenőrzése
a CRLF LF-re történő normalizálása után zajlik, így a renderelési és a munkapéldánybeli soremelések egyaránt megfelelőek.

## Helyi javítási szabályzat

- A UI-lapfülek a fordított perjeleket **a** írásjelek előtt escape-elik. A régi UI rádiógomb-csoportosítása
  a DOM-neveket szó szerint hasonlítja össze, ahelyett hogy szelektorokba illesztené őket,
  megőrizve a meglévő form és no-form hatókört.
- A Bootstrap alert, carousel, collapse, dropdown, modal és tab célpontjai
  kizárólag szelektorokat használó kereséseket alkalmaznak HTML-t is értelmezni képes jQuery-karakterláncok létrehozása helyett.
  A lapfülek továbbra is elfogadják a meglévő DOM-/és jQuery-célpontokat.
- Az eszköztippek/és felugró ablakok nézetei, valamint az affix célpontok a karakterláncokat szelektorként kezelik, miközben megőrzik a
  DOM-, jQuery- és alapértelmezett window-célpontokat. A nézetport visszahívásai továbbra is
  egyszer futnak le, az eredeti kontextussal és argumentummal; a karakterlánc eredményei esetén is kizárólag szelektoros
  keresést végeznek.
- A régi UI pozicionálása a karakterláncban megadott `of` célpontokat szelektorként kezeli, a
  csomagban lévő újabb UI-verzióval összhangban. Mindkét UI-verzió kizárólag szelektoros keresést alkalmaz a
  karakterláncban megadott `within` konténereknél is, miközben megőrzi az elem-, window- és document-konténereket.
  ablak-/dokumentum-
  hívás elkerülve az elemeken kívüli jQuery- `offset()` hívást ezeken az objektumokon.
- Az eszköztippek címei és a felugró ablakok címeinek/és tartalmának megjelenítése **kizárólag szövegként történik,**, beleértve a
  DOM-attribútumokból vagy visszahívásokból származó értékeket is, még akkor is, ha `html: true` a `data-html="true"`
  meg van adva. A jelölőkód szó szerint jelenik meg. A Bootstrap alapértelmezett eszköztipp-/és felugróablak-
  sablon-összeállítása megmarad; az egyéni sablonok továbbra is megbízható kódnak számítanak.

Ezek mélységi védelmi módosítások a hét hiányos escapinggel kapcsolatos, valamint a harminc
Bootstrap DOM-kezelési, magas súlyosságú megállapításhoz, továbbá a tizenkét közepes súlyosságú
nézetport-, affix- és régi pozicionálási megállapításhoz. A szorosan kapcsolódó `within`
konténerkezelés is megerősített. Ezekben a statikus oldalakban nem sikerült megerősíteni támadó által vezérelhető bemeneti útvonalat.
A már védett modern UI- `of` kezelés és a
kizárólag töredékre korlátozott helymeghatározó navigáció változatlan; a nyolc riasztásuk téves pozitívnak tűnik, nem indokolják a védelmi kód eltávolítását. Ezen ellenőrzések sikeres lefutása
nem bizonyítja a CodeQL-riasztások feloldását; ennek külön ellenőrzéséhez futtasd újra a CodeQL-t.
Ezt külön kell ellenőrizni a CodeQL újbóli futtatásával.
Ez a parancs egyetlen riasztást sem zár ki.

## Ellenőrzés

A függőségmentes Node-tesztek ellenőrzik a tényleges inline JavaScript szintaxisát, összevetik
a nem gyártói tartalmat a Git `HEAD`diffjével, valamint ellenőrzik az ismételt alkalmazást és a váratlan bemenetek elutasítását.
Ha telepítve van a Chrome vagy az Edge, a tesztek az **tényleges
beágyazott gyártói szkripteket is futtatják** headless Chromiumban: veszélyes karakterláncok, szó szerinti
szelektor-/rádiógomb-nevek, szokásos célpontnavigáció, lebegő tartalomjegyzék,
eszköztipp-/és felugróablak-szövegek kezelési szabálya, nézetport-visszahívások, affix-beállítások, pozicionálási
célpontok,/konténerek és a forrásletöltés fájlneve/szerepelnek a tesztekben.

A tesztek megkeresik a szokásos Windows Chrome-/és Edge-telepítéseket, vagy a futtatható fájl
útvonalát használják a `R_HTML_BROWSER`helyen. A böngészőteszteket kifejezetten kihagyják, ha egyik sem található;
a kihagyás nem jelent böngészős ellenőrzést. A böngészőtesztelő környezetek és az elkülönített profilok a
könyvtár alatt jönnek létre, majd törlődnek. `.github\tests` A futtató 40 másodpercen belül befejezett böngészőjelentést vár, és csak az elkülönített profilt használó folyamatokat állítja le, így a háttérben futó böngésző-
összeomláskezelő folyamatok nem tarthatják
végtelen ideig várakozásra a tesztet./Ezzel a tesztcsomaggal nem fut R, R Markdown-renderelés vagy CodeQL.
A tesztcsomag nem futtatja az R-t, az R Markdown-renderelést vagy a CodeQL-t.
Ez a tesztcsomag nem hívja meg őket.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->