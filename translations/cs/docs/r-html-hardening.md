# Zpevnění HTML lekcí R

Zabudované verze `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
a `lesson_12.html` obsahují Bootstrap 3.3.5 a jQuery UI 1.11.4 (lekcích 1–2) nebo
1.13.2 (lekcích 4, 11–12). Jde o lokální cílené opravy dodavatelského kódu, nikoli o
aktualizaci upstream knihovny. Stávající licenční oznámení jsou zachována.

Po vykreslení kteréhokoli z příslušných `.Rmd` souborů pomocí `rmarkdown::render`, spusťte
tyto příkazy z kořene úložiště (Node.js 18 nebo novější):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Příkaz zpracuje pět explicitních cest uvedených ve skriptu. Zachovává
konce řádků, obsah lekcí, styly, navigaci a vloženou datovou část se zdrojovým souborem ke stažení.
Opakované spuštění neprovede žádné změny. Před zápisem ověří všechny vstupy,
odmítne neočekávaný kód Bootstrapu nebo chybějící/duplicitní vzory oprav UI
a skončí chybou, místo aby potichu přeskočil změněný dodavatelský balíček.
Když nástroje pro vykreslování změní tyto balíčky, před aktualizací
očekávaného hashe nebo vzorů oprav zkontrolujte jejich nový kód. Otisk SHA-256 Bootstrapu se kontroluje
po normalizaci CRLF na LF, takže fungují konce řádků při vykreslování i při checkoutu.

## Zásady lokálních oprav

- Karty UI escapují zpětná lomítka **před** interpunkcí. Starší seskupování přepínačů UI
  porovnává názvy DOM doslovně, místo aby je vkládalo do selektorů,
  a zachovává stávající rozsah s formulářem i bez něj.
- Cíle alertů, carouselů, sbalovacích prvků, rozevíracích nabídek, modálních oken a karet Bootstrapu používají
  vyhledávání pouze podle selektoru namísto konstrukce řetězců jQuery schopných interpretovat HTML.
  Karty nadále přijímají existující cíle DOM/jQuery.
- Zobrazení tooltipů/a popoverů a cíle affix považují řetězce za selektory, přičemž zachovávají
  cíle DOM, jQuery a výchozí okno. Callbacky viewportu se nadále spouštějí
  jednou s původním kontextem a argumentem; řetězcové výsledky také používají
  vyhledávání pouze podle selektoru.
- Starší UI při umisťování považuje řetězcové `of` cíle za selektory, stejně jako
  novější přibalená verze UI. Obě verze UI také používají vyhledávání pouze podle selektoru pro
  řetězcové `within` kontejnery a zachovávají přitom elementy, okno i dokument jako
  kontejnery. Starší umisťování používá nulové posuny pro kontejnery okna/a dokumentu
  , čímž se vyhýbá volání jQuery určenému pouze pro elementy `offset()` nad těmito objekty.
- Nadpisy tooltipů a nadpisy popoverů/a jejich obsah jsou **pouze text**, včetně hodnot
  z atributů DOM nebo callbacků, i když je zadáno `html: true` nebo `data-html="true"`
  . Značky se zobrazují doslovně. Výchozí konstrukce šablon tooltipů/a popoverů
  Bootstrapu zůstává zachována; vlastní šablony jsou nadále považovány za důvěryhodný kód.

Jde o hloubková obranná opatření pro sedm nálezů vysoké závažnosti týkajících se nedostatečného escapování a třicet nálezů vysoké závažnosti týkajících se manipulace s DOM v Bootstrapu, plus dvanáct nálezů střední závažnosti
a také dvanáct nálezů střední závažnosti
týkajících se viewportu, affixu a staršího umisťování. Související `within`
zpracování kontejnerů je také zabezpečeno. V těchto statických stránkách nebyla potvrzena žádná cesta pro vstup ovládaný útočníkem.
Zpracování moderního UI, které již bylo zabezpečeno, `of` a
navigace založená pouze na fragmentech adresy se nemění; jejich osm upozornění zřejmě představuje falešně pozitivní výsledky, nikoli důvod k odstranění ochranného kódu. Úspěšné projití těchto kontrol
nepotvrzuje vyřešení upozornění CodeQL; tuto skutečnost je třeba ověřit samostatným opětovným spuštěním
CodeQL. Příkaz žádná upozornění nepotlačuje.
Příkaz žádná upozornění nepotlačuje.

## Ověření

Testy bez závislostí na Node.js kontrolují syntaxi skutečného vloženého JavaScriptu, porovnávají obsah mimo dodavatelský kód s Gitem
a ověřují opakované použití i odmítnutí `HEAD`neočekávaného vstupu. Je-li nainstalován Chrome nebo Edge, spustí také
skutečné **vložené dodavatelské skripty
v bezhlavém Chromiu: nebezpečné řetězce, doslovné názvy přepínačů používané jako** selektory
navigaci běžných cílů, plovoucí obsah,/zásady textu tooltipů a
popoverů, callbacky viewportu, volby affixu, cíle umisťování,/kontejnery
a datovou část názvu souboru/ke stažení zdrojového kódu./ke stažení zdrojového kódu.

běžné instalace Chromu pro Windows/nebo Edge, případně použijí cestu ke spustitelnému souboru
uvedenou v `R_HTML_BROWSER`. Testy v prohlížeči jsou výslovně přeskočeny, pokud žádný není nalezen;
přeskočení neznamená ověření v prohlížeči. Testovací prostředí prohlížeče a izolované profily se
vytvářejí v adresáři `.github\tests` a následně se odstraní. Spouštěč vyžaduje dokončení hlášení prohlížeče do 40 sekund a ukončuje pouze procesy používající
jeho izolovaný profil, takže procesy prohlížeče pro obsluhu pádů na pozadí nemohou
nechat test čekat neomezeně dlouho. Sada testů nespouští/R, vykreslování R Markdown ani CodeQL.
R, vykreslování R Markdown ani CodeQL se
touto sadou nespouštějí.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->