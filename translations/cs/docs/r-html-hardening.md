# Zabezpečení vygenerovaného HTML lekcí R

Soubory `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
a `lesson_12.html` obsahují Bootstrap 3.3.5 a jQuery UI 1.11.4 (lekcí 1–2) nebo
1.13.2 (lekcí 4, 11–12). Jde o cílené místní opravy dodávaných knihoven, nikoli o aktualizaci
na novější verzi původní knihovny. Stávající licenční oznámení zůstávají zachována.

Po vygenerování kteréhokoli z jejich sousedních `.Rmd` souborů pomocí `rmarkdown::render`, spusťte
tyto příkazy z kořenového adresáře repozitáře (Node.js 18 nebo novější):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Příkaz zpracuje pět konkrétních cest uvedených ve skriptu. Zachovává
konce řádků, obsah lekcí, styly, navigaci i vložený obsah ke stažení zdrojového kódu.
Opakované spuštění neprovede žádné změny. Před zápisem ověří všechny vstupy,
odmítne neočekávaný kód Bootstrapu nebo chybějící/či duplicitní vzory oprav UI
a v případě změny dodávaného balíčku skončí chybou, místo aby změnu tiše přeskočil.
Pokud nástroje pro generování změní tyto balíčky, před aktualizací
očekávaného hashe nebo vzorů oprav zkontrolujte jejich nový kód. Otisk SHA-256 Bootstrapu se ověřuje
po převedení CRLF na LF, takže fungují konce řádků při generování i při checkoutu.

## Zásady místních oprav

- Karty UI escapují zpětná lomítka **před** interpunkcí. Seskupování přepínačů ve starém UI
  porovnává názvy prvků DOM doslova, místo aby je vkládalo do selektorů,
  a zachovává stávající rozsah s formulářem i bez něj.
- Cíle komponent alert, carousel, collapse, dropdown, modal a tab v Bootstrapu používají
  vyhledávání pouze pomocí selektorů namísto konstrukce řetězců jQuery, které mohou obsahovat HTML.
  Karty stále přijímají stávající cíle DOM/i cíle jQuery.
- Tooltip/a popover považují řetězce pro viewporty i cíle affix za selektory a zároveň
  zachovávají cíle DOM, jQuery i výchozí cíl window. Callbacky viewportu se stále spouštějí
  jednou s původním kontextem a argumentem; i řetězcové výsledky se vyhledávají pouze
  pomocí selektorů.
- Umístění ve starém UI považuje řetězcové `of` cíle za selektory, stejně jako
  novější přibalená verze UI. Obě verze UI také vyhledávají řetězcové
  řetězcové `within` kontejnery pouze pomocí selektorů a přitom zachovávají kontejnery tvořené prvkem, objektem window i dokumentem
  kontejnery. Staré umísťování používá nulové posuny pro kontejnery window/a document,
  čímž se vyhne volání metody jQuery určené pouze pro prvky `offset()` u těchto objektů.
- Názvy tooltipů a názvy obsahu popoverů/jsou **pouze text**, včetně hodnot
  z atributů DOM nebo callbacků, i když je zadáno `html: true` nebo `data-html="true"`
  . Značky se zobrazují doslova. Výchozí konstrukce šablony tooltipu a/popoveru
  v Bootstrapu zůstává zachována; vlastní šablony jsou i nadále považovány za důvěryhodný kód.

Jde o dodatečná obranná opatření k sedmi případům neúplného escapování a třiceti
zjištěním vysoké závažnosti týkajícím se práce s DOM v Bootstrapu a také dvanácti zjištěním střední závažnosti
týkajícím se viewportů, affix a umísťování ve starém UI. Zabezpečeno je také `within`
úzce související zpracování kontejnerů. U těchto statických stránek nebyla potvrzena žádná cesta pro vstup ovládaný útočníkem.
Již zabezpečené moderní UI `of` a
navigace podle samotného fragmentu v URL se nemění; jejich osm upozornění se jeví jako
falešně pozitivní, nikoli jako důvod k odstranění ochranného kódu. Úspěšné absolvování těchto kontrol
neprokazuje vyřešení upozornění CodeQL; pro jeho potvrzení spusťte CodeQL
samostatně. Tento příkaz žádná upozornění nepotlačuje.

## Ověřování

Testy v Node.js bez dalších závislostí kontrolují syntaxi skutečného vloženého JavaScriptu, porovnávají obsah, který nepochází od dodavatelů, s Gitem
a ověřují opakované spuštění i odmítnutí `HEAD`neočekávaného vstupu. Pokud je nainstalován Chrome nebo Edge, spouštějí také
skutečné **vložené
skripty dodávaných knihoven** v bezhlavém Chromiu: nebezpečné řetězce, doslovné
selektory,/názvy přepínačů, běžnou navigaci cílů, plovoucí obsah,
pravidla textu tooltipů a/popoverů, callbacky viewportu, možnosti affix, cíle umístění,
kontejnery/a obsah názvu souboru při stahování zdrojového kódu/.

Testy vyhledají běžné instalace Chrome ve Windows/a Edge nebo použijí spustitelný soubor
zadaný v `R_HTML_BROWSER`. Pokud žádný prohlížeč nenajdou, testy v prohlížeči výslovně přeskočí;
přeskočení neznamená ověření v prohlížeči. Testovací prostředí prohlížeče a izolované profily se
vytvoří v adresáři `.github\tests` a po dokončení se odstraní. Spouštěč vyžaduje
dokončený výsledek testu v prohlížeči do 40 sekund a ukončuje pouze procesy používající
jeho izolovaný profil, takže procesy prohlížeče na pozadí, například obslužné procesy/při pádu, nemohou test nechat
čekat neomezeně dlouho. Tato sada testů nespouští R, vykreslování R Markdown ani
CodeQL.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->