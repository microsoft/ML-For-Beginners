# Zabezpečenie HTML lekcií R generovaného nástrojmi

Verzie uložené v repozitári `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
a `lesson_12.html` obsahujú Bootstrap 3.3.5 a jQuery UI 1.11.4 (lekcií 1–2) alebo
1.13.2 (lekcií 4, 11–12). Ide o lokálne, cielené opravy dodávaných knižníc, nie o
aktualizáciu upstream knižníc. Existujúce licenčné upozornenia zostávajú zachované.

Po vykreslení ktoréhokoľvek zo súvisiacich `.Rmd` súborov pomocou `rmarkdown::render`, spustite
nasledujúce príkazy z koreňového adresára repozitára (Node.js 18 alebo novší):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Príkaz spracuje päť explicitne uvedených ciest v skripte. Zachováva
zalomenia riadkov, obsah lekcií, štýly, navigáciu a vložený obsah na stiahnutie zdrojového kódu.
Opakované spustenie nič nezmení. Pred zápisom overí každý vstup,
odmietne neočakávaný kód Bootstrapu alebo chýbajúce/či duplicitné vzory opráv UI,
a skončí neúspešne namiesto toho, aby potichu preskočil zmenený balík knižnice.
Ak nástroje na vykresľovanie zmenia tieto balíky, pred aktualizáciou
očakávaného hashu alebo vzorov opráv skontrolujte ich nový kód. Odtlačok SHA-256 Bootstrapu sa overuje
po normalizácii CRLF na LF, takže fungujú zalomenia riadkov pri vykreslení aj pri checkout-e.

## Zásady lokálnych opráv

- Karty UI escapujú spätné lomky **pred** interpunkciou. Zoskupovanie prepínačov v staršom UI
  doslovne porovnáva názvy DOM namiesto ich vkladania do selektorov,
  pričom zachováva existujúci rozsah formulárov aj prvkov mimo formulárov.
- Ciele upozornení, karuselov, skladacích panelov, rozbaľovacích ponúk, modálnych okien a kariet Bootstrapu používajú
  vyhľadávanie iba pomocou selektorov namiesto vytvárania reťazcov jQuery, ktoré môžu obsahovať HTML.
  Karty naďalej podporujú existujúce ciele DOM/jQuery.
- Zobrazenia/tooltipov a popoverov a ciele affix považujú reťazce za selektory, pričom
  zachovávajú ciele DOM, jQuery a predvoleného okna. Spätné volania viewportu sa naďalej vykonajú
  raz s pôvodným kontextom a argumentom; výsledky typu reťazec používajú vyhľadávanie iba pomocou selektorov
  aj v tomto prípade.
- Umiestňovanie prvkov v staršom UI považuje reťazcové `of` ciele za selektory, rovnako ako novšia pribalená verzia UI. Obe verzie UI tiež používajú vyhľadávanie iba pomocou selektorov pre
  reťazcové
  kontajnery, pričom zachovávajú kontajnery typu element, window a document. Umiestňovanie v staršej verzii používa nulové posuny pre kontajnery `within` typu
  window a/document,
  čím sa predchádza volaniu jQuery určenému iba pre elementy `offset()` na tieto objekty.
- Nadpisy tooltipov a popoverov/a ich obsah sú **iba text**, vrátane hodnôt
  z atribútov DOM alebo spätných volaní, aj keď je nastavená možnosť `html: true` alebo `data-html="true"`
  je zadaná. Značky sa zobrazujú doslovne. Predvolená konštrukcia šablón tooltipov a/popoverov
  v Bootstrap-e zostáva zachovaná; vlastné šablóny sa naďalej považujú za dôveryhodný kód.

Ide o viacvrstvové obranné úpravy proti siedmim nálezom týkajúcim sa nedostatočného escapovania a tridsiatim
nálezom vysokej závažnosti týkajúcim sa spracovania DOM v Bootstrap-e, ako aj dvanástim nálezom strednej závažnosti týkajúcim sa
viewportov, affix a umiestňovania v staršom UI. Súvisiace `within`
spracovanie kontajnerov je tiež zabezpečené. V týchto statických stránkach sa nepotvrdila žiadna cesta vstupu ovládaná útočníkom.
Už zabezpečené moderné UI `of` spracovanie a
navigácia založená iba na fragmentoch umiestnenia zostávajú nezmenené; ich osem upozornení sa javí ako falošne pozitívnych, nie ako dôvod na odstránenie ochranného kódu. Úspešné vykonanie týchto kontrol
nepotvrdzuje vyriešenie upozornení CodeQL; na samostatné overenie
spustite CodeQL znova. Tento príkaz žiadne upozornenia nevylučuje.
Týmto príkazom sa nevylučujú žiadne upozornenia.

## Overenie

Testy Node bez závislostí kontrolujú syntax skutočného vloženého JavaScriptu, porovnávajú
obsah mimo dodávaných knižníc s Gitom `HEAD`, a overujú opakované použitie a odmietnutie
neočakávaného vstupu. Ak je nainštalovaný Chrome alebo Edge, spustia aj **skutočné
vložené skripty dodávaných knižníc** v bezhlavom Chromium: nebezpečné reťazce, doslovné názvy
selektorov/prepínačov, bežnú navigáciu k cieľom, plávajúci obsah,
zásady textového obsahu tooltipov a/popoverov, spätné volania viewportu, možnosti affix, ciele umiestňovania,
kontajnery/a obsah názvu súboru pri sťahovaní zdrojového kódu/.

Testy vyhľadajú štandardné inštalácie Chrome v systéme Windows a/Edge, alebo použijú cestu k spustiteľnému súboru
uvedenú v `R_HTML_BROWSER`. Testy v prehliadači sa výslovne preskočia, ak sa nenájde žiadny;
preskočenie neznamená overenie v prehliadači. Testovacie prostredia prehliadača a izolované profily sa
vytvoria v adresári `.github\tests` a následne sa odstránia. Spúšťač vyžaduje
dokončenie hlásenia prehliadača do 40 sekúnd a ukončuje iba procesy používajúce
jeho izolovaný profil, takže procesy na spracovanie zlyhaní prehliadača na pozadí/nemôžu spôsobiť nekonečné čakanie testu. Táto sada testov nespúšťa
R, vykresľovanie R Markdown ani CodeQL.
.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->