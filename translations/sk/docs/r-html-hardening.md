# Spevnenie vygenerovaného HTML lekcií R

Súbory zahrnuté v repozitári `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
a `lesson_12.html` obsahujú Bootstrap 3.3.5 a jQuery UI 1.11.4 v (lekciách 1–2) alebo
1.13.2 (lekciách 4, 11–12). Ide o lokálne cielené opravy dodávateľských knižníc, nie o
aktualizáciu nadradenej knižnice. Existujúce licenčné upozornenia zostávajú zachované.

Po vykreslení ktoréhokoľvek z príslušných `.Rmd` súborov pomocou `rmarkdown::render`, spustite
tieto príkazy z koreňového adresára repozitára (Node.js 18 alebo novší):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Príkaz spracuje päť výslovne uvedených ciest zo skriptu. Zachováva
koncovky riadkov, obsah lekcií, štýly, navigáciu a vložený obsah na stiahnutie zdrojového kódu.
Opakované spustenie nič nezmení. Pred zápisom overí každý vstup,
odmietne neočakávaný kód Bootstrapu alebo chýbajúce/duplicitné vzory opráv UI
a v prípade zmeneného dodávateľského balíka skončí neúspešne namiesto toho, aby ho potichu preskočil.
Ak nástroje na vykresľovanie zmenia tieto balíky, pred aktualizáciou očakávaného hash alebo vzorov opráv skontrolujte nový kód.
Odtlačok SHA-256 Bootstrapu sa overuje po normalizácii CRLF na LF,
takže fungujú koncovky riadkov pri vykresľovaní aj pri získaní z repozitára.

## Zásady lokálnych opráv

- Záložky UI escapujú spätné lomky **pred** interpunkciou. Zoskupovanie prepínačov v staršej UI
  porovnáva názvy DOM doslovne namiesto ich interpolácie do selektorov,
  pričom zachováva pôvodný rozsah pre formuláre aj prípady bez formulára.
- Ciele alert, carousel, collapse, dropdown, modal a tab v Bootstrap-e používajú
  vyhľadávanie iba pomocou selektorov namiesto vytvárania reťazcov jQuery, ktoré môžu obsahovať HTML.
  Záložky naďalej prijímajú existujúce ciele DOM/aj ciele jQuery.
- Zobrazenia tooltipov/a popoverov a ciele affix považujú reťazce za selektory, pričom
  zachovávajú ciele DOM, jQuery a predvolené ciele window. Spätné volania zobrazovacej oblasti sa naďalej vykonajú
  raz s pôvodným kontextom a argumentom; pri reťazcových výsledkoch sa tiež používa vyhľadávanie iba pomocou selektorov
  .
- Umiestňovanie prvkov v staršej UI považuje reťazcové `of` ciele za selektory, rovnako ako
  novšia pribalená verzia UI. Obe verzie UI tiež používajú pri reťazcových
  kontajneroch `within` vyhľadávanie iba pomocou selektorov a zachovávajú pritom kontajnery elementov, okna a dokumentu.
  Umiestňovanie v staršej verzii používa nulové posuny pre kontajnery/okna a dokumentu,
  čím sa vyhne volaniu jQuery určenému iba pre elementy `offset()` na týchto objektoch.
- Názvy tooltipov a popoverov aj ich/obsah sú **iba textom,**, vrátane hodnôt
  z atribútov DOM alebo spätných volaní, aj keď je zadané `html: true` alebo `data-html="true"`
  . Značky sa zobrazia doslovne. Predvolená konštrukcia šablóny tooltipu Bootstrapu/a popoveru
  zostáva zachovaná; vlastné šablóny sa naďalej považujú za dôveryhodný kód.

Ide o dodatočné obranné zmeny pre sedem zistení vysokej závažnosti týkajúcich sa nedostatočného escapovania a tridsať zistení
vysokej závažnosti týkajúcich sa spracovania DOM v Bootstrap-e, ako aj dvanásť zistení strednej závažnosti týkajúcich sa
zobrazovacích oblastí, affix a umiestňovania v staršej verzii. Súvisiace `within`
spracovanie kontajnerov je tiež spevnené. Na týchto statických stránkach sa nepotvrdila žiadna cesta vstupu ovládaná útočníkom.
Už chránené spracovanie v modernej verzii UI `of` a navigácia
iba podľa fragmentu v adrese zostávajú nezmenené; ich osem upozornení sa javí ako
falošne pozitívne, nie ako dôvod na odstránenie ochranného kódu. Úspešné vykonanie týchto kontrol
nepotvrdzuje vyriešenie upozornení CodeQL; na jeho potvrdenie spustite CodeQL
samostatne. Tento príkaz žiadne upozornenia nezahadzuje.

## Overenie

Testy Node bez závislostí kontrolujú syntax skutočného vloženého JavaScriptu a porovnávajú obsah, ktorý nepochádza od dodávateľov, s Git
v Git `HEAD`, a overujú opakované použitie a odmietnutie
neočakávaného vstupu. Ak je nainštalovaný Chrome alebo Edge, testy spustia aj **skutočné
vložené skripty dodávateľských knižníc** v bezhlavom Chromium: nebezpečné reťazce, doslovné názvy
selektorov/prepínačov, bežnú navigáciu cieľov, plávajúci obsah,
zásady textu/tooltipov a popoverov, spätné volania zobrazovacích oblastí, možnosti affix, ciele umiestňovania
a kontajnery/aj názov súboru na stiahnutie zdrojového kódu/.

Testy nájdu štandardné inštalácie Chrome pre Windows,/inštalácie Edge alebo použijú cestu k spustiteľnému súboru
uvedenú v `R_HTML_BROWSER`. Ak sa nenájde žiadny prehliadač, testy v prehliadači sa výslovne preskočia;
preskočenie nepredstavuje overenie v prehliadači. Testovacie prostredia prehliadača a izolované profily sa
vytvoria v `.github\tests` a potom odstránia. Spúšťač vyžaduje
dokončenú správu prehliadača do 40 sekúnd a ukončuje iba procesy používajúce
jeho izolovaný profil, takže procesy prehliadača na pozadí/spracúvajúce zlyhania nemôžu neobmedzene zdržiavať
test. Táto sada nespúšťa R, vykresľovanie R Markdown ani CodeQL.
.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->