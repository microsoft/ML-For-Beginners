# Utrjevanje generiranega HTML-ja za lekcije R

V repozitorij vključene datoteke `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
in `lesson_12.html` vsebujejo Bootstrap 3.3.5 in jQuery UI 1.11.4 (lekciji 1–2) ali
1.13.2 (lekcije 4, 11–12). To so lokalni, ciljani popravki zunanjih knjižnic, ne pa
nadgradnja izvornih knjižnic. Obstoječa licenčna obvestila so ohranjena.

Po izrisu katere koli od pripadajočih `.Rmd` datotek z `rmarkdown::render`zaženite
naslednje ukaze iz korena repozitorija (Node.js 18 ali novejši):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Ukaz obdela pet izrecno navedenih poti v skriptu. Ohrani
končnice vrstic, vsebino lekcij, sloge, navigacijo in vdelane podatke za prenos
izvorne kode. Ponavljajoče se izvajanje ne povzroči sprememb. Pred
zapisovanjem preveri vse vhodne datoteke, zavrne nepričakovano kodo Bootstrap ali manjkajoče/podvojene vzorce popravkov UI
in se konča z napako, namesto da bi tiho preskočil spremenjeni paket knjižnic.
Ko orodja za izris spremenijo te pakete, pred posodobitvijo
pričakovane zgoščene vrednosti ali vzorcev popravkov preglejte novo kodo. Prstni odtis Bootstrap SHA-256 se preveri
po pretvorbi CRLF v LF, zato delujejo končnice vrstic tako pri izrisu kot pri prevzemu iz repozitorija.

## Pravila za lokalne popravke

- Zavihki UI ubežijo obratne poševnice **pred** ločili. Starejša različica UI pri združevanju izbirnih gumbov
  dobesedno primerja imena DOM, namesto da bi jih vstavljala v selektorje,
  pri čemer ohrani obstoječi obseg z obrazcem in brez njega.
- Cilji komponent Bootstrap alert, carousel, collapse, dropdown, modal in tab uporabljajo
  iskanje izključno s selektorji namesto ustvarjanja nizov jQuery, ki lahko vsebujejo HTML.
  Zavihki še vedno sprejemajo obstoječe cilje DOM/jQuery.
- Vidna območja komponent Tooltip/popover in cilji komponente affix obravnavajo nize kot selektorje, pri tem pa
  ohranijo cilje DOM, jQuery in privzeto okno. Povratne funkcije za vidno območje se še vedno izvedejo
  enkrat z izvirnim kontekstom in argumentom; tudi rezultati v obliki nizov se
  iščejo izključno s selektorji.
- Pozicioniranje v starejši različici UI obravnava nizovne cilje `of` kot selektorje, tako kot
  novejša vključena različica UI. Obe različici UI uporabljata iskanje izključno s selektorji tudi za
  nizovne vsebnike `within` pri čemer ohranita vsebnike, ki so elementi, okna in dokumenti.
  Starejše pozicioniranje uporablja ničelne odmike za vsebnike tipa okno/dokument
  s čimer se izogne klicu jQuery `offset()` na teh objektih, ki je namenjen samo elementom.
- Naslovi namigov ter naslovi/vsebina pojavnih oken so **samo besedilo**, vključno z vrednostmi
  iz atributov DOM ali povratnih funkcij, tudi če je podan `html: true` ali `data-html="true"`
  . Označevalna koda je prikazana dobesedno. Privzeto ustvarjanje predlog Bootstrap za namige/pojavna okna
  je ohranjeno; predloge po meri ostajajo zaupanja vredna koda.

To so spremembe za večplastno zaščito pred sedmimi ugotovitvami visoke resnosti glede nepopolnega ubežanja in tridesetimi
ugotovitvami visoke resnosti glede obravnave DOM v Bootstrapu ter dvanajstimi ugotovitvami srednje resnosti
glede vidnih območij, affix in starejšega pozicioniranja. Utrjena je tudi tesno povezana obravnava vsebnikov `within`
. Na teh statičnih straneh ni bila potrjena nobena pot vnosa, ki bi jo lahko
nadzoroval napadalec. Že zaščitena obravnava `of` v sodobni različici UI in
navigacija po lokacijah samo s fragmenti ostajata nespremenjeni; zdi se, da je osem pripadajočih opozoril
lažno pozitivnih in ne razlog za odstranitev zaščitne kode. Uspešno opravljeni preizkusi
ne potrjujejo odprave opozoril CodeQL; za ločeno potrditev
znova zaženite CodeQL. Ta ukaz ne zavrne nobenega opozorila.

## Preverjanje

Preizkusi Node brez odvisnosti preverjajo sintakso dejanskega vključenega JavaScripta, primerjajo
vsebino, ki ne pripada zunanjim knjižnicam, z Git `HEAD`ter preverjajo ponovno izvajanje in zavrnitev
nepričakovanega vnosa. Če je nameščen Chrome ali Edge, izvajajo tudi **dejanske
vključene skripte zunanjih knjižnic** v Chromiumu brez grafičnega vmesnika: preverjajo nevarne nize, dobesedna imena
selektorjev/izbirnih gumbov, običajno navigacijo do ciljev, plavajoče kazalo,
besedilna pravila za namige/pojavna okna, povratne funkcije vidnega območja, možnosti affix,
cilje pozicioniranja/vsebnike ter ime datoteke/vsebino za prenos izvorne kode.

Preizkusi poiščejo standardne namestitve Chrome/Edge v sistemu Windows ali uporabijo pot do izvršljive datoteke
v `R_HTML_BROWSER`. Če ne najdejo nobene, izrecno preskočijo preizkuse v brskalniku;
preskok ni enakovreden preverjanju v brskalniku. Okolja za preizkušanje brskalnika in izolirani profili se
ustvarijo v `.github\tests` in se nato odstranijo. Izvajalnik zahteva
dokončano poročilo brskalnika v 40 sekundah in zaključi samo procese, ki uporabljajo
njegov izolirani profil, zato procesi brskalnika/obravnavalnika sesutij v ozadju ne morejo povzročiti
neskončnega čakanja preizkusa. Ta zbirka ne zažene R, izrisa R Markdown ali
CodeQL.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->