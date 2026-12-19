# Pagpapahusay sa seguridad ng nabuong HTML ng mga aralin sa R

Ang mga naka-check in na `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
at `lesson_12.html` ay may naka-embed na Bootstrap 3.3.5 at jQuery UI 1.11.4 (mga aralin 1–2) o
1.13.2 (mga aralin 4, 11–12). Ang mga ito ay lokal at nakatuong mga patch sa vendor code, hindi
upgrade ng upstream library. Pinananatili ang mga umiiral na abiso sa lisensya.

Pagkatapos i-render ang alinman sa mga katabing `.Rmd` file gamit ang `rmarkdown::render`, patakbuhin
ang mga command na ito mula sa root ng repository (Node.js 18 o mas bago):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Pinoproseso ng command ang limang tahasang path na nakalista sa script. Pinananatili nito
ang mga line ending, nilalaman ng aralin, mga style, navigation, at naka-embed na source-download
payload. Walang nababago sa paulit-ulit na pagpapatakbo. Bine-validate nito ang bawat input bago
magsulat, tinatanggihan ang hindi inaasahang Bootstrap code o nawawala/dobleng UI patch pattern,
at nagtatapos nang may error sa halip na tahimik na laktawan ang nabagong vendor bundle.
Kapag binago ng mga rendering tool ang mga bundle na ito, suriin ang bagong code bago i-update
ang inaasahang hash o mga patch pattern. Sinusuri ang Bootstrap SHA-256 fingerprint
pagkatapos gawing LF ang CRLF, upang gumana ang mga line ending sa render at checkout.

## Patakaran sa lokal na patch

- Ini-escape ng UI tabs ang mga backslash **bago** ang mga bantas. Ang pagpapangkat ng radio sa legacy UI
  ay literal na inihahambing ang mga pangalan sa DOM sa halip na ipasok ang mga ito sa mga selector,
  habang pinananatili ang umiiral na saklaw na may form at walang form.
- Gumagamit ang mga target ng Bootstrap alert, carousel, collapse, dropdown, modal, at tab ng
  selector-only na paghahanap sa halip na pagbuo ng jQuery string na maaaring magproseso ng HTML.
  Tumatanggap pa rin ang mga tab ng mga umiiral na DOM/jQuery target.
- Itinuturing ng mga viewport ng tooltip/popover at mga target ng affix ang mga string bilang selector habang
  pinananatili ang mga DOM, jQuery, at default na window target. Tumatakbo pa rin nang
  isang beses ang mga viewport callback gamit ang orihinal na context at argument; gumagamit din ng selector-only
  na paghahanap para sa mga string na resulta.
- Itinuturing ng legacy UI positioning ang mga string na `of` target bilang mga selector, tulad ng sa
  mas bagong naka-bundle na bersyon ng UI. Pareho ring gumagamit ang dalawang bersyon ng UI ng selector-only na paghahanap para sa
  mga string na `within` container habang pinananatili ang mga element, window, at document
  container. Gumagamit ang legacy positioning ng zero offset para sa mga window/document
  container, upang maiwasan ang jQuery `offset()` call na para lamang sa element sa mga object na iyon.
- Ang mga pamagat ng tooltip at mga pamagat/nilalaman ng popover ay **text lamang**, kabilang ang mga value
  mula sa mga DOM attribute o callback, kahit na may ibinigay na `html: true` o `data-html="true"`
  . Literal na ipinapakita ang markup. Pinananatili ang default na pagbuo ng template ng Bootstrap para sa tooltip/popover
  ; nananatiling pinagkakatiwalaang code ang mga custom na template.

Ang mga ito ay mga karagdagang hakbang sa seguridad para sa pitong high-severity na finding tungkol sa hindi kumpletong escaping at tatlumpung
high-severity na finding tungkol sa Bootstrap DOM handling, pati na rin sa labindalawang medium-severity na finding
tungkol sa viewport, affix, at legacy positioning. Pinahigpit din ang malapit na kaugnay na `within`
container handling. Walang nakumpirmang input path na kontrolado ng attacker
sa mga static na pahinang ito. Hindi binago ang may proteksyon nang modern UI `of` handling at
fragment-only na location navigation; ang walong alert ng mga ito ay mukhang
mga false positive, hindi dahilan upang alisin ang code na nagbibigay ng proteksyon. Ang pagpasa sa mga pagsusuring ito
ay hindi nagpapatunay na nalutas na ang mga CodeQL alert; patakbuhin muli ang CodeQL upang kumpirmahin
iyon nang hiwalay. Walang alert na dini-dismiss ng command na ito.

## Pag-validate

Sinusuri ng mga Node test na walang dependency ang syntax ng aktuwal na inline JavaScript, inihahambing
ang non-vendor na nilalaman gamit ang Git `HEAD`, at sinusuri ang paulit-ulit na pagpapatakbo at pagtanggi sa
hindi inaasahang input. Kapag naka-install ang Chrome o Edge, pinapatakbo rin ng mga ito ang **aktuwal na
naka-embed na vendor script** sa headless Chromium: mga mapanganib na string, literal na mga pangalan ng
selector/radio, karaniwang target navigation, lumulutang na talaan ng mga nilalaman,
patakaran sa text ng tooltip/popover, mga viewport callback, opsyon ng affix, mga target
container ng positioning/at ang filename/payload ng source-download.

Hinahanap ng mga test ang mga karaniwang installation ng Chrome/Edge sa Windows, o ginagamit ang path ng executable
sa `R_HTML_BROWSER`. Tahasang nilalaktawan ang mga browser test kung walang makita;
ang paglaktaw ay hindi browser validation. Ang mga browser harness at nakahiwalay na profile ay
ginagawa sa ilalim ng `.github\tests` at inaalis pagkatapos. Nangangailangan ang runner ng
kumpletong browser report sa loob ng 40 segundo at tinatapos lamang ang mga prosesong gumagamit ng
nakahiwalay nitong profile, upang hindi makapagpahintay nang walang hanggan sa test ang mga background na proseso ng browser/crash-handler
. Ang R, R Markdown rendering, at CodeQL ay hindi
pinapatakbo ng suite na ito.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->