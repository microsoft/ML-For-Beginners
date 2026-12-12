# Kuimarisha usalama wa HTML ya masomo ya R iliyozalishwa

Yaliyowekwa kwenye hifadhi `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
na `lesson_12.html` zinajumuisha Bootstrap 3.3.5 na jQuery UI 1.11.4 (masomo 1–2) au
1.13.2 (masomo 4, 11–12). Haya ni marekebisho mahususi ya ndani ya vendor, si
kuboresha maktaba za upstream. Notisi zilizopo za leseni zimehifadhiwa.

Baada ya kutoa matokeo ya uwasilishaji wa faili zozote zilizo karibu na `.Rmd` kwa kutumia `rmarkdown::render`, endesha
amri hizi kutoka kwenye mzizi wa hifadhi (Node.js 18 au toleo la baadaye):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Amri hii huchakata njia tano zilizoainishwa wazi kwenye hati. Huhifadhi
miisho ya mistari, maudhui ya somo, mitindo, urambazaji na data ya chanzo iliyopachikwa ya upakuaji.
Utekelezaji unaorudiwa hauleti mabadiliko. Huthibitisha kila ingizo kabla ya
kuandika, hukataa msimbo wa Bootstrap usiotarajiwa au mifumo ya marekebisho ya UI isiyopo au iliyorudiwa,/mifumo ya marekebisho ya UI isiyopo au iliyorudiwa,
na hukomesha kwa hitilafu badala ya kuruka kimyakimya kifurushi cha vendor kilichobadilika.
Zana za uwasilishaji zikibadilisha vifurushi hivi, kagua msimbo wao mpya kabla ya kusasisha
alama ya kidole ya SHA-256 inayotarajiwa au mifumo ya marekebisho. Alama ya kidole ya SHA-256 ya Bootstrap hukaguliwa
baada ya kusawazisha CRLF kuwa LF, kwa hiyo miisho ya mistari ya uwasilishaji na ya checkout hufanya kazi.

## Sera ya marekebisho ya ndani

- Vichupo vya UI hufanya escape ya viboko vya nyuma **kabla ya** alama za uakifishaji. Uwekaji wa vikundi vya redio wa UI ya zamani
  hulinganisha majina ya DOM moja kwa moja badala ya kuyaingiza kwenye selectors,
  na hivyo kuhifadhi upeo uliopo wa fomu na usio wa fomu.
- Malengo ya Bootstrap ya alert, carousel, collapse, dropdown, modal na tab hutumia
  utafutaji wa selectors pekee badala ya ujenzi wa mifuatano ya jQuery inayoweza kutafsiri HTML.
  Vichupo bado vinakubali malengo yaliyopo ya/jQuery ya DOM.
- Viewports za tooltip/na popover pamoja na malengo ya affix huchukulia mifuatano kuwa selectors huku
  zikihifadhi malengo ya DOM, jQuery na window chaguomsingi. Callback za viewport bado huendeshwa
  mara moja zikiwa na muktadha na hoja ya awali; matokeo ya mifuatano hutumia utafutaji wa selectors pekee
  pia.
- Uwekaji wa nafasi wa UI ya zamani huchukulia malengo ya mifuatano kuwa `of` selectors, kama ilivyo kwenye toleo jipya zaidi la UI lililojumuishwa. Matoleo yote mawili ya UI pia hutumia utafutaji wa selectors pekee kwa
  mifuatano ya
  mifuatano `within` ya containers huku yakihifadhi containers za elementi, window na document.
  Uwekaji wa nafasi wa zamani hutumia offset sifuri kwa containers za window na/document
  ili kuepuka kuita jQuery inayohitaji elementi kwenye vitu hivyo. `offset()` kwenye vitu hivyo.
- Vichwa vya tooltip na maudhui ya/popover ni **maandishi pekee**, hata kwa thamani
  zinazotoka kwenye sifa za DOM au callback, hata kama `html: true` au `data-html="true"`
  imetolewa. Alama za markup huonyeshwa jinsi zilivyo. Ujenzi chaguomsingi wa template ya tooltip ya Bootstrap/na popover
  umehifadhiwa; template maalum bado huchukuliwa kuwa msimbo unaoaminika.

Haya ni mabadiliko ya kuimarisha ulinzi kwa kina kwa matokeo saba ya ukali wa juu yanayohusu escape isiyokamilika na thelathini yanayohusu ushughulikiaji wa DOM wa Bootstrap, pamoja na matokeo kumi na mawili ya ukali wa wastani yanayohusu
viewport, affix na uwekaji wa nafasi wa zamani. Ushughulikiaji unaohusiana kwa karibu wa
container pia umeimarishwa. Hakuna njia ya ingizo inayodhibitiwa na mshambulizi `within`
iliyothibitishwa katika kurasa hizi tuli. Ushughulikiaji wa UI ya kisasa ambao tayari umelindwa na
ushughulikiaji wa UI ya kisasa `of` na urambazaji wa location unaotumia fragment pekee havijabadilishwa; tahadhari zake nane zinaonekana kuwa
kuwa matokeo yasiyo sahihi, si sababu ya kuondoa msimbo wa ulinzi. Kupita ukaguzi huu
hakuthibitishi kuwa tahadhari za CodeQL zimetatuliwa; endesha tena CodeQL ili kuthibitisha hilo
kando. Hakuna tahadhari inayofutwa na amri hii.
kando. Hakuna tahadhari inayofutwa na amri hii.

## Uthibitishaji

Majaribio ya Node yasiyotegemea vifurushi vya ziada hukagua sintaksia ya JavaScript halisi iliyo ndani ya ukurasa na kulinganisha maudhui yasiyo ya vendor na Git
na hukagua utekelezaji wa kurudia na kukataa `HEAD`ingizo lisilotarajiwa. Chrome au Edge ikiwa imesakinishwa, majaribio hayo pia huendesha
hati halisi za vendor zilizopachikwa **halisi
za vendor zilizopachikwa** katika Chromium isiyo na kiolesura: mifuatano hatari, majina halisi ya redio ya
selector/, urambazaji wa kawaida wa lengo, jedwali la yaliyomo linaloelea, sera ya maandishi ya
tooltip/na popover, callback za viewport, chaguo za affix, malengo ya uwekaji wa nafasi,
malengo/containers, na data ya jina la faili ya upakuaji wa chanzo/payload.

Majaribio hupata usakinishaji wa kawaida wa Chrome kwa Windows/au Edge, au hutumia njia ya kitekelez
aji iliyo kwenye `R_HTML_BROWSER`. Majaribio ya kivinjari hurukwa wazi ikiwa hakuna kinachopatikana;
kuruka si uthibitishaji wa kivinjari. Vifaa vya majaribio ya kivinjari na profaili zilizotengwa
huundwa ndani ya `.github\tests` na kuondolewa baadaye. Kianzishaji huhitaji ripoti ya kivinjari iliyokamilika ndani ya sekunde 40 na hukomesha michakato inayotumia tu
wasifu wake uliotengwa, kwa hiyo michakato ya
kishughulikiaji cha hitilafu cha kivinjari inayobaki nyuma haiwezi kuzuia/jaribio kusubiri bila kikomo. R, uwasilishaji wa R Markdown na CodeQL haviendeshwi
na kundi hili la majaribio.
na kundi hili la majaribio.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->