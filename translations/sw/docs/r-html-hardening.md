# Kuimarisha usalama wa HTML ya somo la R iliyozalishwa

Zilizowekwa kwenye hifadhi `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
na `lesson_12.html` zinajumuisha Bootstrap 3.3.5 na jQuery UI 1.11.4 (masomo ya 1–2) au
1.13.2 (masomo ya 4, 11–12). Haya ni marekebisho ya ndani, mahususi ya vipengele vya muuzaji, si
uboreshaji wa maktaba ya msingi. Ilani zilizopo za leseni zimehifadhiwa.

Baada ya kutoa matokeo ya uwasilishaji wa mojawapo ya `.Rmd` faili zilizo jirani kwa kutumia `rmarkdown::render`, endesha
amri hizi kutoka kwenye mzizi wa hazina (Node.js 18 au toleo jipya zaidi):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Amri hii huchakata njia tano mahususi zilizoorodheshwa kwenye hati ya amri. Huhifadhi
miisho ya mistari, maudhui ya masomo, mitindo, urambazaji na data iliyopachikwa ya kupakua chanzo.
Utekelezaji unaorudiwa hauleti mabadiliko. Huthibitisha kila ingizo kabla ya
kuandika, hukataa msimbo wa Bootstrap usiotarajiwa au kukosekana kwa mifumo ya marekebisho ya UI iliyorudiwa,/ya UI iliyorudiwa,
na hushindwa badala ya kuruka kimyakimya kifurushi cha muuzaji kilichobadilika.
Zana za uwasilishaji zinapobadilisha vifurushi hivi, kagua msimbo wake mpya kabla ya kusasisha
alama ya reli au mifumo ya marekebisho inayotarajiwa. Alama ya kidole ya SHA-256 ya Bootstrap hukaguliwa
baada ya kusawazisha CRLF kuwa LF, kwa hivyo miisho ya mistari ya uwasilishaji na ya checkout hufanya kazi.

## Sera ya marekebisho ya ndani

- Vichupo vya UI hukwepa alama za backslash **kabla ya** alama za uakifishaji. Upangaji wa vikundi vya vitufe vya redio vya UI ya zamani
  hulinganisha majina ya DOM kihalisi badala ya kuyaingiza kwenye viteuzi,
  huku ukihifadhi upeo uliopo wa fomu na usio wa fomu.
- Walengwa wa tahadhari, jukwa, kukunja, menyu kunjuzi, modali na kichupo vya Bootstrap hutumia
  utafutaji wa viteuzi pekee badala ya ujenzi wa mfuatano wa jQuery unaoweza kuchakata HTML.
  Vichupo bado hukubali walengwa wa DOM/wa jQuery waliopo.
- Vidokezo vya zana/na madirisha ya kutazama ya madokezo ibukizi pamoja na walengwa wa affix huchukulia mifuatano kama viteuzi huku
  vikihifadhi walengwa wa DOM, jQuery na dirisha-msingi. Vitendaji vya dirisha la kutazama bado huendeshwa
  mara moja kwa muktadha na hoja asilia; matokeo ya mifuatano pia hutafutwa kwa kutumia viteuzi pekee
  pia.
- Uwekaji wa UI ya zamani huchukulia mifuatano `of` ya walengwa kama viteuzi, sawa na toleo jipya zaidi la UI lililofungamanishwa.
  Matoleo yote mawili ya UI pia hutumia utafutaji wa viteuzi pekee kwa
  mifuatano ya `within` kontena huku yakihifadhi kontena za vipengele, dirisha na hati.
  Uwekaji wa zamani hutumia miale sifuri kwa kontena za dirisha na/hati
  kontena, na hivyo kuepuka kuita jQuery inayofanya kazi na vipengele pekee `offset()` kwenye vitu hivyo.
- Vichwa vya vidokezo vya zana na vichwa vya madokezo ibukizi/pamoja na maudhui yake ni **maandishi pekee**, ikiwemo thamani
  kutoka kwa sifa za DOM au vitendaji vya kurudisha thamani, hata pale ambapo `html: true` au `data-html="true"`
  imetolewa. Alama za HTML huonyeshwa kama zilivyo. Uundaji wa violezo chaguomsingi vya vidokezo vya zana vya Bootstrap/na madokezo ibukizi
  umehifadhiwa; violezo maalum bado huchukuliwa kuwa msimbo unaoaminika.

Haya ni mabadiliko ya kuongeza ulinzi kwa matokeo saba ya ukaguzi kuhusu ukwepaji usiokamilika na matokeo thelathini ya ukali wa juu kuhusu ushughulikiaji wa DOM wa Bootstrap, pamoja na matokeo kumi na mawili ya ukali wa kati kuhusu
dirisha la kutazama, affix na uwekaji wa UI ya zamani.
Ushughulikiaji unaohusiana kwa karibu wa `within`
kontena pia umeimarishwa. Hakuna njia ya ingizo inayodhibitiwa na mshambulizi iliyothibitishwa katika kurasa hizi tuli.
Ushughulikiaji wa UI ya kisasa ambao tayari ulikuwa na ulinzi `of` na
urambazaji wa eneo la ukurasa unaotumia vipande pekee haujabadilika; tahadhari zake nane zinaonekana kuwa chanya za uongo,
si sababu za kuondoa msimbo wa ulinzi. Kufanikiwa kwa ukaguzi huu
hakuthibitishi kwamba tahadhari za CodeQL zimetatuliwa; endesha CodeQL tena ili kuthibitisha hilo
kando. Amri hii haitupilii mbali tahadhari zozote.

## Uthibitishaji

Majaribio ya Node yasiyotegemea vifurushi vya ziada hukagua sintaksia ya JavaScript halisi iliyo ndani ya ukurasa, hulinganisha maudhui yasiyo ya muuzaji na Git
Git `HEAD`, na hukagua utekelezaji unaorudiwa na kukataliwa kwa
ingizo lisilotarajiwa. Chrome au Edge ikiwa imesakinishwa, pia huendesha **hati
halisi za muuzaji zilizopachikwa** katika Chromium isiyo na kiolesura cha picha: mifuatano hatari, majina ya redio ya
kiteuzi/halisi, urambazaji wa kawaida wa walengwa, jedwali la maudhui linaloelea, sera ya maandishi ya vidokezo vya zana na madokezo ibukizi, vitendaji vya dirisha la kutazama, chaguo za affix, walengwa na
kontena za/uwekaji, pamoja na data ya jina la faili ya kupakua chanzo
na/data ya jina la faili ya kupakua chanzo/.

Majaribio hutafuta usakinishaji wa kawaida wa Chrome wa Windows/na Edge, au hutumia njia ya kitekelezi
iliyo ndani ya `R_HTML_BROWSER`. Majaribio ya kivinjari hurukwa waziwazi ikiwa hakuna kinachopatikana;
kuruka si uthibitishaji wa kivinjari. Vifaa vya majaribio ya kivinjari na wasifu zilizotengwa
huundwa chini ya `.github\tests` na kuondolewa baadaye. Kitekelezaji huhitaji ripoti kamili ya kivinjari ndani ya sekunde 40 na husitisha tu michakato inayotumia
wasifu wake uliotengwa, kwa hivyo michakato ya kivinjari ya
ushughulikiaji wa kuacha kufanya kazi inayoendeshwa chinichini haiwezi kufanya/jaribio lisubiri bila kikomo.
R, uwasilishaji wa R Markdown na CodeQL haviendeshwi
na kundi hili la majaribio.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->