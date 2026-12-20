# Sugeneruoto R pamokų HTML saugumo sustiprinimas

Į repozitoriją įtraukti `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
ir `lesson_12.html` įterpia Bootstrap 3.3.5 ir jQuery UI 1.11.4 (1–2 pamokose) arba
1.13.2 (4, 11–12 pamokose). Tai vietinės, tikslinės tiekėjo kodo pataisos, o ne
bibliotekos naujinimas į naujesnę versiją. Esami licencijos pranešimai išsaugomi.

Atvaizdavę bet kurį iš greta esančių `.Rmd` failų naudodami `rmarkdown::render`, paleiskite
šias komandas iš repozitorijos šakninio katalogo (Node.js 18 ar naujesnę versiją):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Komanda apdoroja penkis scenarijuje aiškiai nurodytus kelius. Ji išsaugo
eilučių pabaigas, pamokų turinį, stilius, naršymą ir įterptą šaltinio atsisiuntimo
duomenų rinkinį. Pakartotinai pritaikius pataisas, pakeitimų neatsiranda. Prieš
rašydama ji patikrina kiekvieną įvestį, atmeta netikėtą Bootstrap kodą arba trūkstamus/pasikartojančių UI pataisų šablonus,
ir nesėkmingai baigia darbą, užuot tyliai praleidusi pakeistą tiekėjo paketą.
Kai atvaizdavimo įrankiai pakeičia šiuos paketus, prieš atnaujindami
numatomą maišą ar pataisų šablonus, peržiūrėkite naują jų kodą. Bootstrap SHA-256 kontrolinis atspaudas tikrinamas
CRLF normalizavus į LF, todėl tinka ir atvaizduotų, ir išsaugotų failų eilučių pabaigos.

## Vietinių pataisų politika

- UI skirtukai prieš skyrybos ženklus apsaugo atvirkštinius pasviruosius brūkšnius **prieš** skyrybos ženklus. Senasis UI radijo mygtukų grupavimas
  DOM pavadinimus lygina pažodžiui, o ne įterpia juos į selektorius,
  išsaugodamas esamą formos ir ne formos sričių aprėptį.
- Bootstrap įspėjimų, karuselių, suskleidimo, išskleidžiamųjų sąrašų, modalinių langų ir skirtukų taikiniams naudojamos
  tik selektoriais pagrįstos paieškos, o ne jQuery eilutės, kurias galima interpretuoti kaip HTML.
  Skirtukai ir toliau priima esamus DOM/jQuery taikinius.
- Patarimų/ir iškylančiųjų langų peržiūros sritims bei affix taikiniams eilutės laikomos selektoriais, o
  DOM, jQuery ir numatytieji window taikiniai išsaugomi. Peržiūros srities atgaliniai iškvietimai ir toliau vykdomi
  vieną kartą, naudojant pradinį kontekstą ir argumentą; eilučių rezultatai taip pat ieškomi tik
  pagal selektorių.
- Senasis UI elementų pozicionavimas eilutinius `of` taikinius laiko selektoriais, kaip ir
  naujesnė įtrauktos UI versija. Abi UI versijos taip pat atlieka paiešką tik pagal selektorių, kai nurodytas
  eilutinis `within` konteineris, kartu išsaugodamos elementų, window ir document
  konteinerius. Senasis pozicionavimas naudoja nulinius poslinkius, kai taikinys yra window/arba document
  konteineriuose, taip išvengdamas tik elementams skirto jQuery `offset()` iškvietimo šiems objektams.
- Patarimų pavadinimai ir iškylančiųjų langų pavadinimai/jų turinys yra **tik tekstas**, įskaitant reikšmes,
  gautas iš DOM atributų arba atgalinių iškvietimų, net jei pateikiamas `html: true` arba `data-html="true"`
  . Žymėjimas rodomas pažodžiui. Išsaugomas numatytasis Bootstrap patarimų/iškylančiųjų langų
  šablonų kūrimas; pasirinktiniai šablonai ir toliau laikomi patikimu kodu.

Tai papildomos apsaugos priemonės nuo septynių nepakankamo ekranavimo ir trisdešimties
didelio pavojingumo Bootstrap DOM apdorojimo radinių bei dvylikos vidutinio pavojingumo
peržiūros srities, affix ir senojo pozicionavimo radinių. Taip pat sustiprintas glaudžiai susijęs `within`
konteinerių apdorojimas. Šiuose statiniuose puslapiuose nepatvirtintas joks užpuoliko valdomos įvesties kelias.
Jau apsaugotas šiuolaikinės UI apdorojimas `of` ir
tik fragmentus naudojantis vietos naršymas nekeičiami; jų aštuoni įspėjimai, regis, yra
klaidingai teigiami, o ne priežastis pašalinti apsauginį kodą. Šių patikrų išlaikymas
neįrodo, kad CodeQL įspėjimai išspręsti; tai atskirai patvirtinkite iš naujo paleidę
CodeQL. Ši komanda neatmeta jokių įspėjimų.

## Tikrinimas

Node testai, kuriems nereikia priklausomybių, patikrina tikrąjį įterptąjį JavaScript sintaksės požiūriu, palygina
ne tiekėjo turinį su Git `HEAD`ir patikrina, ar pakartotinis taikymas nieko nekeičia, taip pat ar atmetama
netikėta įvestis. Jei įdiegtas Chrome arba Edge, testai taip pat paleidžia **tikruosius
įterptus tiekėjo scenarijus** headless Chromium aplinkoje: pavojingas eilutes, pažodinius
selektoriaus/radijo mygtukų pavadinimus, įprastą naršymą taikiniais, slankųjį turinį,
patarimų ir iškylančiųjų langų teksto politiką, peržiūros srities atgalinius iškvietimus, affix parinktis, pozicionavimo/taikinius
ir/konteinerius bei šaltinio atsisiuntimo failo pavadinimo/duomenis.

Testai aptinka įprastas Windows sistemose įdiegtas Chrome/arba Edge versijas arba naudoja vykdomojo failo
kelią, nurodytą `R_HTML_BROWSER`. Jei nė viena nerandama, naršyklės testai aiškiai praleidžiami;
praleistas testas nėra naršyklės patikra. Naršyklių testavimo aplinka ir izoliuoti profiliai
sukuriami kataloge `.github\tests` ir vėliau pašalinami. Vykdyklė reikalauja, kad naršyklė pateiktų
užbaigtą ataskaitą per 40 sekundžių, ir nutraukia tik procesus, naudojančius
jos izoliuotą profilį, todėl fone veikiantys naršyklės gedimų/apdorojimo procesai negali neribotam laikui užlaikyti
testo. Šis testų rinkinys nepaleidžia R, R Markdown atvaizdavimo ar
CodeQL.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->