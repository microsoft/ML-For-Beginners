# Mapitio ya afya ya hazina ya msimbo

Tarehe ya mapitio: **9 Desemba 2026**. Msingi wa awali: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Marekebisho ya baadaye na uthibitishaji wa wagombea vilitumia matawi yaliyotambuliwa moja moja yaliyoelezwa hapa chini; hii **si** uthibitishaji mmoja kamili baada ya marekebisho kwa kila mafunzo.

Mapitio yalifuata `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, na `TROUBLESHOOTING.md`. Ukaguzi wa sehemu ndogo ya hazina haukujumuisha `translations/` zilizozalishwa na `translated_images/`. Marekebisho yanalenga vyanzo vya Kiingereza pekee; tafsiri za mtaala zilizozalishwa lazima zisawazishwe tena kupitia Co-op Translator. Waandishi, shukrani, leseni na nafasi za mazoezi ya wanafunzi zilizokuwepo zilihifadhiwa.

## 1. Muhtasari wa kiutendaji

**Afya ya jumla: 5/10, ya muda.** Huu ni uamuzi wa msimamizi, si alama ya ubora wa kitakwimu. Utekelezaji, usahihi wa kiufundi, viungo, uthibitishaji wa usalama na otomatiki ya matengenezo kila kimoja kimepewa 1/2: maboresho muhimu yamethibitishwa, lakini hakuna eneo lililoidhinishwa kikamilifu. Alama hii haipaswi kutafsiriwa kama idhini ya kutoa toleo.

Rekodi ya awali ya utekelezaji ina **notebook 51: 20 zilifaulu, 22 zilishindwa, na 9 zilizuiwa kwa sababu R haikupatikana**. Kati ya notebook 42 za Python, 20 zilikamilika mwanzoni; mazoezi tupu yamejumuishwa katika hesabu hizo ghafi. Utekelezaji upya uliolengwa ulithibitisha baadaye suluhisho zilizorekebishwa, muundo wa mwanzo uliorejeshwa, ubashiri halisi wa Flask, uelekezaji wa hitimisho la ONNX, programu ya jaribio na urambazaji wa Docsify. Mwanzo tupu unaofaulu ni ukaguzi wa moshi wa uchanganuzi//utekelezaji tu, si kukamilisha somo lake.

PR tisa za marekebisho yaliyolengwa zilifunguliwa. Baadaye GitHub iliripoti kuwa zote tisa zimeunganishwa; miunganisho hiyo ilifanyika nje ya amri za kuunganisha za kipindi hiki. PR zote 25 zilizokuwa wazi awali zilipitiwa kwa ulinzi wa kichwa cha tawi; mapitio mawili ya wakati wa utekelezaji yalisasishwa baada ya utekelezaji wake mrefu kukamilika. Masuala saba ya awali bado yako wazi, yakiwa na maamuzi na maoni yaliyoandaliwa hapa chini.

### Hatari na maamuzi 10 muhimu yaliyosalia

1. **Uvujaji wa tathmini:** data ya uainishaji inafanyiwa sampuli upya kabla ya mgawanyo wa train/na test katika chanzo cha awali. #1069 ndiyo marekebisho muhimu; uthibitishaji wake wa pamoja wa Python na #1070 ulifaulu, lakini bado unahitaji mapitio ya msimamizi.
2. **Uhitimu usiokamilika wa lugha mbalimbali:** notebook tisa za R na vyanzo tisa vya Rmd havikutekelezwa//kuwasilishwa. Ulinganifu wa vifurushi vya R na HTML iliyozalishwa na R haviwezi kuthibitishwa kutokana na utekelezaji wa Python.
3. **API za zamani za uimarishaji:** #Suluhisho la Gymnasium la 1087 linatekelezeka, lakini uhamishaji bado ni PR ya utendaji iliyopo inayohitaji mapitio. Uendeshaji mmoja wa nasibu ulikuwa na wastani wa zawadi 190.17; haukuthibitisha kuwa CartPole-v1 imetatuliwa.
4. **Mrundikano wa usalama ambao haujatatuliwa:** msingi ulikuwa na tahadhari 26 za Dependabot na 60 za uchanganuzi wa msimbo. Ukaguzi safi wa ndani wa mazingira yaliyochaguliwa hauzimalizi tahadhari hizo wala kuthibitisha usalama wa hazina nzima.
5. **HTML ya R iliyozalishwa:** tahadhari 57 za uchanganuzi wa msimbo zinahusu HTML ya R iliyozalishwa/na maudhui ya vendor. Zalisha upya kwa mnyororo wa zana za R unaotumika na uchanganue tena; usihariri mwenyewe/maktaba zilizofungashwa na kufupishwa.
6. **Masharti ya data ya nje:** suluhisho za mapitio ya hoteli zinahitaji seti ya data ya Kaggle iliyopatikana kivyake na faili zilizotokana nayo. Hakuna sharti la uthibitishaji, leseni au upakuaji wa seti ya data lililokiukwa.
7. **Maana ya ARIMA:** ya kila saa/uendanishi wa tensor umerekebishwa, lakini marekebisho ya upeo wa README/na mihimili katika #1072 bado ni uamuzi tofauti wa mapitio. Usiunganishe jedwali la malengo ya ziada katika #1065.
8. **Madeni ya viungo yaliyosalia:** lengo 29 za nje za kipekee mwanzoni zilirejesha 404/410, na 32 hazikuweza kuthibitishwa. Miisho 11 ya zamani ya jaribio la R ilibadilishwa, lakini uchanganuzi kamili wa viungo haukuendeshwa tena kwenye toleo moja la mwisho lililounganishwa.
9. **Milango ya kiotomatiki isiyokamilika:** mitiririko ya sasa ya ujenzi haithibitishi kila suluhisho la Python//R, sharti la seti ya data na kiungo katika kila PR. Uunganishaji wa kiotomatiki wa hazina umezimwa; haukuzungukwa.
10. **Uthibitisho wa chanzo cha toleo bado unatumia vizalia vya kiolezo:** muunganisho wa matokeo ya SLSA umerekebishwa, lakini mtiririko wa kazi bado hutengeneza vizalia vya nafasi za muda. Msimamizi lazima achague vitu halisi vya toleo au aondoe kiolezo kisichotumika.

### Mazingira na wigo

| Eneo | Matokeo yaliyopimwa |
|---|---|
| Python | Mazingira ya pekee ya Python 3.11.14; utekelezaji wa chanzo katika nakala za muda |
| Rafu kuu iliyojaribiwa | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Mazingira mengine ya utekelezaji yaliyojaribiwa | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / kontena | `Rscript` haipatikani; injini ya Linux ya Docker haipatikani. Hakuna dai la ujenzi wa R 4.x au devcontainer |
| Uadilifu wa majaribio | vitambulisho 52 vya majaribio ya Kiingereza, maswali 156, ufunguo mmoja tu wa jibu kwa kila swali |
| Orodha ya viungo | tukio 1,409 za viungo zilizotolewa; URL 570 za nje za kipekee: 509 zilifaulu, 29 HTTP 404/410, 32 zilizozuiwa/hazijathibitishwa; malengo manne ya ndani hayapo kweli |
| Docsify | Toleo la 4.13.1 liliwasilishwa; upau wa pembeni wa mzizi ulikuwa na viungo 19; urambazaji wa somo la regression-tools uliwasilishwa ukiwa na viungo 15 vya upau wa pembeni na vitambulisho vya jaribio 9/10 |
| Mapitio ya maudhui | Mapitio ya kiufundi yaliyolengwa ya hitilafu, API, mpangilio wa tathmini, maana za utabiri na majaribio; si uthibitishaji huru kamili wa kila kauli ya maandishi, chati au sifa ya uandishi |

Utegemezi/orodha ya uingizaji inajumuisha visaidizi vya Python na seli za notebook, faili ya mahitaji ya Python, manifesti zote mbili za npm/faili za lock na matamko ya maktaba za R. Hesabu na API zilizopitwa na wakati hapa chini ni za kuaminika zaidi kuliko kudhani kila utegemezi uliotangazwa umefungwa kwa toleo au umejaribiwa kivyake.

## 2. Matokeo ya kila somo

Jedwali linatofautisha suluhisho lililotekelezwa na mwanzo wenye mazoezi. **R imezuiwa** inamaanisha kuwa notebook ya R wala Rmd inayolingana haikuthibitishwa. **N/A** inamaanisha hakuna notebook inayolingana katika somo hilo, si kwamba maandishi yake yalithibitishwa kivyake.

Safu ya viungo vilivyovunjika huhesabu malengo ya nje ya kipekee yaliyorejesha 404/410 katika picha ya awali ndani ya mti huo wa somo. Sifuri haiondoi maombi yaliyozuiwa, maudhui yanayojifanya 404, viungo vya jumla vya ukurasa wa mwanzo wa majaribio au malengo ya ndani yaliyokosekana. Jozi zote 26 za README za masomo ya Kiingereza na majaribio zilitengenezwa na kulinganishwa na vichwa vya moja kwa moja katika #1097.

| Somo | Utekelezaji (Py/R) | Masuala ya usahihi / Vikwazo | API zilizopitwa na wakati | Viungo vilivyovunjika, msingi | Hatua |
|---|---|---|---|---:|---|
| 1. Utangulizi wa ML | N/A / N/A | Dhana tatu za jaribio zilihitaji maneno mahususi zaidi; hakuna dai kwamba ML yote huiga ubongo | Hakuna kilichothibitishwa katika mapitio yaliyolengwa ya maandishi | 0 | #1104 hubadilisha vifungu vinne vya Kiingereza vya jaribio |
| 2. Historia ya ML | N/A / N/A | Hakuna kasoro ya kiufundi iliyolengwa iliyothibitishwa; madai ya kihistoria hayakufanyiwa utafiti upya kikamilifu | N/A | 0 | Viungo vya jaribio vimerekebishwa; fuatilia mapitio ya maudhui |
| 3. Haki | N/A / N/A | Ubadilishaji wa nyenzo za AI inayowajibika ulitatua matatizo kivyake | Sehemu za nyenzo zilizostaafishwa | 0 | #1046 imepitiwa; sera ya hazina ilikataa uunganishaji wa kiotomatiki |
| 4. Mbinu za ML | N/A / N/A | Hakuna kasoro iliyolengwa iliyothibitishwa; si uthibitishaji kamili wa usahihi | N/A | 0 | Viungo vya jaribio vimerekebishwa |
| 5. Zana za regression | Suluhisho limefaulu; ukaguzi wa moshi wa mwanzo uliorejeshwa umefaulu / R imezuiwa | Mwanzo tupu lazima ubaki zoezi, si nakala ya suluhisho | Hakuna kinachozuia suluhisho la Python | 1 | #1096 imeunganishwa; uthibitishaji wa R bado unahitajika |
| 6. Data ya regression | Mwanzo wa Python/suluhisho limefaulu / R imezuiwa | Hakuna kasoro mpya ya utekelezaji iliyothibitishwa | Hakuna API ya Python inayozuia iliyopatikana | 0 | Hifadhi tofauti kati ya matokeo ya suluhisho na zoezi la wanaoanza |
| 7. Linear / polynomial regression | Python imefaulu / R imezuiwa | Badilisho lililopendekezwa katika #1057 linaelekeza kwenye sehemu ya log-transform | Kiungo cha nyenzo, si API ya modeli | 3 | Pendekezo la sehemu ya ndani ya polynomial limechapishwa; #1048 inashughulikia viungo kadhaa vya R/picha |
| 8. Logistic regression | Python imefaulu / R imezuiwa | Hakuna kasoro mpya ya utekelezaji iliyothibitishwa | Lengo la nyaraka za pandas lililoondolewa linahitaji mbadala unaolingana ipasavyo | 1 | Hifadhi maana ya modeli; kamilisha uthibitishaji wa R//viungo |
| 9. Programu ya wavuti ya UFO | Suluhisho limefaulu; ukaguzi wa moshi wa mwanzo umefaulu / N/A | Utabiri halisi/majaribio ya mpangilio wa vipengele yalifaulu baada ya/marekebisho ya uthibitishaji na usanidi; hakuna dai la usahihi | Maonyo bado yapo katika notebook ya mafunzo ambayo haijabadilishwa | 0 | #1096 na #1100 zimeunganishwa |
| 10. Utangulizi wa uainishaji | Suluhisho limefaulu; pia lilitekelezwa tena pamoja na marekebisho ya mgombea / R imezuiwa | SMOTE lazima ifanyike baada ya kugawa data asilia; CSV ya zamani iliyosawazishwa lazima izalishwe upya | Marekebisho ya mpangilio wa tathmini, si sintaksia tu | 2 | #1069 imepitiwa; utekelezaji wa pamoja wa suluhisho la Python mara nne ulifaulu |
| 11. Vainishaji vya kwanza | Msingi ulishindwa; suluhisho la mgombea limefaulu / R imezuiwa | Hifadhi nia ya wazi ya OvR huku ukiondoa hoja iliyopitwa na wakati | Imeondolewa `multi_class` | 3 | #1070 + #Uendeshaji wa pamoja wa 1069 ulifaulu; si CI huru ya kichwa cha PR |
| 12. Vainishaji zaidi | Suluhisho limefaulu; utekelezaji wa mgombea tena umefaulu / R imezuiwa | Inarithi tatizo la mpangilio wa tathmini ya/data ya uainishaji | Hakuna API tofauti inayozuia iliyothibitishwa | 2 | #1069; R na viungo vya chanzo bado vinahitaji uthibitishaji |
| 13. Uainishaji uliotumika | Suluhisho limefaulu; uelekezaji wa hitimisho wa ONNX asilia na wa kivinjari umefaulu / N/A | Wasiwasi uleule wa kuvuja kwa data; ukaguzi wa moshi wa hitimisho si uthibitishaji wa usahihi | Mazingira ya CDN ya kivinjari yaliyokuwepo pia yalipakia modeli | 0 | #1069 imepitiwa; vekta ya mchuzi wa soya ilitoa matokeo `japanese` katika mazingira yote mawili |
| 14. Kuonyesha clustering | Msingi ulishindwa; suluhisho kamili lililorekebishwa limefaulu / R imezuiwa | Punguza uhusiano wa korelesheni kwa vipengele vya nambari | `corr` aina mchanganyiko; seaborn `FacetGrid(size=...)` | 3 | #1098 imeunganishwa; vihisishi vya/plot ya nambari vimefaulu |
| 15. K-means | Msingi ulishindwa; suluhisho kamili lililorekebishwa limefaulu / R imezuiwa | Notebook ya majaribio inaainisha kimakosa lengo endelevu; haikubuniwa upya kwa makusudi | seaborn ya nafasi `lineplot`; kisanduku cha maandishi kimewekewa alama ya Python | 2 | #1098 imeunganishwa; ukaguzi wa elbow/cluster umefaulu; notebook ya majaribio inahitaji uamuzi wa uundaji wa modeli |
| 16. Utangulizi wa NLP | N/A / N/A | Rasilimali za NLTK lazima zisakinishwe pamoja na vifurushi vya Python | Rasilimali ya korpasi/sharti la rasilimali | 0 | Usichukulie usakinishaji wa kifurushi kuwa usakinishaji wa korpasi |
| 17. Kazi za NLP | N/A / N/A | Hakuna dai la utekelezaji lililolengwa kwa mifano ya maandishi pekee | Lengo la rasilimali ya korpasi/ya nje lililoondolewa | 1 | Chagua kwa uangalifu mbadala wa rasilimali |
| 18. Tafsiri / hisia | Msingi haukuwa na maandishi ya ndani; seli zote sita za suluhisho zilifaulu baadaye baada ya kuweka masharti ya awali / N/A | Kitabu cha kikoa cha umma + `punkt_tab` inahitajika; huduma mbadala ya tafsiri ilirejesha kikomo cha kiwango cha maombi | Imeondolewa `TextBlob.translate()` katika maandishi | 0 | #1071/#1062 imepitiwa; idhini ya utegemezi haijatatuliwa kwa faragha |
| 19. Mapitio ya hoteli 1 | Ukaguzi wa moshi wa mwanzo umefaulu; suluhisho limezuiwa na sharti la awali / N/A | Seti ya data ya Kaggle inahitajika; suluhisho lote halijathibitishwa | Hakuna hitimisho la API zaidi ya kizuizi cha data | 0 | #1096 imeunganishwa; pata seti ya data inayoruhusiwa na utekeleze tena |
| 20. Mapitio ya hoteli 2 | Ukaguzi wa moshi wa mwanzo umefaulu; suluhisho tatu zimezuiwa na masharti ya awali / N/A | Chanzo/data ya hoteli iliyochujwa inahitajika; usahihi wa matokeo haujathibitishwa | Hakuna hitimisho la API zaidi ya kizuizi cha data | 0 | #1096 imeunganishwa; tekeleza hatua zote baada ya maandalizi ya data yanayoruhusiwa |
| 21. Utangulizi wa mfululizo wa wakati | Msingi ulishindwa; suluhisho lote lililorekebishwa limefaulu katika sekunde 46.25 / N/A | Uhifadhi halisi wa ingizo lenye safu 26,304 umethibitishwa | Marudio ya saa kwa herufi kubwa | 0 | #1101 imeunganishwa; nakala zote za visaidizi zimejumuishwa |
| 22. ARIMA | Msingi ulishindwa; suluhisho lote la uendanishi limefaulu katika sekunde 581.67 / N/A | Upeo/maandishi/tatizo la mihimili bado ni tofauti; MAPE iliyoripotiwa hutegemea uendeshaji | `H` marudio, iliyoondolewa `as_matrix` | 0 | #1101 imeunganishwa; #1072 imepitiwa, #1065 imeomba marekebisho |
| 23. SVR | Msingi ulishindwa; suluhisho limefaulu katika sekunde 45.81 / N/A | Notebook inayofanya kazi husimama kimakusudi kwenye `x_train, y_train = None`; si kasoro ya suluhisho lililokamilika | Imeondolewa `as_matrix`, chaguo-msingi za kila saa | 0 | #1101 imeunganishwa; onyo la majina ya vipengele bado lipo |
| 24. Q-learning | Msingi ulishindwa; suluhisho zote mbili za mgombea zimefaulu / N/A | Kuu sekunde 78.5, zoezi sekunde 156.9; muda na matokeo ya nasibu si dhamana zinazojirudia | Imeondolewa `np.float`; ujongezaji wa README | 0 | #1088 imepitiwa kwa ushahidi wa mwisho wa utekelezaji kamili |
| 25. Gym | Msingi ulishindwa; suluhisho kamili la mgombea limefaulu katika sekunde 1,207.9 / N/A | vipindi 100,000 vya mafunzo; wastani wa zawadi ya tathmini 190.17/vipindi 100, si dai la kuwa kazi imetatuliwa | Gym hadi Gymnasium; API za reset/step/render | 1 | #1087 imepitiwa; unganisha #1082; kiolesura cha kompyuta ya mezani hakijakaguliwa |
| 26. Matumizi ya ulimwengu halisi | N/A / N/A | Hakuna kasoro ya kiufundi iliyolengwa iliyothibitishwa | Usambazaji uliostaafishwa/rasilimali za segmentation | 2 | Viungo vya jaribio vimerekebishwa; uteuzi wa rasilimali bado unahitajika |
| Dibaji ya ziada ya utatuzi | N/A / N/A | Hakuna jozi ya jaribio la Kiingereza iliyofafanuliwa; usibuni wala kutumia tena vitambulisho vya tathmini visivyohusiana | N/A | 0 | Mmiliki wa mtaala lazima aamue kama ni somo linalotathminiwa au dibaji isiyotathminiwa |
| Nyongeza: Misingi ya PyTorch | Notebook nzima ilifaulu ndani ya sekunde 18.6 / N/A | Utekelezaji si uthibitisho kamili wa ubora wa kielimu wa/maudhui | Hakuna API inayozuia kazi iliyojaribiwa katika PyTorch | Tazama orodha kuu ya hazina | Ihifadhi tofauti na tathmini 26 za kawaida za ML |

Faili zote 27 za README za somo/za nyongeza zilikuwa na kazi/changamoto/au viashiria vya ukaguzi wa maarifa. Ukaguzi huu wa kimuundo hauthibitishi ubora au ukamilifu wa kila zoezi. Urambazaji mkuu unaorodhesha masomo 25 yenye nambari na machapisho mawili ya nyongeza, ilhali hazina inaeleza masomo 26 yaliyotathminiwa; fafanua uwasilishaji huo bila kubadilisha sifa za waandishi au kubuni tathmini.

### Ukaguzi wa programu

Marekebisho ya Flask yana majaribio kumi mahususi yanayotumia modeli iliyofunzwa kutoka kwenye notebook halisi ya suluhisho katika mti wa data wa muda. Yanashughulikia vipengele halali vya/vilivyopangwa upya/desimali, idadi kamili, vilivyokosekana/vya ziada/vinavyojirudia/visivyo vya nambari/visivyo na kikomo/pembejeo zilizo nje ya masafa, mipaka jumuishi, eneo la modeli kutoka kwenye saraka ya kazi ya nje, mwongozo wa modeli inayokosekana, na uanzishaji wa moja kwa moja usio wa utatuzi. Faili ya zamani ya pickle iliyofuatiliwa haikubadilishwa wala kuwasilishwa kama modeli inayoweza kutumika popote.

Modeli ya ONNX ya uainishaji iliyotumika ilipakiwa katika ONNX Runtime 1.32.0 na kutoa `thai` kwa ingizo la majaribio la vekta ya sifuri ya float32 lenye umbo la `(1, 380)`. Programu halisi ya kivinjari pia ilipakia runtime yake ya CDN/modeli: kuchagua mchuzi wa soya kulitoa `japanese`, kulikolingana na hitimisho la asili huku kipengele cha 327 kikiwa kimewekwa. Uchaguzi mtupu ulitoa ujumbe wa uthibitishaji uliotarajiwa, bila makosa ya hitimisho yaliyonaswa. Hizi ni ukaguzi wa haraka wa upakiaji/ingizo/matokeo na UI, si uthibitishaji wa usahihi au wa mchanganyiko wote wa ingizo.

## 3. Uchambuzi wa masuala

Masuala yote saba yaliyo wazi yalipatikana kwa `gh issue list --state open --limit 500` pamoja na sehemu zenye muundo. Yote saba ni halali kwa kuzingatia hali ya awali husika; hakuna lililofungwa kimyakimya kwa kudhani limepitwa na wakati au kutajwa kuwa limerekebishwa kwa sababu tu kuna PR inayoweza kutatua.

Maoni yafuatayo ni rasimu, hayajachapishwa kama maoni ya suala. Lebo ni mapendekezo, si madai kuwa lebo hizo zilitumika. Taarifa za uwezekano wa kuathiriwa hazipaswi kuwekwa kwenye maoni haya ya masuala ya umma.

| # | Kichwa | Aina | Uzalishaji wa tatizo / hali | Hatua inayopendekezwa |
|---|---|---|---|---|
| #1084 | Kiungo cha seti ya data ya zoezi hakifanyi kazi (Leseni ya kishairi / Emily Dickinson) | Kiungo kimevunjika / sharti la data | Halali; sehemu ya kubadilisha ya PoetryDB ilirudisha rekodi 446 za mashairi na jaribio la haraka la uchanganuzi wa hisia la ndani lilifaulu | Kiungo #1085; ukaguzi wa msimamizi, kisha funga baada ya kuunganishwa/imethibitishwa |
| #1081 | 8-Uimarishaji/2-Gym Imepitwa na Wakati | Hitilafu / utegemezi | Hitilafu halali ya API ya zamani; #mgombea wa 1087 unatekelezeka kikamilifu | Unganisha #1087/#1082; usiunganishe uhamishaji kiotomatiki |
| #1063 | 7-Mfululizo wa Muda/2-Hitilafu za ARIMA | Maudhui / usahihi wa utabiri | Halali: upeo wa utabiri/tatizo la mchoro, lisilohusiana na ulinganifu wa pandas uliorekebishwa | Kagua #1072; pendelea kuliko #1065; acha wazi hadi marekebisho ya maana yathibitishwe |
| #1061 | kazi ya translate haipatikani kwenye textblob | Hitilafu / API iliyoondolewa | Halali kwa TextBlob ya sasa; kiwango cha maombi cha mbadala uliopendekezwa kilizidiwa | Unganisha #1071/#1062; uamuzi kuhusu utegemezi ubaki wa faragha |
| #1059 | multi_class iliyotumika kwenye mafunzo imepitwa na wakati katika sklearn 1.5 | Hitilafu / API iliyoondolewa | Suluhisho la sasa lilishindwa; mgombea wa explicit-OvR alifaulu | Kagua #1070 pamoja na #1069; pendelea kuliko #1060 |
| #1056 | Kiungo cha mfano wa urejeshaji wa polinomia kimepitwa na wakati | Kiungo kimevunjika | Halali; ukurasa mpya uliopendekezwa unatatua tatizo lakini sehemu yake ndogo si sahihi | Tumia pendekezo la ndani kwenye #1057; kazi ndogo inayofaa ya nyaraka, tayari ina PR inayoshughulikiwa |
| #1055 | SMOTE kabla ya train_test_split huharibu tathmini | Maudhui / usahihi wa tathmini | Halali; sampuli sanisi hazipaswi kuingia kwenye mgawanyo wa majaribio | Kagua #1069, tengeneza upya data na ukague vipimo; si mabadiliko ya uundaji modeli ya suala linalofaa kwa wanaoanza |

**Rasimu ya #1084:** "Asante kwa kuripoti hili. Kiungo cha korpasi ya zoezi kinahitaji kubadilishwa. Nimekagua sehemu ya PoetryDB iliyopendekezwa katika #1085: JSON inaonyesha majina na mistari ya mashairi, na mfano wa uchanganuzi wa hisia wa TextBlob unaotumia faili iliyohifadhiwa/unafanya kazi. Tafadhali kagua badilisho hilo mahususi; suala hili linapaswa kubaki wazi hadi sasisho la zoezi liunganishwe na kuthibitishwa."

**Rasimu ya #1081:** "Limethibitishwa kwa kutumia utegemezi wa sasa. Suluhisho kamili la #1087 sasa linafanya kazi na Gymnasium, likijumuisha vipindi vyake 100,000 vya mafunzo na matokeo ya GIF katika mazingira yasiyo na kiolesura cha picha. Hii inathibitisha utekelezaji, si alama ya kazi iliyotatuliwa au uonyeshaji kwenye kompyuta ya mezani. Tafadhali unganisha mabadiliko yanayofanana ya #1082 na ufunge suala hili tu baada ya uhamishaji kukaguliwa na kuunganishwa."

**Rasimu ya #1063:** "Imethibitishwa. Marekebisho ya ulinganifu katika #1101 hayatatui yenyewe maana ya lengo la utabiri na ya michoro kwenye README. #1072 inashughulikia hoja hizo; #1065 badala yake huongeza lengo jingine kwa upeo wa hatua tatu. Tafadhali thibitisha upeo wa hatua 1 na 3 na uhakikishe README na suluhisho vinafanana kabla ya kufunga hili."

**Rasimu ya #1061:** "Imethibitishwa: TextBlob ya sasa haitoi tena translate(). #1071 inatoa utegemezi tofauti wa tafsiri, ilhali #1062 hufanya mwito wa zamani usitekelezeke. Ombi la kutumia huduma mbadala ya moja kwa moja lilizuiwa na kikomo cha kiwango wakati wa ukaguzi, kwa hiyo haliripotiwi kuwa limehitimu kikamilifu. Tafadhali kubalianeni kuhusu mbinu inayotumika ya huduma ya hiari kabla ya kufunga hili."

**Rasimu ya #1059:** "Imethibitishwa katika mazingira ya sasa ya scikit-learn. Kwa kutumia #1070 na marekebisho tofauti ya mpangilio wa tathmini katika #1069 kwa pamoja, suluhisho zote nne za uainishaji za Python zinafanya kazi. Huu ni ushahidi wa utekelezaji wa viraka vilivyounganishwa, si CI ya kila kichwa cha PR kivyake. Tafadhali kagua mabadiliko ya wazi ya OneVsRestClassifier badala ya kuhifadhi mwito mkuu uliopitwa na wakati."

**Rasimu ya #1056:** "Imethibitishwa. Ukurasa mbadala uliopendekezwa katika #1057 upo, lakini sehemu yake inachagua ubadilishaji wa log badala ya mifano ya polinomia. Pendekezo la ndani sasa linaelekeza kwenye sehemu inayopatikana ya mifano ya urejeshaji wa polinomia. Tafadhali tumia marekebisho hayo mahususi na uruhusu tafsiri zilizozalishwa zisawazishwe upya kutoka Kiingereza."

**Rasimu ya #1055:** "Imethibitishwa. Kugawa data baada ya kufanya usampulishaji upya kunaharibu mgawanyo wa tathmini. #1069 huhamisha usampulishaji upya kwenye data ya mafunzo; notebook zote nne za suluhisho za Python zinafanya kazi nayo na #1070. Tafadhali tengeneza upya CSV ya awali iliyosafishwa na isiyo na usawazishaji badala ya kutumia tena kisanii kilichosawazishwa awali, kisha kagua vipimo vya data iliyotengwa kwa majaribio kabla ya kufunga hili."

## 4. Ukaguzi wa maombi ya kuvuta

Orodha ya awali ilitumia `gh pr list --state open --limit 200`. PR zote 25 zilizopo zilikaguliwa kwa upeo, toleo la kichwa, ukaguzi, CLA, migongano, hali ya kuunganisha, tafsiri zilizozalishwa/na muda tangu kufunguliwa. Ukaguzi ulichapishwa tu baada ya kuthibitisha kuwa PR ilikuwa bado wazi kwenye kichwa kilichokaguliwa; nanga isiyo sahihi ya polinomia ilipokea pendekezo halisi la ndani la GitHub.

Safu wima ya CI hapa chini ina ukaguzi ambao GitHub iliripoti kwenye picha ya hali iliyorekodiwa. Ukaguzi wa CLA au CodeQL uliofaulu haumaanishi notebook imetekelezwa. Metadata ya awali ya kuunganisha ilionyesha kuwa ingeweza kuunganishwa lakini ilizuiwa/kwa sababu ya hitaji la ukaguzi; majibu ya baadaye ya orodha wakati mwingine yalirudisha `UNKNOWN`, jambo ambalo si ushahidi kuwa mgongano au kizuizi cha ukaguzi kiliondoka.

Umri na kutotumika ni tofauti ya siku za kalenda za UTC hadi tarehe 9 Desemba 2026, kwa kutumia muda wa kuundwa/na kusasishwa uliorekodiwa kabla ya ukaguzi huu kuchapishwa. Hizi si vipimo vya saa zilizopita wala sababu ya kufunga kiotomatiki marekebisho ambayo bado ni halali.

<!-- PR_TABLE -->

| # | Kichwa | Umri / siku bila shughuli | Picha ya hali ya CI | Hatari | Uamuzi / ukaguzi halisi |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Rekebisha np.float iliyoondolewa na hitilafu ya ujongezaji katika 1-QLearning | 8 / 8 | leseni/cla: SUCCESS | Mabadiliko ya somo yanayotekelezeka | Mgombea kamili alifaulu; ukaguzi wa binadamu; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Hamisha somo la 2-Gym kutoka Gym ya zamani hadi Gymnasium | 8 / 8 | leseni/cla: SUCCESS | Uhamishaji wa utendaji; ujifunzaji usio wa kubainika | Mgombea kamili alifaulu; unganisha #1082; ukaguzi wa binadamu; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Rekebisha upakiaji wa data ya kila saa katika pandas 3 | 8 / 8 | leseni/cla: SUCCESS | Ufunikaji wa sehemu tu wa ulinganifu | Pendekeza kufunga; imechukuliwa nafasi na #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Rejesha korpasi ya mashairi inayoweza kupakuliwa kwa zoezi la uchanganuzi wa hisia la NLP | 13 / 13 | leseni/cla: SUCCESS | Mabadiliko madogo ya nyaraka za rasilimali za data | Sehemu ya/mwisho na uchanganuzi wa hisia wa ndani vimekaguliwa; uamuzi wa msimamizi; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Sasisho la msimbo katika README ya clustering | 19 / 19 | leseni/cla: SUCCESS | Upeo wa mtiririko wa kazi mchanganyiko; notebook batili | Mabadiliko yameombwa; gawanya/ondoa mabadiliko yaliyopitwa na wakati; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Hamisha mifano ya Gym hadi Gymnasium | 31 / 18 | leseni/cla: QUEUED | Uhamishaji wa utendaji unaojirudia | Unganisha na #1087; kichwa tofauti hakikutekelezwa; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | marekebisho(i18n): sawazisha tafsiri na mabadiliko ya hivi karibuni ya chanzo | 33 / 32 | Changanua (vitendo): SUCCESS; Changanua (javascript-typescript): SUCCESS; Changanua (python): SUCCESS; leseni/cla: QUEUED; CodeQL: SUCCESS | Tafsiri zilizozalishwa; nje ya upeo wa uhariri | Ukaguzi wa msimamizi wa tafsiri; usiunganishe kiotomatiki; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Rekebisha malengo ya utabiri wa ARIMA na mihimili ya michoro | 33 / 0 | Changanua (vitendo): SUCCESS; Changanua (javascript-typescript): SUCCESS; Changanua (python): SUCCESS; CodeQL: SUCCESS; leseni/cla: SUCCESS | Usahihi wa utabiri | Uthibitishaji wa upeo uliopendekezwa/wa utabiri; ukaguzi wa binadamu; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Badilisha API ya tafsiri ya TextBlob iliyoondolewa | 33 / 0 | Changanua (vitendo): SUCCESS; Changanua (javascript-typescript): SUCCESS; Changanua (python): SUCCESS; CodeQL: SUCCESS; leseni/cla: SUCCESS | Huduma mpya/utegemezi; kikomo cha kiwango cha runtime | Mabadiliko yaliyopendekezwa; uamuzi wa faragha kuhusu utegemezi unasubiri; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Badilisha kigezo cha LogisticRegression kilichopitwa na wakati multi_class kigezo | 33 / 0 | Changanua (vitendo): SUCCESS; Changanua (javascript-typescript): SUCCESS; Changanua (python): SUCCESS; CodeQL: SUCCESS; leseni/cla: SUCCESS | API iliyoondolewa; hifadhi semantiki za OvR | Utekelezaji wa Python uliounganishwa ulifaulu; ukaguzi wa binadamu; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Tumia SMOTE tu baada ya kugawa data ya mafunzo na ya majaribio | 33 / 0 | Changanua (vitendo): SUCCESS; Changanua (javascript-typescript): SUCCESS; Changanua (python): SUCCESS; CodeQL: SUCCESS; leseni/cla: SUCCESS | Uvujaji wa tathmini / vipimo | Utekelezaji wa Python uliounganishwa ulifaulu; ukaguzi wa binadamu/R; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Rekebisha jedwali la matokeo na michoro ya somo la ARIMA | 33 / 33 | leseni/cla: SUCCESS | Lengo la nne lisilo sahihi | Mabadiliko yameombwa; pendelea #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Rekebisha mfano wa translate wa TextBlob katika 3-Translation-Sentiment | 35 / 33 | leseni/cla: SUCCESS | Zoezi bado haliwezi kutekelezwa | Unganisha mbinu inayotumika na #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Rekebisha: multi_class hitilafu ya kigezo kilichopitwa na wakati | 38 / 32 | leseni/cla: SUCCESS | Mwito mkuu uliopitwa na wakati umehifadhiwa | Mabadiliko yameombwa; pendelea #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Rekebisha kiungo kilichovunjika cha mifano ya urejeshaji wa polinomia (#1056) | 41 / 33 | leseni/cla: SUCCESS | Kiungo kinaelekeza kwenye sehemu ndogo isiyo sahihi | Mabadiliko yameombwa; badilisho la ndani limechapishwa; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | leseni/cla: QUEUED | Mradi mkuu usiohusiana ambao haujaunganishwa | Pendekeza kufunga au kuwasilisha pendekezo tofauti lenye upeo maalumu; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Rekebisha notebook tupu kwa kurejesha muundo halali wa JSON (#1010) | 62 / 33 | leseni/cla: QUEUED | Suluhisho lililokamilika linachukua nafasi ya zoezi la mwanafunzi | Pendekeza kufunga; imechukuliwa nafasi na #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Rekebisha njia za picha na viungo vilivyovunjika katika notebook za suluhisho za R | 63 / 33 | leseni/cla: SUCCESS | Viungo vya nyaraka katika vyanzo vya R | Pendekeza kuoanisha upya; uwasilishaji wa R haukupatikana; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Elekeza kiungo cha STAT 501 cha Mifano ya Urejeshaji wa Polinomia kwenye ukurasa wa sasa | 72 / 33 | leseni/cla: SUCCESS | Tafsiri zilizozalishwa; sehemu ndogo isiyo sahihi | Mabadiliko yameombwa; unganisha marekebisho ya Kiingereza; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Badilisha kiungo cha Microsoft Responsible AI kilichostaafishwa | 72 / 26 | leseni/cla: SUCCESS | Mabadiliko madogo ya kiungo cha rasilimali | Kuunganisha kiotomatiki kwa masharti kumekataliwa; uamuzi wa msimamizi; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | rekebisha pandas iliyopitwa na wakati as_matrix matumizi | 88 / 33 | leseni/cla: SUCCESS | Sehemu/mabadiliko ya helper yanayojirudia | Pendekeza kufunga; imechukuliwa nafasi na #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Ongeza mwongozo wa haraka wa GitHub Codespaces na ramani ya nyimbo za mtaala kwenye README | 88 / 33 | leseni/cla: IMEFANIKIWA | Ongezeko kubwa la usanidi/wa ramani ya njia | Mgawanyo unaopendekezwa/ufafanuzi wa mahitaji; ukaguzi wa mmiliki; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | rekebisha(hati): sasisha uumbizaji wa maandishi katika daftari la zana za regression 2 | 90 / 33 | leseni/cla: IMEPANGWA | Mfano unaofanyiwa kazi unachukua nafasi ya kianzio | Pendekeza kufungwa; imepitwa na #1096; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Badilisha as_matrix() na to_numpy() kwa safu | 121 / 33 | leseni/cla: IMEFANIKIWA | Mabadiliko rudufu ya kitendakazi kisaidizi cha kati | Pendekeza kufungwa; imepitwa na #1101; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Badilisha as_matrix() na to_numpy() kwa uoanifu | 121 / 33 | leseni/cla: IMEFANIKIWA | Kitendakazi kisaidizi kimoja tu cha ndani | Pendekeza kufungwa; imepitwa na #1101; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Hatua za kuunganisha

Jaribio pekee la kuunganisha lililindwa `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, baada ya kukagua upeo wake finyu na maeneo ya mbadala. GitHub ililikataa kwa sababu uunganishaji otomatiki haujawashwa kwa hazina hii. Hakukuwa na uunganishaji wa papo hapo, API mbadala ya kuunganisha, msukumo wa kulazimisha, au kupita ulinzi uliofuata.

Hakuna uhamishaji wa toleo kuu, mabadiliko ya mtiririko wa kazi, PR ya tafsiri iliyozalishwa, au mabadiliko makubwa ya uundaji modeli yaliyounganishwa kiotomatiki na kipindi hiki. Baadaye GitHub iliripoti kuunganishwa kwa PR za marekebisho zilizofunguliwa hivi karibuni; hali zake za sasa zimeorodheshwa hapa chini bila kuhusisha hatua hizo za nje za kuunganisha na ukaguzi huu.

## 5. Matokeo ya usalama na mipaka

Rekodi nyeti za kichanganuzi na utafiti wa utumikaji ziliwekwa katika mabaki ya kipindi cha faragha. Hakuna maelezo ya udhaifu yaliyowasilishwa katika masuala ya umma. Rasimu ya faragha ya uchunguzi wa awali inayolenga MSRC **si** ushauri uliowasilishwa, wala haidai kwamba matokeo ya kichanganuzi yamethibitishwa kuwa udhaifu unaoweza kutumiwa vibaya.

Msingi wa awali ulikuwa na **tahadhari 26 zilizo wazi za Dependabot** (3 muhimu, 8 za juu, 13 za kati, 2 za chini), **tahadhari 60 zilizo wazi za uchanganuzi wa msimbo** (43 za juu, 17 za kati), na hakuna rekodi za tahadhari za uchanganuzi wa siri zilizorejeshwa katika jibu la API lililonaswa. Idadi za vichanganuzi tofauti zinaingiliana na hazipaswi kujumlishwa kuwa idadi ya udhaifu tofauti unaoweza kutumiwa vibaya. Jibu tupu la uchanganuzi wa siri halithibitishi kwamba hakuna siri katika historia.

| Ukali | Eneo | Matokeo / hali ya ushahidi | Marekebisho au hatua inayofuata | PR |
|---|---|---|---|---|
| MUHIMU SANA / JUU / KATI / CHINI, iliyokadiriwa na kichanganuzi | Tahadhari za vitegemezi | Tahadhari 26 za msingi; athari katika hazina nzima na kufungwa kwake hakujathibitishwa | Changanua upya grafu zilizounganishwa; fanya uchunguzi wa faragha wa tahadhari zilizosalia zinazohusu faili maalum za usanidi | #1102 inachukua nafasi ya grafu ya maswali, si vitegemezi vyote vya hazina |
| JUU / KATI, iliyokadiriwa na kichanganuzi | Uchanganuzi wa msimbo | Tahadhari 60 za msingi; 57 zinahusu maudhui ya HTML ya R yaliyotengenezwa/na yaliyowekwa kwenye vendor | Tengeneza upya kwa kutumia mnyororo wa zana za R unaoungwa mkono na uchanganue tena; tathmini kwa faragha rekodi zilizobaki za msimbo wa kwanza | Hakuna kukataa kila kitu kwa jumla au kiraka cha mkono cha maktaba iliyominishwa |
| Matokeo ya ukaguzi wa vitegemezi, si dai la unyonyaji | Grafu ya npm ya maswali | Ukaguzi wa awali: matokeo 41; grafu mpya iliyofungwa: hakuna lililoripotiwa | Usakinishaji safi, ujenzi, lint, majaribio mahususi na ukaguzi kamili wa kivinjari vilifaulu | #1102 |
| Uimarishaji wa usalama wa kiwango cha CHINI | Wigo wa tokeni za mtiririko wa kazi uliopo | Kufunga/Ujenzi wa SLSA haukuwa na wigo wa chini ulioainishwa wazi | Kazi ya kufunga suala imewekewa ruhusa ya kuandika masuala pekee; ruhusa chaguomsingi za ujenzi zimefanywa za kusoma tu; wigo wa uthibitishaji wa asili uliopo umehifadhiwa | #1103 |
| Usahihi wa kiwango cha CHINI / uadilifu | Matokeo ya mtiririko wa kazi wa uthibitishaji wa asili | Hatua ya heshi ilitoa ufunguo tofauti na ule uliotumiwa na mtumiaji wa matokeo ya kazi | Unganisha `digests` ufunguo uliotolewa na uthibitishe heshi halisi za faili | #1103; mada halisi za toleo bado zinahitaji uamuzi |
| Uimarishaji wa usalama, hakuna unyonyaji wa mbali uliothibitishwa | Mafunzo ya Flask ya ndani | Ingizo/usanidi/tabia ya utatuzi wa hitilafu ilikuwa dhaifu; upakiaji wa modeli za ndani zinazoaminika pekee ndio ulioonekana | Vipengele vyenye/masafa maalum na yaliyokaguliwa, hitilafu zilizo wazi, njia bainifu ya modeli na uanzishaji usio wa hali ya utatuzi | #1100 |
| Utumikaji haujathibitishwa | Kitegemezi cha hiari cha uthibitishaji pekee | Masafa yasiyo na kikomo ya ushauri wa kihistoria yalizalisha alama ya ziada; uovu wa matoleo ya baadaye haukuthibitishwa | Nyongeza iliondolewa bila kuficha ushauri; ukaguzi wa mazingira yaliyorejeshwa hauripoti chochote; ufuatiliaji wa faragha umehifadhiwa | Hakuna kitegemezi kipya kutoka jaribio hilo kilichoongezwa na ukaguzi huu |
| Haijathibitishwa | Zana za PDF za mzizi | Ukaguzi wa npm wa mzizi ulishindwa kwa "must provide string spec" kupitia majaribio ya sajili iliyosanidiwa na ya moja kwa moja | Rekebisha/na urudie ukaguzi wa grafu ya zana/kando; si matokeo safi | Ufuatiliaji wa mtunzaji |

Mtiririko wote wa kazi tano wa sasa uliokaguliwa tayari ulitumia marejeo ya kitendo ya SHA ya commit. Hakuna `pull_request_target` matumizi au uingizaji wa moja kwa moja kwenye amri za shell wa usemi wa tukio lisiloaminika uliothibitishwa na ukaguzi finyu wa chanzo. Huu si uhakikisho kamili kuhusu mabadiliko yajayo ya mtiririko wa kazi au ndani ya vitendo vya wahusika wengine.

Ripoti za mwisho za mazingira yaliyotengwa `pip-audit` zinaonyesha hakuna udhaifu unaojulikana **baada ya kuondoa kitegemezi cha hiari cha uthibitishaji pekee**. Hii haithibitishi usalama wa utekelezaji wa awali, asili ya vizalia, ukaguzi wa usakinishaji wote unaowezekana wa wanafunzi, wala kuchukua nafasi ya uchunguzi wa tahadhari za GitHub. Unda upya mazingira ya muda ya uthibitishaji kabla ya kazi nyingine ya vitegemezi visivyoaminika.

### Muundo wa muhtasari wa ukaguzi wa usalama

Uchunguzi wa uimarishaji uliothibitishwa hapa chini una ukali wa chini; si udhaifu mpya ulioonyeshwa kuwa unaweza kutumiwa vibaya. Rekodi za kichanganuzi pekee zimetenganishwa na uchunguzi huu wa kiwango cha chanzo.

| # | Ukali | Faili | Mistari | Udhaifu | Uhakika |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ CHINI | `.github/workflows/lock.yml` | 10-11, wigo uliosahihishwa | Wigo wa chini wa tokeni haukuwa wazi; umesahihishwa | 10/10 kwa uchunguzi wa usanidi |

Mtunzaji alichagua "Fix all issues" wakati wa ukaguzi. Marekebisho yenye wigo maalum hapo juu yalitekelezwa; utumikaji wa kichanganuzi ambao haujatatuliwa, utengenezaji upya wa R, na uhitimu wa mazingira vimeachwa wazi wazi badala ya kuwakilishwa kama udhaifu uliorekebishwa.

## 6. PR za marekebisho zilizofunguliwa

Kila marekebisho hutumia tawi tofauti/na huhifadhi kiolezo kamili cha PR za tafsiri cha hazina chenye muktadha wa N/A. Chanzo cha maswali cha Kiingereza chini ya `quiz-app/src/assets/translations/en.json` si tafsiri ya mzizi iliyotengenezwa. Faili za chanzo cha maswali ya lugha zisizo za Kiingereza hazikuhaririwa.

Hali zilizo hapa chini ni picha za sasa, si ahadi za hali ya baadaye. Ushahidi kamili na mipaka iliyobaki viko katika maelezo ya kila PR; ripoti inapaswa kusasishwa badala ya kuchukulia kimyakimya kila mabadiliko ya baadaye ya hazina kuwa sehemu ya ukaguzi huu.

<!-- FIX_PR_TABLE -->

| PR | Mada | Hali ya sasa | Uthibitishaji |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Rejesha daftari nne halali za mwanzo zilizo tupu | IMEUNGANISHWA | Ukaguzi wa uvutaji wa nbformat/viungo/wa nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Unganisha jozi 26 za maswali ya Kiingereza za README | IMEUNGANISHWA | Majina 52 ya sasa/ya vitambulisho; orodha iliyoruhusiwa ya maudhui pekee |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Uoanifu wa pandas wa clustering/na seaborn | IMEUNGANISHWA | Suluhisho mbili kamili pamoja na mchoro/vigezo vya cluster |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Rekebisha viungo vya zamani vya maswali katika vyanzo vya Kiingereza vya R | IMEUNGANISHWA | faili 14 / ubadilishaji 22; majina 11 ya mwisho ya vituo |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Ingizo za utabiri wa Flask na usanidi wa ndani | IMEUNGANISHWA | Majaribio 10 ya regression kwa modeli halisi |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Kisaidizi cha mfululizo wa muda/uoanifu wa kipakiaji | IMEUNGANISHWA | Visaidizi vitano, majaribio mahususi matatu, suluhisho kamili tatu |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Vue ya maswali/mazingira ya utekelezaji/uoanishaji wa ujenzi | IMEUNGANISHWA | Usakinishaji safi, ukaguzi, majaribio/lint/ujenzi na ukaguzi kamili wa DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Wigo wa mtiririko wa kazi na matokeo ya uthibitishaji wa asili | IMEUNGANISHWA | Mrija halisi wa Bash wa heshi na vigezo vya YAML/vigezo vya pin |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Usahihi wa maswali ya utangulizi ya Kiingereza | IMEUNGANISHWA | Mifuatano minne tu; uadilifu wa maswali/lint/ujenzi |

Ukaguzi muhimu wa matokeo:

- Faili nne za mwanzo zenye ukubwa wa baiti sifuri zikawa daftari halali tupu za umbizo la 4. Yote manne yalifaulu ukaguzi wa uvutaji wa nbformat na nbconvert; hakuna suluhisho kamili wala seti za data za nje zilizonakiliwa kwenye mazoezi.
- Vituo vyote 52 vya maswali ya Kiingereza vilivyotathminiwa katika README vilijibu HTTP 200 **na kichwa cha H1 cha swali kilichotarajiwa**, na si ukurasa mbadala wa SPA tu. Ufuatiliaji wa chanzo cha R ulirekebisha ubadilishaji 22 katika faili 14 na kukagua majina yote 11 tofauti ya vituo; haukudai utekelezaji wa R.
- Suluhisho zote mbili za clustering ziliendeshwa baada ya marekebisho ya uwiano wa nambari, seaborn ya kisasa na aina ya seli. Thamani kumi za elbow zisizoongezeka na ugawaji kamili wa makundi matatu vilikaguliwa.
- Vipakiaji vyote vitano vya mfululizo wa muda/vilihifadhi thamani sahihi za kila saa na vigezo vya tensor, ikijumuisha upeo mwingi. Suluhisho zote tatu kamili zilifaulu; mipaka ya kichujio cha onyo kilichopo kwa majina ya vipengele/na covariance/imeandikwa katika #1101.
- Ukaguzi wa mwisho wa DOM ya maswali ya uzalishaji ulikamilisha maswali yote 52 ya Kiingereza, mibofyo 156 ya majibu sahihi, ukaguzi 52 wa mrejesho wa majibu yasiyo sahihi, swali moja katika kila mojawapo ya lugha saba, uwekaji upya wa njia, uanzishaji wa moja kwa moja wa lugha ya Kifaransa, urejeshaji wa lugha kwa ufunguo uliorithiwa na uonyeshaji wa njia isiyojulikana. Uwekaji katika saraka ndogo pia ulionyesha maudhui ya Kifaransa kwa msingi sahihi wa rauta/wa vipengee.
- Marekebisho ya baadaye ya usahihi wa maswali yenye mifuatano minne yalifaulu majaribio ya uadilifu, lint na ujenzi. Ukaguzi wa awali wa kivinjari wa maswali 52 haupaswi kuwakilishwa kimakosa kana kwamba ulifanyika baada ya mabadiliko hayo ya maneno yaliyofuata.

## 7. Maamuzi ya watunzaji-binadamu na ufuatiliaji

Ukaguzi huu haukufunga masuala kimyakimya, kufuta matawi ya wachangiaji wengine, kubadilisha uandishi/au leseni, wala kuhariri tafsiri zilizotengenezwa kwa mkono. Mambo yaliyosalia ni mipaka halisi ya uthibitishaji/na umiliki, si madai kwamba sharti lisilokuwepo lazima liwe hitilafu ya msimbo.

Uhitimu unaofuata unapaswa kutumia marekebisho yaliyokaguliwa katika marekebisho moja baada ya kuunganishwa. Usihesabu jumla mpya iliyofaulu kila kitu kwa kujumlisha utekelezaji kutoka matawi, mazingira, seti za data na sera za utekelezaji tofauti.

| Uamuzi / kazi | Matokeo yanayohitajika |
|---|---|
| Uundaji modeli wa uainishaji | Kagua #1069/#1070 kwa pamoja, tengeneza upya CSV ya chanzo isiyosawazishwa, endesha tena Python na R, na tathmini vipimo vya data vilizuiwa |
| Semantiki za ARIMA | Kagua #1072 baada ya #1101; jaribu upeo 1/na 3 pamoja na michoro; funga chaguo lisilo sahihi la lengo la ziada baada tu ya makubaliano |
| Uhamishaji wa uimarishaji wa ujifunzaji | Unganisha #1087/#1082, kagua uonyeshaji wa kompyuta ya mezani, andika utendaji wa ujifunzaji usio bainifu; zingatia #1088 kando |
| Zoezi la tafsiri | Chagua huduma ya hiari inayoungwa mkono/kitegemezi baada ya ukaguzi wa faragha wa vitegemezi na udhibiti wa kiwango cha maombi; unganisha #1071/#1062 |
| Mnyororo wa zana za R | Toa R 4.x, vifurushi vya CRAN na kernel ya Jupyter ya R; endesha daftari tisa za R na utoe vyanzo vyote tisa vya Rmd |
| HTML ya R iliyotengenezwa | Tengeneza upya na uchanganue tena; hifadhi ushahidi wa utumikaji wa kichanganuzi kwa faragha |
| Seti za data za hoteli | Pata data kwa kuzingatia masharti yake, tengeneza faili za awali zilizochujwa zinazohitajika, kisha endesha hatua zote za ukaguzi wa hoteli |
| Viungo vya rasilimali/za ndani vilivyokosekana | Kagua #1048, tumia #marekebisho ya ndani ya 1057, na chagua rasilimali za nje zilizosalia zilizoorodheshwa katika kiambatisho |
| Muundo wa tathmini | Amua kama utatuzi wa hitilafu unatathminiwa; patanisha masomo 25 yenye nambari + maudhui ya nyongeza na uwasilishaji wa tathmini 26; sawazisha chanzo cha maswali kilichotafsiriwa kimakusudi |
| Toleo/Zana za PDF | Badilisha mada za kishikilia nafasi za SLSA kwa vizalia halisi au ondoa kiolezo kisichotumika; rudia ujenzi wa PDF ya mzizi/na ukaguzi kabla ya kudai kuwa unaungwa mkono |
| Sera ya kuunganisha | Dumisha katazo la sasa, au washa uunganishaji otomatiki waziwazi kupitia sera ya kawaida ya hazina; usiipite kamwe |
| Ukamilifu wa maudhui | Kamilisha ukaguzi huru wa/maandishi ya chati/mwandishi/upatikanaji wa Python-R; uchanganuzi wa alama za kimuundo na utekelezaji havithibitishi kila maelezo |

### CI inayopendekezwa, haijatekelezwa wala kuunganishwa

Pendekeza PR tofauti ya/mtiririko wa kazi wa uhitimu wa kila wiki kwenye `pull_request` na ratiba ya kila wiki, yenye ruhusa chaguomsingi za kusoma tu, vitendo vilivyofungwa kwa SHA, udhibiti wa wakati mmoja wenye kikomo/muda wa kuisha na ushahidi wa hitilafu uliopakiwa. Inapaswa kuendesha usakinishaji safi wa maswali/majaribio/lint/ujenzi na ukaguzi wa vipengee vilivyotengenezwa, ukaguzi wa viungo, suluhisho kamili za Python kupitia nbconvert, na daftari za R/Rmd katika kazi ya R 4.x iliyosanidiwa.

Tenganisha vishikilia nafasi vya faili za mwanzo na suluhisho kamili. Bainisha wazi mahitaji ya seti za data za nje na utumie sampuli zilizoakibishwa zinazoruhusiwa au kazi maalum zinazotumia data; usiwahi kutengeneza matokeo ya mafanikio kwa kuruka seli za msimbo zilizoshindwa, kuzima maonyo kwa jumla, au kutumia seti tofauti ya data kimyakimya. Weka kitambulisho na seti za data zenye ufikiaji uliozuiwa nje ya utekelezaji wa PR za fork. Mtiririko huu wa kazi wa jumla ni pendekezo tu; #1103 inahariri mitiririko miwili ya kazi iliyopo, si kizuizi hiki kipya kinachopendekezwa.

## Kiambatisho cha ushahidi na vitegemezi

Ushahidi unaosomeka na mashine umehifadhiwa katika mabaki ya kipindi cha faragha: orodha ya msingi, matokeo ya daftari zote 51/muda/kumbukumbu, matokeo ya viungo vilivyotolewa, matokeo ya mwisho ya kivinjari, utekelezaji wa PR za mgombea, ukaguzi wa heshi za mtiririko wa kazi, matoleo ya vitegemezi/matokeo yaliyopitwa na wakati na vitambulisho vya ukaguzi vilivyowasilishwa. JSON ghafi ya tahadhari za usalama, madokezo ya ushauri wa faragha na data ya mkusanyiko iliyopakuliwa **havija** wekwa pamoja na ripoti hii.

Sehemu zilizotengenezwa hapa chini zinaonyesha ushahidi usio nyeti wa utekelezaji/vitegemezi/na viungo pekee. Ukaguzi uliozuiwa au uliofeli umehifadhiwa kimakusudi badala ya kubadilishwa na muhtasari unaoonekana kufanikiwa.

<!-- GENERATED_EVIDENCE -->

### A. Orodha ya vitegemezi na maamuzi ya matoleo

Ingizo za Python zilizo hapa chini zimeunganishwa na usambazaji wake inapohusika. Moduli za maktaba ya kawaida na za ndani ya hazina zimetenganishwa; orodha ya kileksika ya uingizaji haiwezi kubaini kila kitegemezi kinachoweza kupakiwa kwa nguvu. Matoleo yaliyosakinishwa yanaeleza mazingira ya ukaguzi yaliyotengwa, si faili ya jumla ya kufunga matoleo iliyowekwa kwenye hazina.

Orodha ya vitegemezi inayosomeka na mashine [inajumuisha uingizaji kwa kila chanzo](../../REVIEW_DEPENDENCIES.json) ramani za vifurushi vya R, kila ingizo katika faili zote mbili za kufunga za npm/bila vitambulisho vya sajili (URL/na faili za manifesti za moja kwa moja, mahitaji na mazingira ya uthibitishaji yaliyotengwa. Thamani za SHA-256 za faili za kufunga zinaunganisha orodha hiyo na faili zilizokaguliwa.)Chanzo kilichoingizwa

| Usambazaji | toleo lililosakinishwa / Faili chanzo | Faili chanzo |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Maktaba ya kawaida ya Python | 1 |
| `collections` | Maktaba ya kawaida ya Python | 5 |
| `common` | Moduli ya ndani ya hifadhi ya msimbo | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Maktaba ya kawaida ya Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Maktaba ya kawaida ya Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Maktaba ya kawaida ya Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Maktaba ya kawaida ya Python | 2 |
| `random` | Maktaba ya kawaida ya Python | 8 |
| `rlboard` | Moduli ya ndani ya hifadhi ya msimbo | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Maktaba ya kawaida ya Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Maktaba ya kawaida ya Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Maktaba ya kawaida ya Python | 4 |
| `zipfile` | Maktaba ya kawaida ya Python | 4 |

Faili pekee ya mahitaji ya Python inayofuatiliwa iliyopatikana ndani ya upeo ni `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, bila vizuizi vya matoleo. Masomo mengine yanategemea maagizo/ya uingizaji badala ya faili kamili ya pamoja ya kufunga matoleo.

**Orodha ya vifurushi vya moja kwa moja vya R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Matoleo/na hali ya kupitwa na wakati havikuthibitishwa kwa kuwa R haikupatikana; vifurushi tegemezi vinavyosakinishwa na vifurushi hivi vikuu havijawekewa vizuizi vya matoleo kivyake hapa.

| Manifesti ya npm | Utegemezi wa moja kwa moja | Masafa yaliyotangazwa |
|---|---|---|
| `package.json` (vitegemezi vya usanidi) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (vitegemezi) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (vitegemezi) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (vitegemezi) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (vitegemezi vya usanidi) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (vitegemezi vya usanidi) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (vitegemezi vya usanidi) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (vitegemezi vya usanidi) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (vitegemezi vya usanidi) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (vitegemezi vya usanidi) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (vitegemezi vya usanidi) | `vue-eslint-parser` | `^10.0.0` |

Faili za kufunga za mzizi na za quiz zote zilikaguliwa. Manifesti ya PDF ya mzizi inatangaza docsify-to-pdf 0.0.5; sajili pia iliripoti kuwa 0.0.5 ndilo toleo jipya zaidi, lakini hilo halithibitishi kuwa grafu yake ya vitegemezi au utekelezaji wa PDF ni salama. Kushindwa kwa ukaguzi wake bado hakujatatuliwa.

| Utegemezi wa Quiz ulioripotiwa na npm outdated | Ya sasa | Linalotakiwa | Toleo jipya zaidi kwenye sajili |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/compiler 3.6 RC na Vue I18n 12 alpha hazikupitishwa. Router 5 na ESLint 10 ni matoleo makuu mengine yanayoweza kuzingatiwa, hayakusasishwa kimyakimya wala kuwasilishwa kuwa yamejaribiwa pamoja na Router 4 / uthibitishaji wa ESLint 9. Masafa yote ya matoleo yaliyotangazwa yalitimia. Kifurushi pekee cha Python kilichosakinishwa na kuripotiwa kuwa kimepitwa na wakati kilikuwa mpmath 1.3.0 dhidi ya 1.4.1; SymPy iliyosakinishwa inahitaji `mpmath>=1.1.0,<1.4`, kwa hiyo kusasisha bila kuchunguza kungekiuka sharti hilo.

**Zilizopitwa na wakati/miingiliano iliyoondolewa ilizalishwa tena:** sklearn `multi_class`; pandas hourly `H` na `as_matrix`; NumPy `np.float`; ya aina mchanganyiko `corr`; seaborn `FacetGrid(size=...)` na ya nafasi `lineplot`; TextBlob `translate`; mkataba wa zamani wa Gym wa reset/step/render. Hakuna `mean_squared_error(squared=...)` mwito uliopatikana katika vyanzo vya Kiingereza vya mfululizo wa muda vilivyokaguliwa, kwa hiyo hakuna mbadala wa kubahatisha uliowekwa.

**Kivinjari/vitegemezi vya CDN:** Docsify 4.13.1 ilionekana wakati wa utekelezaji. HTML ya cuisine inarejelea ONNX Runtime Web 1.9.0. Programu halisi ya kivinjari ilipakia runtime hiyo/modeli, ikakataa uteuzi tupu, na ikarejesha japanese kwa soy sauce, kulingana na uelekezaji wa ONNX asilia. Majaribio haya ya haraka hayathibitishi michanganyiko yote, usahihi, uadilifu wa CDN au usaidizi wa matoleo yajayo ya kivinjari.

### B. Rekodi ya utekelezaji wa daftari asilia

Haya ni matokeo ya msingi ya awali, si jumla zilizosasishwa baada ya marekebisho huru. Muda ni vipimo vya mchakato wa kila daftari, si muda wa jumla wa ukutani unaojumlishwa.

| Daftari | Matokeo ya msingi | Sekunde |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | imeshindwa | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | imezuiwa—R haipatikani | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | imefaulu | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | imefaulu | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | imezuiwa—R haipatikani | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | imefaulu | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | imefaulu | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | imezuiwa—R haipatikani | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | imefaulu | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | imefaulu | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | imezuiwa—R haipatikani | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | imefaulu | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | imeshindwa | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | imefaulu | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | imefaulu | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | imezuiwa—R haipatikani | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | imefaulu | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | imefaulu | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | imezuiwa—R haipatikani | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | imeshindwa | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | imefaulu | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | imezuiwa—R haipatikani | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | imefaulu | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | imefaulu | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | imefaulu | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | imefaulu | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | imezuiwa—R haipatikani | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | imeshindwa | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | imefaulu | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | imezuiwa—R haipatikani | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | imeshindwa | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | imeshindwa | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | imeshindwa | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | imeshindwa | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | imeshindwa | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | imeshindwa | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | imeshindwa | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | imeshindwa | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | imeshindwa | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | imeshindwa | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | imefaulu | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | imeshindwa | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | imefaulu | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | imeshindwa | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | imeshindwa | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | imeshindwa | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | imeshindwa | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | imeshindwa | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | imeshindwa | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | imeshindwa | 41.7 |
| `PyTorch_Fundamentals.ipynb` | imefaulu | 18.6 |

Vyanzo tisa vya Rmd pia viliorodheshwa lakini havikutolewa. Makosa ghafi, maonyo na nakala zilizotekelezwa bado ni za faragha. Baadhi ya daftari asilia huficha maonyo ndani yake, kwa hiyo ukusanyaji wa maonyo haujakamilika./Taarifa za mzunguko wa matukio za Jupyter kwenye Windows na maonyo yasiyozuia ya modeli hazikuainishwa upya kuwa hatua zilizofanikiwa za kurekebisha matumizi yaliyopitwa na wakati.

### C. Malengo ya nje yanayorejesha 404/410 katika msingi

Hali ya HTTP ni picha ya wakati fulani, si uthibitisho wa kustaafishwa kwa kudumu. URL zimeonyeshwa kama msimbo ili kiambatisho hiki cha ushahidi kisiwasilishe maeneo yanayojulikana kuwa mabovu kana kwamba ni viungo vya kujifunzia vinavyopendekezwa. Malengo kumi na moja ya zamani ya quiz ya R yalibadilishwa katika #1099; malengo mengine ya msingi bado yanahitaji kuratibiwa upya/na kuthibitishwa tena.

| Hali | Lengo asilia |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Marejeleo manne ya ndani yaliyokosekana yalikuwa njia mbili za picha za daftari la R la regression (`../images/slope.png`, `../images/calculation.png`) na kukosekana kwa `https://` kwenye URL ya janitor katika daftari la R na Rmd. ##1048 inahusu haya na njia nyingine zinazohusiana za masomo yaliyotangulia; haijachukuliwa kuwa tayari imeunganishwa.

### D. Makundi ya amri yanayoweza kurudiwa na mipaka yake

Hati za kipindi zilizohifadhiwa zinarekodi hoja kamili na maandalizi ya nakala zinazoweza kutupwa. Zifuatazo ni makundi ya amri, si dai kwamba kila mwito wa hiari ulifaulu.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Amri za jaribio hapo juu zilifaulu kwenye grafu mpya; jaribio la rasilimali ya uzalishaji lilifaulu mara mbili. Ujenzi ulioandikwa wa `/ml-test/` base-path na njia ya kivinjari pia vilifaulu. Kifaa cha majaribio cha proksi ya zamani iliyogandishwa ya PR-1089 si jaribio la jumla la Vite, na hakikuwasilishwa kuwa kilifaulu kwa programu mpya.

Uainishaji wa wagombea/Uendeshaji wa majaribio ya uimarishaji ulitumia nakala zinazoweza kutupwa. Amri za usakinishaji hazikujumuishwa ili kuepuka kubadilisha mazingira ya uthibitishaji yaliyoshirikiwa; seli mchanganyiko za usakinishaji na/uingizaji zilihifadhi uingizaji wake. Mizunguko ya mafunzo haikufupishwa. Hitilafu ya awali ya Gym iliyosababishwa na kuruka uingizaji na kuisha kwa muda kwa Q-learning kutokana na bajeti fupi vilikuwa masuala ya/bajeti ya kifaa cha majaribio yaliyorekebishwa; matokeo ya mwisho ya uendeshaji kamili yamerekodiwa kando, hayajafutwa.

Suluhisho la hisia baadaye lilifaulu katika seli zote sita baada ya kuandaa kitabu cha Project Gutenberg kilicho katika kikoa cha umma, nambari 1342, kwenye kifaa cha ndani na kusakinisha rasilimali ya NLTK. `punkt_tab` Kifaa hicho cha ndani hakikuingizwa kwenye hazina, na ni tofauti na ombi la huduma ya tafsiri ya nje lililofaulu, ambalo liliwekewa kikomo cha kiwango.

Ukaguzi wa npm audit kwenye mzizi ulifeli; uwasilishaji wa R/utekelezaji wa kernel, ujenzi wa kontena, suluhisho kamili za mapitio ya hoteli na urudiaji mmoja wa pamoja wa maudhui yote baada ya marekebisho bado havijakamilika. Mapengo hayo yanazuia kutoa kauli ya jumla kwamba kila kitu kimefaulu au kwamba masuala yote ya usalama yametatuliwa.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->