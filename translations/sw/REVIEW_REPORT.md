# Mapitio ya hali ya hazina ya msimbo

Tarehe ya mapitio: **9 Desemba 2026**. Msingi wa awali: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Marekebisho ya baadaye na uthibitishaji wa wagombea vilitumia matawi yaliyotambuliwa moja moja yaliyoelezwa hapa chini; huu **si** uthibitishaji mmoja safi wa kila somo baada ya marekebisho.

Mapitio yalifuata `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, na `TROUBLESHOOTING.md`. Ukaguzi wa sehemu ndogo ya hazina uliondoa `translations/` na `translated_images/`. Marekebisho yanalenga vyanzo vya Kiingereza pekee; tafsiri za mtaala zilizozalishwa lazima zisawazishwe tena kupitia Co-op Translator. Waandishi, shukrani, leseni na nafasi za mazoezi ya wanafunzi zilizokuwepo zilihifadhiwa.

## 1. Muhtasari wa kiutendaji

**Hali ya jumla: 5/10, ya muda.** Huu ni uamuzi wa msimamizi, si alama ya ubora wa kitakwimu. Utekelezaji, usahihi wa kiufundi, viungo, uthibitishaji wa usalama na uotomatiki wa matengenezo kila moja limepewa alama 1/2: maboresho muhimu yamethibitishwa, lakini hakuna eneo kati ya hayo lililoidhinishwa kikamilifu. Alama hiyo haipaswi kutafsiriwa kama idhini ya kutoa toleo.

Rejesta ya awali ya utekelezaji ina **madaftari 51: 20 yalifaulu, 22 yalifeli, na 9 yalikwama kwa sababu R haikupatikana**. Kati ya madaftari 42 ya Python, 20 yalikamilika mwanzoni; mazoezi tupu yamejumuishwa katika jumla hizo ghafi. Uendeshaji upya uliolengwa ulithibitisha baadaye suluhisho zilizorekebishwa, muundo wa mwanzo uliorejeshwa, utabiri halisi wa Flask, uelekezaji wa makisio wa ONNX, programu ya maswali na urambazaji wa Docsify. Kifurushi cha mwanzo tupu kinachofaulu ni ukaguzi wa msingi wa sintaksia na/utekelezaji, si kukamilisha somo lake.

PR tisa za marekebisho mahususi zilifunguliwa. Baadaye GitHub iliripoti kuwa zote tisa ziliunganishwa; miunganisho hiyo ilifanyika nje ya amri za kuunganisha za kipindi hiki. PR zote 25 zilizokuwa wazi hapo awali zilipitiwa kwa ulinzi wa kichwa cha tawi; mapitio mawili ya wakati wa utekelezaji yalisasishwa baada ya utekelezaji wake mrefu kukamilika. Masuala saba ya awali bado yako wazi, pamoja na maamuzi na maoni yaliyotayarishwa hapa chini.

### Hatari na maamuzi 10 muhimu yaliyosalia

1. **Uvujaji wa tathmini:** data ya uainishaji inasampuliwa upya kabla ya mgawanyo wa mafunzo/na majaribio katika chanzo asilia. #1069 ndiyo marekebisho muhimu; uthibitishaji wake wa pamoja wa Python na #1070 ulifaulu, lakini bado unahitaji mapitio ya msimamizi.
2. **Uthibitishaji wa lugha mbalimbali haujakamilika:** madaftari tisa ya R na vyanzo tisa vya Rmd havikutekelezwa/wala kuonyeshwa. Ulinganifu wa vifurushi vya R na HTML iliyozalishwa na R haviwezi kuthibitishwa kutokana na uendeshaji wa Python.
3. **API za zamani za uimarishaji wa ujifunzaji:** #suluhisho la Gymnasium la 1087 linatekelezeka, lakini uhamishaji bado ni PR ya utendaji iliyopo inayohitaji mapitio. Uendeshaji mmoja wa nasibu ulipata wastani wa zawadi 190.17; haukuthibitisha kuwa CartPole-v1 imetatuliwa.
4. **Mrundikano wa usalama ambao haujatatuliwa:** msingi ulikuwa na tahadhari 26 za Dependabot na 60 za uchanganuzi wa msimbo. Ukaguzi safi wa ndani wa mazingira teule hauondoi tahadhari hizo wala kuthibitisha usalama wa hazina nzima.
5. **HTML ya R iliyozalishwa:** tahadhari 57 za uchanganuzi wa msimbo zinahusu HTML ya R iliyozalishwa/na maudhui ya wauzaji. Zalisha upya kwa kutumia zana za R zinazotumika na uchanganue tena; usihariri mwenyewe maktaba zilizounganishwa,/zilizopunguzwa ukubwa.
6. **Masharti ya awali ya data ya nje:** suluhisho za ukaguzi wa hoteli zinahitaji seti ya data ya Kaggle iliyopatikana kivyake na faili zilizotokana nayo. Sharti la uthibitishaji, leseni au upakuaji wa seti ya data halikupitishwa.
7. **Maana ya ARIMA:** ya kila saa/uendani wa tensor umerekebishwa, lakini marekebisho ya upeo katika README/na mihimili katika #1072 ni maamuzi tofauti ya mapitio. Usiunganishe jedwali la malengo ya ziada katika #1065.
8. **Deni la viungo lililosalia:** malengo 29 ya kipekee ya nje yalirudisha 404/au 410, na 32 hayakuweza kuthibitishwa. Viungo 11 vya zamani vya maswali ya R vilibadilishwa, lakini uchanganuzi kamili wa viungo haukuendeshwa tena kwenye marekebisho ya mwisho yaliyounganishwa.
9. **Milango ya kiotomatiki haijakamilika:** mitiririko ya sasa ya ujenzi haithibitishi kila suluhisho la Python/na la R, sharti la seti ya data na kiungo katika kila PR. Uunganishaji otomatiki wa hazina umezimwa; haukupitiwa kwa njia ya mkato.
10. **Asili ya toleo bado hutumia vizalia vya kiolezo:** muunganisho wa matokeo ya SLSA umerekebishwa, lakini mtiririko bado huunda vizalia vya kishikilia nafasi. Msimamizi lazima achague vipengee halisi vya toleo au aondoe kiolezo kisichotumika.

### Mazingira na wigo wa majaribio

| Eneo | Matokeo yaliyopimwa |
|---|---|
| Python | Mazingira ya Python 3.11.14 yaliyotengwa; utekelezaji wa chanzo katika nakala za kutupwa |
| Mkusanyiko mkuu uliojaribiwa | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Mazingira mengine ya utekelezaji yaliyojaribiwa | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / kontena | `Rscript` haikupatikana; injini ya Linux ya Docker haikupatikana. Hakuna dai la ujenzi wa R 4.x au devcontainer |
| Uadilifu wa maswali | Vitambulisho 52 vya maswali ya Kiingereza, maswali 156, ufunguo mmoja tu wa jibu kwa kila swali |
| Orodha ya viungo | Matukio 1,409 ya viungo yaliyotolewa; URL 570 za kipekee za nje: 509 zilifaulu, 29 HTTP 404/au 410, 32 vilizuiwa/havikuthibitishwa; malengo manne ya ndani hayapo kabisa |
| Docsify | Toleo la 4.13.1 lilionyeshwa; utepe wa ukurasa mkuu ulikuwa na viungo 19; urambazaji wa somo la zana za urejeshaji ulionyeshwa ukiwa na viungo 15 vya utepe na vitambulisho vya maswali 9/10 |
| Mapitio ya maudhui | Mapitio lengwa ya kiufundi ya hitilafu, API, mpangilio wa tathmini, semantiki za utabiri na maswali; si uthibitishaji huru wa kina wa kila kauli, chati au sifa ya uandishi |

Utegemezi/orodha ya import inajumuisha visaidizi vya Python na seli za madaftari, faili ya mahitaji ya Python, faili zote mbili za npm/na faili zake za kufunga matoleo, pamoja na matamko ya maktaba za R. Idadi na API zilizopitwa na wakati zilizo hapa chini zinaaminika zaidi kuliko kudhani kila utegemezi uliotangazwa umefungwa kwa toleo au umejaribiwa kivyake.

## 2. Matokeo ya kila somo

Jedwali linatofautisha suluhisho lililotekelezwa na kifurushi cha mwanzo chenye mazoezi. **R imekwama** humaanisha kuwa daftari la R wala Rmd inayolingana haikuthibitishwa. **N/A** humaanisha hakuna daftari linalolingana katika somo hilo, si kwamba maandishi yake yalithibitishwa kivyake.

Safu ya viungo vilivyovunjika huhesabu malengo ya kipekee ya nje yaliyorejesha 404/au 410 katika picha ya awali ndani ya mti wa somo hilo. Sifuri haimaanishi kuwa maombi yaliyozuiwa, maudhui yanayorudisha 404 kwa kujificha, viungo vya jumla vya ukurasa mkuu wa maswali au malengo ya ndani yasiyokuwepo havipo. Jozi zote 26 zilizotathminiwa za README ya somo la Kiingereza na maswali zilirekebishwa na kulinganishwa na mada hai katika #1097.

| Somo | Uendeshaji (Python/R) | Masuala ya usahihi / Vizuizi | API zilizopitwa na wakati | Viungo vilivyovunjika, msingi | Hatua |
|---|---|---|---|---:|---|
| 1. Utangulizi wa ML | N/A / N/A | Dhana tatu za maswali zilihitaji maneno mahususi zaidi; hakuna dai kwamba ML yote huiga ubongo | Hakuna kilichothibitishwa katika mapitio lengwa ya maandishi | 0 | #1104 hubadilisha tungo nne za maswali ya Kiingereza |
| 2. Historia ya ML | N/A / N/A | Hakuna kasoro ya kiufundi iliyolengwa iliyothibitishwa; madai ya kihistoria hayakutafutiwa vyanzo upya kikamilifu | N/A | 0 | Viungo vya maswali vimerekebishwa; fuatilia mapitio ya maudhui |
| 3. Haki | N/A / N/A | Mibadala ya nyenzo za AI inayowajibika ilitatua suala kivyake | Malengo ya zamani ya nyenzo | 0 | #1046 ilipitiwa; sera ya hazina ilikataa uunganishaji otomatiki |
| 4. Mbinu za ML | N/A / N/A | Hakuna kasoro lengwa iliyothibitishwa; si uthibitishaji kamili wa usahihi | N/A | 0 | Viungo vya maswali vimerekebishwa |
| 5. Zana za urejeshaji | Suluhisho lilifaulu; ukaguzi wa msingi wa kifurushi cha mwanzo kilichorejeshwa pia ulifaulu / R imekwama | Kifurushi cha mwanzo tupu lazima kibaki zoezi, si suluhisho lililonakiliwa | Hakuna kilichozuia suluhisho la Python | 1 | #1096 imeunganishwa; uthibitishaji wa R bado unahitajika |
| 6. Data ya urejeshaji | Kifurushi cha mwanzo cha Python/suluhisho lilifaulu / R imekwama | Hakuna kasoro mpya ya utekelezaji iliyothibitishwa | Hakuna API ya Python iliyozuia iliyopatikana | 0 | Hifadhi tofauti kati ya matokeo ya suluhisho na zoezi la wanaoanza |
| 7. Urejeshaji wa mstari / na urejeshaji wa polinomia | Python ilifaulu / R imekwama | Mbadala uliopendekezwa katika #1057 unaelekeza kwenye sehemu ya log-transform | Kiungo cha nyenzo, si API ya modeli | 3 | Pendekezo la kiungo cha ndani cha polinomia lilichapishwa; #1048 inashughulikia viungo kadhaa vya R/na picha |
| 8. Urejeshaji wa lojistiki | Python ilifaulu / R imekwama | Hakuna kasoro mpya ya utekelezaji iliyothibitishwa | Lengo la nyaraka za pandas lililoondolewa linahitaji mbadala unaolingana ipasavyo | 1 | Hifadhi semantiki za modeli; kamilisha uthibitishaji wa R na/viungo |
| 9. Programu ya wavuti ya UFO | Suluhisho lilifaulu; ukaguzi wa kifurushi cha mwanzo ulifaulu / N/A | Utabiri halisi/majaribio ya mpangilio wa vipengele yalifaulu baada ya marekebisho ya/usanidi; hakuna dai la usahihi | Maonyo bado yapo katika daftari la mafunzo ambalo halikubadilishwa | 0 | #1096 na #1100 yameunganishwa |
| 10. Utangulizi wa uainishaji | Suluhisho lilifaulu; lilijaribiwa tena pia kwa marekebisho yaliyopendekezwa / R imekwama | SMOTE lazima ifanyike baada ya kugawa data asilia; CSV ya zamani iliyosawazishwa lazima izalishwe upya | Marekebisho ya mpangilio wa tathmini, si sintaksia pekee | 2 | #1069 ilipitiwa; uendeshaji wa suluhisho la Python ulifaulu mara nne kwa marekebisho yaliyounganishwa |
| 11. Vainishaji vya kwanza | Msingi ulifeli; suluhisho la mgombea lilifaulu / R imekwama | Hifadhi nia bayana ya OvR huku ukiondoa hoja iliyopitwa na wakati | Imeondolewa `multi_class` | 3 | #1070 + #uendeshaji wa pamoja wa 1069 ulifaulu; si CI huru ya kichwa cha PR |
| 12. Vainishaji zaidi | Suluhisho lilifaulu; jaribio jipya la mgombea lilifaulu / R imekwama | Linarithi suala la mpangilio wa tathmini ya/data ya uainishaji | Hakuna API tofauti iliyothibitishwa kuwa kizuizi | 2 | #1069; R na viungo vya chanzo bado vinahitaji uthibitishaji |
| 13. Uainishaji uliotumika | Suluhisho lilifaulu; uelekezaji asilia na wa kivinjari wa ONNX ulifaulu / N/A | Wasiwasi uleule wa uvujaji wa data; ukaguzi wa msingi wa uelekezaji si uthibitishaji wa usahihi | Mazingira ya CDN ya kivinjari yaliyokuwepo pia yalipakia modeli | 0 | #1069 ilipitiwa; vekta ya mchuzi wa soya ilitoa matokeo `japanese` katika mazingira yote mawili ya uendeshaji |
| 14. Kuonyesha makundi | Msingi ulifeli; suluhisho kamili lililorekebishwa lilifaulu / R imekwama | Punguza uhusiano kwa vipengele vya nambari pekee | `corr` aina mchanganyiko; seaborn `FacetGrid(size=...)` | 3 | #1098 imeunganishwa; vigezo vya/chati za nambari vilifaulu |
| 15. K-means | Msingi ulifeli; suluhisho kamili lililorekebishwa lilifaulu / R imekwama | Daftari la majaribio huainisha kimakosa lengo endelevu; halikusanifiwa upya kimakusudi | seaborn ya nafasi `lineplot`; kisanduku cha maandishi kimewekewa alama ya Python | 2 | #1098 imeunganishwa; ukaguzi wa/kiwiko na makundi ulifaulu; mjaribu anahitaji uamuzi wa kimodeli |
| 16. Utangulizi wa NLP | N/A / N/A | Rasilimali za NLTK lazima zisakinishwe pamoja na vifurushi vya Python | Rasilimali za/awali za korpasi | 0 | Usichukulie usakinishaji wa kifurushi kuwa usakinishaji wa korpasi |
| 17. Kazi za NLP | N/A / N/A | Hakuna dai lengwa la utekelezaji kwa mifano ya maandishi pekee | Lengo la nje la korpasi/lililostaafishwa | 1 | Chagua kwa uangalifu mbadala wa nyenzo |
| 18. Tafsiri / ya hisia | Msingi haukuwa na maandishi ya ndani; baadaye seli zote sita za suluhisho zilifaulu baada ya kuweka masharti ya awali / N/A | Kitabu cha kikoa cha umma + `punkt_tab` inahitajika; huduma mbadala ya tafsiri ilirudisha hitilafu ya kiwango cha maombi | Imeondolewa `TextBlob.translate()` katika maandishi | 0 | #1071/#1062 ilipitiwa; idhini ya utegemezi bado haijatatuliwa kwa faragha |
| 19. Maoni ya hoteli 1 | Ukaguzi wa kifurushi cha mwanzo ulifaulu; suluhisho lilikwama kwa sharti la awali / N/A | Seti ya data ya Kaggle inahitajika; suluhisho kamili halikuthibitishwa | Hakuna hitimisho kuhusu API zaidi ya kizuizi cha data | 0 | #1096 imeunganishwa; pata seti ya data inayoruhusiwa na uendeshe tena |
| 20. Maoni ya hoteli 2 | Ukaguzi wa kifurushi cha mwanzo ulifaulu; suluhisho tatu zilikwama kwa masharti ya awali / N/A | Chanzo/kinahitaji data ya hoteli iliyochujwa; usahihi wa matokeo haujathibitishwa | Hakuna hitimisho kuhusu API zaidi ya kizuizi cha data | 0 | #1096 imeunganishwa; tekeleza hatua zote baada ya maandalizi ya data yanayoruhusiwa |
| 21. Utangulizi wa mfululizo wa muda | Msingi ulifeli; suluhisho kamili lililorekebishwa lilifaulu kwa sekunde 46.25 / N/A | Uhifadhi kamili wa ingizo la safu mlalo 26,304 umethibitishwa | Masafa ya kila saa yenye herufi kubwa | 0 | #1101 imeunganishwa; nakala zote za visaidizi zimejumuishwa |
| 22. ARIMA | Msingi ulifeli; suluhisho kamili la ulinganifu lilifaulu kwa sekunde 581.67 / N/A | Upeo/wa maandishi/suala la mihimili bado ni tofauti; MAPE iliyoripotiwa hutegemea uendeshaji husika | `H` masafa, lililoondolewa `as_matrix` | 0 | #1101 imeunganishwa; #1072 ilipitiwa, #marekebisho ya 1065 yaliombwa |
| 23. SVR | Msingi ulifeli; suluhisho lilifaulu kwa sekunde 45.81 / N/A | Daftari linalofanya kazi husimama kimakusudi kwenye `x_train, y_train = None`; si kasoro ya suluhisho lililokamilika | Imeondolewa `as_matrix`, chaguomsingi za kila saa | 0 | #1101 imeunganishwa; onyo la majina ya vipengele bado lipo |
| 24. Q-learning | Msingi ulifeli; suluhisho zote mbili za wagombea zilifaulu / N/A | Kuu sekunde 78.5, zoezi sekunde 156.9; muda na matokeo ya nasibu si hakikisho linalojirudia | Imeondolewa `np.float`; ujongezaji wa README | 0 | #1088 ilipitiwa kwa ushahidi wa mwisho wa uendeshaji kamili |
| 25. Gym | Msingi ulifeli; suluhisho kamili la mgombea lilifaulu kwa sekunde 1,207.9 / N/A | Vipindi 100,000 vya mafunzo; wastani wa zawadi ya tathmini 190.17/vipindi 100, si dai kwamba kazi imetatuliwa | Gym hadi Gymnasium; API za/step/na render | 1 | #1087 ilipitiwa; unganisha #1082; kiolesura cha kompyuta ya mezani hakikukaguliwa |
| 26. Matumizi ya ulimwengu halisi | N/A / N/A | Hakuna kasoro lengwa ya kiufundi iliyothibitishwa | Utekelezaji uliostaafishwa/na nyenzo za ugawaji wa sehemu | 2 | Viungo vya maswali vimerekebishwa; uteuzi wa nyenzo bado unahitajika |
| Dokezo la ziada la utatuzi wa hitilafu | N/A / N/A | Hakuna jozi ya maswali ya Kiingereza iliyobainishwa; usibuni wala kutumia tena vitambulisho vya tathmini visivyohusiana | N/A | 0 | Mmiliki wa mtaala lazima aamue kama hili ni somo linalotathminiwa au dokezo lisilotathminiwa |
| Nyongeza: Misingi ya PyTorch | Daftari kamili lilifaulu kwa sekunde 18.6 / H/A | Utekelezaji si uthibitisho kamili wa ubora wa/maudhui ya kielimu | Hakuna API inayozuia katika PyTorch iliyojaribiwa | Tazama orodha kuu | Itunze tofauti na tathmini 26 za kawaida za ML |

Faili zote 27 za README za/masomo ya nyongeza zilikuwa na alama za/changamoto/ukaguzi au kipimo cha maarifa. Ukaguzi huu wa kimuundo hauthibitishi ubora au ukamilifu wa kila zoezi. Urambazaji mkuu unaorodhesha masomo 25 yenye namba na masomo mawili ya nyongeza, ilhali hazina inaeleza masomo 26 yaliyotathminiwa; fafanua uwasilishaji huo bila kubadilisha sifa za waandishi au kubuni tathmini.

### Ukaguzi wa programu

Marekebisho ya Flask yana majaribio kumi mahususi yanayotumia modeli iliyofunzwa kutoka daftari halisi la suluhisho katika mti wa data wa muda. Yanashughulikia vipengele halali/vilivyopangwa upya/vya desimali, idadi kamili,/zaidi/zilizorudiwa/zisizo za nambari/zisizo na kikomo/na ingizo lililo nje ya masafa, mipaka jumuishi, eneo la modeli kutoka saraka ya kazi ya nje, mwongozo wa modeli inayokosekana, na uanzishaji wa moja kwa moja usio wa utatuzi. Faili ya pickle ya zamani iliyofuatiliwa haikubadilishwa wala kuwasilishwa kama modeli inayohamishika.

Modeli ya ONNX ya uainishaji uliotumika ilipakiwa katika ONNX Runtime 1.32.0 na ikarudisha `thai` kwa ingizo la majaribio la vekta sifuri ya float32 lenye umbo la `(1, 380)`. Programu halisi ya kivinjari pia ilipakia runtime yake ya CDN/modeli: kuchagua mchuzi wa soya kulitoa `japanese`, ikilingana na ukisiaji wa asili huku kipengele cha 327 kikiwa kimewekwa. Uchaguzi tupu ulitoa ujumbe wa uthibitishaji uliotarajiwa, bila hitilafu zozote za ukisiaji zilizorekodiwa. Hizi ni ukaguzi wa kupakia,/ingizo,/matokeo na UI, si uthibitishaji wa usahihi au wa michanganyiko yote ya ingizo.

## 3. Upangaji wa masuala

Masuala yote saba yaliyo wazi yalipatikana kwa kutumia `gh issue list --state open --limit 500` pamoja na sehemu zenye muundo. Yote saba ni halali kulingana na msingi husika wa awali; hakuna lililofungwa kimyakimya kama lililopitwa na wakati au kuwekewa lebo kuwa limerekebishwa kwa sababu tu kuna PR inayoweza kulitatua.

Maoni yafuatayo ni rasimu, hayajachapishwa kama maoni ya masuala. Lebo ni mapendekezo, si madai kwamba lebo zimetumika. Hakuna taarifa ya udhaifu inayopaswa kuwekwa kwenye maoni haya ya masuala ya umma.

| # | Kichwa | Aina | Uzalishaji wa tatizo / hali | Hatua inayopendekezwa |
|---|---|---|---|---|
| #1084 | Kiungo cha seti ya data ya zoezi kimekufa (Leseni ya kishairi / Emily Dickinson) | Kiungo kimevunjika / sharti la data | Halali; endpoint mbadala ya PoetryDB ilirejesha rekodi 446 za mashairi na jaribio la ndani la hisia lilifaulu | Kiungo #1085; ukaguzi wa msimamizi, kisha funga ikiunganishwa/imethibitishwa |
| #1081 | 8-Uimarishaji/2-Gym Iliyopitwa na Wakati | Hitilafu / utegemezi | Hitilafu ya API ya zamani ni halali; #mgombea wa 1087 unatekelezeka kikamilifu | Unganisha #1087/#1082; usiunganishe uhamishaji kiotomatiki |
| #1063 | 7-Mfululizo wa Muda/2-Hitilafu za ARIMA | Maudhui / usahihi wa utabiri | Horizon halali/tatizo la grafu, lisilotegemea ulinganifu wa pandas uliorekebishwa | Kagua #1072; ipendelee kuliko #1065; liache wazi hadi marekebisho ya maana yakaguliwe |
| #1061 | function ya translate haipatikani kwenye textblob | Hitilafu / API iliyoondolewa | Halali kwa TextBlob ya sasa; mbadala uliopendekezwa ulizuiwa kwa kikomo cha maombi | Unganisha #1071/#1062; uamuzi wa utegemezi ubaki wa faragha |
| #1059 | multi_class iliyotumika kwenye mafunzo imepitwa na wakati kwenye sklearn 1.5 | Hitilafu / API iliyoondolewa | Suluhisho la sasa lilishindwa; mgombea wa explicit-OvR alifaulu | Kagua #1070 pamoja na #1069; ipendelee kuliko #1060 |
| #1056 | Kiungo cha mfano wa urejeshaji wa polinomia kimepitwa na wakati | Kiungo kimevunjika | Halali; ukurasa mpya uliopendekezwa unapatikana lakini sehemu yake ndogo si sahihi | Tumia pendekezo la ndani kwenye #1057; kazi ndogo inayofaa ya nyaraka, tayari ina PR hai |
| #1055 | SMOTE kabla ya train_test_split huharibu tathmini | Maudhui / usahihi wa tathmini | Halali; sampuli sanisi hazipaswi kuingia kwenye usambazaji wa majaribio | Kagua #1069, tengeneza upya data na kagua vipimo; si mabadiliko ya uundaji wa modeli yanayofaa kwa anayeanza |

**Rasimu ya #1084:** "Asante kwa kuripoti hili. Kiungo cha korpasi ya zoezi kinahitaji kubadilishwa. Nimekagua endpoint ya PoetryDB iliyopendekezwa kwenye #1085: JSON inaonyesha majina na mistari ya mashairi, na faili iliyohifadhiwa ya/mfano wa hisia wa TextBlob inafanya kazi. Tafadhali kagua badilisho hilo mahususi; suala hili linapaswa kubaki wazi hadi sasisho la zoezi liunganishwe na kuthibitishwa."

**Rasimu ya #1081:** "Imethibitishwa dhidi ya vitegemezi vya sasa. Suluhisho kamili la #1087 sasa linafanya kazi na Gymnasium, ikijumuisha vipindi vyake 100,000 vya mafunzo na matokeo ya GIF katika mazingira yasiyo na kiolesura cha picha. Hili linathibitisha utekelezaji, si alama ya kazi iliyotatuliwa wala uonyeshaji wa kompyuta ya mezani. Tafadhali unganisha mabadiliko yanayojirudia ya #1082 na ufunge hili tu baada ya uhamishaji kukaguliwa na kuunganishwa."

**Rasimu ya #1063:** "Imethibitishwa. Marekebisho ya ulinganifu katika #1101 pekee hayatatui maana ya lengo la utabiri na michoro kwenye README. #1072 inashughulikia masuala hayo; #1065 badala yake huongeza lengo la ziada kwa horizon ya hatua tatu. Tafadhali thibitisha horizon za hatua 1 na 3, na uhakikishe README na suluhisho vinaendana kabla ya kufunga hili."

**Rasimu ya #1061:** "Imethibitishwa: TextBlob ya sasa haitoi tena translate(). #1071 inatoa utegemezi tofauti wa tafsiri, ilhali #1062 hufanya mwito wa zamani usitekelezeke. Ombi la mbadala wa moja kwa moja lilizuiwa kwa kikomo cha maombi wakati wa ukaguzi, kwa hiyo haliripotiwi kuwa limehitimu kikamilifu. Tafadhali amueni mbinu inayotumia huduma ya hiari inayoungwa mkono kabla ya kufunga hili."

**Rasimu ya #1059:** "Imethibitishwa katika mazingira ya sasa ya scikit-learn. Kwa kutumia #1070 pamoja na marekebisho tofauti ya mpangilio wa tathmini katika #1069, suluhisho zote nne za uainishaji za Python zinafanya kazi. Huu ni ushahidi wa kiraka kilichounganishwa, si CI ya vichwa vya PR vilivyojitegemea. Tafadhali kagua mabadiliko ya wazi ya OneVsRestClassifier badala ya kuhifadhi mwito mkuu uliopitwa na wakati."

**Rasimu ya #1056:** "Imethibitishwa. Ukurasa mbadala uliopendekezwa katika #1057 upo, lakini sehemu yake iliyounganishwa inaelekeza kwenye ubadilishaji wa log badala ya mifano ya polinomia. Pendekezo la ndani sasa linaelekeza kwenye sehemu hai ya mifano ya polynomial-regression-examples. Tafadhali tumia marekebisho hayo mahususi na uruhusu tafsiri zinazozalishwa zisawazishwe tena kutoka Kiingereza."

**Rasimu ya #1055:** "Imethibitishwa. Kugawa data baada ya kusampuli upya kunaharibu usambazaji wa tathmini. #1069 huhamishia usampulishaji upya kwenye data ya mafunzo; daftari zote nne za suluhisho za Python zinafanya kazi pamoja nayo na #1070. Tafadhali tengeneza upya CSV ya awali iliyosafishwa isiyo na usawa badala ya kutumia tena kifaa kilichosawazishwa awali, na kagua vipimo vya data iliyotengwa kwa majaribio kabla ya kufunga hili."

## 4. Ukaguzi wa maombi ya kuvuta

Orodha ya awali ilitumia `gh pr list --state open --limit 200`. PR zote 25 zilizokuwepo zilikaguliwa kwa upeo, marekebisho ya kichwa, ukaguzi, CLA, migongano, hali ya kuunganisha, tafsiri zilizozalishwa na muda tangu sasisho/Ukaguzi uliwekwa tu baada ya kuthibitisha kuwa PR bado ilikuwa wazi kwenye kichwa kilichokaguliwa; kiungo kisicho sahihi cha polinomia kilipokea pendekezo halisi la ndani kwenye GitHub.

Safu ya CI hapa chini ina ukaguzi ambao GitHub iliripoti katika picha iliyorekodiwa. Ukaguzi wa CLA au CodeQL uliofaulu si utekelezaji wa daftari. Metadata ya awali ya kuunganisha iliripoti kuwa inaweza kuunganishwa lakini imezuiwa/kwa sababu ukaguzi ulihitajika; majibu ya orodha ya baadaye wakati mwingine yalirudisha `UNKNOWN`, jambo ambalo si ushahidi kwamba mgongano au sharti la ukaguzi liliondoka.

Umri na kutokuwa na shughuli ni tofauti ya siku za kalenda za UTC hadi 9 Desemba 2026, kwa kutumia nyakati za kuundwa/na kusasishwa zilizorekodiwa kabla ya ukaguzi huu kuchapishwa. Si vipimo vya saa zilizopita wala sababu ya kufunga kiotomatiki marekebisho mengine halali.

<!-- PR_TABLE -->

| # | Kichwa | Umri / siku bila shughuli | Picha ya CI | Hatari | Uamuzi / ukaguzi halisi |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Rekebisha np.float iliyoondolewa na hitilafu ya ujongezaji katika 1-QLearning | 8 / 8 | leseni/cla: SUCCESS | Mabadiliko ya somo yanayoathiri utendaji | Mgombea kamili alifaulu; ukaguzi wa binadamu; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Hamisha somo la 2-Gym kutoka Gym ya zamani hadi Gymnasium | 8 / 8 | leseni/cla: SUCCESS | Uhamishaji wa utendaji; ujifunzaji usio bainifu | Mgombea kamili alifaulu; unganisha #1082; ukaguzi wa binadamu; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Rekebisha upakiaji wa data ya kila saa kwenye pandas 3 | 8 / 8 | leseni/cla: SUCCESS | Ufunikaji wa ulinganifu wa sehemu | Pendekeza kufunga; limezidiwa na lililounganishwa #1101; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Rejesha korpasi ya mashairi inayoweza kupakuliwa kwa zoezi la hisia la NLP | 13 / 13 | leseni/cla: SUCCESS | Mabadiliko madogo ya nyaraka za rasilimali ya data | Endpoint/hisia za ndani zimekaguliwa; uamuzi wa msimamizi; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Sasisho la msimbo kwenye README ya Clustering | 19 / 19 | leseni/cla: SUCCESS | Upeo wa mtiririko wa kazi mchanganyiko; daftari batili | Mabadiliko yameombwa; gawanya/ondoa mabadiliko yaliyopitwa na wakati; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Hamisha mifano ya Gym hadi Gymnasium | 31 / 18 | leseni/cla: QUEUED | Uhamishaji wa utendaji unaorudiwa | Unganisha na #1087; kichwa tofauti hakikutekelezwa; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | kazi ya kawaida(i18n): sawazisha tafsiri na mabadiliko ya hivi punde ya chanzo | 33 / 32 | Changanua (vitendo): SUCCESS; Changanua (javascript-typescript): SUCCESS; Changanua (python): SUCCESS; leseni/cla: QUEUED; CodeQL: SUCCESS | Tafsiri zilizozalishwa; nje ya upeo wa kuhariri | Ukaguzi wa msimamizi wa tafsiri; usiunganishe kiotomatiki; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Rekebisha malengo ya utabiri wa ARIMA na mihimili ya michoro | 33 / 0 | Changanua (vitendo): SUCCESS; Changanua (javascript-typescript): SUCCESS; Changanua (python): SUCCESS; CodeQL: SUCCESS; leseni/cla: SUCCESS | Usahihi wa utabiri | Horizon iliyopendekezwa/uthibitishaji wa michoro; ukaguzi wa binadamu; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Badilisha API ya tafsiri ya TextBlob iliyoondolewa | 33 / 0 | Changanua (vitendo): SUCCESS; Changanua (javascript-typescript): SUCCESS; Changanua (python): SUCCESS; CodeQL: SUCCESS; leseni/cla: SUCCESS | Huduma mpya/utegemezi; kikomo cha maombi wakati wa utekelezaji | Mabadiliko yaliyopendekezwa; uamuzi wa faragha kuhusu utegemezi unasubiri; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Badilisha LogisticRegression iliyopitwa na wakati multi_class kigezo | 33 / 0 | Changanua (vitendo): SUCCESS; Changanua (javascript-typescript): SUCCESS; Changanua (python): SUCCESS; CodeQL: SUCCESS; leseni/cla: SUCCESS | API iliyoondolewa; hifadhi maana ya OvR | Utekelezaji wa pamoja wa Python ulifaulu; ukaguzi wa binadamu; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Tumia SMOTE baada tu ya kugawa data ya mafunzo na majaribio | 33 / 0 | Changanua (vitendo): SUCCESS; Changanua (javascript-typescript): SUCCESS; Changanua (python): SUCCESS; CodeQL: SUCCESS; leseni/cla: SUCCESS | Uvujaji wa tathmini / vipimo | Utekelezaji wa pamoja wa Python ulifaulu; ukaguzi wa binadamu/wa R; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Rekebisha jedwali la matokeo ya somo la ARIMA na michoro | 33 / 33 | leseni/cla: SUCCESS | Lengo la nne si sahihi | Mabadiliko yameombwa; pendelea #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Rekebisha mfano wa translate wa TextBlob katika 3-Translation-Sentiment | 35 / 33 | leseni/cla: SUCCESS | Zoezi bado halitekelezeki | Unganisha mbinu inayoungwa mkono na #1071; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Rekebisha: multi_class hitilafu ya kigezo kilichopitwa na wakati | 38 / 32 | leseni/cla: SUCCESS | Mwito mkuu uliopitwa na wakati umehifadhiwa | Mabadiliko yameombwa; pendelea #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Rekebisha kiungo kilichovunjika cha mifano ya urejeshaji wa polinomia (#1056) | 41 / 33 | leseni/cla: SUCCESS | Sehemu ndogo inayolengwa si sahihi | Mabadiliko yameombwa; badilisho la ndani limechapishwa; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | leseni/cla: QUEUED | Mradi mkuu usiohusiana ambao haujaunganishwa | Pendekeza kufunga au kuwasilisha pendekezo tofauti lenye upeo maalum; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Rekebisha daftari tupu kwa kurejesha muundo halali wa JSON (#1010) | 62 / 33 | leseni/cla: QUEUED | Suluhisho lililokamilika linachukua nafasi ya zoezi la mwanafunzi | Pendekeza kufunga; limezidiwa na #1096; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Rekebisha njia za picha na viungo vilivyovunjika katika daftari za suluhisho za R | 63 / 33 | leseni/cla: SUCCESS | Viungo vya nyaraka katika vyanzo vya R | Pendekeza kuunganisha upya; uwasilishaji wa R haukupatikana; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Elekeza kiungo cha STAT 501 cha Mifano ya Urejeshaji wa Polinomia kwenye ukurasa wa sasa | 72 / 33 | leseni/cla: SUCCESS | Tafsiri zilizozalishwa; sehemu ndogo si sahihi | Mabadiliko yameombwa; unganisha marekebisho ya Kiingereza; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Badilisha kiungo cha Microsoft Responsible AI kilichoondolewa | 72 / 26 | leseni/cla: SUCCESS | Mabadiliko madogo ya kiungo cha rasilimali | Muunganisho otomatiki wenye masharti umekataliwa; uamuzi wa msimamizi; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | rekebisha pandas iliyopitwa na wakati as_matrix matumizi | 88 / 33 | leseni/cla: SUCCESS | Sehemu/mabadiliko ya helper yaliyorudiwa | Pendekeza kufunga; limezidiwa na #1101; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Ongeza mwongozo wa kuanza haraka wa GitHub Codespaces na ramani ya nyimbo za mtaala kwenye README | 88 / 33 | leseni/cla: IMEFANIKIWA | Ongezeko kubwa la usanidi/wa ramani ya maendeleo | Mgawanyo uliopendekezwa/ufafanuzi wa mahitaji; ukaguzi wa mmiliki; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | rekebisha(hati): sasisha uumbizaji wa maandishi katika daftari la 2-Regression tools | 90 / 33 | leseni/cla: IMEPANGWA | Mfano wa kufanya kazi unachukua nafasi ya kianzio | Pendekeza kufungwa; limepitwa na wakati na #1096; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Badilisha as_matrix() na to_numpy() kwa safu | 121 / 33 | leseni/cla: IMEFANIKIWA | Mabadiliko rudufu ya kitendakazi saidizi cha pamoja | Pendekeza kufungwa; limepitwa na wakati na #1101; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Badilisha as_matrix() na to_numpy() kwa uoanifu | 121 / 33 | leseni/cla: IMEFANIKIWA | Kitendakazi kimoja tu cha ndani cha kusaidia | Pendekeza kufungwa; limepitwa na wakati na #1101; [MAONI](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Vitendo vya kuunganisha

Jaribio pekee la kuunganisha lililindwa kwa `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, baada ya kuangalia upeo wake finyu na maeneo mbadala. GitHub ililikataa kwa sababu uunganishaji otomatiki haujawezeshwa kwa hifadhi hii. Hakukuwa na uunganishaji wa papo hapo, API mbadala ya kuunganisha, force push, wala kukwepa ulinzi uliofuata.

Hakuna uhamishaji wa toleo kuu, mabadiliko ya mtiririko wa kazi, PR ya tafsiri iliyozalishwa, au mabadiliko makubwa ya uundaji modeli yaliyounganishwa kiotomatiki na kipindi hiki. Baadaye GitHub iliripoti kuunganishwa kwa PR za marekebisho zilizofunguliwa hivi karibuni; hali zake za sasa zimeorodheshwa hapa chini bila kuhusisha vitendo hivyo vya nje vya kuunganisha na ukaguzi huu.

## 5. Matokeo ya usalama na mipaka

Rekodi nyeti za skana na utafiti wa uhusikaji vilihifadhiwa katika faili za kipindi cha faragha. Hakuna maelezo ya udhaifu yaliyowasilishwa katika masuala ya umma. Rasimu ya faragha ya uchujaji wa awali inayohusu MSRC ni **sio** ushauri uliowasilishwa, na haidai kuwa matokeo ya skana yamethibitishwa kuwa udhaifu unaoweza kutumiwa vibaya.

Hali ya msingi ilikuwa na **arifa 26 za Dependabot zilizo wazi** (3 muhimu, 8 za juu, 13 za wastani, 2 za chini), **arifa 60 za uchanganuzi wa msimbo zilizo wazi** (43 za juu, 17 za wastani), na hakuna rekodi za arifa za uchanganuzi wa siri zilizorejeshwa katika jibu la API lililonaswa. Idadi kutoka kwa skana tofauti huingiliana na haipaswi kujumlishwa ili kupata idadi ya udhaifu tofauti unaoweza kutumiwa vibaya. Jibu tupu la uchanganuzi wa siri halithibitishi kuwa hakuna siri katika historia.

| Ukali | Eneo | Matokeo / hali ya ushahidi | Marekebisho au hatua inayofuata | PR |
|---|---|---|---|---|
| MUHIMU SANA / JUU / WASTANI / CHINI, iliyokadiriwa na skana | Arifa za utegemezi | Arifa 26 za msingi; athari katika hifadhi nzima na kufungwa kwao hakujathibitishwa | Changanua tena grafu zilizounganishwa; chunguza kwa faragha arifa zilizosalia zinazohusu manifesti mahususi | #1102 inachukua nafasi ya grafu ya jaribio, si kila utegemezi wa hifadhi |
| JUU / WASTANI, iliyokadiriwa na skana | Uchanganuzi wa msimbo | Arifa 60 za msingi; 57 zinahusu maudhui ya R HTML yaliyotengenezwa/maudhui ya vendor | Tengeneza upya kwa toolchain ya R inayotumika na uchanganue tena; tathmini kwa faragha rekodi zilizosalia za msimbo wa kwanza | Hakuna kufutilia mbali kwa jumla wala kiraka cha mkono cha maktaba iliyominishwa |
| Matokeo ya ukaguzi wa utegemezi, si dai la unyonyaji | Grafu ya npm ya jaribio | Ukaguzi wa awali: matokeo 41; grafu mpya iliyofungwa: hakuna lililoripotiwa | Usakinishaji safi, build, lint, majaribio lengwa na ukaguzi kamili wa kivinjari vilifaulu | #1102 |
| Uimarishaji wa kiwango cha CHINI | Wigo wa tokeni za mtiririko wa kazi uliopo | Funga/Build ya SLSA haikuwa na wigo wa chini kabisa uliobainishwa wazi | Kazi ya issue-lock imewekewa ruhusa ya kuandika issues tu; ruhusa chaguomsingi za build zimewekwa kuwa za kusoma tu; wigo uliopo wa uthibitisho wa asili umehifadhiwa | #1103 |
| Usahihi wa kiwango cha CHINI / uadilifu | Matokeo ya mtiririko wa kazi wa uthibitisho wa asili | Hatua ya hash ilitoa ufunguo tofauti na ule uliotumiwa na mtumiaji wa matokeo ya kazi | Unganisha `digests` ufunguo uliotolewa na uthibitishe hash halisi za faili | #1103; bado kuna haja ya kufanya uamuzi kuhusu vipengee halisi vya toleo |
| Uimarishaji, hakuna unyonyaji wa mbali uliothibitishwa | Mafunzo ya Flask ya ndani | Ingizo/usanidi/tabia ya debug ilikuwa dhaifu; ulishuhudiwa tu upakiaji wa modeli za ndani zinazoaminika | Zenye majina na zenye mipaka/vipengele vilivyokaguliwa kwa masafa, hitilafu zilizo wazi, njia bainifu ya modeli na uanzishaji usio wa debug | #1100 |
| Uhusikaji ambao haujathibitishwa | Utegemezi wa hiari wa uthibitishaji pekee | Masafa yasiyo na kikomo ya ushauri wa zamani yalizalisha alama ya ziada; haikuthibitishwa kuwa matoleo ya baadaye yana nia hasidi | Nyongeza iliondolewa bila kuficha ushauri; ukaguzi wa mazingira yaliyorejeshwa unaripoti sifuri; ufuatiliaji wa faragha umehifadhiwa | Hakuna utegemezi mpya kutoka kwa jaribio hilo ulioongezwa na ukaguzi huu |
| Haijathibitishwa | Zana za PDF za mzizi | Ukaguzi wa npm wa mzizi ulishindwa kwa "must provide string spec" kupitia majaribio ya sajili yaliyosanidiwa na ya moja kwa moja | Rekebisha/zalisha upya ukaguzi wa/grafu ya zana kando; si matokeo safi | Ufuatiliaji wa msimamizi |

Mitiririko yote mitano ya sasa ya kazi iliyokaguliwa tayari ilitumia marejeleo ya action yaliyofungwa kwa commit-SHA. Hakuna `pull_request_target` matumizi au uingizaji wa moja kwa moja wa usemi wa tukio lisiloaminika kwenye amri za shell uliothibitishwa na ukaguzi finyu wa msimbo wa chanzo. Huu si uhakikisho wa kina kuhusu mabadiliko ya baadaye ya mtiririko wa kazi au vipengele vya ndani vya action za wahusika wengine.

Ripoti za mwisho za mazingira yaliyotengwa `pip-audit` zinaonyesha udhaifu sifuri unaojulikana **baada ya kuondoa utegemezi wa hiari wa uthibitishaji pekee**. Hii haithibitishi kuwa utekelezaji wa awali ulikuwa salama, haithibitishi asili ya vizalia, haikagui usakinishaji wote unaowezekana wa wanafunzi, wala haichukui nafasi ya uchujaji wa arifa za GitHub. Tengeneza upya mazingira ya uthibitishaji yanayotupwa kabla ya kazi nyingine ya utegemezi usioaminika.

### Muundo wa muhtasari wa ukaguzi wa usalama

Uchunguzi wa uimarishaji uliothibitishwa hapa chini una ukali wa chini; si udhaifu mpya ulioonyeshwa kuwa unaweza kutumiwa vibaya. Rekodi za skana pekee zimewekwa kando na uchunguzi huu wa kiwango cha msimbo wa chanzo.

| # | Ukali | Faili | Mistari | Udhaifu | Uhakika |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ CHINI | `.github/workflows/lock.yml` | 10-11, wigo uliosahihishwa | Hakukuwa na wigo wa chini kabisa wa tokeni uliobainishwa wazi; umesahihishwa | 10/10 kwa uchunguzi wa usanidi |

Msimamizi alichagua "Fix all issues" wakati wa ukaguzi. Marekebisho yenye wigo maalum yaliyo hapo juu yalitekelezwa; uhusikaji wa skana ambao haujatatuliwa, utengenezaji upya wa R, na uthibitishaji wa mazingira vimeachwa wazi wazi badala ya kuwasilishwa kama udhaifu uliorekebishwa.

## 6. PR za marekebisho zilizofunguliwa

Kila marekebisho hutumia tawi tofauti la/mandhari na huhifadhi kiolezo kamili cha PR za tafsiri cha hifadhi pamoja na muktadha wa N/A. Chanzo cha jaribio la Kiingereza chini ya `quiz-app/src/assets/translations/en.json` si tafsiri ya mzizi iliyotengenezwa. Faili za chanzo za jaribio zisizo za Kiingereza hazikuhaririwa.

Hali zilizo hapa chini ni picha za hali ya sasa, si ahadi kuhusu hali ya baadaye. Ushahidi kamili na mipaka iliyobaki viko katika maelezo ya kila PR; ripoti inapaswa kusasishwa badala ya kudhani kimyakimya kuwa kila mabadiliko ya baadaye ya hifadhi ni sehemu ya ukaguzi huu.

<!-- FIX_PR_TABLE -->

| PR | Mandhari | Hali ya sasa | Uthibitishaji |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Rejesha daftari nne tupu za kianzio zilizo halali | IMEUNGANISHWA | Ukaguzi mfupi wa nbformat/viungo/na nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Unganisha jozi 26 za jaribio za README ya Kiingereza | IMEUNGANISHWA | vichwa 52 vya sasa/Vitambulisho; orodha ya ruhusa ya maudhui pekee iliyo sahihi |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Uoanifu wa pandas wa clustering/na seaborn | IMEUNGANISHWA | Suluhisho mbili kamili pamoja na grafu/na kanuni zisizobadilika za cluster |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Rekebisha viungo vya zamani vya jaribio katika vyanzo vya R vya Kiingereza | IMEUNGANISHWA | faili 14 / ubadilishaji 22; vichwa 11 vya endpoint vilivyopo |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Ingizo za utabiri wa Flask na usanidi wa ndani | IMEUNGANISHWA | Majaribio 10 ya regression kwa modeli halisi |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Kitendakazi saidizi cha mfululizo wa muda/uoanifu wa kipakiaji | IMEUNGANISHWA | Vitendakazi saidizi vitano, majaribio matatu lengwa, suluhisho tatu kamili |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Quiz Vue/runtime/uolinganishi wa build | IMEUNGANISHWA | Usakinishaji safi, ukaguzi, majaribio/lint/build na ukaguzi kamili wa DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Wigo wa mtiririko wa kazi na matokeo ya uthibitisho wa asili | IMEUNGANISHWA | Mfuatano halisi wa hash wa Bash na kanuni zisizobadilika za YAML/na pin |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Usahihi wa jaribio la Kiingereza la utangulizi | IMEUNGANISHWA | Mifuatano minne pekee; uadilifu wa jaribio/lint/build |

Ukaguzi muhimu wa matokeo:

- Daftari nne za kianzio zenye baiti sifuri zikawa daftari tupu halali za format-4. Yote manne yalifaulu ukaguzi mfupi wa nbformat na nbconvert; hakuna suluhisho zilizokamilishwa wala seti za data za nje zilizonakiliwa kwenye mazoezi.
- Endpoint zote 52 za jaribio za README ya Kiingereza zilizotathminiwa zilirudisha HTTP 200 **na H1 ya jaribio iliyotarajiwa**, si ukurasa mbadala wa SPA tu. Ufuatiliaji wa chanzo cha R ulirekebisha ubadilishaji 22 katika faili 14 na kukagua vichwa vyote 11 tofauti vya endpoint; haukudai kuwa R iliendeshwa.
- Suluhisho zote mbili za clustering ziliendeshwa baada ya kurekebisha uhusiano wa nambari, seaborn ya kisasa, na aina za seli. Thamani kumi zisizoongezeka za elbow na ugawaji kamili wa makundi matatu vilikaguliwa.
- Vitendakazi saidizi vyote vitano vya vipakiaji vya mfululizo wa muda/vilihifadhi thamani sahihi za kila saa na kanuni zisizobadilika za tensor, ikijumuisha upeo mwingi. Suluhisho tatu kamili zilifaulu; majina ya vipengele yaliyopo/na/mipaka ya vichujio vya maonyo ya covariance imerekodiwa katika #1101.
- Ukaguzi wa mwisho wa DOM ya jaribio la uzalishaji ulikamilisha majaribio yote 52 ya Kiingereza, mibofyo 156 ya majibu sahihi, ukaguzi 52 wa mrejesho wa majibu yasiyo sahihi, jaribio moja katika kila mojawapo ya lugha saba, uwekaji upya wa njia, uanzishaji wa moja kwa moja wa lugha ya Kifaransa, kurejesha lugha kwa kutumia ufunguo uliorithiwa na uonyeshaji wa njia isiyojulikana. Uwekaji chini ya saraka ndogo pia ulionyesha maudhui ya Kifaransa kwa njia sahihi ya/rasilimali.
- Marekebisho ya baadaye ya mifuatano minne ya usahihi wa jaribio yalifaulu majaribio ya uadilifu, lint na build. Ukaguzi wa awali wa kivinjari wa majaribio 52 haupaswi kuwasilishwa kimakosa kana kwamba ulifanyika baada ya marekebisho hayo ya baadaye ya maneno.

## 7. Maamuzi na ufuatiliaji wa msimamizi-mtunza binadamu

Ukaguzi huu haukufunga masuala kimyakimya, kufuta matawi ya wachangiaji wengine, kubadilisha uandishi/au leseni, wala kuhariri mwenyewe tafsiri zilizotengenezwa. Vipengee vilivyosalia ni mipaka halisi ya uthibitishaji/na umiliki, si madai kwamba sharti la awali lisilokuwepo lazima liwe kasoro ya msimbo.

Uthibitishaji unaofuata unapaswa kutumia marekebisho yaliyopitiwa katika toleo moja baada ya kuunganishwa. Usihesabu jumla mpya iliyofaulu kila kitu kwa kuongeza matokeo ya matawi, mazingira, seti za data na sera za utekelezaji tofauti.

| Uamuzi / kazi | Matokeo yanayohitajika |
|---|---|
| Uundaji wa modeli za uainishaji | Kagua #1069/#1070 kwa pamoja, tengeneza upya CSV ya chanzo isiyosawazishwa, endesha Python na R upya, na tathmini vipimo vya data zilizotengwa |
| Semantiki za ARIMA | Kagua #1072 baada ya #1101; jaribu upeo 1/na 3 pamoja na grafu; funga tu baada ya makubaliano mbadala usio sahihi wa lengo la ziada |
| Uhamishaji wa Reinforcement | Unganisha pamoja #1087/#1082, kagua uwasilishaji wa kompyuta ya mezani, andika utendaji wa ujifunzaji usio bainifu; zingatia #1088 kando |
| Zoezi la tafsiri | Chagua huduma ya hiari inayotumika/ya utegemezi baada ya ukaguzi wa utegemezi wa faragha na ushughulikiaji wa kikomo cha maombi; unganisha pamoja #1071/#1062 |
| Toolchain ya R | Toa R 4.x, vifurushi vya CRAN na kernel ya R Jupyter; endesha daftari tisa za R na uwasilishe vyanzo vyote tisa vya Rmd |
| R HTML iliyotengenezwa | Tengeneza upya na uchanganue tena; hifadhi faragha ushahidi wa uhusikaji wa skana |
| Seti za data za hoteli | Pata data kwa kufuata masharti yake, tengeneza faili zilizochujwa zinazohitajika, kisha endesha hatua zote za ukaguzi wa hoteli |
| Viungo vya rasilimali za ndani/vilivyokosekana | Kagua #1048, tumia #marekebisho ya ndani ya 1057, na chagua rasilimali za nje zilizosalia zilizoorodheshwa kwenye kiambatisho |
| Muundo wa tathmini | Amua kama utatuzi wa hitilafu unatathminiwa; linganisha masomo 25 yenye nambari pamoja na machapisho ya nyongeza na uwasilishaji wa tathmini 26; sawazisha kimakusudi chanzo cha jaribio kilichotafsiriwa |
| Toleo/zana za PDF | Badilisha vipengee vya kishikilia nafasi vya SLSA kwa vizalia halisi au ondoa kiolezo kisichotumika; zalisha upya/ukaguzi wa build ya PDF ya mzizi kabla ya kudai kuwa inatumika |
| Sera ya kuunganisha | Dumisha katazo la sasa, au washa wazi uunganishaji otomatiki kupitia sera ya kawaida ya hifadhi; usiukwepe kamwe |
| Ukamilifu wa maudhui | Kamilisha chati huru/maandishi/mwandishi/ukaguzi wa upatikanaji wa Python-R; uchanganuzi wa alama za muundo na utekelezaji havithibitishi kila maelezo |

### CI inayopendekezwa, haijatekelezwa wala kuunganishwa

Pendekeza PR tofauti/ya mtiririko wa kazi wa uthibitishaji wa kila wiki kwenye `pull_request` na ratiba ya kila wiki, yenye ruhusa chaguomsingi za kusoma tu, action zilizowekwa kwa SHA, ulinganifu wenye kikomo/muda uliowekwa wa mwisho na ushahidi wa hitilafu uliopakiwa. Inapaswa kuendesha usakinishaji safi wa jaribio/majaribio/lint/build na ukaguzi wa vizalia vilivyotengenezwa, ukaguzi wa viungo, suluhisho kamili za Python kupitia nbconvert, na daftari za R/pamoja na Rmd katika kazi iliyosanidiwa ya R 4.x.

Weka vihishikilia nafasi vya daftari za kianzio kando na suluhisho zilizokamilika. Bainisha wazi mahitaji ya seti za data za nje na utumie data za majaribio zilizohifadhiwa kwenye kashe kwa ruhusa au kazi maalum zenye ufikiaji wa data; usiwahi kutengeneza matokeo yanayoonekana kufaulu kwa kuruka seli za msimbo zilizoshindwa, kuficha maonyo kote, au kutumia kimyakimya seti tofauti ya data. Weka kitambulisho cha kuingia na seti za data zenye masharti ya ufikiaji mbali na utekelezaji wa PR za fork. Mtiririko huu mkuu wa kazi ni pendekezo tu; #1103 huhariri mitiririko miwili iliyopo ya kazi, si kizuizi hiki kipya kinachopendekezwa.

## Kiambatisho cha ushahidi na utegemezi

Ushahidi unaoweza kusomwa na mashine umehifadhiwa katika faili za kipindi cha faragha: orodha ya msingi, matokeo ya daftari zote 51/muda/kumbukumbu, matokeo ya viungo yaliyotolewa, matokeo ya mwisho ya kivinjari, majaribio ya PR zinazowezekana, ukaguzi wa hash za mtiririko wa kazi, matoleo ya utegemezi/matokeo yaliyopitwa na wakati na vitambulisho vya ukaguzi vilivyowasilishwa. JSON ghafi za arifa za usalama, madokezo ya ushauri wa faragha na data ya kundi iliyopakuliwa **hazija** wekwa pamoja na ripoti hii.

Sehemu zilizotengenezwa hapa chini zinaonyesha ushahidi usio nyeti wa utekelezaji/wa utegemezi/na viungo pekee. Ukaguzi uliozuiwa au uliofeli umeachwa kimakusudi badala ya kubadilishwa na muhtasari unaoonekana kufaulu.

<!-- GENERATED_EVIDENCE -->

### A. Orodha ya utegemezi na maamuzi ya matoleo

Ingizo za Python zilizo hapa chini zimehusishwa na usambazaji wake pale inapofaa. Moduli za maktaba ya kawaida na zile za ndani ya hifadhi zimetenganishwa; orodha ya kileksika ya ingizo haiwezi kugundua kila utegemezi unaoweza kupakiwa kwa njia inayobadilika. Matoleo yaliyosakinishwa yanaelezea mazingira ya ukaguzi yaliyotengwa, si faili ya kufunga matoleo ya jumla iliyowekwa kwenye hifadhi.

Orodha inayoweza kusomwa na mashine ya [utege](../../REVIEW_DEPENDENCIES.json) gemezi inajumuisha ulinganishaji wa ingizo kwa kila chanzo,/ulinganishaji wa vifurushi vya R, kila ingizo katika faili zote mbili za npm lock (bila kitambulisho cha sajili/URL)za moja kwa moja, manifesti, mahitaji na mazingira ya uthibitishaji yaliyotengwa. Thamani za SHA-256 za lockfile huunganisha orodha hiyo na faili zilizokaguliwa.

| Mzizi ulioingizwa | Usambazaji / toleo lililosakinishwa | Faili za chanzo |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Maktaba ya kawaida ya Python | 1 |
| `collections` | Maktaba ya kawaida ya Python | 5 |
| `common` | Moduli ya ndani ya hazina | 4 |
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
| `rlboard` | Moduli ya ndani ya hazina | 2 |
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

Faili pekee ya mahitaji ya Python iliyofuatiliwa iliyopatikana ndani ya upeo ni `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, bila matoleo mahususi yaliyobandikwa. Masomo mengine hutegemea maagizo ya/uingizaji badala ya faili kamili ya pamoja ya kufunga matoleo.

**Orodha ya moja kwa moja ya vifurushi vya R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Matoleo na/hali ya kutopitwa na wakati havikuthibitishwa kwa kuwa R haikupatikana; vifurushi tegemezi vilivyosakinishwa na vifurushi hivi vya jumla havijawekewa matoleo mahususi kivyake hapa.

| Manifest ya npm | Utegemezi wa moja kwa moja | Masafa yaliyotangazwa |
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

Faili za kufunga matoleo za mzizi na za maswali zote ziliorodheshwa. Manifest ya PDF ya mzizi inatangaza docsify-to-pdf 0.0.5; sajili pia iliripoti kuwa 0.0.5 ndilo toleo jipya zaidi, jambo ambalo halithibitishi kuwa grafu yake ya vitegemezi tegemezi au utekelezaji wa PDF ni salama. Hitilafu yake ya ukaguzi bado haijatatuliwa.

| Utegemezi wa maswali ulioripotiwa na npm outdated | Ya sasa | Linalotakiwa | Toleo jipya zaidi kwenye sajili |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Compiler 3.6 RC na Vue I18n 12 alpha hazikupitishwa. Router 5 na ESLint 10 ni chaguo za ziada za matoleo makuu, hazikupandishwa kimyakimya wala kuwasilishwa kana kwamba zilijaribiwa katika uthibitishaji wa Router 4 / ESLint 9. Masafa yote yaliyotangazwa yalitimia. Kifurushi pekee cha Python kilichosakinishwa kilichoripotiwa kuwa kimepitwa na wakati kilikuwa mpmath 1.3.0 ikilinganishwa na 1.4.1; SymPy iliyosakinishwa inahitaji `mpmath>=1.1.0,<1.4`, kwa hiyo kusasisha bila kuchunguza kungevunja sharti hilo.

**Vilivyopitwa na wakati/miingiliano iliyoondolewa ilitolewa tena:** sklearn `multi_class`; masaa ya pandas `H` na `as_matrix`; NumPy `np.float`; aina mchanganyiko `corr`; seaborn `FacetGrid(size=...)` na za nafasi `lineplot`; TextBlob `translate`; mkataba wa zamani wa kuweka upya wa Gym/na/mikataba ya uwasilishaji. Hakuna `mean_squared_error(squared=...)` simu iliyokuwepo katika vyanzo vya mfululizo wa muda vya Kiingereza vilivyokaguliwa, kwa hiyo hakuna mbadala wa kubahatisha uliowekwa.

**Kivinjari/vitegemezi vya CDN:** Docsify 4.13.1 ilionekana wakati wa utekelezaji. HTML ya vyakula inarejelea ONNX Runtime Web 1.9.0. Programu halisi ya kivinjari ilipakia runtime hiyo ya/muundo, ilikataa uteuzi tupu, na ikarejesha japanese kwa mchuzi wa soya, sawa na hitimisho la ONNX asilia. Majaribio haya ya haraka hayathibitishi michanganyiko yote, usahihi, uadilifu wa CDN au usaidizi wa matoleo yajayo ya kivinjari.

### B. Rekodi ya utekelezaji wa daftari asilia

Haya ni matokeo ya msingi ya awali, si jumla zilizosasishwa baada ya marekebisho huru. Muda ni vipimo vya mchakato kwa kila daftari, si jumla ya muda wa ukutani.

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

Vyanzo tisa vya Rmd pia viliorodheshwa lakini havikutolewa. Makosa ghafi, maonyo na nakala zilizotekelezwa zimesalia kuwa za faragha. Baadhi ya daftari asilia huficha maonyo ndani, kwa hiyo ukusanyaji wa maonyo haujakamilika. Arifa za mzunguko wa matukio za Jupyter kwenye Windows/na maonyo yasiyoathiri utekelezaji wa miundo hazikuainishwa upya kana kwamba ni marekebisho yaliyofaulu ya vipengele vilivyopitwa na wakati.

### C. Viungo vya nje vinavyorejesha 404/410 katika hali ya msingi

Msimbo wa hali ya HTTP ni picha ya wakati fulani, si uthibitisho wa kufutwa kabisa. URL zimeonyeshwa kama msimbo ili kiambatisho hiki cha ushahidi kisioneshe maeneo yanayojulikana kuwa mabovu kana kwamba ni viungo vinavyopendekezwa vya kujifunzia. Viungo kumi na moja vya maswali ya R vilivyostaafishwa vilibadilishwa katika #1099; viungo vingine vya msingi bado vinahitaji kuratibiwa upya na/kuthibitishwa tena.

| Hali | Kiungo asilia |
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

Marejeleo manne ya ndani yaliyokosekana yalikuwa njia mbili za picha za daftari la R za regression (`../images/slope.png`, `../images/calculation.png`) na kukosekana kwa `https://` kwenye URL ya janitor katika daftari la R na Rmd. ##1048 inashughulikia haya na njia nyingine zinazohusiana za masomo yaliyotangulia; haijachukuliwa kuwa tayari imeunganishwa.

### D. Makundi ya amri yanayoweza kurudiwa na mipaka yake

Hati za kipindi zilizohifadhiwa zinaandika hoja halisi na maandalizi ya nakala zinazoweza kutupwa. Zifuatazo ni makundi ya amri, si dai kwamba kila matumizi ya hiari yalifaulu.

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

Ujenzi uliorekodiwa kwa kutumia `/ml-test/` wa base-path na njia ya kivinjari pia zilifaulu. Mfumo wa zamani uliogandishwa wa proxy wa PR-1089 si jaribio la jumla la Vite, na haukuwasilishwa kuwa umefaulu kwenye programu mpya.

Uainishaji wa wagombea/utekelezaji wa reinforcement ulitumia nakala zinazoweza kutupwa. Amri za usakinishaji ziliachwa ili kuepuka kubadilisha mazingira ya uthibitishaji yanayotumiwa kwa pamoja; seli mchanganyiko za usakinishaji/na uingizaji ziliacha uingizaji wake. Mizunguko ya mafunzo haikufupishwa. Hitilafu ya awali ya Gym baada ya kuruka uingizaji na kuisha kwa muda kwa Q-learning kutokana na bajeti fupi vilikuwa matatizo ya bajeti ya harness; matokeo ya mwisho ya uendeshaji kamili yameandikwa kivyake, hayajafutwa./matatizo ya bajeti; matokeo ya mwisho ya uendeshaji kamili yameandikwa kivyake, hayajafutwa.

Suluhisho la sentiment lilifaulu baadaye katika seli zote sita baada ya kuandaa kitabu cha Project Gutenberg cha kikoa cha umma nambari 1342 na kusakinisha rasilimali ya NLTK `punkt_tab` rasilimali hiyo. Kifaa hicho cha majaribio cha ndani hakikujumuishwa kwenye commit na ni tofauti na ombi la huduma ya tafsiri ya nje lililofaulu, ambalo lilizuiwa na kikomo cha idadi ya maombi.

Ukaguzi wa npm katika mzizi wa mradi haukufaulu; uwasilishaji wa R/uendeshaji wa kernel, ujenzi wa kontena, suluhisho kamili za ukaguzi wa hoteli, na urudiaji mmoja wa maudhui yote baada ya marekebisho bado havijakamilika. Mapengo hayo yanazuia kutoa kauli ya jumla kwamba kila kitu kimefaulu au kwamba masuala yote ya usalama yametatuliwa.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->