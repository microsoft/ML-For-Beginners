# Pagsusuri sa kalusugan ng repositoryo

Petsa ng pagsusuri: **9 Disyembre 2026**. Orihinal na baseline: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Gumamit ang mga sumunod na pag-aayos at pagpapatunay ng mga kandidato ng mga sangay na tinukoy nang paisa-isa sa ibaba; hindi ito **isang** iisang malinis na sertipikasyon pagkatapos ng pag-aayos para sa bawat tutorial.

Sinunod sa pagsusuri ang `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, at `TROUBLESHOOTING.md`. Hindi isinama ng sparse checkout ang mga nabuong `translations/` at `translated_images/`. Mga English source lang ang inayos; kailangang muling i-sync ang mga nabuong salin ng kurikulum sa pamamagitan ng Co-op Translator. Pinanatili ang mga kasalukuyang may-akda, pasasalamat, lisensya, at mga placeholder ng pagsasanay para sa mga mag-aaral.

## 1. Buod ng ehekutibo

**Pangkalahatang kalusugan: 5/10, pansamantala.** Paghuhusga ito ng mga tagapangasiwa, hindi estadistikal na marka ng kalidad. Bawat isa sa pagpapatakbo, katumpakang teknikal, mga link, pagpapatunay sa seguridad, at awtomasyon sa pagpapanatili ay nakatanggap ng 1/2: napatunayan ang mahahalagang pagpapabuti, ngunit wala sa mga aspetong iyon ang lubusang nalutas. Hindi dapat ituring ang marka bilang pag-apruba sa paglabas.

Naglalaman ang paunang talaan ng pagpapatakbo ng **51 notebook: 20 ang pumasa, 22 ang bumagsak, at 9 ang naharang dahil walang R**. Sa 42 Python notebook, 20 ang unang nakumpleto; kabilang sa mga hilaw na bilang na ito ang mga walang lamang pagsasanay. Sa mga kasunod na piling muling pagpapatakbo, napatunayan ang mga inayos na solusyon, naibalik na panimulang istruktura, aktuwal na Flask prediction, ONNX inference, quiz application, at pag-navigate sa Docsify. Ang pumasa na walang-lamang panimulang notebook ay pagsusuri lang ng parser/sa pagpapatakbo, hindi pagkumpleto ng aralin nito.

Nagbukas ng siyam na nakapokus na PR para sa mga pag-aayos. Iniulat ng GitHub kalaunan na na-merge ang lahat ng siyam; naganap ang mga merge na ito sa labas ng mga merge command ng session na ito. Sinuri ang lahat ng 25 dati nang bukas na PR nang may proteksiyon sa head; na-update ang dalawang runtime review matapos makumpleto ang mahahabang pagpapatakbo ng mga ito. Nananatiling bukas ang pitong orihinal na isyu, kasama ang mga pasya at burador ng komento sa ibaba.

### Nangungunang 10 natitirang panganib at pasya

1. **Pagtagas ng datos sa pagsusuri:** ni-resample ang data ng classification bago hatiin ang/train at test sa orihinal na source. #Ang 1069 ang pangunahing pagwawasto; pumasa ito sa pinagsamang pagpapatunay sa Python kasama ng #1070, ngunit kailangan pa rin itong suriin ng tagapangasiwa.
2. **Hindi kumpleto ang kwalipikasyon sa iba’t ibang wika:** hindi naisagawa ang siyam na R notebook at siyam na Rmd source/at hindi na-render. Hindi mapatutunayan mula sa mga Python run ang pagiging tugma ng mga R package at HTML na ginawa ng R.
3. **Mga lumang reinforcement API:** #Gumagana ang solusyon ng 1087 sa Gymnasium, ngunit ang paglipat ay bahagi pa rin ng kasalukuyang functional PR na kailangang suriin. Sa isang stochastic na run, 190.17 ang karaniwang reward; hindi nito pinatunayan na nalutas ang CartPole-v1.
4. **Hindi pa nalulutas na backlog sa seguridad:** may 26 Dependabot alert at 60 code-scanning alert sa baseline. Hindi isinasara ng malinis na lokal na audit sa mga piling environment ang mga alertong iyon o pinatutunayan ang kaligtasan ng buong repositoryo.
5. **Nabuong R HTML:** Tungkol sa nabuong R HTML ang 57 code-scanning alert/na nilalaman ng vendor. Muling buuin gamit ang sinusuportahang R toolchain at muling i-scan; huwag mano-manong baguhin ang mga naka-bundle na/minified library.
6. **Mga panlabas na kinakailangan sa datos:** Kailangan ng mga solusyon sa pagsusuri ng hotel ang hiwalay na nakuhang Kaggle dataset at mga hinangong file. Walang iniwasang kinakailangan para sa pagpapatotoo, paglilisensya, o pag-download ng dataset.
7. **Semantika ng ARIMA:** oras-oras na/naayos ang pagiging tugma ng tensor, ngunit ang mga pagwawasto sa mga axis ng horizon sa README/sa #1072 ay nananatiling hiwalay na pasya sa pagsusuri. Huwag i-merge ang talahanayan ng dagdag na target sa #1065.
8. **Natitirang utang sa mga link:** 29 na natatanging panlabas na target ang unang nagbalik ng 404/410, at 32 ang hindi napatunayan. Pinalitan ang 11 retiradong R quiz endpoint, ngunit hindi muling pinatakbo ang kumpletong pagsusuri ng mga link sa iisang pinagsamang pinal na revision.
9. **Hindi kumpleto ang mga awtomatikong gate:** hindi kwalipikado ng kasalukuyang build workflow ang bawat Python/at R na solusyon, kinakailangan sa dataset, at link sa bawat PR. Naka-disable ang auto-merge ng repositoryo; hindi ito nilampasan.
10. **Gumagamit pa rin ng mga artifact mula sa template ang pinagmulan ng release:** naayos na ang koneksiyon sa output ng SLSA, ngunit gumagawa pa rin ng mga placeholder artifact ang workflow. Kailangang pumili ang tagapangasiwa ng mga totoong release subject o ihinto ang hindi ginagamit na template.

### Mga environment at saklaw

| Aspeto | Nasukat na resulta |
|---|---|
| Python | Nakahiwalay na environment ng Python 3.11.14; isinagawa ang source sa mga pansamantalang kopya |
| Pangunahing stack na sinubukan | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Iba pang runtime na sinubukan | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / container | `Rscript` hindi magagamit; hindi magagamit ang Linux engine ng Docker. Walang pahayag na binuo ang R 4.x o devcontainer |
| Integridad ng quiz | 52 English quiz ID, 156 tanong, eksaktong isang susi ng sagot sa bawat tanong |
| Talaan ng mga link | 1,409 na nakuhang paglitaw ng link; 570 natatanging panlabas na URL: 509 matagumpay, 29 HTTP 404/410, 32 na-block/hindi napatunayan; apat na talagang nawawalang panloob na target |
| Docsify | Na-render ang Bersiyon 4.13.1; may 19 link ang root sidebar; na-render ang pag-navigate sa aralin ng regression-tools na may 15 link sa sidebar at mga quiz ID 9/10 |
| Pagsusuri ng nilalaman | Nakapokus na teknikal na pagsusuri sa mga pagkabigo, API, pagkakasunod-sunod ng pagsusuri, semantika ng forecast, at mga quiz; hindi ito lubusang independiyenteng pagpapatunay sa bawat pahayag sa teksto, tsart, o pagbanggit sa may-akda |

Dependency/Kasama sa talaan ng import ang mga Python helper at cell ng notebook, manifest ng mga kinakailangan sa Python, dalawang npm manifest/at lockfile, at mga deklarasyon ng R library. Mas mapagkakatiwalaan ang mga bilang at hindi na ginagamit na API sa ibaba kaysa ipagpalagay na hiwalay na naka-pin o nasubukan ang bawat idineklarang dependency.

## 2. Mga resulta sa bawat aralin

Ibinubukod ng talahanayan ang isinagawang solusyon sa panimulang materyal na may mga pagsasanay. **Naharang ang R** nangangahulugang hindi naging kwalipikado ang R notebook ni ang katumbas nitong Rmd. **N/A** nangangahulugang walang katumbas na notebook sa araling iyon, hindi na hiwalay na napatunayan ang teksto nito.

Binibilang ng kolum ng sirang link ang mga natatanging panlabas na target na nagbalik ng 404/410 sa orihinal na snapshot sa loob ng puno ng araling iyon. Hindi nangangahulugang walang naka-block na request, soft-404 na nilalaman, pangkalahatang link sa homepage ng quiz, o nawawalang panloob na target ang zero. Inayos at sinuri ang lahat ng 26 English na pares ng README at quiz ng aralin batay sa mga aktuwal na pamagat sa #1097.

| Aralin | Mga run (Py/R) | Mga isyu sa katumpakan / Mga limitasyon | Mga lumang API | Mga sirang link, baseline | Aksyon |
|---|---|---|---|---:|---|
| 1. Panimula sa ML | N/A / N/A | Kinailangang gawing mas tiyak ang tatlong konsepto sa quiz; walang pahayag na ginagaya ng lahat ng ML ang utak | Walang natukoy sa nakapokus na pagsusuri ng teksto | 0 | #Binago ng 1104 ang apat na English na string ng quiz |
| 2. Kasaysayan ng ML | N/A / N/A | Walang natukoy na nakapokus na teknikal na depekto; hindi lubusang muling sinaliksik ang mga pahayag sa kasaysayan | N/A | 0 | Inayos ang mga link ng quiz; panatilihin ang kasunod na pagsusuri ng nilalaman |
| 3. Pagkamakatarungan | N/A / N/A | Hiwalay na naayos ang mga pamalit na sanggunian para sa Responsible AI | Mga destinasyon ng retiradong sanggunian | 0 | #Sinuri ang 1046; tinanggihan ng patakaran ng repositoryo ang auto-merge |
| 4. Mga teknik sa ML | N/A / N/A | Walang natukoy na nakapokus na depekto; hindi ito ganap na sertipikasyon ng katumpakan | N/A | 0 | Inayos ang mga link ng quiz |
| 5. Mga tool sa regression | Pumasa ang solusyon; pumasa rin ang pagsusuri sa panimulang materyal matapos itong ibalik / Naharang ang R | Dapat manatiling pagsasanay ang walang-lamang panimulang materyal, hindi kopya ng solusyon | Walang humaharang sa solusyon sa Python | 1 | #Na-merge ang 1096; kailangan pa rin ang pagpapatunay sa R |
| 6. Datos ng regression | Panimulang materyal sa Python/pumasa ang solusyon / Naharang ang R | Walang natukoy na bagong depekto sa pagpapatakbo | Walang natukoy na humaharang na Python API | 0 | Panatilihin ang pagkakaiba ng output ng solusyon at pagsasanay para sa baguhan |
| 7. Linear / polynomial regression | Pumasa ang Python / Naharang ang R | Ang iminungkahing pamalit sa #1057 ay tumutukoy sa seksiyon tungkol sa log-transform | Link ng sanggunian, hindi model API | 3 | Iminungkahi sa inline na komento ang polynomial anchor; #sumasaklaw ang 1048 sa ilang R link/at larawan |
| 8. Logistic regression | Pumasa ang Python / Naharang ang R | Walang natukoy na bagong depekto sa pagpapatakbo | Kailangan ng inalis na target ng dokumentasyon ng pandas ang angkop na kapalit | 1 | Panatilihin ang semantika ng modelo; kumpletuhin ang kwalipikasyon ng R/at mga link |
| 9. UFO web app | Pumasa ang solusyon; pumasa rin ang pagsusuri sa panimulang materyal / N/A | Pumasa ang mga pagsubok sa/aktuwal na prediction at pagkakasunod-sunod ng feature matapos ang mga pag-aayos sa pagpapatunay/sa setup; walang pahayag tungkol sa katumpakan | May mga babala pa rin sa hindi binagong notebook ng pagsasanay | 0 | #Na-merge ang 1096 at #1100 |
| 10. Panimula sa classification | Pumasa ang solusyon; muling pinatakbo rin gamit ang mga pag-aayos ng kandidato / Naharang ang R | Dapat gawin ang SMOTE pagkatapos hatiin ang orihinal na data; kailangang buuing muli ang lumang balanseng CSV | Pagwawasto sa pagkakasunod-sunod ng pagsusuri, hindi lang sa sintaks | 2 | #Sinuri ang 1069; pumasa ang apat na pinagsamang Python run ng solusyon |
| 11. Mga unang classifier | Bumagsak ang baseline; pumasa ang solusyon ng kandidato / Naharang ang R | Panatilihin ang tahasang layuning OvR habang inaalis ang deprecated na argumento | Inalis ang `multi_class` | 3 | #1070 + #1069; pumasa ang pinagsamang run, ngunit hindi ito independiyenteng CI sa PR head |
| 12. Iba pang classifier | Pumasa ang solusyon; pumasa rin ang muling pagpapatakbo ng kandidato / Naharang ang R | Namamana ang isyu sa pagkakasunod-sunod ng pagsusuri ng/classification data | Walang natukoy na hiwalay na humaharang na API | 2 | #1069; kailangan pa ring kwalipikahin ang mga R at source link |
| 13. Inilapat na classification | Pumasa ang solusyon; pumasa ang ONNX inference sa native at browser / N/A | Pareho pa rin ang alalahanin sa pagtagas ng data; hindi pagpapatunay ng katumpakan ang inference smoke test | Na-load din ng kasalukuyang CDN runtime ng browser ang modelo | 0 | #Sinuri ang 1069; nakagawa ng soy-sauce vector `japanese` sa dalawang runtime |
| 14. Ilarawan ang clustering | Bumagsak ang baseline; pumasa ang buong inayos na solusyon / Naharang ang R | Limitahan ang correlation sa mga numeric feature | `corr` na may halo-halong uri; seaborn `FacetGrid(size=...)` | 3 | #Na-merge ang 1098; pumasa ang mga invariant ng numerikal na/plot |
| 15. K-means | Bumagsak ang baseline; pumasa ang buong inayos na solusyon / Naharang ang R | Maling inuuri ng notebook ng tester ang tuloy-tuloy na target; hindi ito sadyang muling idinisenyo | Positional seaborn `lineplot`; namarkahan bilang Python ang cell ng teksto | 2 | #Na-merge ang 1098; pumasa ang mga pagsusuri sa elbow/at cluster; kailangan ng pasya sa pagmomodelo para sa tester |
| 16. Panimula sa NLP | N/A / N/A | Kailangang i-install ang mga resource ng NLTK gayundin ang mga Python package | Corpus/mga kinakailangan sa resource | 0 | Huwag ituring na pag-install ng corpus ang pag-install ng package |
| 17. Mga gawain sa NLP | N/A / N/A | Walang pahayag tungkol sa target na pagpapatakbo para sa mga halimbawang teksto lamang | Retiradong panlabas na corpus/target ng resource | 1 | Pumili ng kapalit na resource |
| 18. Pagsasalin / sentimento | Walang lokal na teksto ang baseline; pumasa kalaunan ang lahat ng anim na cell ng solusyon matapos matugunan ang mga kinakailangan / N/A | Kinakailangan ang aklat na nasa pampublikong domain at `punkt_tab` ibinalik ng pamalit na serbisyo sa pagsasalin ang limitasyon sa rate | Inalis ang `TextBlob.translate()` sa teksto | 0 | #1071/#Sinuri ang 1062; hindi pa nalulutas nang pribado ang pag-apruba sa dependency |
| 19. Mga pagsusuri ng hotel 1 | Pumasa ang pagsusuri sa panimulang materyal; naharang ang solusyon dahil sa kinakailangan / N/A | Kailangan ang Kaggle dataset; hindi naging kwalipikado ang buong solusyon | Walang konklusyon tungkol sa API bukod sa hadlang ng data | 0 | #Na-merge ang 1096; kunin ang pinahihintulutang dataset at muling patakbuhin |
| 20. Mga pagsusuri ng hotel 2 | Pumasa ang pagsusuri sa panimulang materyal; naharang dahil sa kinakailangan ang tatlong solusyon / N/A | Kinakailangan ang source/at na-filter na data ng hotel; hindi napatunayan ang katumpakan ng output | Walang konklusyon tungkol sa API bukod sa hadlang ng data | 0 | #Na-merge ang 1096; isagawa ang lahat ng yugto matapos ihanda ang data sa pinahihintulutang paraan |
| 21. Panimula sa time series | Bumagsak ang baseline; pumasa ang buong inayos na solusyon sa loob ng 46.25s / N/A | Napatunayan ang eksaktong pagpapanatili ng input na may 26,304 row | Malalaking titik para sa dalas na oras-oras | 0 | #Na-merge ang 1101; nasaklaw ang lahat ng kopya ng helper |
| 22. ARIMA | Bumagsak ang baseline; pumasa ang buong solusyon sa pagiging tugma sa loob ng 581.67s / N/A | Isyu sa/teksto ng horizon/at mga axis na hiwalay pa ring nakabinbin; nakabatay sa partikular na run ang iniulat na MAPE | `H` dalas; inalis ang `as_matrix` | 0 | #Na-merge ang 1101; #sinuri ang 1072, #hiniling ang mga pagbabago sa 1065 |
| 23. SVR | Bumagsak ang baseline; pumasa ang solusyon sa loob ng 45.81s / N/A | Sadyang humihinto ang gumaganang notebook sa `x_train, y_train = None`; hindi ito depekto ng nakumpletong solusyon | Inalis ang `as_matrix`, mga default na oras-oras | 0 | #Na-merge ang 1101; nananatili ang babala tungkol sa pangalan ng feature |
| 24. Q-learning | Bumagsak ang baseline; pumasa ang dalawang solusyon ng kandidato / N/A | 78.5s ang pangunahing run at 156.9s ang assignment; hindi garantisadong deterministiko ang stochastic na oras at output | Inalis ang `np.float`; indentation sa README | 0 | #Sinuri ang 1088 batay sa ebidensiya ng huling buong run |
| 25. Gym | Bumagsak ang baseline; pumasa ang buong solusyon ng kandidato sa loob ng 1,207.9s / N/A | 100,000 episode ng pagsasanay; 190.17 ang karaniwang reward sa pagsusuri/100 episode, hindi pahayag na nalutas ang gawain | Gym patungong Gymnasium; mga API ng reset/step/at render | 1 | #Sinuri ang 1087; pagsamahin ang #1082; hindi nasuri ang desktop UI |
| 26. Mga aplikasyon sa totoong mundo | N/A / N/A | Walang natukoy na nakapokus na teknikal na depekto | Retiradong deployment/at mga resource ng segmentation | 2 | Inayos ang mga link ng quiz; kailangan pa ring pumili ng mga resource |
| Karagdagang postscript sa pag-debug | N/A / N/A | Walang tinukoy na English na pares ng quiz; huwag mag-imbento o gumamit muli ng mga walang kaugnayang ID ng pagtatasa | N/A | 0 | Kailangang magpasya ang may-ari ng kurikulum kung susuriin ang aralin o mananatili itong postscript na walang pagtatasa |
| Karagdagan: Mga batayan ng PyTorch | Naipasa ang buong notebook sa loob ng 18.6 segundo / H/A | Hindi katumbas ng buong pagpapatunay sa nilalamang pedagogikal ang matagumpay na pagpapatakbo/ng nilalaman | Walang humaharang na API sa nasubok na PyTorch | Tingnan ang imbentaryo sa root | Panatilihing hiwalay sa 26 na pagtatasa ng klasikong machine learning |

Lahat ng 27 lesson/postscript na README file ay may mga marker para sa takdang-aralin,/hamon/pagsusuri o pagsusuri ng kaalaman. Hindi pinatutunayan ng pagsusuring ito sa istruktura ang kalidad o pagiging kumpleto ng bawat pagsasanay. Nakalista sa root navigation ang 25 may bilang na lesson at dalawang postscript, samantalang inilalarawan ng repository ang 26 na tinatasang lesson; linawin ang presentasyong iyon nang hindi binabago ang mga pagkilala sa mga may-akda o nag-iimbento ng mga pagtatasa.

### Mga pagsusuri sa aplikasyon

May sampung nakatuong pagsubok ang pag-aayos sa Flask na gumagamit ng modelong sinanay mula sa aktuwal na solution notebook sa pansamantalang puno ng data. Sinasaklaw ng mga ito ang wasto at/muling inayos na/mga decimal na feature, eksaktong cardinality, nawawala,/dagdag na/dobleng/hindi numeriko,/hindi pino,/wala sa saklaw na input, mga inklusibong hangganan, lokasyon ng modelo mula sa ibang working directory, gabay kapag nawawala ang modelo, at direktang pagsisimula nang hindi naka-debug mode. Hindi pinalitan o ipinakitang portable na modelo ang lumang sinusubaybayang pickle file.

Nag-load ang inilapat na ONNX model para sa classification sa ONNX Runtime 1.32.0 at nagbalik ng `thai` para sa smoke input na zero-vector na float32, na may hugis na `(1, 380)`. Nag-load din ang totoong browser application ng runtime nito mula sa CDN/modelo: ang pagpili sa toyo ay nagbigay ng `japanese`, na tumutugma sa native inference kung saan nakatakda ang feature 327. Nagpakita ang walang laman na seleksyon ng inaasahang mensahe ng pagpapatunay, at walang naitalang error sa inference. Mga smoke check lamang ito ng pag-load,/input/output at UI, hindi pagpapatunay sa katumpakan o sa lahat ng kombinasyon ng input.

## 3. Pagsusuri ng mga isyu

Kinuha ang lahat ng pitong bukas na isyu gamit ang `gh issue list --state open --limit 500` kasama ang mga structured field. Wasto ang lahat ng pito batay sa kaugnay na orihinal na baseline; walang tahimik na isinara bilang lipas na o tinawag na naayos dahil lamang may kandidatong PR.

Mga draft ang sumusunod na komento, hindi mga komentong nai-post sa isyu. Mga rekomendasyon ang mga label, hindi pahayag na nailapat na ang mga ito. Walang impormasyong tungkol sa kahinaan ang dapat mapabilang sa mga pampublikong komentong ito sa isyu.

| # | Pamagat | Kategorya | Pag-uulit / katayuan | Inirerekomendang aksyon |
|---|---|---|---|---|
| #1084 | Patay na ang link ng dataset para sa takdang-aralin (Poetic license / Emily Dickinson) | Sirang link / kinakailangan ang data | Wasto; nagbalik ang pamalit na endpoint na PoetryDB ng 446 na tala ng tula at pumasa ang lokal na sentiment smoke test | Link #1085; pagsusuri ng tagapangasiwa, saka isara kapag na-merge/nakumpirma |
| #1081 | 8-Pampalakas/2-Luma na ang Gym | Bug / dependency | Wasto ang lumang API failure; #lubos na naipapatakbo ang kandidatong 1087 | Pagsamahin #1087/#1082; huwag awtomatikong i-merge ang migration |
| #1063 | 7-Serye ng oras/2-Mga bug sa ARIMA | Nilalaman / katumpakan ng forecast | Wasto ang isyu sa horizon/ng plot, hiwalay sa inayos na compatibility ng pandas | Suriin #1072; mas mainam kaysa #1065; panatilihing bukas hanggang mapatunayan ang semantikong pag-aayos |
| #1061 | hindi nahanap ang translate function sa textblob | Bug / inalis na API | Wasto sa kasalukuyang TextBlob; natamaan ng rate limit ang iminungkahing pamalit | Pagsamahin #1071/#1062; mananatiling pribado ang pasya sa dependency |
| #1059 | multi_class ginamit sa tutorial, hindi na ginagamit sa sklearn 1.5 | Bug / inalis na API | Bumagsak ang kasalukuyang solusyon; pumasa ang tahasang kandidatong OvR | Suriin #1070 sa #1069; mas mainam kaysa #1060 |
| #1056 | Luma na ang link ng halimbawa ng polynomial regression | Sirang link | Wasto; inaayos ng iminungkahing bagong pahina ang problema ngunit mali ang subsection nito | Ilapat ang inline na mungkahi sa #1057; angkop na maliit na gawain sa dokumentasyon, mayroon nang aktibong PR |
| #1055 | SMOTE bago train_test_split nakokompromiso ang pagsusuri | Nilalaman / katumpakan ng pagsusuri | Wasto; hindi dapat mapabilang ang mga sintetikong sample sa distribusyon ng test | Suriin #1069, buuin muli ang data at suriin ang mga sukatan; hindi magandang pagbabago sa pagmomodelo para sa unang isyu |

**Draft para sa #1084:** "Salamat sa pag-uulat nito. Kailangang palitan ang link ng corpus para sa takdang-aralin. Sinuri ko ang endpoint ng PoetryDB na iminungkahi sa #1085: inilalantad ng JSON ang mga pamagat at linya ng tula, at gumagana ang halimbawa ng sentiment ng TextBlob sa naka-save na file/. Pakisuri ang nakatuong pamalit na ito; dapat manatiling bukas ang isyung ito hanggang ma-merge at makumpirma ang update sa takdang-aralin."

**Draft para sa #1081:** "Kinumpirma batay sa kasalukuyang mga dependency. Gumagana na ngayon ang buong solusyon ng #1087 sa Gymnasium, kasama ang 100,000 training episode nito at output na GIF sa headless na kapaligiran. Pinatutunayan nito ang pagpapatakbo, hindi ang iskor sa paglutas ng gawain o pag-render sa desktop. Pakipagsama ang magkakapatong na pagbabago ng #1082 at isara lamang ito kapag nasuri at na-merge na ang migration."

**Draft para sa #1063:** "Nakumpirma. Hindi kusang nalulutas ng mga pag-aayos sa compatibility sa #1101 ang semantika ng target ng forecast at pag-plot sa README. #Tinutugunan ng #1072 ang mga alalahaning iyon; sa halip, nagdaragdag ang 1065 ng karagdagang target para sa three-step horizon. Pakiberipika ang horizon na 1 at 3 at tiyaking magkatugma ang README at solusyon bago ito isara."

**Draft para sa #1061:** "Nakumpirma: wala na sa kasalukuyang TextBlob ang translate(). #Nag-aalok ang 1071 ng hiwalay na dependency para sa pagsasalin, samantalang #ginagawang hindi naipapatakbo ng 1062 ang lumang tawag. Na-rate-limit ang live na kahilingan sa pamalit habang sinusuri, kaya hindi ito iniuulat bilang ganap na kwalipikado. Pakipagpasyahan ang suportadong opsyonal na paraan ng serbisyo bago ito isara."

**Draft para sa #1059:** "Nakumpirma sa kasalukuyang kapaligiran ng scikit-learn. Kapag magkasamang inilapat ang #1070 at ang hiwalay na pagwawasto sa pagkakasunod-sunod ng pagsusuri sa #1069, naipapatakbo ang lahat ng apat na Python classification solution. Ebidensiya ito mula sa pinagsamang patch, hindi mula sa CI ng magkakahiwalay na PR head. Pakisuri ang pagbabago sa tahasang OneVsRestClassifier sa halip na panatilihin ang lipas na pangunahing tawag."

**Draft para sa #1056:** "Nakumpirma. Umiiral ang iminungkahing pamalit na pahina sa #1057, ngunit tungkol sa log transformation ang pinupuntahan nitong fragment sa halip na mga halimbawa ng polynomial. Itinuturo na ngayon ng inline na mungkahi ang aktibong seksyong polynomial-regression-examples. Pakilapat ang nakatuong pagwawastong ito at hayaang muling mag-sync mula sa English ang mga nabuong pagsasalin."

**Draft para sa #1055:** "Nakumpirma. Nakokompromiso ng paghahati pagkatapos ng resampling ang distribusyon ng pagsusuri. #Inililipat ng 1069 ang resampling sa training data; naipapatakbo ang lahat ng apat na Python solution notebook kasama nito at ng #1070. Pakibuo muli ang orihinal na hindi balanseng nilinis na CSV sa halip na muling gamitin ang dating balanseng artifact, at suriin ang mga resultang sukatan sa held-out data bago ito isara."

## 4. Pagsusuri ng mga pull request

Gumamit ang orihinal na imbentaryo ng `gh pr list --state open --limit 200`. Sinuri ang lahat ng 25 kasalukuyang PR ayon sa saklaw, rebisyon ng head, mga check, CLA, salungatan,/estado ng merge, mga nabuong pagsasalin at edad. Nag-post lamang ng mga review matapos kumpirmahing bukas pa ang PR sa sinuring head; aktuwal na inline na mungkahi sa GitHub ang inilagay para sa maling polynomial anchor.

Nilalaman ng column ng CI sa ibaba ang mga check na iniulat ng GitHub sa nakuhang snapshot. Hindi pagpapatakbo ng notebook ang pumapasang CLA o CodeQL check. Iniulat ng orihinal na metadata ng merge na maaaring i-merge ngunit kailangan ng pag-apruba sa review; minsan namang nagbalik ang mga sumunod na tugon sa listahan ng/na hindi `UNKNOWN`ebidensiya na nawala na ang salungatan o hadlang sa review.

Ang edad at kawalan ng aktibidad ay mga pagkakaiba ng araw sa kalendaryong UTC hanggang 9 Disyembre 2026, gamit ang mga oras ng paggawa at/pag-update na nakuha bago i-post ang mga review na ito. Hindi ito mga sukat ng lumipas na oras o dahilan para awtomatikong isara ang isang wastong pag-aayos.

<!-- PR_TABLE -->

| # | Pamagat | Edad / araw na walang aktibidad | Snapshot ng CI | Panganib | Pasya / aktuwal na review |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Ayusin ang inalis na np.float at error sa indentation sa 1-QLearning | 8 / 8 | lisensya/cla: TAGUMPAY | Pagbabago sa gumaganang lesson | Pumasa ang buong kandidatong pagbabago; pagsusuri ng tao; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Ilipat ang 2-Gym lesson mula sa legacy Gym patungo sa Gymnasium | 8 / 8 | lisensya/cla: TAGUMPAY | Paglipat sa functionality; hindi deterministikong pagkatuto | Pumasa ang buong kandidatong pagbabago; pagsamahin #1082; pagsusuri ng tao; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Ayusin ang pag-load ng oras-oras na data sa pandas 3 | 8 / 8 | lisensya/cla: TAGUMPAY | Bahagyang saklaw ng compatibility | Iminumungkahing isara; napalitan na ng na-merge na #1101; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Ibalik ang mada-download na corpus ng tula para sa takdang-aralin sa NLP sentiment | 13 / 13 | lisensya/cla: TAGUMPAY | Maliit na pagbabago sa dokumentasyon ng mapagkukunan ng data | Endpoint/nasuri ang lokal na sentiment; pasya ng tagapangasiwa; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Pag-update ng code sa readme ng clustering | 19 / 19 | lisensya/cla: TAGUMPAY | Magkahalong saklaw ng workflow; di-wastong notebook | Hiniling ang mga pagbabago; hatiin/alisin ang mga napalitang pagbabago; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Ilipat ang mga halimbawa ng Gym sa Gymnasium | 31 / 18 | lisensya/cla: NAKAPILA | Magkakapatong na functional na migration | Pagsamahin sa #1087; hindi naipatakbo ang natatanging head; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | pag-aayos(internasyonalisasyon): i-synchronize ang mga pagsasalin sa pinakabagong pagbabago sa pinagmulan | 33 / 32 | Suriin (mga aksyon): TAGUMPAY; Suriin (javascript-typescript): TAGUMPAY; Suriin (python): TAGUMPAY; lisensya/cla: NAKAPILA; CodeQL: TAGUMPAY | Mga nabuong pagsasalin; hindi saklaw ng pag-edit | Pagsusuri ng tagapangasiwa ng pagsasalin; walang awtomatikong merge; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Itama ang mga target ng ARIMA forecast at mga axis ng plot | 33 / 0 | Suriin (mga aksyon): TAGUMPAY; Suriin (javascript-typescript): TAGUMPAY; Suriin (python): TAGUMPAY; CodeQL: TAGUMPAY; lisensya/cla: TAGUMPAY | Katumpakan ng forecast | Iminumungkahing horizon/pagpapatunay ng plot; pagsusuri ng tao; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Palitan ang inalis na TextBlob translation API | 33 / 0 | Suriin (mga aksyon): TAGUMPAY; Suriin (javascript-typescript): TAGUMPAY; Suriin (python): TAGUMPAY; CodeQL: TAGUMPAY; lisensya/cla: TAGUMPAY | Bagong serbisyo/dependency; limitasyon sa runtime | Mga iminungkahing pagbabago; nakabinbin ang pribadong pasya sa dependency; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Palitan ang hindi na ginagamit na parameter ng LogisticRegression multi_class parameter | 33 / 0 | Suriin (mga aksyon): TAGUMPAY; Suriin (javascript-typescript): TAGUMPAY; Suriin (python): TAGUMPAY; CodeQL: TAGUMPAY; lisensya/cla: TAGUMPAY | Inalis na API; panatilihin ang semantika ng OvR | Pumasa ang pinagsamang pagpapatakbo ng Python; pagsusuri ng tao; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Ilapat lamang ang SMOTE pagkatapos hatiin ang training at test data | 33 / 0 | Suriin (mga aksyon): TAGUMPAY; Suriin (javascript-typescript): TAGUMPAY; Suriin (python): TAGUMPAY; CodeQL: TAGUMPAY; lisensya/cla: TAGUMPAY | Pagtagas sa pagsusuri / mga sukatan | Pumasa ang pinagsamang pagpapatakbo ng Python; pagsusuri ng tao/R; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Ayusin ang output table at pag-plot sa ARIMA lesson | 33 / 33 | lisensya/cla: TAGUMPAY | Maling ikaapat na target | Hiniling ang mga pagbabago; mas mainam ang #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Ayusin ang halimbawa ng TextBlob translate sa 3-Translation-Sentiment | 35 / 33 | lisensya/cla: TAGUMPAY | Hindi pa rin maipapatakbo ang pagsasanay | Pagsamahin ang suportadong paraan sa #1071; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Ayusin: multi_class bug sa hindi na ginagamit na parameter | 38 / 32 | lisensya/cla: TAGUMPAY | Nananatili ang lipas na pangunahing tawag | Hiniling ang mga pagbabago; mas mainam ang #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Ayusin ang sirang link sa mga halimbawa ng polynomial regression (#1056) | 41 / 33 | lisensya/cla: TAGUMPAY | Maling destinasyon ng subsection | Hiniling ang mga pagbabago; nailagay ang inline na pamalit; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | lisensya/cla: NAKAPILA | Hindi naisama at walang kaugnayan na root project | Iminumungkahing isara o maghain ng hiwalay na panukalang may nakatutok na saklaw; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Ayusin ang walang-lamang notebook sa pamamagitan ng pagbabalik ng wastong JSON structure (#1010) | 62 / 33 | lisensya/cla: NAKAPILA | Pinalitan ng gumaganang solusyon ang pagsasanay ng mag-aaral | Iminumungkahing isara; napalitan na ng #1096; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Ayusin ang sirang mga path at link ng larawan sa mga R solution notebook | 63 / 33 | lisensya/cla: TAGUMPAY | Mga link sa dokumentasyon sa mga R source | Iminungkahing i-rebase; hindi available ang pag-render ng R; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Ituro ang link ng STAT 501 Polynomial Regression Examples sa kasalukuyang pahina | 72 / 33 | lisensya/cla: TAGUMPAY | Mga nabuong pagsasalin; maling subsection | Hiniling ang mga pagbabago; pagsamahin ang pag-aayos sa English; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Palitan ang retiradong link ng Microsoft Responsible AI | 72 / 26 | lisensya/cla: TAGUMPAY | Napakasimpleng pagbabago sa link ng mapagkukunan | Tinanggihan ang may kundisyong auto-merge; pasya ng tagapangasiwa; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | ayusin ang hindi na ginagamit na pandas as_matrix paggamit | 88 / 33 | lisensya/cla: TAGUMPAY | Bahagyang/pagbabago sa duplicate helper | Iminumungkahing isara; napalitan na ng #1101; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Magdagdag ng roadmap para sa mabilisang pagsisimula sa GitHub Codespaces at mga track ng kurikulum sa README | 88 / 33 | lisensya/cla: TAGUMPAY | Malaking dagdag sa setup/na roadmap | Iminungkahing paghahati/paglilinaw ng mga kinakailangan; pagsusuri ng may-ari; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | ayusin(docs): i-update ang pag-format ng teksto sa notebook na 2-Regression tools | 90 / 33 | lisensya/cla: NAKAPILA | Pinalitan ng gumaganang halimbawa ang panimulang halimbawa | Iminumungkahing isara; napalitan na ng #1096; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Palitan ang as_matrix() ng to_numpy() para sa mga array | 121 / 33 | lisensya/cla: TAGUMPAY | Nadobleng pagbabago sa gitnang helper | Iminumungkahing isara; napalitan na ng #1101; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Palitan ang as_matrix() ng to_numpy() para sa compatibility | 121 / 33 | lisensya/cla: TAGUMPAY | Isang lokal na helper lang | Iminumungkahing isara; napalitan na ng #1101; [KOMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Mga aksyon sa pagsasanib

May bantay ang tanging pagtatangkang magsanib `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, matapos suriin ang makitid nitong saklaw at mga destinasyong papalit dito. Tinanggihan ito ng GitHub dahil hindi pinagana ang auto-merge para sa repositoryong ito. Walang agarang pagsasanib, alternatibong merge API, force push, o pag-bypass sa proteksyon na sumunod dito.

Walang awtomatikong isinama sa session na ito na paglipat sa major version, pagbabago sa workflow, PR ng nabuong salin, o malaking pagbabago sa pagmomodelo. Iniulat kalaunan ng GitHub ang pagsasanib ng mga bagong binuksang fix PR; nakalista sa ibaba ang mga kasalukuyang estado ng mga ito nang hindi iniaatas sa pagsusuring ito ang mga panlabas na aksyon ng pagsasanib.

## 5. Mga natuklasan at limitasyon sa seguridad

Itinago ang mga sensitibong tala ng scanner at pananaliksik sa pagiging naaangkop sa mga pribadong artifact ng session. Walang detalye ng kahinaan na isinampa sa mga pampublikong isyu. Ang pribadong draft ng triage na nakatuon sa MSRC ay **hindi** isang isinumiteng advisory at hindi nito sinasabing napatunayang mapagsasamantalahan ang mga natuklasan ng scanner.

Mayroon ang baseline na **26 bukas na alerto ng Dependabot** (3 kritikal, 8 mataas, 13 katamtaman, 2 mababa), **60 bukas na alerto ng code scanning** (43 mataas, 17 katamtaman), at walang ibinalik na tala ng alerto sa pag-scan ng mga lihim sa nakuhang tugon ng API. Nagkakapatong ang bilang ng magkakaibang scanner at hindi dapat pagsamahin bilang bilang ng magkakaibang mapagsasamantalahang kahinaan. Hindi patunay na walang lihim sa kasaysayan ang walang laman na tugon ng pag-scan ng mga lihim.

| Kalubhaan | Bahagi | Natuklasan / katayuan ng ebidensya | Pag-aayos o susunod na hakbang | PR |
|---|---|---|---|---|
| KRITIKAL / MATAAS / KATAMTAMAN / MABABA, itinalaga ng scanner | Mga alerto sa dependency | 26 na alerto sa baseline; hindi pa natitiyak ang epekto sa buong repositoryo at pagsasara | Muling i-scan ang mga pinagsamang graph; pribadong suriin ang natitirang mga alertong partikular sa manifest | #Pinapalitan ng 1102 ang graph ng quiz, hindi ang lahat ng dependency ng repositoryo |
| MATAAS / KATAMTAMAN, itinalaga ng scanner | Code scanning | 60 na alerto sa baseline; 57 ang may kinalaman sa nabuong R HTML/nilalamang vendor | Muling buuin gamit ang sinusuportahang R toolchain at muling i-scan; pribadong suriin ang natitirang mga tala ng first-party | Walang pangkalahatang pagbalewala o manu-manong pag-aayos sa minified library |
| Natuklasan sa pag-audit ng dependency, hindi pahayag ng pagsasamantala | npm graph ng quiz | Orihinal na audit: 41 natuklasan; bagong naka-lock na graph: walang iniulat | Matagumpay ang malinis na pag-install, build, lint, mga nakatuong pagsubok at buong browser sweep | #1102 |
| PAGPAPATIBAY NA MABABA | Mga saklaw ng token ng kasalukuyang workflow | I-lock ang/walang tahasang minimum na saklaw ang SLSA build | Nilimitahan sa pagsulat ng isyu ang issue-lock job; ginawang read-only ang default ng build; pinanatili ang mga kasalukuyang saklaw ng provenance | #1103 |
| KAWASTUHANG MABABA / integridad | Output ng workflow ng provenance | Naglabas ang hakbang ng hash ng ibang key kaysa sa ginagamit ng consumer ng job output | Ikonekta ang inilabas na `digests` key at tiyakin ang aktuwal na mga hash ng file | #1103; kailangan pa rin ng pasya tungkol sa mga aktuwal na subject ng release |
| Pagpapatibay; walang napatunayang pagsasamantala mula sa malayo | Lokal na tutorial sa Flask | Input/pag-setup/marupok ang gawi ng debug; naobserbahan lamang ang pag-load ng pinagkakatiwalaang lokal na modelo | Pinangalanan at may hangganang/mga feature na sinuri ang saklaw, tahasang mga error, deterministikong path ng modelo at pagsisimula nang walang debug | #1100 |
| Hindi kumpirmadong pagiging naaangkop | Opsyonal na dependency para lamang sa validation | Nagdulot ng karagdagang flag ang walang-hanggang saklaw sa isang makasaysayang advisory; hindi napatunayang mapaminsala ang mga mas huling bersyon | Inalis ang dagdag nang hindi pinipigilan ang advisory; zero ang iniulat ng naibalik na audit ng kapaligiran; pinanatili ang pribadong follow-up | Walang bagong dependency mula sa eksperimentong iyon na idinagdag ng pagsusuring ito |
| Hindi napatunayan | Mga tool ng root PDF | Nabigo ang root npm audit sa "must provide string spec" kapwa sa pamamagitan ng naka-configure at direktang pagsubok sa registry | Ayusin/at ulitin ang audit/nang hiwalay ang graph ng mga tool; hindi ito malinis na resulta | Follow-up ng maintainer |

Gumamit na ang lahat ng limang sinuring kasalukuyang workflow ng mga action reference na naka-pin sa commit SHA. Walang `pull_request_target` naitatag na paggamit ng hindi pinagkakatiwalaang event expression o direktang paglalagay nito sa shell command. Hindi ito komprehensibong garantiya para sa mga pagbabago sa workflow sa hinaharap o sa mga panloob na bahagi ng third-party action.

Ang huling nakahiwalay na kapaligiran `pip-audit` ay nag-ulat ng serong kilalang kahinaan **matapos alisin ang opsyonal na dependency na para lamang sa validation**. Hindi nito pinatutunayang ligtas ang naunang pagpapatakbo, naitatag ang provenance ng artifact, naa-audit ang lahat ng posibleng pag-install ng mga mag-aaral, o napapalitan ang triage ng alerto sa GitHub. Muling likhain ang mga pansamantalang kapaligiran ng validation bago gumawa ng karagdagang gawain sa mga hindi pinagkakatiwalaang dependency.

### Format ng buod ng pagsusuri sa seguridad

Mababa ang kalubhaan ng kumpirmadong obserbasyon sa pagpapatibay sa ibaba; hindi ito bagong naipakitang mapagsasamantalahang kahinaan. Hiwalay ang mga tala na mula lamang sa scanner sa obserbasyong ito sa antas ng source code.

| # | Kalubhaan | File | Mga linya | Kahinaan | Kumpiyansa |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ MABABA | `.github/workflows/lock.yml` | 10-11, naayos na ang saklaw | Walang tahasang minimum na saklaw ng token; naitama | 10/10 para sa obserbasyon sa configuration |

Pinili ng maintainer ang "Ayusin ang lahat ng isyu" habang isinasagawa ang pagsusuri. Naipatupad ang mga limitadong pag-aayos sa itaas; hayagang nananatiling bukas ang hindi pa nasusuring pagiging naaangkop ng scanner, muling pagbuo ng R, at kwalipikasyon ng kapaligiran sa halip na ipakitang mga naayos na kahinaan ang mga ito.

## 6. Mga binuksang fix PR

Gumagamit ang bawat pag-aayos ng hiwalay na branch/at pinananatili ang buong template ng translation PR ng repositoryo na may N/A context. Nasa ilalim ng `quiz-app/src/assets/translations/en.json` ang English quiz source, hindi ito salin ng root na nabuo. Hindi inedit ang mga source file ng quiz sa ibang wika.

Mga live na snapshot ang mga estadong nasa ibaba, hindi mga pangako tungkol sa magiging estado. Nasa katawan ng bawat PR ang buong ebidensya at natitirang limitasyon; dapat i-update ang ulat sa halip na tahimik na ituring na bahagi ng pagsusuring ito ang bawat pagbabagong ginawa kalaunan sa repositoryo.

<!-- FIX_PR_TABLE -->

| PR | Tema | Live na estado | Validation |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Ibalik ang apat na wastong walang-lamang starter notebook | PINAGSAMA | Apat na nbformat/mga/pagsubok na smoke sa nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | I-link ang 26 pares ng English README quiz | PINAGSAMA | 52 live na pamagat/ID; eksaktong allowlist na nilalaman lamang |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Pagiging tugma ng clustering sa pandas/at seaborn | PINAGSAMA | Dalawang buong solusyon at plot/mga invariant ng cluster |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Ayusin ang mga lumang link ng quiz sa mga English R source | PINAGSAMA | 14 na file / 22 pagpapalit; 11 live na pamagat ng endpoint |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Mga input ng prediksyon sa Flask at lokal na setup | PINAGSAMA | 10 pagsubok ng regression gamit ang aktuwal na modelo |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Helper ng time-series/compatibility ng loader | PINAGSAMA | Limang helper, tatlong nakatuong pagsubok, tatlong buong solusyon |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Runtime ng quiz na Vue/runtime/pagkakatugma ng build | PINAGSAMA | Malinis na pag-install, audit, mga pagsubok/lint/build at buong DOM sweep |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Mga saklaw ng workflow at output ng provenance | PINAGSAMA | Aktuwal na Bash hash pipeline at mga invariant ng YAML/mga invariant ng pin |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Kawastuhan ng pambungad na English quiz | PINAGSAMA | Apat na string lamang; integridad ng quiz/lint/build |

Mga pangunahing pagsusuri sa resulta:

- Naging wastong walang-lamang notebook na format-4 ang apat na starter na zero-byte. Pumasa ang lahat sa mga pagsubok na smoke ng nbformat at nbconvert; walang kinopyang mga nakumpletong solusyon o panlabas na dataset sa mga pagsasanay.
- Nagbalik ng HTTP 200 ang lahat ng 52 sinuring English README quiz endpoint **at ang inaasahang quiz H1**, hindi lang SPA fallback. Inayos ng follow-up sa R source ang 22 pagpapalit sa 14 na file at sinuri ang lahat ng 11 magkakaibang pamagat ng endpoint; hindi nito inaangking naisagawa ang R.
- Matagumpay na naisagawa ang parehong solusyon sa clustering matapos ayusin ang numeric correlation, modernong seaborn at mga uri ng cell. Sinuri ang sampung hindi pataas na halaga ng elbow at ang kumpletong pagtatalaga ng tatlong cluster.
- Napanatili ng lahat ng limang helper ng time-series loader/ang eksaktong mga oras-oras na halaga at invariant ng tensor, kabilang ang maraming horizon. Pumasa ang tatlong buong solusyon; nakatala sa/covariance/ang mga limitasyon ng umiiral na filter ng babala sa pangalan ng feature #1101.
- Nakumpleto ng huling DOM sweep sa produksyon ng quiz ang lahat ng 52 English quiz, 156 pag-click sa tamang sagot, 52 pagsusuri ng feedback sa maling sagot, tig-isang quiz sa bawat isa sa pitong locale, pag-reset ng ruta, direktang pagsisimula sa French locale, fallback ng locale sa minanang key at pag-render ng hindi kilalang ruta. Nag-render din ang pag-deploy sa subdirectory ng French na nilalaman gamit ang wastong router/base ng asset.
- Pumasa sa mga pagsusuri sa integridad, lint at build ang sumunod na pagwawasto ng kawastuhan ng quiz na may apat na string. Hindi dapat ipakita nang mali na naisagawa ang browser sweep ng 52 quiz matapos ang mga sumunod na pag-edit sa pananalita.

## 7. Mga pasya at follow-up para sa human maintainer

Hindi tahimik na isinara ng pagsusuring ito ang mga isyu, tinanggal ang mga branch ng ibang contributor, binago ang pagiging may-akda/o paglilisensya, o manu-manong inedit ang mga nabuong salin. Ang mga natitirang item ay tunay na limitasyon sa validation/at pagmamay-ari, hindi pahayag na tiyak na depekto sa code ang nawawalang paunang kailangan.

Dapat gamitin sa susunod na kwalipikasyon ang iisang pinagsamang rebisyon matapos maisama ang mga sinuring pag-aayos. Huwag bumuo ng bagong kabuuang pawang berde sa pamamagitan ng pagsasama-sama ng mga pagtakbo mula sa magkakaibang branch, kapaligiran, dataset at patakaran sa pagpapatakbo.

| Pasya / gawain | Kinakailangang resulta |
|---|---|
| Pagmomodelo ng klasipikasyon | Suriin #1069/#ang 1070 nang magkakasama, buuing muli ang hindi balanseng source CSV, patakbuhin muli ang Python at R, at suriin ang mga sukatan sa held-out data |
| Semantika ng ARIMA | Suriin #ang 1072 pagkatapos ng #1101; subukan ang mga horizon na 1/at 3 pati mga plot; isara lamang ang maling alternatibong dagdag na target kapag nagkasundo na |
| Paglipat ng reinforcement learning | Pagsamahin #1087/#ang 1082, siyasatin ang pag-render sa desktop, idokumento ang hindi deterministikong performance sa pagkatuto; isaalang-alang nang hiwalay ang #1088 |
| Pagsasanay sa pagsasalin | Pumili ng sinusuportahang opsyonal na serbisyo/dependency matapos ang pribadong pagsusuri sa dependency at paghawak sa limitasyon ng rate; pagsamahin #1071/#1062 |
| R toolchain | Magbigay ng R 4.x, mga CRAN package at R Jupyter kernel; isagawa ang siyam na R notebook at i-render ang lahat ng siyam na Rmd source |
| Nabuong R HTML | Muling buuin at i-scan; panatilihing pribado ang ebidensya tungkol sa pagiging naaangkop ng scanner |
| Mga hotel dataset | Kumuha ng data alinsunod sa mga tuntunin nito, buuin ang mga paunang kailangang na-filter na file, saka isagawa ang lahat ng yugto ng pagsusuri sa hotel |
| Nawawalang panloob na/mga link ng resource | Suriin #ang 1048, ilapat ang #inline na pagwawasto ng 1057, at piliin ang natitirang panlabas na resource na nakalista sa apendise |
| Istruktura ng pagtatasa | Magpasya kung tinatasa ang pag-debug; itugma ang 25 may bilang na aralin at mga postscript sa presentasyong may 26 na pagtatasa; sadyang i-synchronize ang naisalokal na quiz source |
| Release/Mga tool ng PDF | Palitan ang mga placeholder subject ng SLSA ng mga aktuwal na artifact o alisin ang hindi ginagamit na template; ulitin ang root PDF build/audit bago sabihing sinusuportahan ito |
| Patakaran sa pagsasanib | Panatilihin ang kasalukuyang pagbabawal, o tahasang paganahin ang auto-merge sa pamamagitan ng karaniwang patakaran ng repositoryo; huwag itong lampasan kailanman |
| Pagkakumpleto ng nilalaman | Tapusin ang hiwalay na pagsusuri sa chart/prosa/may-akda/pagsusuri sa availability ng Python-R; hindi pinatutunayan ng mga structural marker scan at pagpapatakbo ang bawat paliwanag |

### Iminungkahing CI, hindi ipinatupad o isinama

Magmungkahi ng hiwalay na PR/para sa lingguhang workflow ng kwalipikasyon sa `pull_request` at lingguhang iskedyul, na may default na pahintulot na read-only, mga action na naka-pin sa SHA, limitadong concurrency/mga timeout at ina-upload na ebidensya ng pagkabigo. Dapat nitong patakbuhin ang malinis na pag-install ng quiz/mga pagsubok/lint/build at pagsusuri ng nabuong asset, pagsusuri ng link, mga nakumpletong Python solution sa pamamagitan ng nbconvert, at mga R notebook/at Rmd sa naka-configure na R 4.x job.

Ihiwalay ang mga placeholder ng starter sa mga nakumpletong solusyon. Gawing tahasan ang mga kinakailangan sa panlabas na dataset at gumamit ng pinahihintulutang naka-cache na fixture o nakalaang job na may access sa data; huwag kailanman magkunwaring matagumpay sa pamamagitan ng paglaktaw sa mga nabigong code cell, pandaigdigang pagpigil sa mga babala, o tahimik na paggamit ng ibang dataset. Huwag isama ang mga kredensyal at dataset na may kontroladong access sa pagpapatakbo ng fork-PR. Panukala lamang ang pangkalahatang workflow na ito; #binabago ng 1103 ang dalawang umiiral na workflow, hindi ang iminungkahing bagong gate na ito.

## Apendise ng ebidensya at dependency

Napanatili ang ebidensyang nababasa ng makina sa mga pribadong artifact ng session: ang imbentaryo ng baseline, lahat ng 51 resulta ng notebook/mga oras/log, mga nakuha na resulta ng link, huling resulta ng browser, mga pagtakbo ng kandidatong PR, mga pagsusuri sa hash ng workflow, mga bersyon ng dependency/mga lumang resulta at inilathalang ID ng pagsusuri. Hindi **isinama** sa ulat na ito ang hilaw na JSON ng alerto sa seguridad, mga pribadong tala ng advisory at na-download na corpus data.

Ipinapakita lamang ng mga nabuong seksyon sa ibaba ang hindi sensitibong ebidensya ng pagpapatakbo/dependency/at link. Sadyang pinananatili ang mga naharang o nabigong pagsusuri sa halip na palitan ng buod na mukhang matagumpay.

<!-- GENERATED_EVIDENCE -->

### A. Imbentaryo ng dependency at mga pasya sa bersyon

Itinutugma sa mga distribution, kung naaangkop, ang mga import ng Python sa ibaba. Hiwalay ang mga module ng standard library at lokal sa repositoryo; hindi matutukoy ng lexical na imbentaryo ng import ang lahat ng posibleng dependency na dina-load nang dinamiko. Tumutukoy ang mga naka-install na bersyon sa nakahiwalay na kapaligiran ng pagsusuri, hindi sa pangkalahatang lockfile na naka-commit.

Kasama sa nababasang makina na [imbentaryo ng dependency](../../REVIEW_DEPENDENCIES.json) ang pagmamapa ng mga import ayon sa source/at mga pagmamapa ng R package, bawat entry sa dalawang npm lockfile (nang walang kredensyal ng registry/mga URL), mga direktang manifest, requirements at nakahiwalay na kapaligiran ng validation. Itinatali ng mga SHA-256 value ng lockfile ang imbentaryong iyon sa mga sinuring file.

| Na-import na root | Distribution / naka-install na bersyon | Mga source file |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Karaniwang library ng Python | 1 |
| `collections` | Karaniwang library ng Python | 5 |
| `common` | Module na lokal sa repositoryo | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Karaniwang library ng Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Karaniwang library ng Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Karaniwang library ng Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Karaniwang library ng Python | 2 |
| `random` | Karaniwang library ng Python | 8 |
| `rlboard` | Module na lokal sa repositoryo | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Karaniwang library ng Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Karaniwang library ng Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Karaniwang library ng Python | 4 |
| `zipfile` | Karaniwang library ng Python | 4 |

Ang tanging sinusubaybayang file ng mga requirement ng Python na natagpuan sa saklaw ay `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, at walang naka-pin na bersyon sa alinman. Umaasa ang ibang aralin sa mga tagubilin/at mga import sa halip na sa isang kumpletong pinagsasaluhang lockfile.

**Tuwirang imbentaryo ng mga R package:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Hindi/nakumpirma ang pagiging luma ng mga bersyon nang walang R; hindi hiwalay na naka-pin dito ang mga transitive package na ini-install ng mga meta-package na ito.

| npm manifest | Tuwirang dependency | Ipinahayag na saklaw |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Inimbentaryo ang parehong root at quiz lockfile. Ipinapahayag ng root PDF manifest ang docsify-to-pdf 0.0.5; iniulat din ng registry na 0.0.5 ang pinakabagong bersyon, ngunit hindi nito pinatutunayang ligtas ang transitive graph nito o ang pagpapatakbo ng PDF. Hindi pa nareresolba ang pagkabigo nito sa audit.

| Dependency ng quiz na iniulat ng npm outdated | Kasalukuyan | Ninanais | Pinakabago sa registry |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Hindi pinagtibay ang compiler 3.6 RC at Vue I18n 12 alpha. Mga karagdagang kandidato para sa pangunahing bersyon ang Router 5 at ESLint 10; hindi sila tahimik na in-upgrade o ipinakitang nasubukan sa pagpapatunay gamit ang Router 4 / at ESLint 9. Natugunan ang lahat ng umiiral na ipinahayag na saklaw. Ang tanging naka-install na Python package na iniulat na luma ay mpmath 1.3.0 kumpara sa 1.4.1; kailangan ng naka-install na SymPy ang `mpmath>=1.1.0,<1.4`, kaya malalabag ang limitasyong iyon kung basta ito ia-upgrade.

**Hindi na ginagamit/mga inalis na interface na muling ginamit:** sklearn `multi_class`; pandas kada oras `H` at `as_matrix`; NumPy `np.float`; halo-halong uri `corr`; seaborn `FacetGrid(size=...)` at ayon sa posisyon `lineplot`; TextBlob `translate`; mga legacy na kontrata ng pag-reset ng Gym/at hakbang/at pag-render. Walang `mean_squared_error(squared=...)` tawag na umiiral sa siniyasat na mga source ng English time series, kaya walang ginawang haka-hakang kapalit.

**Browser/mga dependency ng CDN:** Naobserbahan sa runtime ang Docsify 4.13.1. Tinutukoy ng cuisine HTML ang ONNX Runtime Web 1.9.0. Na-load ng aktuwal na browser application ang runtime na iyon/at modelo, tinanggihan ang walang laman na pagpili, at ibinalik ang japanese para sa soy sauce, na tumutugma sa native na ONNX inference. Hindi pinatutunayan ng mga smoke check na ito ang lahat ng kombinasyon, katumpakan, integridad ng CDN, o suporta sa mga susunod na bersyon ng browser.

### B. Talaan ng pagpapatakbo ng mga orihinal na notebook

Ito ang mga kinalabasan ng orihinal na baseline, hindi mga bagong kabuuan pagkatapos ng magkakahiwalay na pag-aayos. Sukat ng proseso ng bawat notebook ang mga tagal, hindi pinagsama-samang oras ng aktuwal na pagpapatakbo.

| Notebook | Kinalabasan ng baseline | Segundo |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | nabigo | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | naharang—hindi available ang R | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | pumasa | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | pumasa | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | naharang—hindi available ang R | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | pumasa | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | pumasa | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | naharang—hindi available ang R | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | pumasa | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | pumasa | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | naharang—hindi available ang R | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | pumasa | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | nabigo | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | pumasa | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | pumasa | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | naharang—hindi available ang R | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | pumasa | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | pumasa | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | naharang—hindi available ang R | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | nabigo | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | pumasa | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | naharang—hindi available ang R | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | pumasa | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | pumasa | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | pumasa | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | pumasa | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | naharang—hindi available ang R | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | nabigo | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | pumasa | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | naharang—hindi available ang R | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | nabigo | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | nabigo | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | nabigo | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | nabigo | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | nabigo | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | nabigo | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | nabigo | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | nabigo | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | nabigo | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | nabigo | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | pumasa | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | nabigo | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | pumasa | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | nabigo | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | nabigo | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | nabigo | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | nabigo | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | nabigo | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | nabigo | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | nabigo | 41.7 |
| `PyTorch_Fundamentals.ipynb` | pumasa | 18.6 |

Inimbentaryo rin ang siyam na Rmd source ngunit hindi ni-render. Nananatiling pribado ang mga orihinal na error, babala, at isinagawang kopya. May ilang orihinal na notebook na panloob na nagtatago ng mga babala, kaya hindi kumpleto ang pagkuha sa mga babala. Hindi/muling binansagan bilang matagumpay na pag-aayos ng mga babala sa mga Jupyter event loop ng Windows at mga hindi nakamamatay na babala ng modelo.

### C. Mga panlabas na target na nagbabalik ng 404/410 sa baseline

Snapshot ang HTTP status, hindi patunay ng permanenteng pagreretiro. Ipinapakita bilang code ang mga URL upang hindi ilahad ng apendiks na ito ng ebidensiya ang mga alam nang sirang destinasyon bilang inirerekomendang mga link sa pag-aaral. Pinalitan ang labing-isang retiradong target ng R quiz sa #1099; kailangan pa ring isaayos/at muling beripikahin ang mga natitirang target ng baseline.

| Status | Orihinal na target |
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

Apat na nawawalang panloob na sanggunian ang dalawang path ng larawan ng regression R notebook (`../images/slope.png`, `../images/calculation.png`) at ang nawawalang `https://` sa URL ng janitor sa R notebook at Rmd. #Saklaw ng 1048 ang mga ito at ang mga kaugnay na path mula sa naunang aralin; hindi ito itinuring na naisama na.

### D. Mga pamilya ng reproducible na command at mga limitasyon

Nakatala sa mga napanatiling session script ang eksaktong mga argumento at ang paghahanda ng mga disposable na kopya. Mga pamilya ng command ang sumusunod, hindi pahayag na matagumpay ang bawat opsyonal na pagpapatakbo.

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

Matagumpay na naipasa ng mga command sa quiz sa itaas ang mga pagsusuri sa bagong graph; dalawang beses na naipasa ang production asset test. Matagumpay ding naipasa ang nakadokumentong `/ml-test/` build na may base path at browser route. Hindi pangkalahatang pagsubok sa Vite ang lumang frozen na proxy harness ng PR-1089, at hindi ito iniharap bilang matagumpay na pagsubok sa bagong application.

Pag-uuri ng mga kandidato/gumamit ng mga disposable na kopya ang mga reinforcement execution. Hindi isinama ang mga command sa pag-install upang maiwasang baguhin ang pinagsasaluhang kapaligiran ng validation; pinanatili ng mga mixed na installation/import cell ang mga import ng mga ito. Hindi pinaikli ang mga training loop. Ang unang pagkabigo ng Gym dahil nilaktawan ang import at ang timeout ng Q-learning dahil sa maikling badyet ay mga naitama nang isyu sa badyet ng harness;/magkakahiwalay na nakatala ang mga resulta ng huling buong pagpapatakbo, at hindi binura ang mga ito.

Nang maglaon, matagumpay na naipasa ng sentiment solution ang lahat ng anim na cell matapos ihanda ang lokal na aklat na Project Gutenberg 1342 na nasa pampublikong domain at i-install ang resource ng NLTK `punkt_tab` Ang lokal na fixture na iyon ay hindi isinama sa commit at naiiba sa matagumpay na kahilingan sa panlabas na serbisyo ng pagsasalin, na nalimitahan ng rate.

Nabigo ang root npm audit; ang pag-render ng R/ay nananatiling hindi kumpleto, gayundin ang mga pagpapatakbo ng kernel, pagbuo ng container, buong hotel-review solution, at iisang pinag-isang muling pagpapatakbo ng lahat ng nilalaman matapos ang mga pag-aayos. Dahil sa mga kakulangang ito, hindi maaaring sabihing maayos ang lahat o naayos na ang lahat ng isyu sa seguridad.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->