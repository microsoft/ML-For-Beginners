# Pabaigai: mašininis mokymasis realiame pasaulyje


![Mašininio mokymosi realiame pasaulyje santrauka vizualinių užrašų forma](../../../../translated_images/lt/ml-realworld.26ee274671615577.webp)
> Vizualinius užrašus sukūrė [Tomomi Imura](https://www.twitter.com/girlie_mac)

Šioje mokymo programoje išmokote daugybę būdų paruošti duomenis mokymui ir kurti mašininio mokymosi modelius. Sukūrėte keletą klasikinių regresijos, klasterizavimo, klasifikavimo, natūraliosios kalbos apdorojimo ir laiko eilučių modelių. Sveikiname! Dabar jums gali kilti klausimas, kam visa tai skirta... kaip šie modeliai taikomi realiame pasaulyje?

Nors pramonėje daug dėmesio sulaukė dirbtinis intelektas, kuriame dažniausiai naudojamas gilusis mokymasis, klasikiniai mašininio mokymosi modeliai taip pat turi vertingų taikymo sričių. Galbūt kai kuriomis iš jų naudojatės jau šiandien! Šioje pamokoje sužinosite, kaip aštuonios skirtingos pramonės šakos ir dalykinės sritys naudoja šių tipų modelius, kad jų programos būtų našesnės, patikimesnės, išmanesnės ir naudingesnės naudotojams.

## [Testas prieš pamoką](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finansai

Finansų sektoriuje yra daug galimybių taikyti mašininį mokymąsi. Daugelį šios srities problemų galima modeliuoti ir spręsti pasitelkiant ML.

### Kreditinių kortelių sukčiavimo aptikimas

Anksčiau kurse sužinojome apie [k-means klasterizavimą](../../5-Clustering/2-K-Means/README.md) bet kaip jį galima pritaikyti su kreditinių kortelių sukčiavimu susijusioms problemoms spręsti?

K-means klasterizavimas praverčia taikant kreditinių kortelių sukčiavimo aptikimo metodą, vadinamą **nuokrypių aptikimu**. Nuokrypiai arba duomenų rinkinio stebėjimų nukrypimai gali parodyti, ar kreditinė kortelė naudojama įprastai, ar vyksta kas nors neįprasto. Toliau pateiktame straipsnyje parodyta, kaip kreditinių kortelių duomenis galima suskirstyti naudojant k-means klasterizavimo algoritmą ir kiekvieną operaciją priskirti klasteriui pagal tai, kiek ji atrodo kaip nuokrypis. Tada galima įvertinti rizikingiausius klasterius ir nustatyti, kurios operacijos yra apgaulingos, o kurios teisėtos.
[Šaltinis](https://ijariie.com/manuscript/4783)

### Turto valdymas

Turto valdymo srityje asmuo ar įmonė tvarko klientų investicijas. Jų užduotis – išsaugoti ir ilgainiui didinti turtą, todėl būtina pasirinkti gerai veikiančias investicijas.

Vienas iš būdų įvertinti konkrečios investicijos rezultatus – statistinė regresija. [Tiesinė regresija](../../2-Regression/1-Tools/README.md) yra vertingas įrankis, padedantis suprasti, kaip fondas veikia, palyginti su tam tikru etalonu. Taip pat galime nustatyti, ar regresijos rezultatai yra statistiškai reikšmingi ir kokį poveikį jie galėtų turėti kliento investicijoms. Analizę galima dar labiau išplėsti naudojant daugialypę regresiją, kurioje atsižvelgiama į papildomus rizikos veiksnius. Toliau pateiktame straipsnyje apie fondo rezultatų vertinimą naudojant regresiją rasite konkretaus fondo pavyzdį.
[Šaltinis](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Švietimas

Švietimo sektorius taip pat yra labai įdomi sritis, kurioje galima taikyti ML. Čia esama įdomių problemų, kurias reikia spręsti, pavyzdžiui, aptikti sukčiavimą per testus ar rašant esė arba valdyti tyčinį ar netyčinį šališkumą vertinimo procese.

### Mokinių elgesio prognozavimas

[Coursera](https://www.coursera.org/), atviruosius internetinius kursus teikianti platforma, savo technologijų tinklaraštyje aptaria daugybę inžinerinių sprendimų. Šiame atvejo tyrime jie nubraižė regresijos tiesę, kad išnagrinėtų, ar yra ryšys tarp žemo NPS (grynojo rekomendavimo balo) įvertinimo ir kurso lankymo tęstinumo arba nutraukimo.
[Šaltinis](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Šališkumo mažinimas

[Grammarly](https://grammarly.com), rašymo pagalbinė priemonė, tikrinanti rašybos ir gramatikos klaidas, savo produktuose naudoja pažangias [natūraliosios kalbos apdorojimo sistemas](../../6-NLP/README.md) . Savo technologijų tinklaraštyje jie paskelbė įdomų atvejo tyrimą apie tai, kaip sprendė lyčių šališkumo problemą mašininiame mokymesi, apie kurią sužinojote mūsų [įvadinėje sąžiningumo pamokoje](../../1-Introduction/3-fairness/README.md).
[Šaltinis](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Mažmeninė prekyba

Mažmeninės prekybos sektorius tikrai gali pasinaudoti ML – nuo geresnės klientų patirties kūrimo iki optimalaus atsargų kaupimo.

### Kliento kelionės personalizavimas

„Wayfair“ – namų apyvokos prekių, pavyzdžiui, baldų, pardavėjos – prioritetas yra padėti klientams rasti jų skonį ir poreikius atitinkančius produktus. Šiame straipsnyje bendrovės inžinieriai aprašo, kaip jie naudoja ML ir NLP, kad „klientams pateiktų tinkamus rezultatus“. Pažymėtina, kad jų „Query Intent Engine“ sukurta taip, kad būtų naudojamas esybių išskyrimas, klasifikatorių mokymas, objektų ir nuomonių išskyrimas bei klientų atsiliepimų sentimentų žymėjimas. Tai klasikinis NLP taikymo internetinėje mažmeninėje prekyboje pavyzdys.
[Šaltinis](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Atsargų valdymas

Inovatyvios ir lanksčios įmonės, tokios kaip [StitchFix](https://stitchfix.com), drabužius vartotojams siunčianti prenumeratos dėžutės paslauga, rekomendacijoms ir atsargoms valdyti labai pasikliauja ML. Jų stilistų ir prekybos komandos iš tiesų dirba kartu: „Vienas iš mūsų duomenų mokslininkų išbandė genetinį algoritmą ir pritaikė jį drabužiams, kad prognozuotų, koks neegzistuojantis drabužis galėtų būti sėkmingas. Parodėme tai prekių komandai, o dabar jie gali naudoti šį įrankį.“
[Šaltinis](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Sveikatos priežiūra

Sveikatos priežiūros sektoriuje ML galima pasitelkti tyrimų užduotims optimizuoti, taip pat logistikos problemoms spręsti, pavyzdžiui, pakartotiniam pacientų hospitalizavimui mažinti ar ligų plitimui stabdyti.

### Klinikinių tyrimų valdymas

Klinikinių tyrimų toksiškumas kelia didelį susirūpinimą vaistų gamintojams. Koks toksiškumo lygis yra priimtinas? Šiame tyrime išanalizavus įvairius klinikinių tyrimų metodus buvo sukurtas naujas būdas prognozuoti klinikinių tyrimų baigčių tikimybę. Visų pirma, naudojant atsitiktinių miškų metodą buvo sukurtas [klasifikatorius](../../4-Classification/README.md) , galintis atskirti vaistų grupes.
[Šaltinis](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Pakartotinio pacientų hospitalizavimo valdymas

Ligoninės paslaugos brangios, ypač kai pacientus tenka hospitalizuoti pakartotinai. Šiame straipsnyje aptariama įmonė, kuri ML algoritmais prognozuoja pakartotinio hospitalizavimo tikimybę naudodama [klasterizavimo](../../5-Clustering/README.md) algoritmus. Šie klasteriai padeda analitikams „atrasti pakartotinio hospitalizavimo grupes, kurių priežastis gali būti bendra“.
[Šaltinis](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Ligų valdymas

COVID-19 pandemijos metu mokslininkai palygino SIR, tiesinės regresijos, logistinės funkcijos ir ARIMA modelius, kad prognozuotų užsikrėtimo atvejus.
[Šaltinis](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ekologija ir žaliosios technologijos

Gamtoje ir ekologijoje veikia daug jautrių sistemų, kuriose svarbi gyvūnų ir gamtos sąveika. Svarbu gebėti tiksliai išmatuoti šias sistemas ir tinkamai reaguoti, jei kas nors nutinka, pavyzdžiui, kyla miško gaisras arba sumažėja gyvūnų populiacija.

### Miškų valdymas

Ankstesnėse pamokose sužinojote apie [mokymąsi pastiprinimu](../../8-Reinforcement/README.md) . Jis gali būti labai naudingas bandant prognozuoti gamtos reiškinių dėsningumus. Visų pirma, jį galima naudoti ekologinėms problemoms, tokioms kaip miškų gaisrai ir invazinių rūšių plitimas, stebėti. Kanadoje mokslininkų grupė, naudodama mokymąsi pastiprinimu, iš palydovinių vaizdų sukūrė miško gaisrų dinamikos modelius. Taikydami novatorišką „erdvinio plitimo proceso (SSP)“ metodą, jie miško gaisrą įsivaizdavo kaip „agentą bet kuriame kraštovaizdžio langelyje“. „Bet kuriuo laiko momentu gaisras iš savo buvimo vietos gali plisti į šiaurę, pietus, rytus ar vakarus arba visai neplisti.“

Šis metodas apverčia įprastą mokymosi pastiprinimu sąranką, nes atitinkamo Markovo sprendimų proceso dinamika (MDP) yra žinoma tiesioginio gaisro plitimo funkcija.“ Daugiau apie klasikinius šios grupės naudotus algoritmus skaitykite toliau pateiktoje nuorodoje.
[Šaltinis](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Gyvūnų judėjimo stebėjimas

Nors gilusis mokymasis sukėlė revoliuciją vizualiai stebint gyvūnų judėjimą (galite patys sukurti [baltųjų lokių stebėjimo sistemą](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) čia), tačiau klasikinis ML šioje užduotyje vis dar naudingas.

Ūkinių gyvūnų judėjimui stebėti skirti jutikliai ir daiktų internetas naudoja tokio tipo vaizdo apdorojimą, tačiau duomenims iš anksto apdoroti praverčia ir paprastesni ML metodai. Pavyzdžiui, šiame straipsnyje avių pozos buvo stebimos ir analizuojamos naudojant įvairius klasifikavimo algoritmus. 335 puslapyje galite atpažinti ROC kreivę.
[Šaltinis](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Energijos valdymas
  
Pamokose apie [laiko eilučių prognozavimą](../../7-TimeSeries/README.md), aptarėme išmaniųjų stovėjimo parkomatų koncepciją, kuri miestui padėtų gauti pajamų atsižvelgiant į pasiūlą ir paklausą. Šiame straipsnyje išsamiai aptariama, kaip klasterizavimas, regresija ir laiko eilučių prognozavimas kartu padėjo numatyti būsimą energijos suvartojimą Airijoje, remiantis išmaniaisiais skaitikliais.
[Šaltinis](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Draudimas

Draudimo sektorius taip pat naudoja ML perspektyviems finansiniams ir aktuariniams modeliams kurti bei optimizuoti. 

### Nepastovumo valdymas

Gyvybės draudimo paslaugų teikėja „MetLife“ atvirai pasakoja, kaip analizuoja ir mažina savo finansinių modelių nepastovumą. Šiame straipsnyje pastebėsite dvejetainės ir ranginės klasifikacijos vizualizacijas. Taip pat rasite prognozavimo vizualizacijų.
[Šaltinis](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (archyvuota kopija)

## 🎨 Menas, kultūra ir literatūra

Meno srityje, pavyzdžiui, žurnalistikoje, kyla daug įdomių problemų. Melagingų naujienų aptikimas yra didžiulė problema, nes įrodyta, kad jos veikia žmonių nuomonę ir net gali sužlugdyti demokratijas. Muziejams ML taip pat gali būti naudingas – nuo sąsajų tarp artefaktų paieškos iki išteklių planavimo.

### Melagingų naujienų aptikimas

Šiandieninėje žiniasklaidoje melagingų naujienų aptikimas tapo nuolatine kova. Šiame straipsnyje mokslininkai siūlo išbandyti sistemą, apjungiančią keletą mūsų nagrinėtų ML metodų, ir įdiegti geriausią modelį: „Ši sistema pagrįsta natūraliosios kalbos apdorojimu, kuriuo iš duomenų išskiriamos ypatybės, o tada jos naudojamos mašininio mokymosi klasifikatoriams, pavyzdžiui, Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)ir Logistic Regression(LR)."
[Šaltinis](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Šiame straipsnyje parodyta, kad skirtingų ML sričių metodų derinimas gali duoti įdomių rezultatų ir padėti sustabdyti melagingų naujienų plitimą bei jų daromą realią žalą; šiuo atveju paskata buvo gandų apie COVID gydymą sklaida, sukėlusi minios smurtą.

### ML muziejuose

Muziejai atsidūrė ant dirbtinio intelekto revoliucijos slenksčio: tobulėjant technologijoms, kolekcijas vis lengviau kataloguoti ir skaitmeninti, taip pat rasti sąsajas tarp artefaktų. Tokie projektai kaip [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) padeda atskleisti tokių neprieinamų kolekcijų, kaip Vatikano archyvai, paslaptis. Tačiau ML modeliai naudingi ir muziejų verslo aspektams.

Pavyzdžiui, Čikagos meno institutas sukūrė modelius, kad prognozuotų, kuo domisi lankytojai ir kada jie lankysis parodose. Tikslas – kiekvieno apsilankymo metu sukurti individualizuotą ir optimizuotą lankytojo patirtį. „2017 finansiniais metais modelis lankomumą ir bilietų pardavimą prognozavo 1 procento tikslumu, – sako Andrew Simnick, vyresnysis Čikagos meno instituto viceprezidentas.“
[Šaltinis](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Rinkodara

### Klientų segmentavimas

Veiksmingiausios rinkodaros strategijos skirtingai taikomos klientams, suskirstytiems į įvairias grupes. Klasterių analizė gali padėti nustatyti klientų grupes, kurioms būtų galima taikyti tikslingesnę rinkodarą. Daugiau apie tai sužinosite šiame [klasterių analizės rinkodaroje apžvalginiame straipsnyje](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Užduotis

Nurodykite kitą sektorių, kuriam naudingi kai kurie šioje mokymo programoje aptarti metodai, ir išsiaiškinkite, kaip jame naudojamas ML.

## [Testas po pamokos](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Apžvalga ir savarankiškas mokymasis

„Wayfair“ duomenų mokslo komanda yra parengusi keletą įdomių vaizdo įrašų apie tai, kaip jų įmonėje naudojamas ML. Verta [juos peržiūrėti](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Užduotis

[ML paieškos lobio medžioklė](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->