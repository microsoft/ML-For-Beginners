# Dodatek: strojno učenje v resničnem svetu


![Povzetek strojnega učenja v resničnem svetu v obliki sketchnota](../../../../translated_images/sl/ml-realworld.26ee274671615577.webp)
> Sketchnote je ustvarila oseba [Tomomi Imura](https://www.twitter.com/girlie_mac)

V tem učnem načrtu ste se naučili številnih načinov za pripravo podatkov za učenje in ustvarjanje modelov strojnega učenja. Zgradili ste vrsto klasičnih modelov za regresijo, gručenje, klasifikacijo, obdelavo naravnega jezika in časovne vrste. Čestitamo! Zdaj se morda sprašujete, čemu vse to služi ... Kakšna je uporaba teh modelov v resničnem svetu?

Čeprav je umetna inteligenca, ki običajno uporablja globoko učenje, v industriji vzbudila veliko zanimanja, imajo tudi klasični modeli strojnega učenja še vedno dragocene možnosti uporabe. Nekatere od njih morda uporabljate že danes! V tej lekciji boste spoznali, kako osem različnih panog in strokovnih področij uporablja te vrste modelov za izboljšanje zmogljivosti, zanesljivosti in inteligentnosti svojih aplikacij ter njihove vrednosti za uporabnike.

## [Preverjanje znanja pred lekcijo](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finance

Finančni sektor ponuja številne možnosti za strojno učenje. Številne probleme na tem področju je mogoče modelirati in reševati z uporabo strojnega učenja.

### Odkrivanje goljufij s kreditnimi karticami

V tem učnem načrtu smo spoznali [gručenje k-means](../../5-Clustering/2-K-Means/README.md) Kako pa ga lahko uporabimo za reševanje težav, povezanih z goljufijami s kreditnimi karticami?

Gručenje k-means pride prav pri tehniki odkrivanja goljufij s kreditnimi karticami, imenovani **odkrivanje osamelcev**. Osamelci oziroma odstopanja v opazovanjih v naboru podatkov nam lahko povedo, ali se kreditna kartica uporablja običajno ali pa se dogaja kaj nenavadnega. Kot je prikazano v spodaj povezanem članku, lahko podatke o kreditnih karticah razvrstite z algoritmom gručenja k-means in vsako transakcijo dodelite gruči glede na to, kako izrazito izstopa. Nato lahko ocenite najbolj tvegane gruče in ugotovite, katere transakcije so goljufive in katere legitimne.
[Vir](https://ijariie.com/manuscript/4783)

### Upravljanje premoženja

Pri upravljanju premoženja posameznik ali podjetje upravlja naložbe v imenu svojih strank. Njihova naloga je dolgoročno ohranjati in povečevati premoženje, zato je izbira uspešnih naložb ključnega pomena.

Eden od načinov za ocenjevanje uspešnosti določene naložbe je statistična regresija. [Linearna regresija](../../2-Regression/1-Tools/README.md) je dragoceno orodje za razumevanje uspešnosti sklada glede na določeno referenčno vrednost. Ugotovimo lahko tudi, ali so rezultati regresije statistično značilni oziroma v kolikšni meri bi vplivali na naložbe stranke. Analizo lahko še razširite z uporabo večkratne regresije, pri kateri upoštevate dodatne dejavnike tveganja. Primer uporabe te metode pri določenem skladu najdete v spodnjem članku o ocenjevanju uspešnosti skladov z regresijo.
[Vir](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Izobraževanje

Tudi izobraževalni sektor je zelo zanimivo področje za uporabo strojnega učenja. Med zanimivimi izzivi so odkrivanje goljufanja pri testih ali esejih ter obvladovanje pristranskosti, namerne ali nenamerne, pri ocenjevanju.

### Napovedovanje vedenja učencev

[Coursera](https://www.coursera.org/), ponudnik spletnih odprtih tečajev, ima odličen tehnološki blog, kjer obravnavajo številne inženirske odločitve. V tej študiji primera so prikazali regresijsko premico, da bi raziskali morebitno povezavo med nizko oceno NPS (neto rezultat priporočil) in tem, ali udeleženci ostanejo pri tečaju ali ga opustijo.
[Vir](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Zmanjševanje pristranskosti

[Grammarly](https://grammarly.com), pomočnik pri pisanju, ki preverja pravopisne in slovnične napake, v svojih izdelkih uporablja napredne [sisteme za obdelavo naravnega jezika](../../6-NLP/README.md) . Na svojem tehnološkem blogu so objavili zanimivo študijo primera o tem, kako so obravnavali spolno pristranskost pri strojnem učenju, o kateri ste se učili v naši [uvodni lekciji o pravičnosti](../../1-Introduction/3-fairness/README.md).
[Vir](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Trgovina na drobno

Trgovina na drobno lahko vsekakor izkoristi strojno učenje, tako za izboljšanje nakupne izkušnje kot za optimalno upravljanje zalog.

### Prilagajanje nakupne izkušnje

Za podjetje Wayfair, ki prodaja izdelke za dom, kot je pohištvo, je ključnega pomena, da strankam pomaga najti izdelke, ki ustrezajo njihovemu okusu in potrebam. V tem članku inženirji podjetja opisujejo, kako uporabljajo strojno učenje in obdelavo naravnega jezika za »prikaz ustreznih rezultatov strankam«. Njihov mehanizem za razumevanje namena poizvedb je zasnovan tako, da uporablja prepoznavanje entitet, učenje klasifikatorjev, pridobivanje značilnosti in mnenj ter označevanje sentimenta v ocenah strank. To je klasičen primer uporabe obdelave naravnega jezika v spletni trgovini.
[Vir](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Upravljanje zalog

Inovativna in prilagodljiva podjetja, kot je [StitchFix](https://stitchfix.com), ki strankam pošilja škatle z oblačili, se pri priporočilih in upravljanju zalog močno zanašajo na strojno učenje. Njihove ekipe stilistov dejansko sodelujejo z ekipami za prodajo: »eden od naših podatkovnih znanstvenikov je preizkusil genetski algoritem in ga uporabil za oblačila, da bi napovedal, kateri kos oblačila, ki danes še ne obstaja, bi bil uspešen. To smo predstavili ekipi za prodajo, ki ga zdaj lahko uporablja kot orodje.«
[Vir](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Zdravstvo

Zdravstveni sektor lahko strojno učenje uporabi za optimizacijo raziskovalnih nalog in logističnih težav, kot sta ponovni sprejem bolnikov ali preprečevanje širjenja bolezni.

### Upravljanje kliničnih preskušanj

Toksičnost v kliničnih preskušanjih je za proizvajalce zdravil velik razlog za skrb. Kolikšna stopnja toksičnosti je še sprejemljiva? V tej študiji je analiza različnih metod kliničnih preskušanj privedla do razvoja novega pristopa za napovedovanje verjetnosti izidov kliničnih preskušanj. Natančneje, z naključnim gozdom so lahko ustvarili [klasifikator](../../4-Classification/README.md) ki razlikuje med skupinami zdravil.
[Vir](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Upravljanje ponovnih sprejemov v bolnišnico

Bolnišnično zdravljenje je drago, zlasti kadar je treba bolnike ponovno sprejeti. Ta članek obravnava podjetje, ki s pomočjo algoritmov strojnega učenja napoveduje verjetnost ponovnega sprejema z uporabo algoritmov za [gručenje](../../5-Clustering/README.md) . Te gruče analitikom pomagajo »odkriti skupine ponovnih sprejemov, ki imajo lahko skupen vzrok«.
[Vir](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Upravljanje bolezni

Med pandemijo bolezni COVID-19 so raziskovalci primerjali modele SIR, linearne regresije, logistične funkcije in ARIMA za napovedovanje števila primerov.
[Vir](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ekologija in zelene tehnologije

Narava in ekologija obsegata številne občutljive sisteme, v katerih pridejo v ospredje medsebojni vplivi med živalmi in naravo. Pomembno je, da te sisteme natančno merimo in se ustrezno odzovemo, če se kaj zgodi, na primer gozdni požar ali zmanjšanje živalske populacije.

### Upravljanje gozdov

V prejšnjih lekcijah ste se učili o [učenju s spodbujevanjem](../../8-Reinforcement/README.md) in njegovi uporabnosti pri napovedovanju vzorcev v naravi. Uporabimo ga lahko zlasti za spremljanje ekoloških težav, kot so gozdni požari in širjenje invazivnih vrst. V Kanadi je skupina raziskovalcev uporabila učenje s spodbujevanjem za izdelavo modelov dinamike gozdnih požarov na podlagi satelitskih posnetkov. Z inovativnim »prostorsko razširjajočim se procesom (SSP)« so si gozdni požar predstavljali kot »agenta na kateri koli celici v pokrajini«. »Množica dejanj, ki jih požar lahko izvede z določene lokacije v katerem koli trenutku, vključuje širjenje proti severu, jugu, vzhodu ali zahodu oziroma neširjenje.«

Ta pristop obrne običajno zasnovo učenja s spodbujevanjem, saj je dinamika ustreznega Markovovega odločitvenega procesa (MDP) znana funkcija takojšnjega širjenja gozdnega požara.« Več o klasičnih algoritmih, ki jih je uporabila ta skupina, preberite na spodnji povezavi.
[Vir](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Zaznavanje gibanja živali

Čeprav je globoko učenje povzročilo revolucijo pri vizualnem spremljanju gibanja živali, (lahko tudi sami izdelate [sledilnik polarnih medvedov](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) tukaj), ima pri tej nalogi še vedno svoje mesto tudi klasično strojno učenje.

Senzorji za spremljanje gibanja domačih živali in internet stvari uporabljajo tovrstno vizualno obdelavo, za predobdelavo podatkov pa so uporabne tudi osnovnejše tehnike strojnega učenja. V tem članku so na primer spremljali in analizirali položaje ovac z različnimi klasifikacijskimi algoritmi. Morda boste na strani 335 prepoznali krivuljo ROC.
[Vir](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Upravljanje z energijo
  
V naših lekcijah o [napovedovanju časovnih vrst](../../7-TimeSeries/README.md)smo omenili koncept pametnih parkirnih avtomatov, ki mestu pomagajo ustvarjati prihodke na podlagi razumevanja ponudbe in povpraševanja. Ta članek podrobno opisuje, kako so kombinacija gručenja, regresije in napovedovanja časovnih vrst pomagala napovedati prihodnjo porabo energije na Irskem na podlagi pametnih števcev.
[Vir](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Zavarovalništvo

Zavarovalniški sektor je še eno področje, ki uporablja strojno učenje za izdelavo in optimizacijo vzdržnih finančnih in aktuarskih modelov. 

### Upravljanje volatilnosti

MetLife, ponudnik življenjskega zavarovanja, odkrito opisuje, kako analizirajo in zmanjšujejo volatilnost v svojih finančnih modelih. V tem članku boste opazili vizualizacije binarne in ordinalne klasifikacije. Spoznali boste tudi vizualizacije napovedi.
[Vir](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (arhivirana kopija)

## 🎨 Umetnost, kultura in književnost

V umetnosti, na primer v novinarstvu, je veliko zanimivih problemov. Odkrivanje lažnih novic je velik izziv, saj je dokazano, da vplivajo na mnenje ljudi in lahko celo ogrozijo demokracijo. Tudi muzeji lahko strojno učenje uporabijo za vse, od iskanja povezav med artefakti do načrtovanja virov.

### Odkrivanje lažnih novic

Odkrivanje lažnih novic je v današnjih medijih postalo igra mačke in miši. V tem članku raziskovalci predlagajo, da preizkusimo sistem, ki združuje več tehnik strojnega učenja, o katerih smo se učili, in uvedemo najboljši model: »Ta sistem temelji na obdelavi naravnega jezika za pridobivanje značilnosti iz podatkov, nato pa se te značilnosti uporabijo za učenje klasifikatorjev strojnega učenja, kot so Naivni Bayes, podporni vektorski stroj (SVM), naključni gozd (RF), stohastični gradientni spust (SGD)in logistična regresija(LR)."
[Vir](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Ta članek pokaže, kako lahko združevanje različnih področij strojnega učenja prinese zanimive rezultate, ki pomagajo preprečiti širjenje lažnih novic in resno škodo; v tem primeru je bil povod širjenje govoric o zdravljenju bolezni COVID-19, ki so sprožile nasilje množic.

### Strojno učenje v muzejih

Muzeji so na pragu revolucije umetne inteligence, v kateri sta popisovanje in digitalizacija zbirk ter iskanje povezav med artefakti z napredkom tehnologije vse lažja. Projekti, kot je [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) , pomagajo razkrivati skrivnosti nedostopnih zbirk, kot je Vatikanski arhiv. Toda modeli strojnega učenja koristijo tudi poslovnemu vidiku muzejev.

Umetniški inštitut v Chicagu je na primer izdelal modele za napovedovanje zanimanja občinstva in obiska razstav. Cilj je ob vsakem obisku muzeja ustvariti prilagojeno in optimizirano izkušnjo za obiskovalce. »V proračunskem letu 2017 je model napovedal obisk in število vstopov z natančnostjo do enega odstotka,« pravi Andrew Simnick, višji podpredsednik Umetniškega inštituta.
[Vir](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Trženje

### Segmentacija strank

Najučinkovitejše trženjske strategije nagovarjajo stranke na različne načine glede na različne skupine. Analiza gručenja lahko pomaga prepoznati skupine strank za bolj ciljno usmerjeno trženje. Več si preberite v tem [pregledu analize gručenja v trženju](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Izziv

Določite še en sektor, ki mu koristijo nekatere tehnike, o katerih ste se učili v tem učnem načrtu, in raziščite, kako uporablja strojno učenje.

## [Preverjanje znanja po lekciji](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Ponovitev in samostojno učenje

Ekipa za podatkovno znanost pri Wayfairju je objavila več zanimivih videoposnetkov o uporabi strojnega učenja v podjetju. Vredno si jih je [ogledati](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Naloga

[Lov na primere strojnega učenja](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->