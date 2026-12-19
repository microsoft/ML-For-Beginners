# Järelsõna: masinõpe pärismaailmas


![Masinõpe pärismaailmas sketšmärkmikus](../../../../translated_images/et/ml-realworld.26ee274671615577.webp)
> Sketšmärkmiku autor [Tomomi Imura](https://www.twitter.com/girlie_mac)

Selles õppekavas õppisite andmete treeninguks ettevalmistamise ja masinõppemudelite loomise kohta palju. Koostasite terve rea klassikalisi regressiooni-, klasterdamis-, klassifitseerimis-, loomuliku keele töötluse ja aegridade mudeleid. Palju õnne! Nüüd võite mõelda, milleks seda kõike vaja on... Millised on nende mudelite rakendused pärismaailmas?

Kuigi tehisintellekt, mis kasutab tavaliselt süvaõpet, on pälvinud tööstuses palju tähelepanu, leidub klassikalistel masinõppemudelitel endiselt väärtuslikke rakendusi. Võib-olla kasutate mõnda neist juba praegu! Selles õppetunnis uurite, kuidas kaheksa eri tööstusharu ja valdkonda kasutavad seda tüüpi mudeleid, et muuta oma rakendused kasutajate jaoks tõhusamaks, töökindlamaks, nutikamaks ja väärtuslikumaks.

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Rahandus

Finantssektor pakub masinõppele palju võimalusi. Paljud selles valdkonnas esinevad probleemid sobivad masinõppe abil modelleerimiseks ja lahendamiseks.

### Krediitkaardipettuste tuvastamine

Õppisime [K-keskmiste klasterdamise](../../5-Clustering/2-K-Means/README.md) kohta varem kursusel, aga kuidas saab seda kasutada krediitkaardipettustega seotud probleemide lahendamiseks?

K-keskmiste klasterdamine tuleb kasuks krediitkaardipettuste tuvastamise meetodis, mida nimetatakse **kõrvalekallete tuvastamiseks**. Kõrvalekalded ehk andmestiku vaatluste hälbed võivad näidata, kas krediitkaarti kasutatakse tavapäraselt või toimub midagi ebatavalist. Nagu allpool lingitud artiklis näidatakse, saab krediitkaardiandmeid sortida K-keskmiste klasterdamise algoritmi abil ja määrata iga tehingu klastrisse selle põhjal, kui suurel määral see kõrvalekalle näib olevat. Seejärel saab hinnata kõige riskantsemaid klastreid, et eristada petturlikke tehinguid seaduslikest.
[Viide](https://ijariie.com/manuscript/4783)

### Varahaldus

Varahalduse puhul korraldab isik või ettevõte klientide nimel investeeringuid. Nende ülesanne on vara pikas perspektiivis säilitada ja kasvatada, seega on oluline valida hästi tootvad investeeringud.

Üks viis konkreetse investeeringu tootluse hindamiseks on statistiline regressioon. [Lineaarne regressioon](../../2-Regression/1-Tools/README.md) on kasulik vahend selle mõistmiseks, kuidas fond mõne võrdlusalusega võrreldes toimib. Samuti saame järeldada, kas regressiooni tulemused on statistiliselt olulised või kui palju need mõjutaksid kliendi investeeringuid. Analüüsi saab veelgi laiendada mitmese regressiooniga, mis võimaldab arvesse võtta täiendavaid riskitegureid. Näite sellest, kuidas see konkreetse fondi puhul toimib, leiate allpool olevast artiklist, kus hinnatakse fondi tootlust regressiooni abil.
[Viide](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Haridus

Haridusvaldkond on samuti väga huvitav masinõppe rakendusala. Lahendamist väärivaid probleeme on palju, näiteks eksamitel või esseedes petmise tuvastamine ning tahtliku või tahtmatu kallutatuse ohjamine hindamisprotsessis.

### Õpilaste käitumise ennustamine

[Coursera](https://www.coursera.org/), veebipõhiste avatud kursuste pakkujal, on suurepärane tehnoloogiablogi, kus arutletakse paljude insenertehniliste valikute üle. Selles juhtumiuuringus joonistasid nad regressioonijoone, et uurida, kas madala NPS-i (soovitusindeksi) skoori ja kursusel püsimise või katkestamise vahel on seos.
[Viide](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Kallutatuse vähendamine

[Grammarly](https://grammarly.com), kirjutamisassistent, mis kontrollib õigekirja- ja grammatikavigu, kasutab keerukaid [loomuliku keele töötluse süsteeme](../../6-NLP/README.md) kogu oma tootevalikus. Ettevõte avaldas oma tehnoloogiablogis huvitava juhtumiuuringu selle kohta, kuidas nad tegelesid soolise kallutatusega masinõppes, millest õppisite meie [õigluse sissejuhatavas õppetunnis](../../1-Introduction/3-fairness/README.md).
[Viide](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Jaekaubandus

Jaekaubandus saab masinõppest kindlasti kasu, olgu selleks siis parema kliendikogemuse loomine või laovarude optimaalsel viisil täiendamine.

### Kliendikogemuse isikupärastamine

Wayfairi, kodukaupu, näiteks mööblit müüva ettevõtte jaoks on ülioluline aidata klientidel leida nende maitsele ja vajadustele vastavad tooted. Selles artiklis kirjeldavad ettevõtte insenerid, kuidas nad kasutavad masinõpet ja loomuliku keele töötlust, et „tuua klientideni õiged tulemused“. Märkimisväärselt on nende päringukavatsuste mootor loodud nii, et see kasutab olemite eraldamist, klassifikaatorite treenimist, omaduste ja arvamuste eraldamist ning klientide arvustuste meelestatuse märgendamist. See on klassikaline näide loomuliku keele töötluse kasutamisest veebikaubanduses.
[Viide](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Laovarude haldamine

Uuenduslikud ja paindlikud ettevõtted, nagu [StitchFix](https://stitchfix.com), rõivaid tarbijatele saadetav kastiteenus, toetuvad soovituste andmisel ja laovarude haldamisel suurel määral masinõppele. Nende stilistide ja kaupmeeskonnad teevad tihedat koostööd: „Üks meie andmeteadlastest katsetas geneetilist algoritmi ja rakendas seda rõivastele, et ennustada, milline veel olematu rõivaese võiks edukaks osutuda. Tutvustasime seda kaupmeeskonnale ja nüüd saavad nad seda tööriistana kasutada.“
[Viide](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Tervishoid

Tervishoiusektor saab masinõpet kasutada teadustöö ülesannete optimeerimiseks ning ka logistiliste probleemide lahendamiseks, näiteks patsientide korduva haiglasse sattumise vähendamiseks või haiguste leviku tõkestamiseks.

### Kliiniliste uuringute haldamine

Toksilisus kliinilistes uuringutes on ravimitootjatele suur murekoht. Kui suur toksilisus on talutav? Selles uuringus viis erinevate kliiniliste uuringute meetodite analüüs uue lähenemisviisi väljatöötamiseni, mille abil ennustada kliiniliste uuringute tulemuste tõenäosust. Täpsemalt suutsid nad kasutada juhuslikku metsa, et luua [klassifikaator](../../4-Classification/README.md) mis suudab eristada ravimite rühmi.
[Viide](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Patsientide korduva haiglasse sattumise haldamine

Haiglaravi on kulukas, eriti kui patsiendid peavad uuesti haiglasse sattuma. Selles artiklis käsitletakse ettevõtet, mis kasutab masinõpet korduva haiglaravi tõenäosuse ennustamiseks [klasterdamisalgoritmide](../../5-Clustering/README.md) abil. Need klastrid aitavad analüütikutel „avastada selliseid korduva haiglaravi rühmi, millel võib olla ühine põhjus“.
[Viide](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Haiguste haldamine

COVID-19 pandeemia ajal võrdlesid teadlased juhtumite prognoosimiseks SIR-, lineaarse regressiooni, logistilise funktsiooni ja ARIMA mudeleid.
[Viide](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ökoloogia ja roheline tehnoloogia

Loodus ja ökoloogia koosnevad paljudest tundlikest süsteemidest, milles loomade ja looduse vastastikmõju on oluline. Neid süsteeme tuleb täpselt mõõta ning midagi juhtudes, näiteks metsatulekahju või loomapopulatsiooni vähenemise korral, asjakohaselt tegutseda.

### Metsade haldamine

Õppisite [tugevdusõppe](../../8-Reinforcement/README.md) kohta varasemates õppetundides. Sellest võib looduses toimuvate mustrite ennustamisel palju kasu olla. Eelkõige saab seda kasutada ökoloogiliste probleemide, näiteks metsatulekahjude ja invasiivsete liikide leviku jälgimiseks. Kanadas kasutas teadlaste rühm tugevdusõpet satelliidipiltide põhjal metsatulekahjude dünaamika mudelite loomiseks. Uuenduslikku „ruumiliselt leviva protsessi (SSP)“ abil kujutasid nad metsatulekahju ette kui „maastiku mis tahes ruudustikus asuvat agenti“. „Tulekahju võimalike tegevuste hulka igas asukohas ja ajahetkel kuulub põhja, lõuna, ida või lääne suunas levimine või levimata jätmine.“

See lähenemisviis pöörab ümber tavapärase tugevdusõppe seadistuse, kuna vastava Markovi otsustusprotsessi dünaamika (MDP) on vahetu metsatulekahju leviku teadaolev funktsioon.“ Lisateavet selle rühma kasutatud klassikaliste algoritmide kohta leiate allolevalt lingilt.
[Viide](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Loomade liikumise tajumine

Kuigi süvaõpe on loomade liikumise visuaalses jälgimises revolutsiooni tekitanud, (saate siin ise luua [jääkarude jälgija](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) siin), on klassikalisel masinõppel selles ülesandes endiselt oma koht.

Põllumajandusloomade liikumist jälgivad andurid ja asjade internet kasutavad seda tüüpi visuaalset töötlust, kuid andmete eeltöötlemiseks on kasulikud ka lihtsamad masinõppevõtted. Näiteks jälgiti ja analüüsiti selles artiklis lammaste asendeid mitmesuguste klassifitseerimisalgoritmide abil. Võib-olla tunnete leheküljel 335 ära ROC-kõvera.
[Viide](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Energiahaldus
  
Meie õppetundides, mis käsitlesid [aegridade prognoosimist](../../7-TimeSeries/README.md), kasutasime nutikate parkimisautomaatide näidet, et linna tulusid pakkumise ja nõudluse mõistmise abil suurendada. Selles artiklis kirjeldatakse üksikasjalikult, kuidas klasterdamine, regressioon ja aegridade prognoosimine aitasid nutikate arvestite andmete põhjal Iirimaa tulevast energiatarbimist ennustada.
[Viide](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Kindlustus

Kindlustussektor kasutab masinõpet samuti elujõuliste finants- ja aktuaarmudelite loomiseks ning optimeerimiseks. 

### Volatiilsuse haldamine

Elukindlustuse pakkuja MetLife räägib avameelselt sellest, kuidas nad oma finantsmudelite volatiilsust analüüsivad ja vähendavad. Selles artiklis näete binaarse ja ordinaalse klassifitseerimise visualiseeringuid. Samuti leiate sealt prognooside visualiseeringuid.
[Viide](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (arhiveeritud koopia)

## 🎨 Kunst, kultuur ja kirjandus

Kunstivaldkonnas, näiteks ajakirjanduses, leidub palju huvitavaid probleeme. Võltsuudiste tuvastamine on suur probleem, sest on tõestatud, et need mõjutavad inimeste arvamusi ja võivad isegi demokraatiaid kukutada. Muuseumid saavad masinõppest kasu samuti, olgu selleks esemetevaheliste seoste leidmine või ressursside planeerimine.

### Võltsuudiste tuvastamine

Võltsuudiste tuvastamisest on tänapäeva meedias saanud kassi-hiire mäng. Selles artiklis soovitavad teadlased katsetada süsteemi, mis ühendab mitu meie õpitud masinõppevõtet, ning võtta kasutusele parim mudel: „See süsteem kasutab andmetest tunnuste eraldamiseks loomuliku keele töötlust ning seejärel kasutatakse neid tunnuseid masinõppe klassifikaatorite (nt Naive Bayes, tugivektormasin (SVM), juhuslik mets (RF), stohhastiline gradiendi laskumine (SGD)ja logistiline regressioon(LR)."
[Viide](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

See artikkel näitab, kuidas eri masinõppevaldkondade ühendamine võib anda huvitavaid tulemusi, mis aitavad peatada võltsuudiste levikut ja neist tulenevat tegelikku kahju; antud juhul ajendas seda COVID-ravi kohta levivate kuulujuttude levik, mis kutsus esile rahvamassi vägivalla.

### Masinõpe muuseumides

Muuseumid on tehisintellekti revolutsiooni lävel: tehnoloogia arenedes muutub kollektsioonide kataloogimine ja digiteerimine ning esemetevaheliste seoste leidmine üha lihtsamaks. Sellised projektid nagu [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) aitavad avada ligipääsmatute kogude, näiteks Vatikani arhiivi saladusi. Kuid ka muuseumide äritegevus saab masinõppemudelitest kasu.

Näiteks lõi Chicago kunstiinstituut mudeleid, et ennustada, mis külastajaid huvitab ja millal nad näitusi külastavad. Eesmärk on pakkuda iga muuseumikülastuse ajal isikupärastatud ja optimeeritud külastuskogemust. „2017. majandusaastal ennustas mudel külastatavust ja sissepääsude arvu üheprotsendilise täpsusega,“ ütleb Chicago kunstiinstituudi vanemasepresident Andrew Simnick.
[Viide](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Turundus

### Klientide segmenteerimine

Kõige tõhusamad turundusstrateegiad sihivad kliente eri viisidel, lähtudes erinevatest rühmitustest. Klasteranalüüs aitab tuvastada kliendirühmi, kellele turundust täpsemalt suunata. Lisateavet leiate sellest [turunduse klasteranalüüsi ülevaatest](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Väljakutse

Leidke veel üks valdkond, mis saab kasu mõnest selles õppekavas õpitud tehnikast, ja uurige, kuidas seal masinõpet kasutatakse.

## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Kordamine ja iseseisev õpe

Wayfairi andmeteaduse meeskonnal on mitu huvitavat videot selle kohta, kuidas nad oma ettevõttes masinõpet kasutavad. Tasub [nendega tutvuda](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Ülesanne

[Masinõppe aardejaht](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->