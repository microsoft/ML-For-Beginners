# Masinõppe lahenduste loomine vastutustundliku tehisintellektiga
 
![Ülevaade vastutustundlikust tehisintellektist masinõppes visuaalse kokkuvõttena](../../../../translated_images/et/ml-fairness.ef296ebec6afc98a.webp)
> Visuaalse kokkuvõtte autor [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Sissejuhatus

Selles õppekavas hakkad avastama, kuidas masinõpe meie igapäevaelu mõjutab ja võib mõjutada. Juba praegu osalevad süsteemid ja mudelid igapäevastes otsustusprotsessides, näiteks tervishoius diagnooside määramisel, laenude heakskiitmisel või pettuste avastamisel. Seetõttu on oluline, et need mudelid töötaksid hästi ja annaksid usaldusväärseid tulemusi. Nii nagu iga tarkvararakendus, ei vasta ka tehisintellektisüsteemid alati ootustele või võivad anda soovimatuid tulemusi. Seetõttu on oluline osata tehisintellektimudeli käitumist mõista ja selgitada. 

Mõtle, mis võib juhtuda, kui nende mudelite loomiseks kasutatavatest andmetest puuduvad teatud demograafilised rühmad, näiteks rassi, soo, poliitiliste vaadete või usutunnistuse alusel määratletud rühmad, või kui need on andmestikus ebaproportsionaalselt esindatud. Mis juhtub siis, kui mudeli väljundit tõlgendatakse mõnda demograafilist rühma soosivana? Millised on selle tagajärjed rakendusele? Mis juhtub lisaks siis, kui mudel annab ebasoodsa tulemuse ja kahjustab inimesi? Kes vastutab tehisintellektisüsteemi käitumise eest? Neid küsimusi käsitleme selles õppekavas. 

Selles õppetunnis saad sa: 

- teadlikumaks õigluse tähtsusest masinõppes ja õiglusega seotud kahjudest;
- tutvuda erandlike ja ebatavaliste olukordade uurimisega, et tagada töökindlus ja ohutus;
- mõista, miks on oluline kõiki võimestada kaasavaid süsteeme kavandades;
- uurida, kui tähtis on andmete ja inimeste privaatsuse ning turvalisuse kaitsmine;
- näha, kui oluline on tehisintellektimudelite käitumise selgitamiseks läbipaistva süsteemi lähenemisviis;
- mõista, et vastutus on tehisintellektisüsteemide vastu usalduse loomisel hädavajalik;

## Eelteadmised

Eelteadmistena läbige palun õpitee „Vastutustundliku tehisintellekti põhimõtted” ja vaadake allolevat selleteemalist videot:

Lisateavet vastutustundliku tehisintellekti kohta leiate selle [õpitee kaudu](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Microsofti lähenemine vastutustundlikule tehisintellektile](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Video vaatamiseks klõpsake ülaloleval pildil: Microsofti lähenemine vastutustundlikule tehisintellektile

## Õiglus

Tehisintellektisüsteemid peaksid kohtlema kõiki õiglaselt ning vältima sarnaste inimrühmade erinevat kohtlemist. Näiteks kui tehisintellektisüsteemid annavad nõu ravi, laenutaotluste või töölevõtmise kohta, peaksid nad andma samad soovitused kõigile, kellel on sarnased sümptomid, majanduslik olukord või kutsekvalifikatsioon. Me kõik kanname endas kaasa päritud eelarvamusi, mis mõjutavad meie otsuseid ja tegusid. Need eelarvamused võivad ilmneda andmetes, mida kasutame tehisintellektisüsteemide treenimiseks. Selline kallutatus võib vahel tekkida tahtmatult. Sageli on raske teadlikult märgata, millal andmetesse eelarvamusi sisse toome. 

**“Ebaõiglus”** hõlmab negatiivseid mõjusid ehk „kahjusid” inimrühmale, näiteks rassi, soo, vanuse või puude alusel määratletud rühmale. Peamised õiglusega seotud kahjud võib liigitada järgmiselt: 

- **Ressursside jaotamine**, näiteks kui üht sugu või rahvust eelistatakse teisele.
- **Teenuse kvaliteet**. Kui treenite mudelit vaid ühe konkreetse olukorra jaoks, kuid tegelikkus on palju keerukam, võib tulemuseks olla halvasti toimiv teenus. Näiteks ei suutnud üks vedelseebidosaator tumeda nahaga inimesi tuvastada. [Viide](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Halvustamine**. Millegi või kellegi ebaõiglane kritiseerimine ja sildistamine. Näiteks märgistas üks pildituvastustehnoloogia kurikuulsalt tumedanahaliste inimeste pilte gorilladena.
- **Üle- või alaesindatus**. See tähendab, et mõnda rühma ei nähta teatud ametialal ning iga teenus või funktsioon, mis sellist olukorda alal hoiab, aitab kahju põhjustada.
- **Stereotüpiseerimine**. Teatud rühma seostamine etteantud omadustega. Näiteks võib inglise ja türgi keele vaheline tõlkesüsteem teha vigu sõnade tõttu, millel on soolised stereotüüpsed seosed.

![tõlge türgi keelde](../../../../translated_images/et/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> tõlge türgi keelde

![tõlge tagasi inglise keelde](../../../../translated_images/et/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> tõlge tagasi inglise keelde

Tehisintellektisüsteemide kavandamisel ja testimisel peame tagama, et tehisintellekt oleks õiglane ega oleks programmeeritud tegema kallutatud või diskrimineerivaid otsuseid, mida inimestelgi on keelatud teha. Õigluse tagamine tehisintellektis ja masinõppes on endiselt keerukas sotsiaal-tehniline probleem. 

### Töökindlus ja ohutus

Usalduse loomiseks peavad tehisintellektisüsteemid olema töökindlad, ohutud ja järjepidevad nii tavalistes kui ka ootamatutes tingimustes. Oluline on teada, kuidas tehisintellektisüsteemid eri olukordades käituvad, eriti erandjuhtudel. Tehisintellektil põhinevate lahenduste loomisel tuleb põhjalikult läbi mõelda, kuidas toime tulla väga erinevate olukordadega, millega need lahendused kokku puutuvad. Näiteks peab isejuhtiv auto seadma inimeste ohutuse esikohale. Seetõttu peab autot juhtiv tehisintellekt arvestama kõigi võimalike olukordadega, millega auto võib kokku puutuda, näiteks öö, äikesetorm või lumetorm, teele jooksvad lapsed, lemmikloomad, teetööd ja muu. See, kui hästi tehisintellektisüsteem väga erinevates tingimustes töökindlalt ja ohutult toime tuleb, näitab, kui põhjalikult on andmeteadlane või tehisintellekti arendaja süsteemi kavandamisel ja testimisel võimalikke olukordi ette näinud.  

> [🎥 Video vaatamiseks klõpsake siin: töökindlus ja ohutus tehisintellektis](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Kaasatus

Tehisintellektisüsteemid tuleks kavandada nii, et need kaasaksid ja võimestaksid kõiki. Süsteemide kavandamisel ja juurutamisel tuvastavad andmeteadlased ja tehisintellekti arendajad võimalikud takistused ning kõrvaldavad need, et inimesed tahtmatult süsteemist kõrvale ei jääks. Näiteks elab kogu maailmas miljard puudega inimest. Tehisintellekti areng aitab neil oma igapäevaelus hõlpsamini kasutada mitmesugust teavet ja võimalusi. Takistusi kõrvaldades luuakse võimalusi uuendusteks ja selliste tehisintellektitoodete arendamiseks, mis pakuvad kõigile paremat kasutuskogemust. 

> [🎥 Video vaatamiseks klõpsake siin: kaasatus tehisintellektis](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Turvalisus ja privaatsus 

Tehisintellektisüsteemid peaksid olema ohutud ja austama inimeste privaatsust. Inimesed usaldavad vähem süsteeme, mis ohustavad nende privaatsust, teavet või elu. Masinõppemudelite treenimisel kasutame parimate tulemuste saamiseks andmeid. Seejuures tuleb arvestada andmete päritolu ja terviklusega. Näiteks: kas kasutaja esitas andmed või olid need avalikult kättesaadavad? Andmetega töötades on ühtlasi väga oluline arendada tehisintellektisüsteeme, mis suudavad kaitsta konfidentsiaalset teavet ja rünnakutele vastu seista. Tehisintellekti laialdasema levikuga muutub privaatsuse kaitsmine ning olulise isiku- ja äriteabe turvalisuse tagamine üha kriitilisemaks ja keerukamaks. Privaatsuse ja andmeturbe küsimused vajavad tehisintellekti puhul eriti suurt tähelepanu, sest andmetele juurdepääs on tehisintellektisüsteemidele hädavajalik, et teha inimeste kohta täpseid ja põhjendatud ennustusi ning otsuseid. 

> [🎥 Video vaatamiseks klõpsake siin: turvalisus tehisintellektis](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Tööstusharuna oleme teinud suuri edusamme privaatsuse ja turvalisuse vallas, eeskätt tänu sellistele õigusaktidele nagu GDPR (isikuandmete kaitse üldmäärus). 
- Tehisintellektisüsteemide puhul peame siiski tunnistama vastuolu ühelt poolt vajaduse vahel kasutada rohkem isikuandmeid, et muuta süsteemid personaalsemaks ja tõhusamaks, ning teiselt poolt privaatsuse vahel. 
- Nii nagu internetiühendusega arvutite tulekuga, näeme ka praegu tehisintellektiga seotud turvaprobleemide arvu järsku kasvu. 
- Samal ajal oleme näinud, kuidas tehisintellekti kasutatakse turvalisuse parandamiseks. Näiteks põhineb enamik tänapäevaseid viirusetõrjeprogramme praegu tehisintellekti heuristikal. 
- Peame tagama, et meie andmeteaduse protsessid oleksid kooskõlas uusimate privaatsus- ja turvatavadega. 


### Läbipaistvus
Tehisintellektisüsteemid peaksid olema arusaadavad. Läbipaistvuse oluline osa on tehisintellektisüsteemide ja nende komponentide käitumise selgitamine. Tehisintellektisüsteemide paremaks mõistmiseks peavad sidusrühmad aru saama, kuidas ja miks need toimivad, et nad saaksid tuvastada võimalikke jõudlusprobleeme, ohutus- ja privaatsusriske, kallutatust, tõrjuvaid tavasid või soovimatuid tulemusi. Samuti usume, et tehisintellektisüsteemide kasutajad peaksid ausalt ja avatult rääkima sellest, millal, miks ja kuidas nad otsustavad neid rakendada, ning millised on kasutatavate süsteemide piirangud. Näiteks kui pank kasutab tehisintellektisüsteemi tarbijatele laenu andmise otsuste toetamiseks, on oluline tulemusi uurida ja mõista, millised andmed süsteemi soovitusi mõjutavad. Valitsused hakkavad eri tööstusharudes tehisintellekti reguleerima, mistõttu peavad andmeteadlased ja organisatsioonid selgitama, kas tehisintellektisüsteem vastab regulatiivsetele nõuetele, eriti soovimatu tulemuse korral. 

> [🎥 Video vaatamiseks klõpsake siin: läbipaistvus tehisintellektis](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Kuna tehisintellektisüsteemid on väga keerukad, on raske mõista, kuidas need töötavad, ja nende tulemusi tõlgendada. 
- Arusaamatus mõjutab seda, kuidas neid süsteeme hallatakse, töös rakendatakse ja dokumenteeritakse. 
- Veelgi olulisem on, et arusaamatus mõjutab nende süsteemide tulemuste põhjal tehtavaid otsuseid. 

### Vastutus 
 
Tehisintellektisüsteemide kavandajad ja juurutajad peavad vastutama oma süsteemide toimimise eest. Vastutus on eriti oluline tundlike kasutusvaldkondade puhul, näiteks näotuvastustehnoloogia puhul. Hiljuti on nõudlus näotuvastustehnoloogia järele kasvanud, eriti õiguskaitseorganite seas, kes näevad selle võimalikku kasu näiteks kadunud laste leidmisel. Valitsus võib aga neid tehnoloogiaid kasutada ka oma kodanike põhivabaduste ohustamiseks, näiteks võimaldades teatud isikute pidevat jälgimist. Seetõttu peavad andmeteadlased ja organisatsioonid vastutama selle eest, kuidas nende tehisintellektisüsteem üksikisikuid või ühiskonda mõjutab.

[![Juhtiv tehisintellekti uurija hoiatab näotuvastuse abil toimuva massjälgimise eest](../../../../translated_images/et/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Video vaatamiseks klõpsake ülaloleval pildil: hoiatused näotuvastuse abil toimuva massjälgimise eest 

Lõppkokkuvõttes on üks meie põlvkonna suurimaid küsimusi, arvestades et oleme esimene põlvkond, kes toob tehisintellekti ühiskonda, see, kuidas tagada, et arvutid vastutaksid ka edaspidi inimeste ees ning et arvutite kavandajad vastutaksid kõigi teiste ees.

## Mõjuhindamine 

Enne masinõppemudeli treenimist on oluline teha mõjuhindamine, et mõista tehisintellektisüsteemi eesmärki, kavandatud kasutusviisi, juurutamiskohta ja seda, kes süsteemiga suhtleb. See aitab hindaja(d) l või testijatel süsteemi hinnates teada, millega arvestada võimalike riskide ja eeldatavate tagajärgede tuvastamisel.

Mõjuhindamisel keskendutakse järgmistele valdkondadele:

* **Kahjulik mõju üksikisikutele**.  Oluline on olla teadlik piirangutest ja nõuetest, toetamata kasutusviisidest ning teadaolevatest piirangutest, mis takistavad süsteemi toimimist, et tagada, et süsteemi ei kasutataks viisil, mis võib inimesi kahjustada.
* **Andmenõuded**.  Arusaamine sellest, kuidas ja kus süsteem andmeid kasutab, aitab hindajatel uurida, milliste andmenõuetega tuleb arvestada (nt GDPR-i või HIPAA andmekaitse-eeskirjad). Lisaks tuleb uurida, kas andmete allikas või kogus on treenimiseks piisav.
* **Mõju kokkuvõte**.  Koostage loetelu võimalikest kahjudest, mis võivad süsteemi kasutamisel tekkida. Kontrollige kogu masinõppe elutsükli jooksul, kas tuvastatud probleemid on maandatud või lahendatud.
* **Rakendatavad eesmärgid** kõigi kuue põhiprintsiibi puhul. Hinnake, kas iga põhimõtte eesmärgid on täidetud ja kas esineb puudujääke.


## Silumine vastutustundliku tehisintellekti abil  

Nii nagu tarkvararakenduse silumine, on ka tehisintellektisüsteemi silumine vajalik protsess süsteemi probleemide tuvastamiseks ja lahendamiseks. On palju tegureid, mille tõttu mudel ei pruugi ootuspäraselt või vastutustundlikult toimida. Enamik traditsioonilisi mudeli jõudlusmõõdikuid on mudeli jõudluse kvantitatiivsed koondnäitajad, millest ei piisa analüüsimaks, kuidas mudel rikub vastutustundliku tehisintellekti põhimõtteid. Lisaks on masinõppemudel must kast, mistõttu on raske mõista, mis selle tulemusi mõjutab, või selgitada, miks see eksib. Hiljem sellel kursusel õpime kasutama vastutustundliku tehisintellekti töölauda, mis aitab tehisintellektisüsteeme siluda. Töölaud pakub andmeteadlastele ja tehisintellekti arendajatele terviklikku tööriista järgmisteks tegevusteks:

* **Vigade analüüs**.  Mudeli vigade jaotuse tuvastamiseks, kuna see võib mõjutada süsteemi õiglust või töökindlust.
* **Mudeli ülevaade**. Et leida andmekogumite lõikes erinevusi mudeli toimivuses.
* **Andmete analüüs**.  Andmete jaotuse mõistmiseks ning võimaliku andmetes sisalduva kallutatuse tuvastamiseks, mis võib põhjustada probleeme õigluse, kaasatuse ja töökindlusega.
* **Mudeli tõlgendatavus**. Et mõista, mis mõjutab või suunab mudeli ennustusi. See aitab selgitada mudeli käitumist, mis on läbipaistvuse ja vastutuse seisukohalt oluline.


## 🚀 Väljakutse 
 
Et vältida kahju tekkimist juba eos, peaksime: 

- tagama, et süsteemidega töötavate inimeste taustad ja vaatenurgad oleksid mitmekesised; 
- investeerima andmestikesse, mis kajastavad meie ühiskonna mitmekesisust; 
- arendama masinõppe kogu elutsükli vältel paremaid meetodeid vastutustundetu tehisintellekti tuvastamiseks ja parandamiseks selle ilmnemisel; 

Mõelge päriselulistele olukordadele, kus mudeli ebausaldusväärsus ilmneb mudeli loomisel ja kasutamisel. Millega peaksime veel arvestama? 

## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Kordamine ja iseseisev õpe 
 
Selles õppetunnis õppisite masinõppe õigluse ja ebaõigluse mõistete põhialuseid.  
 
Vaadake seda töötuba, et teemadesse põhjalikumalt süveneda: 

- Vastutustundliku tehisintellekti poole püüdlemine: põhimõtete rakendamine praktikas. Autorid: Besmira Nushi, Mehrnoosh Sameki ja Amit Sharma

[![Vastutustundliku tehisintellekti tööriistakast: avatud lähtekoodiga raamistik vastutustundliku tehisintellekti arendamiseks](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Klõpsa ülaloleval pildil, et vaadata videot: Besmira Nushi, Mehrnoosh Sameki ja Amit Sharma „RAI Toolbox: avatud lähtekoodiga raamistik vastutustundliku tehisintellekti arendamiseks“

Loe ka: 

- Microsofti vastutustundliku tehisintellekti ressursikeskus: [Vastutustundliku tehisintellekti ressursid – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsofti FATE-i uurimisrühm: [FATE: õiglus, vastutus, läbipaistvus ja eetika tehisintellektis – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Vastutustundliku tehisintellekti tööriistakasti GitHubi repositoorium](https://github.com/microsoft/responsible-ai-toolbox)

Loe Azure Machine Learningu tööriistade kohta, mis aitavad tagada õiglust:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Ülesanne

[Tutvu RAI Toolboxiga](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->