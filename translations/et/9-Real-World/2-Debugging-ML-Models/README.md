# Järelsõna: mudelite silumine masinõppes vastutustundliku tehisintellekti armatuurlaua komponentide abil
 

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/)
 
## Sissejuhatus

Masinõpe mõjutab meie igapäevaelu. Tehisintellekt leiab üha enam kasutust mõnes kõige olulisemas süsteemis, mis mõjutavad meid nii üksikisikutena kui ka ühiskonnana – tervishoius, rahanduses, hariduses ja tööhõives. Näiteks osalevad süsteemid ja mudelid igapäevastes otsustusülesannetes, näiteks tervisediagnooside panemisel või pettuste tuvastamisel. Seetõttu kaasnevad tehisintellekti arenguga ja selle kiirema kasutuselevõtuga ühiskonna muutuvad ootused ning vastuseks üha rangem regulatsioon. Näeme pidevalt valdkondi, kus tehisintellektisüsteemid ei vasta ootustele, tekitavad uusi probleeme ning kus valitsused hakkavad tehisintellektilahendusi reguleerima. Seepärast on oluline neid mudeleid analüüsida, et tagada kõigile õiglased, usaldusväärsed, kaasavad, läbipaistvad ja vastutustundlikud tulemused.

Selles õppekavas vaatleme praktilisi tööriistu, mille abil hinnata, kas mudelil on vastutustundliku tehisintellektiga seotud probleeme. Traditsioonilised masinõppe silumismeetodid põhinevad sageli kvantitatiivsetel arvutustel, näiteks koondtäpsusel või keskmisel veakaol. Mõelge, mis võib juhtuda, kui nende mudelite loomiseks kasutatavatest andmetest puuduvad teatud demograafilised rühmad, näiteks rassi, soo, poliitiliste vaadete või usutunnistuse alusel määratletud rühmad, või kui need rühmad on ebaproportsionaalselt esindatud. Mis saab siis, kui mudeli väljundit tõlgendatakse nii, et see soosib mõnda demograafilist rühma? See võib põhjustada tundlike tunnuserühmade ala- või üleesindatust ning tuua kaasa õigluse, kaasatuse või usaldusväärsusega seotud probleeme. Teine asjaolu on see, et masinõppemudeleid peetakse mustadeks kastideks, mistõttu on raske mõista ja selgitada, mis mõjutab mudeli ennustust. Kõigi nende probleemidega seisavad andmeteadlased ja tehisintellekti arendajad silmitsi siis, kui neil pole piisavaid tööriistu mudeli õigluse või usaldusväärsuse silumiseks ja hindamiseks.

Selles õppetunnis õpid oma mudeleid siluma järgmiste tööriistade abil:

-	**Vigade analüüs**: tuvastada, millistes andmejaotuse osades on mudeli veamäär suur.
-	**Mudeli ülevaade**: teha eri andmekohortide võrdlevat analüüsi, et avastada erinevusi mudeli toimivusmõõdikutes.
-	**Andmeanalüüs**: uurida, kus andmed võivad olla ala- või üleesindatud ja kallutada mudelit üht demograafilist rühma teisele eelistama.
-	**Tunnuste olulisus**: mõista, millised tunnused mõjutavad mudeli ennustusi üldisel või kohalikul tasandil.

## Eeltingimus

Eeltingimusena palun läbige ülevaade [Vastutustundliku tehisintellekti tööriistad arendajatele](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF vastutustundliku tehisintellekti tööriistadest](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Vigade analüüs

Täpsuse mõõtmiseks kasutatavad traditsioonilised mudeli toimivusmõõdikud põhinevad enamasti õigete ja valede ennustuste arvutamisel. Näiteks võib mudeli toimivust pidada heaks, kui selle täpsus on 89% ja veakadu 0,001. Vead ei jaotu alusandmestikus sageli ühtlaselt. Mudeli täpsus võib olla 89%, kuid selguda võib, et andmete eri osades eksib mudel 42% ajast. Sellised veamustrid teatud andmerühmades võivad põhjustada õigluse või usaldusväärsusega seotud probleeme. Oluline on mõista, millistes valdkondades mudel toimib hästi ja millistes mitte. Andmeosad, kus mudelis esineb palju ebatäpsusi, võivad osutuda oluliseks demograafiliseks rühmaks.  

![Mudeli vigade analüüsimine ja silumine](../../../../translated_images/et/ea-error-distribution.117452e1177c1dd8.webp)

RAI armatuurlaua vigade analüüsi komponent illustreerib puuvaate abil, kuidas mudeli vead eri kohortide vahel jaotuvad. See aitab tuvastada andmestiku tunnuseid või piirkondi, kus veamäär on suur. Kui näete, kust pärineb enamik mudeli ebatäpsustest, saate hakata uurima nende algpõhjust. Analüüsimiseks saate luua ka andmekohorte. Need andmekohordid aitavad silumisprotsessis välja selgitada, miks mudel toimib ühes kohordis hästi, kuid teises eksib.   

![Vigade analüüs](../../../../translated_images/et/ea-error-cohort.6886209ea5d438c4.webp)

Puu visualiseerimise värviindikaatorid aitavad probleemseid piirkondi kiiremini leida. Näiteks mida tumedam punane on puu sõlm, seda suurem on veamäär.  

Soojusskeem on veel üks visualiseerimisvõimalus, mille abil saab ühe või kahe tunnuse põhjal uurida veamäära ning leida mudeli vigade põhjustajaid kogu andmestikus või kohortides.

![Vigade analüüsi soojusskeem](../../../../translated_images/et/ea-heatmap.8d27185e28cee383.webp)

Kasuta vigade analüüsi, kui soovid:

* mõista põhjalikult, kuidas mudeli vead jaotuvad andmestikus ning mitme sisend- ja tunnusedimensiooni lõikes.
* jaotada koondatud toimivusmõõdikud osadeks, et avastada automaatselt vigased kohordid ja suunata sihipäraseid leevendusmeetmeid.

## Mudeli ülevaade

Masinõppemudeli toimivuse hindamiseks tuleb saada selle käitumisest terviklik ülevaade. Selleks saab vaadata mitut mõõdikut, näiteks veamäära, täpsust, saagist, täpsusmäära või MAE-d (keskmine absoluutviga) et leida toimivusmõõdikute erinevusi. Üks toimivusmõõdik võib näida suurepärane, kuid mõni teine mõõdik võib paljastada ebatäpsusi. Lisaks aitab mõõdikute erinevuste võrdlemine kogu andmestiku või kohortide lõikes mõista, kus mudel toimib hästi ja kus mitte. See on eriti oluline mudeli toimivuse hindamisel tundlike ja mittetundlike tunnuste korral (nt patsiendi rass, sugu või vanus) ning mudeli võimaliku ebaõigluse avastamisel. Näiteks võib tundlike tunnustega kohordis esinevate suuremate mudelivigade avastamine paljastada mudeli võimaliku ebaõigluse.

RAI armatuurlaua mudeli ülevaate komponent aitab analüüsida mitte ainult kohordi andmeesituse toimivusmõõdikuid, vaid võimaldab kasutajatel ka võrrelda mudeli käitumist eri kohortides.

![Andmestiku kohordid – mudeli ülevaade RAI armatuurlaual](../../../../translated_images/et/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Komponendi tunnusepõhise analüüsi funktsioon võimaldab kasutajatel piiritleda kindla tunnuse andmete alarühmi ja tuvastada anomaaliaid üksikasjalikul tasandil. Näiteks oskab armatuurlaud automaatselt luua kasutaja valitud tunnuse põhjal kohorte (nt *"time_in_hospital < 3"* või *"time_in_hospital >= 7"*). Nii saab kasutaja eraldada suuremast andmerühmast konkreetse tunnuse, et näha, kas see mõjutab oluliselt mudeli ekslikke tulemusi.

![Tunnusekohordid – mudeli ülevaade RAI armatuurlaual](../../../../translated_images/et/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Mudeli ülevaate komponent toetab kahte erinevuste mõõdikute klassi:

**Erinevused mudeli toimivuses**: Need mõõdikute rühmad arvutavad erinevuse (erinevuse) valitud toimivusmõõdiku väärtustes andmete alarühmade lõikes. Siin on mõned näited:

* Erinevus täpsusmääras
* Erinevus veamääras
* Erinevus täpsuses
* Erinevus saagises
* Erinevus keskmises absoluutses veas (MAE)

**Erinevus valikumääras**: See mõõdik näitab valikumäära erinevust (soodsa ennustuse) korral alarühmade lõikes. Näiteks võib võrrelda laenutaotluste heakskiitmise määrade erinevust. Valikumäär tähendab igas klassis väärtusega 1 liigitatud andmepunktide osakaalu (binaarses klassifitseerimises) või ennustuste väärtuste jaotust (regressioonis).

## Andmeanalüüs

> „Kui piinata andmeid piisavalt kaua, tunnistavad need üles mida tahes.” – Ronald Coase

See väide kõlab äärmuslikult, kuid on tõsi, et andmeid saab manipuleerida nii, et need toetaksid mis tahes järeldust. Mõnikord võib selline manipuleerimine toimuda tahtmatult. Inimestena oleme kõik kallutatud ning sageli on raske teadlikult märgata, millal me andmetesse kallutatust sisse toome. Õigluse tagamine tehisintellektis ja masinõppes on jätkuvalt keeruline probleem. 

Andmed on traditsiooniliste mudeli toimivusmõõdikute jaoks suur pimeala. Täpsusskoorid võivad olla kõrged, kuid see ei kajasta alati andmestikus esineda võivat varjatud kallutatust. Näiteks kui ettevõtte töötajate andmestikus on juhtivatel ametikohtadel 27% naisi ja 73% mehi, võib nendel andmetel treenitud töökuulutuste tehisintellektimudel sihtida kõrgema taseme ametikohtade puhul peamiselt meessoost sihtrühma. Andmete tasakaalustamatus kallutas mudeli ennustusi ühe soo kasuks. See paljastab õiglusega seotud probleemi: tehisintellektimudel on sooliselt kallutatud.  

RAI armatuurlaua andmeanalüüsi komponent aitab tuvastada andmestikus üle- ja alaesindatuse valdkondi. See aitab kasutajatel diagnoosida andmete tasakaalustamatusest või mõne andmerühma alaesindatusest tingitud vigade ja õiglusega seotud probleemide algpõhjuseid. Kasutajad saavad andmestikke visualiseerida ennustatud ja tegelike tulemuste, veagruppide ning kindlate tunnuste põhjal. Mõnikord võib alaesindatud andmerühma avastamine näidata ka seda, et mudel ei õpi hästi, millest tulenevad suured ebatäpsused. Andmete kallutatusega mudel ei ole probleemne ainult õigluse seisukohast, vaid näitab ka, et mudel pole kaasav ega usaldusväärne.

![RAI armatuurlaua andmeanalüüsi komponent](../../../../translated_images/et/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Kasuta andmeanalüüsi, kui soovid:

* uurida andmestiku statistikat ja valida eri filtreid, et jaotada andmed eri dimensioonide järgi (ehk kohortideks).
* mõista andmestiku jaotust eri kohortides ja tunnuserühmades.
* teha kindlaks, kas õigluse, vigade analüüsi ja põhjuslikkusega seotud järeldused (mis pärinevad armatuurlaua teistest komponentidest) tulenevad andmestiku jaotusest.
* otsustada, millistes valdkondades koguda rohkem andmeid, et leevendada esindatuse probleemidest, sildimürast, tunnusemürast, sildikallutatusest ja muudest sarnastest teguritest tingitud vigu.

## Mudeli tõlgendatavus

Masinõppemudelid on sageli mustad kastid. Võib olla keeruline mõista, millised olulised andmetunnused mõjutavad mudeli ennustust. Oluline on selgitada, miks mudel teatud ennustuse teeb. Näiteks kui tehisintellektisüsteem ennustab, et diabeeti põdeval patsiendil on oht sattuda vähem kui 30 päeva jooksul uuesti haiglasse, peaks see suutma esitada ennustust toetavad andmed. Toetavate andmeindikaatorite olemasolu tagab läbipaistvuse ja aitab arstidel või haiglatel teha teadlikke otsuseid. Lisaks aitab üksikpatsiendi puhul mudeli ennustuse põhjuse selgitamine tagada vastutuse tervishoiualaste eeskirjade järgimisel. Kui kasutate masinõppemudeleid viisil, mis mõjutab inimeste elu, on ülioluline mõista ja selgitada, mis mudeli käitumist mõjutab. Mudeli selgitatavus ja tõlgendatavus aitavad vastata näiteks järgmistele küsimustele:

* Mudeli silumine: miks mu mudel selle vea tegi? Kuidas saan oma mudelit täiustada?
* Inimese ja tehisintellekti koostöö: kuidas mõista ja usaldada mudeli otsuseid?
* Õigusnormide järgimine: kas mu mudel vastab seadusest tulenevatele nõuetele?

RAI armatuurlaua tunnuste olulisuse komponent aitab mudelit siluda ja saada põhjaliku ülevaate sellest, kuidas mudel ennustusi teeb. See on kasulik tööriist ka masinõppe spetsialistidele ja otsustajatele, et selgitada ning tõendada, millised tunnused mõjutavad mudeli käitumist õigusnormide järgimise seisukohast. Seejärel saavad kasutajad uurida nii üldisi kui ka kohalikke selgitusi ja kontrollida, millised tunnused mudeli ennustust mõjutavad. Üldised selgitused loetlevad peamised tunnused, mis mõjutasid mudeli ennustusi tervikuna. Kohalikud selgitused näitavad, millised tunnused viisid mudeli konkreetse juhtumi puhul ennustuseni. Kohalike selgituste hindamise võimalus on kasulik ka konkreetse juhtumi silumiseks või auditeerimiseks ning aitab paremini mõista ja tõlgendada, miks mudel tegi õige või vale ennustuse. 

![Tunnuste olulisuse komponent RAI armatuurlaual](../../../../translated_images/et/9-feature-importance.cd3193b4bba3fd4b.webp)

* Üldised selgitused: näiteks millised tunnused mõjutavad diabeediga patsientide haiglasse tagasivõtmise mudeli üldist käitumist?
* Kohalikud selgitused: näiteks miks ennustati, et üle 60-aastane diabeeti põdev patsient, kes on varem haiglas viibinud, võetakse 30 päeva jooksul uuesti haiglasse või mitte?

Mudeli toimivuse uurimisel eri kohortides näitab tunnuste olulisus, kui suur mõju on tunnusel igas kohordis. See aitab tuvastada anomaaliaid, kui võrrelda, kui palju mõjutab tunnus mudeli ekslikke ennustusi. Tunnuste olulisuse komponent näitab, millised tunnuse väärtused mõjutasid mudeli tulemust positiivselt või negatiivselt. Näiteks kui mudel tegi vale ennustuse, saate selle komponendi abil uurida, millised tunnused või tunnuste väärtused seda mõjutasid. Selline üksikasjalikkus aitab mudelit siluda ning tagab läbipaistvuse ja vastutuse auditeerimisel. Lisaks aitab komponent tuvastada õiglusega seotud probleeme. Näiteks kui tundlik tunnus, näiteks rahvus või sugu, mõjutab oluliselt mudeli ennustust, võib see viidata mudeli rassilisele või soolisele kallutatusele.

![Tunnuste olulisus](../../../../translated_images/et/9-features-influence.3ead3d3f68a84029.webp)

Kasuta tõlgendatavust, kui soovid:

* teha kindlaks, kui usaldusväärsed on tehisintellektisüsteemi ennustused, mõistes, millised tunnused on nende jaoks kõige olulisemad.
* läheneda mudeli silumisele nii, et mõistad kõigepealt mudelit ja selgitad välja, kas see kasutab asjakohaseid tunnuseid või üksnes valeseoseid.
* avastada võimalikke ebaõigluse allikaid, selgitades välja, kas mudel teeb ennustusi tundlike tunnuste või nendega tugevalt seotud tunnuste põhjal.
* suurendada kasutajate usaldust mudeli otsuste vastu, luues nende tulemusi illustreerivaid kohalikke selgitusi.
* viia lõpule tehisintellektisüsteemi regulatiivne audit, et valideerida mudeleid ja jälgida mudeliotsuste mõju inimestele.

## Kokkuvõte

Kõik RAI armatuurlaua komponendid on praktilised tööriistad, mis aitavad luua masinõppemudeleid, mis põhjustavad ühiskonnale vähem kahju ja on usaldusväärsemad. Need aitavad paremini ennetada inimõiguste ohustamist, teatud rühmade diskrimineerimist või nende kõrvalejätmist eluvõimalustest ning füüsilise või psühholoogilise kahju ohtu. Samuti aitavad need suurendada usaldust mudeli otsuste vastu, luues nende tulemusi illustreerivaid kohalikke selgitusi. Mõned võimalikud kahjud võib liigitada järgmiselt:

- **Ressursside jaotamine**, näiteks ühe soo või rahvuse eelistamine teisele.
- **Teenuse kvaliteet**. Kui treenite mudelit ühe kindla stsenaariumi jaoks, kuid tegelikkus on palju keerulisem, on teenuse toimivus kehv.
- **Stereotüpiseerimine**. Rühma seostamine etteantud omadustega.
- **Halvustamine**. Millegi või kellegi ebaõiglane kritiseerimine ja sildistamine.
- **Üle- või alaesindatus**. Mõte on selles, et teatud rühm ei ole mingil elukutsel esindatud ning iga teenus või funktsioon, mis seda olukorda jätkuvalt soodustab, aitab kahju tekitada.

### Azure’i RAI armatuurlaud
 
[Azure’i RAI armatuurlaud](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) põhineb juhtivate akadeemiliste asutuste ja organisatsioonide, sealhulgas Microsofti välja töötatud avatud lähtekoodiga tööriistadel, mis aitavad andmeteadlastel ja tehisintellekti arendajatel mudelite käitumist paremini mõista ning tehisintellekti mudelite soovimatuid probleeme tuvastada ja leevendada.

- Vaadake, kuidas erinevaid komponente kasutada, tutvudes RAI armatuurlaua [dokumentatsiooniga.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Tutvuge mõne RAI armatuurlaua [näidismärkmikuga](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) vastutustundlikuma tehisintellekti stsenaariumide silumiseks Azure Machine Learningus. 
  
---
## 🚀 Väljakutse 
 
Et vältida statistilise või andmetest tuleneva kallutatuse tekkimist, peaksime: 

- tagama, et süsteemide kallal töötavatel inimestel oleks mitmekesine taust ja erinevad vaatenurgad 
- investeerima andmestikesse, mis kajastavad meie ühiskonna mitmekesisust 
- töötama välja paremaid meetodeid kallutatuse tuvastamiseks ja korrigeerimiseks, kui see ilmneb 

Mõelge päriselulistele olukordadele, kus ebaõiglus on mudelite loomisel ja kasutamisel ilmne. Millega peaksime veel arvestama? 

## [Loengu lõpu test](https://ff-quizzes.netlify.app/en/ml/)
## Kordamine ja iseseisev õppimine 
 
Selles õppetükis tutvusite praktiliste tööriistadega, mille abil vastutustundlikku tehisintellekti masinõppesse kaasata.  

Süvenege teemadesse selle töötoa abil: 

- Vastutustundliku tehisintellekti armatuurlaud: ühtne keskkond vastutustundliku tehisintellekti rakendamiseks praktikas, autorid Besmira Nushi ja Mehrnoosh Sameki

[![Vastutustundliku tehisintellekti armatuurlaud: ühtne keskkond vastutustundliku tehisintellekti rakendamiseks praktikas](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Video vaatamiseks klõpsake ülaloleval pildil: Vastutustundliku tehisintellekti armatuurlaud: ühtne keskkond vastutustundliku tehisintellekti rakendamiseks praktikas, autorid Besmira Nushi ja Mehrnoosh Sameki
 
Vastutustundliku tehisintellekti ja usaldusväärsemate mudelite loomise kohta lisateabe saamiseks tutvuge järgmiste materjalidega: 

- Microsofti RAI armatuurlaua tööriistad ML-mudelite silumiseks: [Vastutustundliku tehisintellekti tööriistade ressursid](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Tutvuge vastutustundliku tehisintellekti tööriistakomplektiga: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Microsofti vastutustundliku tehisintellekti ressursside keskus: [Vastutustundliku tehisintellekti ressursid – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsofti FATE uurimisrühm: [FATE: õiglus, vastutus, läbipaistvus ja eetika tehisintellektis – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Ülesanne

[Tutvuge RAI armatuurlauaga](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->