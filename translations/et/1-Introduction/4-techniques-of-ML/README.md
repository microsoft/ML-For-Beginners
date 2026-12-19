# Masinõppe tehnikad

Masinõppemudelite ja nende kasutatavate andmete loomise, kasutamise ning hooldamise protsess erineb paljudest teistest arendustöövoogudest märkimisväärselt. Selles õppetunnis selgitame protsessi ning kirjeldame peamisi tehnikaid, mida pead teadma. Sa saad:

- üldise arusaama masinõppe aluseks olevatest protsessidest.
- tutvuda põhimõistetega, nagu „mudelid“, „ennustused“ ja „treeningandmed“.

## [Eeltest](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Masinõppe tehnikad algajatele](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Selle õppetunni lühivideo vaatamiseks klõpsa ülaloleval pildil.

## Sissejuhatus

Üldiselt koosneb masinõppe loomise kunst (ML) protsess mitmest etapist:

1. **Otsusta, millisele küsimusele vastata**. Enamik masinõppeprotsesse algab küsimusest, millele ei saa vastata lihtsa tingimusprogrammi või reeglipõhise süsteemiga. Need küsimused puudutavad sageli andmekogumi põhjal tehtavaid ennustusi.
2. **Kogu ja valmista andmed ette**. Küsimusele vastamiseks on vaja andmeid. Andmete kvaliteet ja mõnikord ka hulk määravad, kui hästi suudad algsele küsimusele vastata. Andmete visualiseerimine on selle etapi oluline osa. Selles etapis jagatakse andmed ka treening- ja testandmeteks, mille põhjal mudel luua.
3. **Vali treeningmeetod**. Olenevalt küsimusest ja andmete laadist tuleb valida, kuidas mudelit treenida, et see peegeldaks andmeid võimalikult hästi ja teeks nende põhjal täpseid ennustusi. See on masinõppeprotsessi osa, mis nõuab eriteadmisi ja sageli märkimisväärselt katsetamist.
4. **Treeni mudelit**. Mudel õpib treeningandmete põhjal eri algoritmide abil andmetes mustreid ära tundma. Mudel võib kasutada sisemisi kaalusid, mida saab kohandada nii, et mõned andmeosad mõjutaksid tulemust teistest rohkem, ning seeläbi parema mudeli luua.
5. **Hinda mudelit**. Kasuta seni nägemata andmeid (oma testandmeid) kogutud andmestikust, et näha, kuidas mudel toimib.
6. **Parameetrite häälestamine**. Mudeli toimivuse põhjal saad protsessi korrata, kasutades teistsuguseid parameetreid ehk muutujaid, mis juhivad mudeli treenimiseks kasutatavate algoritmide käitumist.
7. **Tee ennustusi**. Kasuta uusi sisendeid, et kontrollida mudeli täpsust.

## Millist küsimust esitada

Arvutid on eriti osavad andmetes peituvate mustrite avastamisel. See omadus on väga kasulik teadlastele, kellel on mõne valdkonna kohta küsimusi, millele ei saa hõlpsasti vastata tingimuspõhiste reeglite süsteemi loomisega. Näiteks aktuaarse ülesande puhul võiks andmeteadlane käsitsi koostada reeglid suitsetajate ja mittesuitsetajate suremuse kohta.

Kui aga arvesse võtta palju muid muutujaid, võib masinõppemudel olla tõhusam viis tulevase suremuse ennustamiseks varasema terviseajaloo põhjal. Rõõmsam näide oleks aprillikuu ilma ennustamine mingis kindlas kohas andmete põhjal, mis hõlmavad laius- ja pikkuskraadi, kliimamuutusi, ookeani lähedust, jugavoolu mustreid ja muud.

✅ See [slaidiesitlus](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) ilmamudelite kohta annab ajaloolise ülevaate masinõppe kasutamisest ilma analüüsimisel.  

## Ettevalmistavad ülesanded

Enne mudeli loomise alustamist tuleb teha mitu ettevalmistustööd. Küsimuse kontrollimiseks ja mudeli ennustustele tugineva hüpoteesi sõnastamiseks pead tuvastama ja seadistama mitu elementi.

### Andmed

Küsimusele piisava kindlusega vastamiseks on vaja piisavalt palju õiget tüüpi andmeid. Selles etapis tuleb teha kaks asja:

- **Kogu andmeid**. Andmeanalüüsi õigluse teemal eelmist õppetundi meeles pidades kogu andmeid hoolikalt. Tee kindlaks nende allikad, võimalikud kallutatused ning dokumenteeri nende päritolu.
- **Valmista andmed ette**. Andmete ettevalmistamisel tuleb teha mitu sammu. Kui andmed pärinevad eri allikatest, võib olla vaja need kokku koondada ja normaliseerida. Andmete kvaliteeti ja hulka saab parandada mitmesuguste meetoditega, näiteks stringide arvudeks teisendamisega (nagu me teeme [Klasterdamise](../../5-Clustering/1-Visualize/README.md))õppetunnis. Samuti võid algandmete põhjal uusi andmeid luua (nagu me teeme [Klassifitseerimise](../../4-Classification/1-Introduction/README.md))õppetunnis. Andmeid saab puhastada ja muuta (nagu teeme enne [veebirakenduse](../../3-Web-App/README.md) õppetundi). Olenevalt treeningmeetoditest võib olla vaja andmed ka juhuslikku järjekorda panna ja segada.

✅ Pärast andmete kogumist ja töötlemist vaata, kas nende kuju võimaldab sul soovitud küsimusele vastata. Võib selguda, et andmed ei sobi sinu ülesande jaoks hästi, nagu näeme [Klasterdamise](../../5-Clustering/1-Visualize/README.md) õppetundides!

### Tunnused ja sihtmuutuja

Üks [tunnus](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) on sinu andmete mõõdetav omadus. Paljudes andmestikes on see esitatud veerupäisena, näiteks „kuupäev“, „suurus“ või „värv“. Tunnusmuutuja, mida tavaliselt tähistatakse `X` koodis, on sisendmuutuja, mida kasutatakse mudeli treenimiseks.

Sihtmuutuja on see, mida püüad ennustada. Sihtmuutuja, mida tavaliselt tähistatakse `y` koodis, on vastus küsimusele, mida soovid andmetele esitada: millist **värvi** kõrvitsad detsembris kõige odavamad on? Millistes San Francisco linnaosades on kinnisvara **hind**? Mõnikord nimetatakse sihtmuutujat ka tunnussildiks.

### Tunnusmuutuja valimine

🎓 **Tunnuste valimine ja tunnuste eraldamine** Kuidas teada, millist muutujat mudelit luues valida? Tõenäoliselt valid sobivaima mudeli jaoks õiged muutujad tunnuste valimise või tunnuste eraldamise teel. Need pole siiski üks ja sama: „Tunnuste eraldamisel luuakse algsete tunnuste funktsioonide põhjal uued tunnused, tunnuste valimisel aga valitakse tunnuste alamhulk.“ ([allikas](https://wikipedia.org/wiki/Feature_selection))

### Visualiseeri oma andmeid

Andmeteadlase tööriistakomplekti oluline osa on võime andmeid visualiseerida, kasutades suurepäraseid teeke, nagu Seaborn või MatPlotLib. Andmete visuaalne esitamine võib aidata avastada varjatud seoseid, mida saad ära kasutada. Visualiseeringud võivad samuti aidata tuvastada kallutatust või tasakaalustamata andmeid (nagu näeme [Klassifitseerimise](../../4-Classification/2-Classifiers-1/README.md)).

### Jaga andmestik osadeks

Enne treenimist tuleb andmestik jagada kaheks või enamaks eri suurusega osaks, mis esindavad andmeid siiski hästi.

- **Treeningandmed**. Seda andmestiku osa kasutatakse mudeli treenimiseks. See moodustab suurema osa algsest andmestikust.
- **Testandmed**. Testandmestik on sõltumatu andmerühm, mis on sageli kogutud algandmetest ja mille abil kontrollitakse loodud mudeli toimivust.
- **Valideerimine**. Valideerimiskogum on väiksem sõltumatu näidete kogum, mida kasutatakse mudeli hüperparameetrite või arhitektuuri häälestamiseks ja mudeli täiustamiseks. Olenevalt andmete hulgast ja esitatud küsimusest ei pruugi seda kolmandat kogumit vaja minna (nagu märgime [aegridade prognoosimise](../../7-TimeSeries/1-Introduction/README.md)).

## Mudeli loomine

Treeningandmete abil on sinu eesmärk luua mudel ehk oma andmete statistiline esitus, kasutades selleks eri algoritme, et seda **treenida** . Mudeli treenimisel antakse sellele andmeid ja lastakse teha oletusi leitud mustrite kohta, neid mustreid kontrollida ning kas kinnitada või tagasi lükata.

### Vali treeningmeetod

Olenevalt küsimusest ja andmete laadist valid mudeli treenimiseks sobiva meetodi. Sirvides [Scikit-learni dokumentatsiooni](https://scikit-learn.org/stable/user_guide.html) — mida selles kursuses kasutame — saad tutvuda paljude mudeli treenimise viisidega. Olenevalt oma kogemustest pead võib-olla proovima mitut meetodit, et luua parim mudel. Tõenäoliselt hindavad andmeteadlased mudeli toimivust sellele seni nägemata andmeid ette andes, kontrollivad täpsust, kallutatust ja muid kvaliteeti halvendavaid probleeme ning valivad käsiloleva ülesande jaoks sobivaima treeningmeetodi.

### Treeni mudelit

Treeningandmed olemas, saad mudeli loomiseks need sobitada. Paljudes masinõppeteekides kohtad koodi „model.fit“ — just siis edastad tunnusmuutuja väärtuste massiivina (tavaliselt „X“) ja sihtmuutuja (tavaliselt „y“).

### Hinda mudelit

Kui treening on lõppenud (suure mudeli treenimiseks võib kuluda palju iteratsioone ehk epohhe), saad testandmete abil mudeli kvaliteeti hinnata. Need andmed on algse andmestiku alamhulk, mida mudel pole varem analüüsinud. Saad väljastada tabeli mudeli kvaliteedinäitajatega.

🎓 **Mudeli sobitamine**

Masinõppe kontekstis tähendab mudeli sobitamine selle aluseks oleva funktsiooni täpsust, kui mudel analüüsib andmeid, mida ta varem näinud pole.

🎓 **Alasobitamine** ja **ülesobitamine** on levinud probleemid, mis halvendavad mudeli kvaliteeti: mudel sobitub andmetega kas liiga vähe või liiga hästi. Seetõttu on mudeli ennustused treeningandmetega kas liiga tihedalt või liiga lõdvalt seotud. Ülesobitatud mudel ennustab treeningandmeid liiga hästi, sest on õppinud nende üksikasju ja müra liigagi hästi. Alasobitatud mudel pole täpne, sest ei suuda täpselt analüüsida ei treeningandmeid ega andmeid, mida ta pole veel „näinud“.

![ülesobitatud mudel](../../../../translated_images/et/overfitting.1c132d92bfd93cb6.webp)
> Infograafika autor [Jen Looper](https://twitter.com/jenlooper)

## Parameetrite häälestamine

Kui esmane treening on lõppenud, jälgi mudeli kvaliteeti ja mõtle selle parandamisele „hüperparameetreid“ muutes. Loe protsessi kohta lähemalt [dokumentatsioonist](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Ennustamine

Nüüd saad mudeli täpsuse kontrollimiseks kasutada täiesti uusi andmeid. Rakendusliku masinõppe puhul, kui lood mudelit tootmises kasutavaid veebirakendusi, võib see protsess hõlmata kasutaja sisendi kogumist (näiteks nupuvajutust) muutuja määramiseks ja mudelile järelduse tegemiseks või hindamiseks saatmiseks.

Nendes õppetundides saad teada, kuidas neid samme kasutada ettevalmistamiseks, loomiseks, testimiseks, hindamiseks ja ennustamiseks — kõigeks, mida andmeteadlane teeb, ja enamakski, kui jätkad teekonda täispinu masinõppeinseneriks saamise poole.

---

## 🚀Väljakutse

Joonista vooskeem, mis kajastab masinõppe praktikandi töö etappe. Kus sa enda arvates praegu selles protsessis oled? Millises osas võib sul raskusi tekkida? Mis tundub lihtne?

## [Järeltund](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Kordamine ja iseseisev õpe

Otsi internetist intervjuusid andmeteadlastega, kes räägivad oma igapäevatööst. Siin on [üks näide](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Ülesanne

[Intervjueeri andmeteadlast](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->