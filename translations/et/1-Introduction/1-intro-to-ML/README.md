# Sissejuhatus masinõppesse

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Masinõpe algajatele – sissejuhatus masinõppesse algajatele](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Selle õppetüki lühivideo vaatamiseks klõpsake ülaloleval pildil.

Tere tulemast sellele klassikalise masinõppe kursusele! Olenemata sellest, kas olete selle teemaga täiesti algaja või kogenud ML-i praktik, kes soovib mõnda valdkonda värskendada, on meil hea meel, et liitute meiega! Soovime pakkuda sõbralikku stardipaika teie ML-õpingutele ning hindame, vastame teie [tagasisidele](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Sissejuhatus ML-i](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Video vaatamiseks klõpsake ülaloleval pildil: MIT-i John Guttag tutvustab masinõpet

---
## Masinõppega alustamine

Enne selle õppekava läbimise alustamist tuleb arvuti seadistada nii, et saaksite märkmikke kohapeal käivitada.

- **Seadistage arvuti nende videote abil**. Järgmiste linkide abil saate teada, [kuidas Pythonit installida](https://youtu.be/CXZYvNRIAKM) oma süsteemi ja [seadistada tekstiredaktori](https://youtu.be/EU8eayHWoZg) arendamiseks.
- **Õppige Pythonit**. Samuti soovitame omandada põhiteadmised [Pythonist](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), andmeteadlastele kasulikust programmeerimiskeelest, mida sellel kursusel kasutame.
- **Õppige Node.js-i ja JavaScripti**. Kasutame selle kursuse veebirakenduste loomisel mõnel korral ka JavaScripti, seega peavad teil olema installitud [node](https://nodejs.org) ja [npm](https://www.npmjs.com/) ning [Visual Studio Code](https://code.visualstudio.com/) nii Pythoni kui ka JavaScripti arenduseks.
- **Looge GitHubi konto**. Kuna leidsite meid siit [GitHubist](https://github.com), võib teil konto juba olemas olla. Kui seda pole, looge konto ja tehke seejärel sellest õppekavast enda tarbeks haru. (Võite meile ka tärni anda 😊)
- **Tutvuge Scikit-learniga**. Tutvuge [Scikit-learniga](https://scikit-learn.org/stable/user_guide.html), ML-i teekide kogumiga, millele nendes õppetundides viitame.

---
## Mis on masinõpe?

Mõiste „masinõpe” on tänapäeval üks populaarsemaid ja sagedamini kasutatavaid mõisteid. Kui teil on tehnoloogiaga mingigi kokkupuude, olete sellest tõenäoliselt vähemalt korra kuulnud, olenemata sellest, millises valdkonnas töötate. Masinõppe toimimine on aga enamiku inimeste jaoks mõistatus. Masinõppega alustajale võib see teema mõnikord tunduda üle jõu käiv. Seetõttu on oluline mõista, mida masinõpe tegelikult tähendab, ja õppida seda tundma samm-sammult praktiliste näidete abil.

---
## Hüpekõver

![masinõppe hüpekõver](../../../../translated_images/et/hype.07183d711a17aafe.webp)

> Google Trends näitab, kuidas on mõiste „masinõpe” hiljutine „hüpekõver” kujunenud

---
## Salapärane universum

Elame universumis, mis on täis põnevaid saladusi. Suured teadlased, näiteks Stephen Hawking, Albert Einstein ja paljud teised, on pühendanud oma elu sisuka teabe otsimisele, mis aitaks avada meid ümbritseva maailma saladusi. Õppimine on inimese loomulik osa: laps õpib kasvades igal aastal uusi asju ja avastab oma maailma ülesehitust, kuni saab täiskasvanuks.

---
## Lapse aju

Lapse aju ja meeled tajuvad ümbritseva maailma fakte ning õpivad järk-järgult tundma elu varjatud mustreid, mis aitavad lapsel luua loogilisi reegleid õpitud mustrite tuvastamiseks. Inimaju õppimisprotsess teeb inimesest selle maailma kõige keerukama elusolendi. Varjatud mustreid pidevalt avastades ja nende põhjal uuendusi luues saame end kogu elu jooksul aina paremaks muuta. See õppimisvõime ja arenemisvõime on seotud mõistega [aju plastilisus](https://www.simplypsychology.org/brain-plasticity.html). Pealiskaudsel vaatlusel võib inimaju õppimisprotsessi ja masinõppe mõistete vahel leida mõningaid innustavaid sarnasusi.

---
## Inimese aju

Inimese [aju](https://www.livescience.com/29365-human-brain.html) tajub välismaailma, töötleb saadud teavet, teeb mõistlikke otsuseid ning tegutseb olukorrast lähtudes. Seda nimetame arukaks käitumiseks. Kui programmeerime masinasse aruka käitumise protsessi jäljenduse, nimetatakse seda tehisintellektiks (TI).

---
## Mõningad terminid

Kuigi neid mõisteid võidakse segi ajada, on masinõpe (ML) tehisintellekti oluline alamhulk. **ML tegeleb spetsiaalsete algoritmide abil tajutud andmetest sisuka teabe ja varjatud mustrite leidmisega, et toetada mõistlikku otsustusprotsessi**.

---
## TI, ML, süvaõpe

![TI, ML, süvaõpe, andmeteadus](../../../../translated_images/et/ai-ml-ds.537ea441b124ebf6.webp)

> Skeem, mis näitab TI, ML-i, süvaõppe ja andmeteaduse vahelisi seoseid. Infograafika autor [Jen Looper](https://twitter.com/jenlooper) inspireeritud sellest [graafikust](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Käsitletavad mõisted

Selles õppekavas käsitleme ainult masinõppe põhikontseptsioone, mida algaja peaks teadma. Keskendume nn klassikalisele masinõppele ja kasutame peamiselt Scikit-learni – suurepärast teeki, mille abil paljud õppurid õpivad põhitõdesid. Tehisintellekti või süvaõppe laiemate mõistete mõistmiseks on masinõppe põhjalikud teadmised hädavajalikud, seega soovime neid siin tutvustada.

---
## Sellel kursusel õpite:

- masinõppe põhikontseptsioone
- ML-i ajalugu
- ML-i ja õiglust
- ML-i regressioonitehnikaid
- ML-i klassifitseerimistehnikaid
- ML-i klasterdamistehnikaid
- ML-i loomuliku keele töötluse tehnikaid
- ML-i aegridade prognoosimise tehnikaid
- stiimulõpet
- ML-i tegeliku elu rakendusi

---
## Mida me ei käsitle

- süvaõpet
- tehisnärvivõrke
- TI-d

Õppimise lihtsustamiseks väldime tehisnärvivõrkude keerukust, süvaõpet – tehisnärvivõrkudel põhinevate mitmekihiliste mudelite loomist – ning TI-d, mida käsitleme teises õppekavas. Samuti avaldame peagi andmeteaduse õppekava, mis keskendub selle laiema valdkonna sellele osale.

---
## Miks õppida masinõpet?

Süsteemide vaatenurgast määratletakse masinõpet kui automaatsete süsteemide loomist, mis suudavad andmetest varjatud mustreid õppida, et aidata teha arukaid otsuseid.

See ajend lähtub vabalt sellest, kuidas inimaju õpib teatavaid asju välismaailmast tajutud andmete põhjal.

✅ Mõelge hetkeks, miks võiks ettevõte soovida kasutada masinõppe strateegiaid selle asemel, et luua kindlaks programmeeritud reeglitel põhinev mootor.

---
## Miks on andmete kvaliteet oluline?

Kvaliteetsed andmed parandavad mudeli toimivust. Kehvad või mürarikkad andmed võivad anda ebatäpseid prognoose isegi täiustatud masinõppe algoritmide kasutamisel.

---
## Masinõppe rakendused

Masinõpet kasutatakse nüüd peaaegu kõikjal ning see on sama üldlevinud kui meie ühiskonnas liikuvad andmed, mida loovad nutitelefonid, ühendatud seadmed ja muud süsteemid. Tipptasemel masinõppe algoritmide tohutut potentsiaali arvestades on teadlased uurinud, kuidas neid saaks kasutada mitmemõõtmeliste ja eri valdkondi hõlmavate päriselu probleemide lahendamiseks, ning saavutanud märkimisväärseid tulemusi.

---
## ML-i rakendusnäited

**Masinõpet saab kasutada mitmel viisil**:

- Haigestumise tõenäosuse ennustamiseks patsiendi haigusloo või analüüside põhjal.
- Ilmaandmete kasutamiseks ilmaolude prognoosimisel.
- Teksti hoiaku mõistmiseks.
- Võltsuudiste tuvastamiseks, et peatada propaganda levik.

Rahandus, majandus, maateadused, kosmoseuuringud, biomeditsiinitehnika, kognitiivteadus ja isegi humanitaarteadused on võtnud masinõppe kasutusele, et lahendada oma valdkonna keerulisi ja andmetöötlusmahukaid probleeme.

---
## Kokkuvõte

Masinõpe automatiseerib mustrite avastamise protsessi, leides sisukaid teadmisi päriselu- või tehisandmetest. See on osutunud väga väärtuslikuks muu hulgas äri-, tervishoiu- ja finantsvaldkonna rakendustes.

Lähitulevikus peavad masinõppe põhialuseid tundma kõigi valdkondade inimesed, kuna selle kasutamine levib laialdaselt.

---
# 🚀 Väljakutse

Joonistage paberile või veebirakenduses, näiteks [Excalidrawis](https://excalidraw.com/), kuidas mõistate TI, ML-i, süvaõppe ja andmeteaduse erinevusi. Lisage näiteid probleemidest, mille lahendamiseks iga tehnika sobib.

# [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Kordamine ja iseseisev õppimine

Lisateavet selle kohta, kuidas ML-algoritme pilves kasutada, leiate sellest [õpiteest](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Läbige [õpitee](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) ML-i põhialuste kohta.

---
# Ülesanne

[Alustamine](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->