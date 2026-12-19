# Sissejuhatus tugevdusõppesse

Tugevdusõpet (RL) peetakse üheks põhiliseks masinõppe paradigmadest juhendatud ja juhendamata õppe kõrval. RL-i keskmes on otsuste tegemine: õigete otsuste tegemine või vähemalt neist õppimine.

Kujuta ette simuleeritud keskkonda, näiteks aktsiaturgu. Mis juhtub, kui kehtestad mingi regulatsiooni? Kas sellel on positiivne või negatiivne mõju? Kui juhtub midagi halba, pead seda võtma kui _negatiivset kinnistust_, sellest õppima ja suunda muutma. Kui tulemus on positiivne, tuleks sellele rajada _positiivne kinnistus_.

![Peeter ja hunt](../../../translated_images/et/peter.779730f9ba3a8a8d.webp)

> Peeter ja tema sõbrad peavad näljase hundi eest põgenema! Pildi autor [Jen Looper](https://twitter.com/jenlooper)

## Piirkondlik teema: Peeter ja hunt (Venemaa)

[Peeter ja hunt](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) on vene helilooja kirjutatud muinasjutt muusikas [Sergei Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). See on lugu noorest pioneerist Peetrist, kes läheb vapralt kodust metsalagendikule hunti taga ajama. Selles osas treenime masinõppe algoritme, mis Peetrit aitavad:

- **Avastada** ümbruskonda ja koostada optimaalne liikumiskaart
- **Õppida** rula kasutama ja sellel tasakaalu hoidma, et kiiremini ringi liikuda.

[![Peeter ja hunt](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Kuula Prokofjevi teost „Peeter ja hunt”, klõpsates ülaloleval pildil

## Tugevdusõpe

Eelmistes osades nägid kahte näidet masinõppe ülesannetest:

- **Juhendatud õpe**, mille puhul on meil andmestikud, mis pakuvad näidislahendusi probleemile, mida soovime lahendada. [Klassifitseerimine](../4-Classification/README.md) ja [regressioon](../2-Regression/README.md) on juhendatud õppe ülesanded.
- **Juhendamata õpe**, mille puhul meil pole märgendatud treeningandmeid. Juhendamata õppe peamine näide on [klasterdamine](../5-Clustering/README.md).

Selles osas tutvustame sulle uut tüüpi õppeülesannet, mille jaoks pole märgendatud treeningandmeid vaja. Selliseid ülesandeid on mitut tüüpi:

- **[Pooljuhendatud õpe](https://wikipedia.org/wiki/Semi-supervised_learning)**, mille puhul on meil palju märgendamata andmeid, mida saab kasutada mudeli eeltreenimiseks.
- **[Tugevdusõpe](https://wikipedia.org/wiki/Reinforcement_learning)**, mille puhul agent õpib käituma, katsetades mingis simuleeritud keskkonnas.

### Näide – arvutimäng

Oletame, et tahad õpetada arvutile mängu mängima, näiteks malet või [Super Mariot](https://wikipedia.org/wiki/Super_Mario). Selleks et arvuti saaks mängu mängida, peab ta igas mänguolukorras ennustama, millise käigu teha. See võib näida klassifitseerimisülesandena, kuid seda see pole, sest meil pole andmestikku, mis sisaldaks mänguolukordi ja neile vastavaid käike. Kuigi meil võib olla andmeid olemasolevate malepartiide või Super Mariot mängivate mängijate salvestiste näol, ei kata need tõenäoliselt piisavalt suurt hulka võimalikke mänguolukordi.

Selle asemel et otsida olemasolevaid mänguandmeid, **tugevdusõpe** ((RL)) põhineb ideel, et *arvuti mängib* palju kordi ning me jälgime tulemust. Seega vajame tugevdusõppe rakendamiseks kahte asja:

- **keskkonda** ja **simulaatorit,** mis võimaldavad meil mängu mitu korda mängida. See simulaator määratleks kõik mängureeglid ning võimalikud mänguolukorrad ja käigud.

- **tasufunktsiooni,**, mis ütleks meile, kui hästi meil iga käigu või mängu jooksul läks.

Peamine erinevus teiste masinõppe tüüpide ja RL-i vahel on see, et RL-i puhul ei tea me tavaliselt, kas võidame või kaotame, enne kui mäng on lõppenud. Seega ei saa me öelda, kas üks konkreetne käik on hea või mitte – tasu saame alles mängu lõpus. Meie eesmärk on kavandada algoritme, mis võimaldavad mudelit treenida ebakindlates tingimustes. Õpime tundma üht RL-algoritmi, mida nimetatakse **Q-õppeks**.

## Õppetunnid

1. [Sissejuhatus tugevdusõppesse ja Q-õppesse](1-QLearning/README.md)
2. [Gymnasiumi simulatsioonikeskkonna kasutamine](2-Gym/README.md)

## Autorid

„Sissejuhatuse tugevdusõppesse” kirjutas ♥️ [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->