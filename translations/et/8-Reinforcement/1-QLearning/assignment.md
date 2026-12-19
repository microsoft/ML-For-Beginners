# Realistlikum maailm

Meie olukorras suutis Peter liikuda peaaegu väsimata või nälga tundmata. Realistlikumas maailmas peame aeg-ajalt istuma ja puhkama ning samuti end toitma. Muudame oma maailma realistlikumaks, rakendades järgmisi reegleid:

1. Ühest kohast teise liikudes kaotab Peter **energiat** ja kogub veidi **väsimust**.
2. Peter saab õunu süües energiat juurde.
3. Peter saab väsimusest vabaneda puu all või murul puhates (st liikudes ruudustiku asukohale, kus on puu või muru – rohelisele väljale)
4. Peter peab hundi leidma ja tapma
5. Hundi tapmiseks peab Peteril olema teatud energiatase ja väsimustase, vastasel juhul kaotab ta lahingu.
## Juhised

Kasuta algset [notebook.ipynb](notebook.ipynb) märkmikku lahenduse lähtepunktina.

Muuda ülaltoodud tasufunktsiooni vastavalt mängureeglitele, käivita parima mänguvõidustrateegia õppimiseks tugevdamisõppe algoritm ning võrdle juhusliku liikumise tulemusi oma algoritmi omadega võidetud ja kaotatud mängude arvu põhjal.

> **Märkus**: Sinu uues maailmas on olek keerukam ning sisaldab lisaks inimese asukohale ka väsimus- ja energiataset. Võid kujutada olekut korteežina (Board,energy,fatigue)või määratleda oleku jaoks klassi (võid selle ka tuletada klassist `Board`)või isegi muuta algset `Board` klassi failis [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Hoia oma lahenduses alles juhusliku liikumise strateegia eest vastutav kood ning võrdle lahenduse lõpus oma algoritmi tulemusi juhusliku liikumise tulemustega.

> **Märkus**: Võimalik, et pead selle toimimiseks hüperparameetreid kohandama, eriti epohhide arvu. Kuna mängu võitmine (hundiga võideldes) on haruldane sündmus, arvesta, et treening võtab palju kauem aega.
## Hindamiskriteeriumid

| Kriteeriumid | Suurepärane                                                                                                                                                                                             | Piisav                                                                                                                                                                                | Vajab parandamist                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Esitatud on märkmik, mis sisaldab uue maailma reeglite määratlust, Q-õppe algoritmi ja mõningaid tekstilisi selgitusi. Q-õpe suudab juhusliku liikumisega võrreldes tulemusi märkimisväärselt parandada. | Märkmik on esitatud, Q-õpe on rakendatud ja parandab juhusliku liikumisega võrreldes tulemusi, kuid mitte märkimisväärselt; või märkmik on halvasti dokumenteeritud ja kood pole hästi struktureeritud | Maailma reegleid on püütud uuesti määratleda, kuid Q-õppe algoritm ei tööta või tasufunktsioon pole täielikult määratletud |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->