# Mountain Cari treenimine

[Gymnasium](https://gymnasium.farama.org/) on kujundatud nii, et kõik keskkonnad pakuvad sama API-t – st samu meetodeid `reset`, `step` ja `render`samu abstraktsioone **tegevusruum** ja **vaatlusruum**. Täpsemalt, `reset()` tagastab `(observation, info)`, `step(action)` tagastab `(observation, reward, terminated, truncated, info)`ning renderdamine seadistatakse funktsiooni kaudu `render_mode` kutsumisel `gym.make(...)`. Seega peaks olema võimalik kohandada samu tugevdatud õppimise algoritme erinevate keskkondade jaoks minimaalsete koodimuudatustega.

## Mägiauto keskkond

[Mägiauto keskkond](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) sisaldab orus lõksus olevat autot:

<img src="../../../../translated_images/et/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Eesmärk on orust välja sõita ja lipp kätte saada, tehes igal sammul ühe järgmistest toimingutest:

| Väärtus | Tähendus |
|---|---|
| 0 | Kiirenda vasakule |
| 1 | Ära kiirenda |
| 2 | Kiirenda paremale |

Selle ülesande peamine konks on aga see, et auto mootor pole piisavalt võimas, et ühe hooga mäkke sõita. Seetõttu on ainus viis edu saavutamiseks edasi-tagasi sõita ja hoogu koguda.

Vaatlusruum koosneb vaid kahest väärtusest:

| Nr | Vaatlus  | Min | Max |
|-----|--------------|-----|-----|
|  0  | Auto asukoht | -1.2| 0.6 |
|  1  | Auto kiirus | -0.07 | 0.07 |

Mägiauto tasustamissüsteem on üsna keeruline:

 * Agent saab tasu `-1` igal ajahetkel kuni episoodi lõpuni, mis julgustab teda jõudma lipuni võimalikult väheste sammudega (registreeritud tasulävend on `-110`).

Episood lõpeb, kui auto jõuab lipuni asukohas `>= 0.5` (`terminated=True`)või kui 200 sammu ajalimiit saab täis (`truncated=True`).
## Juhised

Kohanda meie tugevdatud õppimise algoritmi, et lahendada mägiauto probleem. Alusta olemasolevast [notebook.ipynb](notebook.ipynb) koodist, vaheta keskkond, muuda oleku diskretiseerimise funktsioone ja proovi panna olemasolev algoritm treenima minimaalsete koodimuudatustega. Optimeeri tulemust hüperparameetreid kohandades.

> **Märkus**: Algoritmi koondumiseks võib olla vaja hüperparameetreid kohandada. 
## Hindamiskriteeriumid

| Kriteeriumid | Suurepärane | Piisav | Vajab parandamist |
| -------- | --------- | -------- | ----------------- |
|          | Q-õppe algoritm on CartPole'i näite põhjal edukalt kohandatud minimaalsete koodimuudatustega ning suudab lahendada lipu hõivamise ülesande vähem kui 200 sammuga. | Internetist on kasutusele võetud uus Q-õppe algoritm, kuid see on hästi dokumenteeritud; või on kohandatud olemasolevat algoritmi, kuid see ei saavuta soovitud tulemusi | Õpilane ei suutnud ühtegi algoritmi edukalt kohandada, kuid on astunud märkimisväärseid samme lahenduse suunas (rakendatud oleku diskretiseerimine, Q-tabeli andmestruktuur jne.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->