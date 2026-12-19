# Sissejuhatus aegridade prognoosimisse

![Aegridade kokkuvõte visuaalse märkme kujul](../../../../translated_images/et/ml-timeseries.fb98d25f1013fc0c.webp)

> Visuaalse märkme autor on [Tomomi Imura](https://www.twitter.com/girlie_mac)

Selles ja järgmises õppetunnis õpid veidi aegridade prognoosimise kohta. See on masinõppeteadlase tööriistakastis huvitav ja väärtuslik oskus, mida tuntakse mõnevõrra vähem kui muid teemasid. Aegridade prognoosimine on omamoodi „kristallkuul”: muutuja, näiteks hinna, varasema käitumise põhjal saab ennustada selle võimalikku tulevast väärtust.

[![Sissejuhatus aegridade prognoosimisse](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Aegridade prognoosimise videot vaadake, klõpsates ülaloleval pildil

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/41)

See on kasulik ja huvitav valdkond, millel on ettevõtluses reaalne väärtus, sest seda saab otseselt rakendada hinnastamise, varude ja tarneahelaga seotud probleemide lahendamisel. Kuigi tulevase käitumise paremaks prognoosimiseks on hakatud kasutama süvaõppe tehnikaid, põhineb aegridade prognoosimine endiselt suurel määral klassikalistel masinõppetehnikatel.

> Pennsylvania osariigi ülikooli kasuliku aegridade õppekava leiate [siit](https://online.stat.psu.edu/stat510/Lesson01)

## Sissejuhatus

Oletame, et haldate nutikate parkimisautomaatide võrgustikku, mis kogub aja jooksul andmeid selle kohta, kui sageli ja kui kaua neid kasutatakse.

> Mis siis, kui saaksite automaadi varasema käitumise põhjal ning pakkumise ja nõudluse seadusi arvestades ennustada selle tulevast väärtust?

Selle täpne ennustamine, millal tegutseda, et oma eesmärki saavutada, on keeruline ülesanne, mille lahendamisel võib abi olla aegridade prognoosimisest. Inimestele ei meeldiks, kui neilt võetaks rohkem tasu just kiirel ajal, kui nad parkimiskohta otsivad, kuid see oleks kindel viis teenida tulu tänavate puhastamiseks!

Uurime mõningaid aegridade algoritmitüüpe ja alustame märkmikku andmete puhastamiseks ning ettevalmistamiseks. Analüüsitavad andmed pärinevad prognoosimisvõistluselt GEFCom2014. Need koosnevad aastate 2012–2014 kolme aasta tunnipõhistest elektrikoormuse ja temperatuuri väärtustest. Elektrikoormuse ja temperatuuri varasemate mustrite põhjal saate ennustada elektrikoormuse tulevasi väärtusi.

Selles õppetunnis joonistate varasema elektrikoormuse graafiku, selle asemel et prognoosi koostada. Lihtsa ühe tunni võrra ette tehtava prognoosi korral võiksite kasutada selle tunni elektrikoormust järgmise tunni ennustusena. Nii saate **baastaseme**: ehk lihtsa prognoosi, millega mudelit võrrelda.

## Mõned mõisted

Mõiste „aegrida” võib eri kontekstides tähendada erinevaid asju.

🎓 **Aegrida**

Matemaatikas on „aegrida andmepunktide jada, mis on järjestatud (või loetletud või graafikul kujutatud) ajalises järjekorras. Enamasti on aegrida jada, mille väärtused on mõõdetud järjestikustel, võrdsete ajavahemikega hetkedel.” Aegrida on näiteks [Dow Jonesi tööstuskeskmise](https://wikipedia.org/wiki/Time_series)päevane sulgemisväärtus. Aegridade graafikuid ja statistilist modelleerimist kasutatakse sageli signaalitöötluses, ilmaennustuses, maavärinate prognoosimisel ja muudes valdkondades, kus sündmused toimuvad ning andmepunkte saab ajas kujutada.

🎓 **Aegridade analüüs**

Aegridade analüüs on eespool kirjeldatud aegridade andmete analüüsimine. Aegridade andmed võivad esineda eri kujul, sealhulgas „katkestatud aegridadena”, mille puhul tuvastatakse mustreid aegridade muutumises enne katkestavat sündmust ja pärast seda. Aegridade jaoks sobiv analüüs sõltub andmete olemusest. Aegridade andmed ise võivad olla arvude või märkide jadad.

Analüüsimisel kasutatakse mitmesuguseid meetodeid, sealhulgas sagedus- ja ajadomeeni meetodeid ning lineaarseid ja mittelineaarseid meetodeid. [Loe lähemalt](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) seda tüüpi andmete analüüsimise paljude võimaluste kohta.

🎓 **Aegridade prognoosimine**

Aegridade prognoosimisel kasutatakse mudelit, et prognoosida tulevasi väärtusi varem kogutud andmetes ilmnenud mustrite põhjal. Kuigi aegridade andmeid saab uurida ka regressioonimudelitega, kasutades graafikul x-tunnustena ajaindekseid, sobivad selliste andmete analüüsimiseks kõige paremini spetsiaalsed mudelitüübid.

Aegridade andmed on järjestatud vaatluste loend, erinevalt andmetest, mida saab analüüsida lineaarse regressiooniga. Kõige levinum meetod on ARIMA, lühend nimetusest „Autoregressive Integrated Moving Average” ehk autoregressiivne integreeritud libisev keskmine.

[ARIMA-mudelid](https://online.stat.psu.edu/stat510/Lesson01) „seostavad aegridade praeguse väärtuse varasemate väärtuste ja varasemate ennustusvigadega”. Need sobivad kõige paremini ajadomeeni andmete analüüsimiseks, kus andmed on ajas järjestatud.

> ARIMA-mudeleid on mitut tüüpi. Nende kohta saad lugeda [siit](https://people.duke.edu/~rnau/411arim.htm) ning tutvud nendega järgmises õppetunnis.

Järgmises õppetunnis koostad ARIMA-mudeli, kasutades [ühemõõtmelist aegrida](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), mis keskendub ühele ajas muutuvat väärtust omavale muutujale. Seda tüüpi andmete näide on [see andmestik](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) , mis sisaldab Mauna Loa observatooriumis mõõdetud igakuist CO2 kontsentratsiooni:

|  CO2   | AastaKuu | Aasta  | Kuu |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Tuvasta selles andmestikus ajas muutuv muutuja

## Aegridade andmete omadused, mida arvestada

Aegridade andmeid vaadates võid märgata, et neil on [teatud omadused](https://online.stat.psu.edu/stat510/Lesson01) mida tuleb nende mustrite paremaks mõistmiseks arvesse võtta ja leevendada. Kui käsitled aegridade andmeid kui „signaali”, mida soovid analüüsida, võib neid omadusi pidada „müraks”. Sageli tuleb seda „müra” vähendada, tasakaalustades mõningaid omadusi statistiliste meetodite abil.

Siin on mõned mõisted, mida peaksid aegridadega töötamiseks teadma:

🎓 **Trend**

Trend on aja jooksul toimuv mõõdetav kasv või kahanemine. [Loe lähemalt](https://machinelearningmastery.com/time-series-trends-in-python). Aegridade puhul tähendab see seda, kuidas trende kasutada ja vajaduse korral aegridadest eemaldada.

🎓 **[Hooajalisus](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Hooajalisus tähendab perioodilisi kõikumisi, näiteks pühadeaegset ostubuumi, mis võib mõjutada müüki. [Vaata](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) kuidas eri tüüpi graafikud andmete hooajalisust kujutavad.

🎓 **Erindid**

Erindid jäävad andmete tavapärasest varieeruvusest kaugele.

🎓 **Pikaajaline tsükkel**

Hooajalisusest sõltumatult võivad andmed näidata pikaajalist tsüklit, näiteks üle aasta kestvat majanduslangust.

🎓 **Konstantne dispersioon**

Mõned andmed kõiguvad aja jooksul konstantselt, näiteks energiatarbimine päeval ja öösel.

🎓 **Järsud muutused**

Andmetes võib ilmneda järsk muutus, mis vajab täiendavat analüüsi. Näiteks põhjustas ettevõtete järsk sulgemine COVID-i tõttu muutusi andmetes.

✅ Siin on [aegridade näidisgraafik](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) mis näitab mängusisese raha igapäevast kulutamist mõne aasta jooksul. Kas suudad nendes andmetes tuvastada mõne eespool loetletud omaduse?

![Mängusisese raha kulutamine](../../../../translated_images/et/currency.e7429812bfc8c608.webp)

## Harjutus – alustamine energiatarbimise andmetega

Otsime varasema energiatarbimise andmetest mustreid, mis võiksid aidata meil tulevast tarbimist prognoosida.

> Selles näites kasutatud andmed pärinevad prognoosimisvõistluselt GEFCom2014. Need koosnevad aastate 2012–2014 kolme aasta tunnipõhistest elektrikoormuse ja temperatuuri väärtustest.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli ja Rob J. Hyndman, „Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond”, International Journal of Forecasting, kd 32, nr 3, lk 896–913, juuli–september 2016.

1. Ava selle õppetunni `working` kaustas fail _notebook.ipynb_ . Alusta sellest, et lisad teegid, mis aitavad andmeid laadida ja visualiseerida

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Märkus. Kasutad kaasasolevas `common` kaustas olevaid faile, mis seadistavad keskkonna ja haldavad andmete allalaadimist.

2. Järgmiseks uuri andmeid andmeraamina, kasutades `load_data()` ja `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Näed, et seal on kaks veergu, mis tähistavad kuupäeva ja koormust:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Nüüd joonista andmete graafik, kasutades `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![energiatarbimise graafik](../../../../translated_images/et/energy-plot.5fdac3f397a910bc.webp)

4. Nüüd joonista 2014. aasta juuli esimese nädala graafik, edastades selle argumendina `energy` järgmisele `[from date]: [to date]` mustrile:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![juuli](../../../../translated_images/et/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

Järgmises õppetunnis koostad ARIMA-mudeli prognooside tegemiseks.

---

## 🚀 Väljakutse

Koosta loend kõigist tööstusharudest ja uurimisvaldkondadest, millele võiks aegridade prognoosimine kasulik olla. Kas oskad nimetada nende meetodite rakendust kunstis? Ökonomeetrias? Ökoloogias? Jaekaubanduses? Tööstuses? Rahanduses? Kus veel?

## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Kordamine ja iseseisev õppimine

Kuigi me neid siin ei käsitle, kasutatakse mõnikord klassikaliste aegridade prognoosimise meetodite täiustamiseks närvivõrke. Loe nende kohta lähemalt [sellest artiklist](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Ülesanne

[Visualiseeri veel aegridu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->