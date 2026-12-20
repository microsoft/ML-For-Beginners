# Uvod v napovedovanje časovnih vrst

![Povzetek časovnih vrst v sketchnotu](../../../../translated_images/sl/ml-timeseries.fb98d25f1013fc0c.webp)

> Avtor sketchnota je [Tomomi Imura](https://www.twitter.com/girlie_mac)

V tej in naslednji lekciji boste spoznali nekaj osnov napovedovanja časovnih vrst, zanimivega in uporabnega področja v naboru znanj strokovnjakov za strojno učenje, ki je nekoliko manj znano kot druge teme. Napovedovanje časovnih vrst je nekakšna »kristalna krogla«: na podlagi preteklih vrednosti spremenljivke, kot je cena, lahko napoveste njeno prihodnjo vrednost.

[![Uvod v napovedovanje časovnih vrst](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Kliknite zgornjo sliko za videoposnetek o napovedovanju časovnih vrst

## [Kviz pred predavanjem](https://ff-quizzes.netlify.app/en/ml/quiz/41)

To je uporabno in zanimivo področje z resnično poslovno vrednostjo, saj se neposredno uporablja pri reševanju težav s cenami, zalogami in dobavno verigo. Čeprav se tehnike globokega učenja že uporabljajo za pridobivanje dodatnih vpogledov in boljše napovedovanje prihodnjih vrednosti, na področju napovedovanja časovnih vrst še vedno prevladujejo klasične tehnike strojnega učenja.

> Uporaben učni načrt o časovnih vrstah univerze Penn State najdete [tukaj](https://online.stat.psu.edu/stat510/Lesson01)

## Uvod

Predstavljajte si, da upravljate nabor pametnih parkirnih avtomatov, ki vam sporočajo, kako pogosto in kako dolgo se uporabljajo.

> Kaj če bi lahko na podlagi preteklega delovanja avtomata in zakonitosti ponudbe in povpraševanja napovedali njegovo prihodnjo vrednost?

Natančno napovedovanje, kdaj ukrepati, da bi dosegli svoj cilj, je izziv, ki ga je mogoče reševati z napovedovanjem časovnih vrst. Ljudje ne bi bili veseli, če bi morali plačati več v času gneče, ko iščejo parkirno mesto, vendar bi bil to zanesljiv način za ustvarjanje prihodkov za čiščenje ulic!

Raziščimo nekaj vrst algoritmov za časovne vrste in začnimo pripravljati zvezek za čiščenje in pripravo podatkov. Podatki, ki jih boste analizirali, so iz tekmovanja v napovedovanju GEFCom2014. Vsebujejo tri leta urnih podatkov o porabi električne energije in temperaturi, od leta 2012 do 2014. Na podlagi preteklih vzorcev porabe električne energije in temperature lahko napoveste prihodnjo porabo električne energije.

V tej lekciji boste prikazali preteklo porabo, namesto da bi izdelali napoved. Za preprosto napoved za eno uro vnaprej bi lahko kot napoved za naslednjo uro uporabili porabo v tej uri. Tako dobite **izhodiščno vrednost**: preprosto napoved, s katero lahko primerjate model.

## Nekaj opredelitev

Ko naletite na izraz »časovna vrsta«, morate razumeti, da se uporablja v več različnih kontekstih.

🎓 **Časovna vrsta**

V matematiki je »časovna vrsta zaporedje podatkovnih točk, indeksiranih (ali razvrščenih ali prikazanih v grafu) po časovnem vrstnem redu. Najpogosteje gre za zaporedje, zajeto v enakomerno razmaknjenih časovnih intervalih.« Primer časovne vrste je dnevna zaključna vrednost indeksa [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Grafi časovnih vrst in statistično modeliranje se pogosto uporabljajo pri obdelavi signalov, vremenskem napovedovanju, napovedovanju potresov in na drugih področjih, kjer se dogodki odvijajo skozi čas in je mogoče podatkovne točke prikazati na časovni osi.

🎓 **Analiza časovnih vrst**

Analiza časovnih vrst je analiza zgoraj omenjenih podatkov časovnih vrst. Podatki časovnih vrst imajo lahko različne oblike, med drugim obliko »prekinjene časovne vrste«, ki zaznava vzorce v razvoju časovne vrste pred dogodkom prekinitve in po njem. Vrsta analize, ki jo potrebujemo za časovno vrsto, je odvisna od narave podatkov. Podatki časovnih vrst so lahko predstavljeni kot zaporedja števil ali znakov.

Pri analizi se uporabljajo različne metode, med drugim metode v frekvenčni in časovni domeni ter linearne in nelinearne metode. [Več o tem](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) in številnih načinih analize tovrstnih podatkov.

🎓 **Napovedovanje časovnih vrst**

Pri napovedovanju časovnih vrst se model uporablja za napovedovanje prihodnjih vrednosti na podlagi vzorcev, ki jih kažejo podatki, zbrani v preteklosti. Čeprav je za raziskovanje podatkov časovnih vrst mogoče uporabiti regresijske modele, pri čemer so časovni indeksi na grafu spremenljivke x, je takšne podatke najbolje analizirati s posebnimi vrstami modelov.

Podatki časovnih vrst so urejen seznam opazovanj, za razliko od podatkov, ki jih je mogoče analizirati z linearno regresijo. Najpogostejši model je ARIMA, kratica za »avtoregresivno integrirano drseče povprečje«.

[Modeli ARIMA](https://online.stat.psu.edu/stat510/Lesson01) »povezujejo trenutno vrednost vrste s preteklimi vrednostmi in preteklimi napakami napovedi«. Najprimernejši so za analizo podatkov v časovni domeni, kjer so podatki urejeni skozi čas.

> Obstaja več vrst modelov ARIMA, o katerih lahko več izveste [tukaj](https://people.duke.edu/~rnau/411arim.htm) in ki jih boste obravnavali v naslednji lekciji.

V naslednji lekciji boste izdelali model ARIMA z uporabo [Enovariabilna časovna vrsta](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), ki se osredotoča na eno spremenljivko, katere vrednost se skozi čas spreminja. Primer takih podatkov je [ta nabor podatkov](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) , ki beleži mesečno koncentracijo CO2 na observatoriju Mauna Loa:

|  CO2   | YearMonth | Year  | Month |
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

✅ Prepoznajte spremenljivko, ki se v tem naboru podatkov spreminja skozi čas

## Značilnosti časovnih vrst, ki jih je treba upoštevati

Pri pregledovanju podatkov časovnih vrst boste morda opazili, da imajo [določene značilnosti](https://online.stat.psu.edu/stat510/Lesson01) ki jih morate upoštevati in obravnavati, da boste bolje razumeli njihove vzorce. Če podatke časovnih vrst obravnavate kot morebitni »signal«, ki ga želite analizirati, si lahko te značilnosti predstavljate kot »šum«. Ta »šum« boste pogosto morali zmanjšati tako, da nekatere od teh značilnosti izravnate z uporabo statističnih tehnik.

Tukaj je nekaj pojmov, ki jih morate poznati za delo s časovnimi vrstami:

🎓 **Trendi**

Trendi so merljiva naraščanja in upadanja skozi čas. [Preberite več](https://machinelearningmastery.com/time-series-trends-in-python). V kontekstu časovnih vrst gre za to, kako prepoznati trende v svoji časovni vrsti in jih po potrebi odstraniti.

🎓 **[Sezonskost](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Sezonskost so periodična nihanja, na primer povečana nakupovalna dejavnost med prazniki, ki lahko vpliva na prodajo. [Oglejte si](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) kako različne vrste grafov prikazujejo sezonskost v podatkih.

🎓 **Osamelci**

Osamelci so vrednosti, ki močno odstopajo od običajne variabilnosti podatkov.

🎓 **Dolgoročni cikel**

Neodvisno od sezonskosti lahko podatki kažejo dolgoročni cikel, na primer gospodarsko recesijo, ki traja več kot leto dni.

🎓 **Konstantna varianca**

Nekateri podatki skozi čas kažejo stalna nihanja, na primer porabo energije podnevi in ponoči.

🎓 **Nenadne spremembe**

Podatki lahko kažejo nenadno spremembo, ki jo je treba dodatno analizirati. Zaprtje podjetij zaradi covida je na primer povzročilo spremembe v podatkih.

✅ Tukaj je [primer grafa časovne vrste](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) ki prikazuje dnevno porabo igralne valute v igri v obdobju nekaj let. Ali lahko v teh podatkih prepoznate katero od zgoraj naštetih značilnosti?

![Poraba igralne valute](../../../../translated_images/sl/currency.e7429812bfc8c608.webp)

## Vaja – začetek dela s podatki o porabi električne energije

Poiščimo vzorce v pretekli porabi električne energije, ki bi nam lahko pomagali napovedati prihodnjo porabo.

> Podatki v tem primeru so iz tekmovanja v napovedovanju GEFCom2014. Vsebujejo tri leta urnih podatkov o porabi električne energije in temperaturi, od leta 2012 do 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli in Rob J. Hyndman, »Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond«, International Journal of Forecasting, letnik 32, št. 3, str. 896–913, julij–september 2016.

1. V `working` mapi te lekcije odprite datoteko _notebook.ipynb_ . Začnite z dodajanjem knjižnic, ki vam bodo pomagale naložiti in prikazati podatke

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Opomba: uporabljate datoteke iz vključene `common` mape, ki pripravi vaše okolje in poskrbi za prenos podatkov.

2. Nato preglejte podatke kot podatkovni okvir tako, da pokličete `load_data()` in `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Vidite lahko, da sta v podatkih dva stolpca, ki predstavljata datum in porabo:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Zdaj prikažite podatke tako, da pokličete `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![graf porabe energije](../../../../translated_images/sl/energy-plot.5fdac3f397a910bc.webp)

4. Zdaj prikažite prvi teden julija 2014, tako da ga podate kot vhod za `energy` v `[from date]: [to date]` vzorcu:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![julij](../../../../translated_images/sl/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

V naslednji lekciji boste ustvarili model ARIMA in z njim izdelali nekaj napovedi.

---

## 🚀Izziv

Sestavite seznam vseh panog in področij raziskovanja, ki bi jim po vašem mnenju koristilo napovedovanje časovnih vrst. Se lahko domislite uporabe teh tehnik v umetnosti? Ekonometriji? Ekologiji? Trgovini na drobno? Industriji? Financah? Kje še?

## [Kviz po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Ponovitev in samostojni študij

Čeprav jih tukaj ne bomo obravnavali, se nevronske mreže včasih uporabljajo za izboljšanje klasičnih metod napovedovanja časovnih vrst. Več o njih preberite [v tem članku](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Naloga

[Vizualizirajte še nekaj časovnih vrst](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->