# Úvod do predpovedania časových radov

![Prehľad časových radov v sketchnote](../../../../translated_images/sk/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote od [Tomomi Imura](https://www.twitter.com/girlie_mac)

V tejto lekcii a nasledujúcej sa dozviete niečo o predpovedaní časových radov, zaujímavej a užitočnej oblasti v repertoári odborníka na strojové učenie, o ktorej sa vie o niečo menej než o iných témach. Predpovedanie časových radov je akousi „krištáľovou guľou“: na základe minulého vývoja premennej, napríklad ceny, môžete predpovedať jej budúcu potenciálnu hodnotu.

[![Úvod do predpovedania časových radov](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Kliknutím na obrázok vyššie si pozriete video o predpovedaní časových radov

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Je to užitočná a zaujímavá oblasť, ktorá má pre podnikanie skutočný význam, pretože sa priamo uplatňuje pri riešení problémov s cenotvorbou, zásobami a dodávateľským reťazcom. Hoci sa techniky hlbokého učenia začali využívať na získanie ďalších poznatkov a presnejšie predpovedanie budúceho vývoja, predpovedanie časových radov sa stále vo veľkej miere opiera o klasické techniky strojového učenia.

> Užitočné učebné materiály Penn State o časových radoch nájdete [tu](https://online.stat.psu.edu/stat510/lesson/1)

## Úvod

Predstavte si, že spravujete sústavu inteligentných parkovacích automatov, ktoré poskytujú údaje o tom, ako často a ako dlho sa používajú.

> Čo keby ste na základe minulého vývoja používania automatov dokázali predpovedať ich budúcu hodnotu podľa zákonov ponuky a dopytu?

Presné predpovedanie toho, kedy konať, aby ste dosiahli svoj cieľ, je výzvou, ktorú možno riešiť predpovedaním časových radov. Ľudí by nepotešilo, keby im v čase najväčšej vyťaženosti, keď hľadajú parkovacie miesto, účtovali viac, no bol by to spoľahlivý spôsob, ako získať príjmy na čistenie ulíc!

Pozrime sa na niektoré typy algoritmov pre časové rady a začnime pracovať v notebooku, v ktorom vyčistíme a pripravíme údaje. Údaje, ktoré budete analyzovať, pochádzajú zo súťaže v predpovedaní GEFCom2014. Obsahujú hodinové hodnoty zaťaženia elektrickej siete a teploty za 3 roky, od roku 2012 do roku 2014. Na základe historických vzorcov zaťaženia elektrickej siete a teploty môžete predpovedať budúce hodnoty zaťaženia.

V tomto príklade sa naučíte predpovedať hodnotu o jeden časový krok dopredu, pričom použijete iba historické údaje o zaťažení. Pred začiatkom je však užitočné pochopiť, čo sa deje na pozadí.

## Niekoľko definícií

Keď sa stretnete s pojmom „časový rad“, mali by ste rozumieť jeho použitiu v niekoľkých rôznych kontextoch.

🎓 **Časový rad**

V matematike je „časový rad postupnosť údajových bodov usporiadaných (alebo uvedených či znázornených v grafe) v časovom poradí. Časový rad je najčastejšie postupnosť zaznamenaná v po sebe nasledujúcich, rovnako vzdialených časových okamihoch.“ Príkladom časového radu je denná záverečná hodnota indexu [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Grafy časových radov a štatistické modelovanie sa často využívajú pri spracovaní signálov, predpovedaní počasia, predpovedaní zemetrasení a v ďalších oblastiach, v ktorých udalosti prebiehajú a údajové body možno znázorniť v čase.

🎓 **Analýza časových radov**

Analýza časových radov je analýza vyššie uvedených údajov časových radov. Údaje časových radov môžu mať rôzne podoby vrátane „prerušovaného časového radu“, ktorý zachytáva vzorce vývoja časového radu pred udalosťou, ktorá ho preruší, aj po nej. Typ potrebnej analýzy závisí od povahy údajov. Samotné údaje časových radov môžu mať podobu postupnosti čísel alebo znakov.

Pri analýze sa používajú rôzne metódy vrátane metód vo frekvenčnej aj časovej oblasti, lineárnych aj nelineárnych metód a ďalších. [Zistite viac](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) o mnohých spôsoboch analýzy tohto typu údajov.

🎓 **Predpovedanie časových radov**

Predpovedanie časových radov využíva model na predpovedanie budúcich hodnôt na základe vzorcov, ktoré sa prejavili v údajoch zozbieraných v minulosti. Hoci možno na skúmanie údajov časových radov použiť regresné modely, pričom časové indexy slúžia ako premenné x v grafe, tieto údaje sa najlepšie analyzujú pomocou špeciálnych typov modelov.

Údaje časových radov sú usporiadaným zoznamom pozorovaní, na rozdiel od údajov, ktoré možno analyzovať lineárnou regresiou. Najbežnejším modelom je ARIMA, čo je skratka pre „Autoregressive Integrated Moving Average“ (autoregresný integrovaný kĺzavý priemer).

[Modely ARIMA](https://online.stat.psu.edu/stat510/lesson/1/1.1) „spájajú súčasnú hodnotu radu s jeho minulými hodnotami a minulými chybami predpovedí.“ Najvhodnejšie sú na analýzu údajov v časovej oblasti, v ktorých sú údaje usporiadané v čase.

> Existuje niekoľko typov modelov ARIMA. Viac sa o nich dozviete [tu](https://people.duke.edu/~rnau/411arim.htm) a niektorým sa budete venovať v nasledujúcej lekcii.

V nasledujúcej lekcii vytvoríte model ARIMA pomocou [jednorozmerného časového radu](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), ktorý sa zameriava na jednu premennú, ktorej hodnota sa v čase mení. Príkladom tohto typu údajov je [tento súbor údajov](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) , ktorý zaznamenáva mesačnú koncentráciu CO2 na observatóriu Mauna Loa:

|  CO2   | RokMesiac | Rok  | Mesiac |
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

✅ Určte premennú, ktorá sa v tomto súbore údajov mení v čase

## Charakteristiky časových radov, ktoré treba zvážiť

Pri pohľade na údaje časových radov si môžete všimnúť, že majú [určité charakteristiky](https://online.stat.psu.edu/stat510/lesson/1/1.1) ktoré treba zohľadniť a potlačiť, aby ste lepšie porozumeli ich vzorcom. Ak údaje časových radov chápete ako potenciálny „signál“, ktorý chcete analyzovať, tieto charakteristiky možno považovať za „šum“. Často bude potrebné tento „šum“ znížiť tým, že niektoré z týchto charakteristík vykompenzujete pomocou štatistických techník.

Tu je niekoľko pojmov, ktoré by ste mali poznať, aby ste mohli pracovať s časovými radmi:

🎓 **Trendy**

Trendy sú definované ako merateľný nárast alebo pokles v čase. [Prečítajte si viac](https://machinelearningmastery.com/time-series-trends-in-python). V kontexte časových radov ide o to, ako trendy v časovom rade využívať a v prípade potreby odstraňovať.

🎓 **[Sezónnosť](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Sezónnosť je definovaná ako periodické výkyvy, napríklad zvýšený nápor počas sviatkov, ktorý môže ovplyvniť predaj. [Pozrite sa](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) na to, ako rôzne typy grafov znázorňujú sezónnosť v údajoch.

🎓 **Odľahlé hodnoty**

Odľahlé hodnoty sa výrazne líšia od bežnej variability údajov.

🎓 **Dlhodobý cyklus**

Nezávisle od sezónnosti môžu údaje vykazovať dlhodobý cyklus, napríklad hospodársky pokles trvajúci dlhšie než rok.

🎓 **Konštantná variancia**

Niektoré údaje vykazujú v čase konštantné výkyvy, napríklad spotreba energie cez deň a v noci.

🎓 **Náhle zmeny**

V údajoch môže nastať náhla zmena, ktorú treba ďalej analyzovať. Napríklad náhle zatvorenie podnikov v dôsledku COVID-u spôsobilo zmeny v údajoch.

✅ Tu je [ukážkový graf časového radu](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) znázorňujúci denné míňanie hernej meny počas niekoľkých rokov. Dokážete v týchto údajoch rozpoznať niektorú z uvedených charakteristík?

![Míňanie hernej meny](../../../../translated_images/sk/currency.e7429812bfc8c608.webp)

## Cvičenie – začíname s údajmi o spotrebe elektrickej energie

Začnime vytvorením modelu časového radu na predpovedanie budúcej spotreby elektrickej energie na základe jej minulých hodnôt.

> Údaje v tomto príklade pochádzajú zo súťaže v predpovedaní GEFCom2014. Obsahujú hodinové hodnoty zaťaženia elektrickej siete a teploty za 3 roky, od roku 2012 do roku 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli a Rob J. Hyndman, „Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond“, International Journal of Forecasting, roč. 32, č. 3, s. 896 – 913, júl – september 2016.

1. V `working` priečinku tejto lekcie otvorte súbor _notebook.ipynb_ . Začnite pridaním knižníc, ktoré vám pomôžu načítať a vizualizovať údaje

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Poznámka: používate súbory z priloženého `common` priečinka, ktorý nastavuje vaše prostredie a zabezpečuje sťahovanie údajov.

2. Ďalej preskúmajte údaje ako dataframe pomocou volania `load_data()` a `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Vidíte, že sú tu dva stĺpce predstavujúce dátum a zaťaženie:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Teraz vykreslite údaje volaním `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![graf spotreby energie](../../../../translated_images/sk/energy-plot.5fdac3f397a910bc.webp)

4. Teraz vykreslite prvý júlový týždeň roku 2014 tak, že ho zadáte ako vstup do `energy` vo `[from date]: [to date]` vzore:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![júl](../../../../translated_images/sk/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

V nasledujúcej lekcii vytvoríte model ARIMA, pomocou ktorého vytvoríte predpovede.

---

## 🚀 Výzva

Vytvorte zoznam všetkých odvetví a oblastí výskumu, ktorým by podľa vás predpovedanie časových radov pomohlo. Napadá vám využitie týchto techník v umení? V ekonometrike? Ekológii? Maloobchode? Priemysle? Financovaní? Kde ešte?

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Opakovanie a samoštúdium

Hoci sa im tu nebudeme venovať, na zdokonalenie klasických metód predpovedania časových radov sa niekedy používajú neurónové siete. Prečítajte si o nich viac [v tomto článku](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Zadanie

[Vizualizujte ďalšie časové rady](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->