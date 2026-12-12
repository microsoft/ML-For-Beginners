# Introducere în prognozarea seriilor temporale

![Rezumatul seriilor temporale într-o notiță vizuală](../../../../translated_images/ro/ml-timeseries.fb98d25f1013fc0c.webp)

> Notiță vizuală realizată de [Tomomi Imura](https://www.twitter.com/girlie_mac)

În această lecție și în următoarea, vei afla câte ceva despre prognozarea seriilor temporale, o componentă interesantă și valoroasă a repertoriului unui specialist în ML, dar mai puțin cunoscută decât alte subiecte. Prognozarea seriilor temporale este un fel de „glob de cristal”: pe baza performanței trecute a unei variabile, precum prețul, poți estima valoarea sa viitoare.

[![Introducere în prognozarea seriilor temporale](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Dă clic pe imaginea de mai sus pentru a viziona un videoclip despre prognozarea seriilor temporale

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Este un domeniu util și interesant, cu valoare reală pentru afaceri, având în vedere aplicarea sa directă la probleme legate de stabilirea prețurilor, inventar și lanțul de aprovizionare. Deși tehnicile de învățare profundă au început să fie folosite pentru a obține mai multe informații și a prezice mai bine performanțele viitoare, prognozarea seriilor temporale rămâne un domeniu influențat în mare măsură de tehnicile clasice de ML.

> Programa utilă a Penn State despre seriile temporale poate fi găsită [aici](https://online.stat.psu.edu/stat510/lesson/1)

## Introducere

Să presupunem că administrezi o rețea de parcometre inteligente care furnizează date despre frecvența și durata utilizării lor în timp.

> Dacă ai putea prezice, pe baza performanței anterioare a parcometrului, valoarea sa viitoare conform legilor cererii și ofertei?

Să prezici cu exactitate când să acționezi pentru a-ți atinge obiectivul este o provocare care poate fi abordată prin prognozarea seriilor temporale. Oamenii nu s-ar bucura să li se ceară mai mult în perioadele aglomerate, când caută un loc de parcare, dar ar fi o modalitate sigură de a genera venituri pentru curățarea străzilor!

Să explorăm câteva tipuri de algoritmi pentru serii temporale și să începem un notebook pentru curățarea și pregătirea unor date. Datele pe care le vei analiza provin din competiția de prognozare GEFCom2014. Acestea constau în valori orare ale sarcinii electrice și ale temperaturii pe o perioadă de 3 ani, între 2012 și 2014. Pe baza tiparelor istorice ale sarcinii electrice și temperaturii, poți prezice valorile viitoare ale sarcinii electrice.

În acest exemplu, vei învăța să prognozezi cu un singur pas înainte, folosind doar datele istorice despre sarcină. Totuși, înainte de a începe, este util să înțelegi ce se întâmplă în culise.

## Câteva definiții

Când întâlnești termenul „serie temporală”, trebuie să-i înțelegi utilizarea în mai multe contexte diferite.

🎓 **Serie temporală**

În matematică, „o serie temporală este o succesiune de puncte de date indexate (sau enumerate ori reprezentate grafic) în ordine cronologică. Cel mai frecvent, o serie temporală este o succesiune prelevată la momente succesive, echidistante în timp.” Un exemplu de serie temporală este valoarea zilnică de închidere a indicelui [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Graficele seriilor temporale și modelarea statistică sunt utilizate frecvent în procesarea semnalelor, prognoza meteo, predicția cutremurelor și în alte domenii în care evenimentele se produc în timp, iar punctele de date pot fi reprezentate grafic în funcție de timp.

🎓 **Analiza seriilor temporale**

Analiza seriilor temporale este analiza datelor din seriile temporale menționate mai sus. Datele de serii temporale pot avea forme distincte, inclusiv „serii temporale întrerupte”, care detectează tipare în evoluția unei serii temporale înainte și după un eveniment perturbator. Tipul de analiză necesar pentru seria temporală depinde de natura datelor. Datele seriilor temporale pot lua forma unor șiruri de numere sau de caractere.

Analiza care trebuie efectuată folosește o varietate de metode, inclusiv metode în domeniul frecvențelor și în domeniul timpului, liniare și neliniare, precum și altele. [Află mai multe](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) despre numeroasele modalități de analiză a acestui tip de date.

🎓 **Prognozarea seriilor temporale**

Prognozarea seriilor temporale presupune utilizarea unui model pentru a prezice valori viitoare pe baza tiparelor observate în datele colectate anterior. Deși este posibil să folosești modele de regresie pentru a explora datele seriilor temporale, cu indicii temporali ca variabile x pe un grafic, astfel de date sunt analizate cel mai bine cu ajutorul unor tipuri speciale de modele.

Datele seriilor temporale reprezintă o listă de observații ordonate, spre deosebire de datele care pot fi analizate prin regresie liniară. Cel mai frecvent se folosește ARIMA, un acronim pentru „Autoregressive Integrated Moving Average” (medie mobilă integrată autoregresivă).

[Modelele ARIMA](https://online.stat.psu.edu/stat510/lesson/1/1.1) „raportează valoarea curentă a unei serii la valorile anterioare și la erorile de predicție anterioare”. Sunt cele mai potrivite pentru analiza datelor din domeniul timpului, în care datele sunt ordonate în timp.

> Există mai multe tipuri de modele ARIMA, despre care poți afla [aici](https://people.duke.edu/~rnau/411arim.htm) și pe care le vei aborda în lecția următoare.

În lecția următoare, vei construi un model ARIMA folosind [serii temporale univariate](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), care se concentrează asupra unei singure variabile a cărei valoare se modifică în timp. Un exemplu de astfel de date este [acest set de date](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) care înregistrează concentrația lunară de CO2 la Observatorul Mauna Loa:

|  CO2   | AnLună | An  | Lună |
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

✅ Identifică variabila care se modifică în timp în acest set de date

## Caracteristici ale datelor de serii temporale de avut în vedere

Când analizezi datele seriilor temporale, s-ar putea să observi că au [anumite caracteristici](https://online.stat.psu.edu/stat510/lesson/1/1.1) de care trebuie să ții cont și pe care trebuie să le atenuezi pentru a le înțelege mai bine tiparele. Dacă privești datele seriilor temporale ca pe un potențial „semnal” pe care vrei să-l analizezi, aceste caracteristici pot fi considerate „zgomot”. De multe ori, va trebui să reduci acest „zgomot” compensând unele dintre aceste caracteristici cu ajutorul unor tehnici statistice.

Iată câteva concepte pe care ar trebui să le cunoști pentru a putea lucra cu serii temporale:

🎓 **Tendințe**

Tendințele sunt definite ca creșteri și descreșteri măsurabile în timp. [Citește mai mult](https://machinelearningmastery.com/time-series-trends-in-python). În contextul seriilor temporale, este vorba despre utilizarea tendințelor în seriile temporale și, dacă este necesar, eliminarea lor.

🎓 **[Sezonalitate](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Sezonalitatea este definită ca fluctuații periodice, precum aglomerația din perioada sărbătorilor, care poate afecta vânzările, de exemplu. [Aruncă o privire](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) asupra modului în care diferite tipuri de grafice evidențiază sezonalitatea datelor.

🎓 **Valori aberante**

Valorile aberante se află mult în afara variației standard a datelor.

🎓 **Ciclu pe termen lung**

Independent de sezonalitate, datele pot prezenta un ciclu pe termen lung, precum o recesiune economică ce durează mai mult de un an.

🎓 **Varianță constantă**

În timp, unele date prezintă fluctuații constante, precum consumul de energie din timpul zilei și al nopții.

🎓 **Schimbări bruște**

Datele pot prezenta o schimbare bruscă, care ar putea necesita o analiză suplimentară. De exemplu, închiderea bruscă a întreprinderilor din cauza COVID a provocat modificări ale datelor.

✅ Iată un [grafic cu o serie temporală exemplificativă](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) care arată cheltuielile zilnice cu moneda din joc pe parcursul câtorva ani. Poți identifica în aceste date vreuna dintre caracteristicile enumerate mai sus?

![Cheltuieli cu moneda din joc](../../../../translated_images/ro/currency.e7429812bfc8c608.webp)

## Exercițiu – să începem cu datele despre consumul de energie

Să începem să creăm un model de serii temporale care să prezică viitorul consum de energie pe baza consumului anterior.

> Datele din acest exemplu provin din competiția de prognozare GEFCom2014. Acestea constau în valori orare ale sarcinii electrice și ale temperaturii pe o perioadă de 3 ani, între 2012 și 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli și Rob J. Hyndman, „Prognozarea probabilistică a energiei: Competiția Globală de Prognozare a Energiei din 2014 și perspective”, International Journal of Forecasting, vol. 32, nr. 3, pp. 896–913, iulie–septembrie 2016.

1. În `working` dosarul acestei lecții, deschide _notebook.ipynb_ fișierul. Începe prin a adăuga biblioteci care te vor ajuta să încarci și să vizualizezi datele

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Observă că folosești fișierele din `common` dosarul inclus, care configurează mediul și gestionează descărcarea datelor.

2. Apoi, examinează datele ca dataframe apelând `load_data()` și `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Poți vedea că există două coloane, care reprezintă data și sarcina:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Acum, trasează graficul datelor apelând `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![graficul energiei](../../../../translated_images/ro/energy-plot.5fdac3f397a910bc.webp)

4. Acum, trasează graficul primei săptămâni din iulie 2014, furnizând-o ca intrare pentru `energy` în `[from date]: [to date]` modelul:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![iulie](../../../../translated_images/ro/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

În lecția următoare, vei crea un model ARIMA pentru a genera prognoze.

---

## 🚀 Provocare

Fă o listă cu toate industriile și domeniile de cercetare la care te poți gândi și care ar beneficia de prognozarea seriilor temporale. Îți poți imagina o aplicație a acestor tehnici în arte? În econometrie? Ecologie? Comerț cu amănuntul? Industrie? Finanțe? În ce alte domenii?

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Recapitulare și studiu individual

Deși nu le vom aborda aici, rețelele neuronale sunt uneori folosite pentru a îmbunătăți metodele clasice de prognozare a seriilor temporale. Citește mai multe despre acestea [în acest articol](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Temă

[Vizualizează mai multe serii temporale](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->