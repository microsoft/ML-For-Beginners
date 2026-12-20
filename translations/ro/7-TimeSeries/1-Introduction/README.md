# Introducere în prognoza seriilor temporale

![Rezumat al seriilor temporale într-o schiță vizuală](../../../../translated_images/ro/ml-timeseries.fb98d25f1013fc0c.webp)

> Schiță vizuală de [Tomomi Imura](https://www.twitter.com/girlie_mac)

În această lecție și în următoarea, vei afla câte ceva despre prognoza seriilor temporale, un domeniu interesant și valoros din arsenalul unui specialist în învățarea automată, dar mai puțin cunoscut decât alte subiecte. Prognoza seriilor temporale este un fel de „glob de cristal”: pe baza performanțelor trecute ale unei variabile, precum prețul, îi poți prezice valoarea potențială viitoare.

[![Introducere în prognoza seriilor temporale](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Dă clic pe imaginea de mai sus pentru un videoclip despre prognoza seriilor temporale

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Este un domeniu util și interesant, cu valoare reală pentru afaceri, având în vedere aplicarea sa directă la probleme legate de prețuri, inventar și lanțul de aprovizionare. Deși tehnicile de învățare profundă au început să fie folosite pentru a obține mai multe informații și a prezice mai bine performanțele viitoare, prognoza seriilor temporale rămâne un domeniu puternic influențat de tehnicile clasice de învățare automată.

> Programa utilă a Penn State despre seriile temporale poate fi găsită [aici](https://online.stat.psu.edu/stat510/Lesson01)

## Introducere

Să presupunem că administrezi o rețea de parcometre inteligente care furnizează date despre frecvența și durata utilizării lor de-a lungul timpului.

> Dacă ai putea prezice, pe baza performanțelor trecute ale parcometrului, valoarea sa viitoare, conform legilor cererii și ofertei?

A prezice cu precizie când trebuie să acționezi pentru a-ți atinge scopul este o provocare care poate fi abordată prin prognoza seriilor temporale. Oamenii nu s-ar bucura să plătească mai mult în perioadele aglomerate, când caută un loc de parcare, dar aceasta ar fi o modalitate sigură de a genera venituri pentru curățarea străzilor!

Să explorăm câteva tipuri de algoritmi pentru serii temporale și să începem un notebook pentru a curăța și pregăti niște date. Datele pe care le vei analiza provin din competiția de prognoză GEFCom2014. Acestea constau în valori orare ale consumului de energie electrică și ale temperaturii, pe o perioadă de 3 ani, între 2012 și 2014. Pe baza modelelor istorice ale consumului de energie electrică și ale temperaturii, poți prezice valorile viitoare ale consumului de energie electrică.

În această lecție, vei reprezenta grafic consumul istoric, în loc să faci o prognoză. Pentru o prognoză simplă cu un pas înainte, ai putea folosi consumul din această oră pentru a prezice consumul din ora următoare. Astfel obții o **valoare de referință**: o prognoză simplă cu care poți compara un model.

## Câteva definiții

Când întâlnești termenul „serie temporală”, trebuie să-i înțelegi utilizarea în mai multe contexte diferite.

🎓 **Serie temporală**

În matematică, „o serie temporală este o serie de puncte de date indexate (sau enumerate ori reprezentate grafic) în ordine cronologică. Cel mai adesea, o serie temporală este o secvență înregistrată la momente succesive, la intervale egale.” Un exemplu de serie temporală este valoarea zilnică de închidere a indicelui [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Reprezentarea grafică a seriilor temporale și modelarea statistică sunt folosite frecvent în procesarea semnalelor, prognoza meteo, predicția cutremurelor și în alte domenii în care evenimentele au loc, iar punctele de date pot fi reprezentate grafic în timp.

🎓 **Analiza seriilor temporale**

Analiza seriilor temporale este analiza datelor din seriile temporale menționate mai sus. Datele seriilor temporale pot avea forme distincte, inclusiv forma unor „serii temporale întrerupte”, care detectează modele în evoluția unei serii temporale înainte și după un eveniment perturbator. Tipul de analiză necesar pentru seria temporală depinde de natura datelor. Datele seriilor temporale pot consta în șiruri de numere sau de caractere.

Analiza care trebuie efectuată folosește o varietate de metode, inclusiv metode în domeniul frecvenței și în domeniul timpului, liniare și neliniare și altele. [Află mai multe](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) despre numeroasele modalități de analiză a acestui tip de date.

🎓 **Prognoza seriilor temporale**

Prognoza seriilor temporale presupune utilizarea unui model pentru a prezice valori viitoare pe baza modelelor evidențiate de datele colectate anterior. Deși este posibil să folosești modele de regresie pentru a explora datele seriilor temporale, utilizând indicii temporali ca variabile x pe un grafic, astfel de date sunt analizate cel mai bine cu ajutorul unor tipuri speciale de modele.

Datele seriilor temporale reprezintă o listă de observații ordonate, spre deosebire de datele care pot fi analizate prin regresie liniară. Cel mai frecvent model este ARIMA, acronim pentru „medie mobilă autoregresivă integrată”.

[Modelele ARIMA](https://online.stat.psu.edu/stat510/Lesson01) „relaționează valoarea curentă a unei serii cu valorile anterioare și erorile de predicție anterioare”. Sunt cele mai potrivite pentru analiza datelor din domeniul timpului, în care datele sunt ordonate în timp.

> Există mai multe tipuri de modele ARIMA, despre care poți afla [aici](https://people.duke.edu/~rnau/411arim.htm) și pe care le vei aborda în lecția următoare.

În lecția următoare, vei construi un model ARIMA folosind [Serii temporale univariate](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), care se concentrează asupra unei singure variabile, a cărei valoare se schimbă în timp. Un exemplu de acest tip de date este [acest set de date](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) care înregistrează concentrația lunară de CO2 la Observatorul Mauna Loa:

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

✅ Identifică variabila care se schimbă în timp în acest set de date

## Caracteristicile datelor seriilor temporale de luat în considerare

Când analizezi datele seriilor temporale, poți observa că au [anumite caracteristici](https://online.stat.psu.edu/stat510/Lesson01) de care trebuie să ții cont și pe care trebuie să le atenuezi pentru a le înțelege mai bine modelele. Dacă privești datele seriilor temporale ca pe un posibil „semnal” pe care vrei să-l analizezi, aceste caracteristici pot fi considerate „zgomot”. De multe ori, va trebui să reduci acest „zgomot”, compensând unele dintre aceste caracteristici cu ajutorul unor tehnici statistice.

Iată câteva concepte pe care ar trebui să le cunoști pentru a putea lucra cu serii temporale:

🎓 **Tendințe**

Tendințele sunt definite ca creșteri și scăderi măsurabile în timp. [Citește mai multe](https://machinelearningmastery.com/time-series-trends-in-python). În contextul seriilor temporale, este vorba despre cum să folosești tendințele și, dacă este necesar, să le elimini din seria temporală.

🎓 **[Sezonalitate](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Sezonalitatea este definită ca fluctuații periodice, precum creșterea aglomerației de sărbători, care ar putea afecta vânzările, de exemplu. [Privește](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) cum ilustrează diferitele tipuri de grafice sezonalitatea datelor.

🎓 **Valori aberante**

Valorile aberante se află mult în afara variației standard a datelor.

🎓 **Ciclu pe termen lung**

Independent de sezonalitate, datele pot prezenta un ciclu pe termen lung, cum ar fi o recesiune economică ce durează mai mult de un an.

🎓 **Variație constantă**

De-a lungul timpului, unele date prezintă fluctuații constante, precum consumul de energie ziua și noaptea.

🎓 **Schimbări bruște**

Datele pot prezenta o schimbare bruscă, care ar putea necesita o analiză suplimentară. De exemplu, închiderea bruscă a întreprinderilor din cauza COVID a provocat schimbări în date.

✅ Iată un [grafic exemplificativ al unei serii temporale](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) care arată cheltuielile zilnice de monedă virtuală dintr-un joc, de-a lungul câtorva ani. Poți identifica în aceste date vreuna dintre caracteristicile enumerate mai sus?

![Cheltuieli cu moneda virtuală din joc](../../../../translated_images/ro/currency.e7429812bfc8c608.webp)

## Exercițiu - să începem cu datele despre consumul de energie

Să căutăm modele în consumul de energie din trecut, care ne-ar putea ajuta să prezicem consumul viitor.

> Datele din acest exemplu provin din competiția de prognoză GEFCom2014. Acestea constau în valori orare ale consumului de energie electrică și ale temperaturii, pe o perioadă de 3 ani, între 2012 și 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli și Rob J. Hyndman, „Prognoza probabilistică a energiei: Global Energy Forecasting Competition 2014 și ulterior”, International Journal of Forecasting, vol. 32, nr. 3, pp. 896-913, iulie-septembrie 2016.

1. În `working` dosarul acestei lecții, deschide _notebook.ipynb_ fișierul. Începe prin a adăuga biblioteci care te vor ajuta să încarci și să vizualizezi datele

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Observație: folosești fișierele din dosarul `common` inclus, care îți configurează mediul și se ocupă de descărcarea datelor.

2. Apoi, examinează datele ca dataframe apelând `load_data()` și `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Poți vedea că există două coloane, care reprezintă data și consumul:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Acum, reprezintă grafic datele apelând `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![graficul energiei](../../../../translated_images/ro/energy-plot.5fdac3f397a910bc.webp)

4. Acum, reprezintă grafic prima săptămână din iulie 2014, furnizând-o ca intrare pentru `energy` în `[from date]: [to date]` formatul:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![iulie](../../../../translated_images/ro/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

În lecția următoare, vei crea un model ARIMA pentru a genera niște prognoze.

---

## 🚀 Provocare

Fă o listă cu toate industriile și domeniile de cercetare la care te poți gândi și care ar beneficia de prognoza seriilor temporale. Îți poți imagina o aplicație a acestor tehnici în artă? În econometrie? Ecologie? Comerț cu amănuntul? Industrie? Finanțe? În ce alte domenii?

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Recapitulare și studiu individual

Deși nu le vom aborda aici, rețelele neuronale sunt folosite uneori pentru a îmbunătăți metodele clasice de prognoză a seriilor temporale. Citește mai multe despre ele [în acest articol](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Temă

[Vizualizează și alte serii temporale](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->