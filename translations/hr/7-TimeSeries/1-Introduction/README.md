# Uvod u predviđanje vremenskih nizova

![Sažetak o vremenskim nizovima u obliku sketchnotea](../../../../translated_images/hr/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote izradila [Tomomi Imura](https://www.twitter.com/girlie_mac)

U ovoj i sljedećoj lekciji naučit ćete ponešto o predviđanju vremenskih nizova, zanimljivom i vrijednom dijelu repertoara stručnjaka za strojno učenje, koji je nešto manje poznat od drugih tema. Predviđanje vremenskih nizova neka je vrsta „kristalne kugle”: na temelju prošlih vrijednosti neke varijable, kao što je cijena, možete predvidjeti njezinu moguću buduću vrijednost.

[![Uvod u predviđanje vremenskih nizova](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Kliknite gornju sliku za videozapis o predviđanju vremenskih nizova

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/41)

To je korisno i zanimljivo područje koje donosi stvarnu vrijednost poslovanju jer se izravno primjenjuje na probleme određivanja cijena, zaliha i opskrbnog lanca. Iako su se tehnike dubokog učenja počele upotrebljavati za stjecanje boljih uvida i predviđanje budućih rezultata, predviđanje vremenskih nizova i dalje je područje koje se uvelike oslanja na klasične tehnike strojnog učenja.

> Korisne nastavne materijale Sveučilišta Penn State o vremenskim nizovima možete pronaći [ovdje](https://online.stat.psu.edu/stat510/Lesson01)

## Uvod

Zamislite da održavate niz pametnih parkirnih automata koji prikupljaju podatke o tome koliko se često i koliko dugo upotrebljavaju tijekom vremena.

> Što kada biste na temelju dosadašnjeg rada automata mogli predvidjeti njegovu buduću vrijednost u skladu sa zakonima ponude i potražnje?

Točno predviđanje trenutka djelovanja kako biste ostvarili svoj cilj izazov je koji bi se mogao riješiti predviđanjem vremenskih nizova. Ljudi ne bi bili sretni kad bi im se u vrijeme gužve, dok traže parkirno mjesto, naplaćivalo više, no to bi bio siguran način ostvarivanja prihoda za čišćenje ulica!

Istražimo neke vrste algoritama za vremenske nizove i započnimo radnu bilježnicu za čišćenje i pripremu podataka. Podaci koje ćete analizirati preuzeti su iz natjecanja GEFCom2014 za predviđanje. Sastoje se od satnih vrijednosti opterećenja električne mreže i temperature za tri godine, od 2012. do 2014. Na temelju povijesnih obrazaca opterećenja električne mreže i temperature možete predvidjeti buduće vrijednosti opterećenja električne mreže.

U ovoj ćete lekciji prikazati povijesno opterećenje, a ne izraditi prognozu. Za jednostavnu prognozu za jedan sat unaprijed mogli biste upotrijebiti opterećenje u ovom satu kao predviđanje za sljedeći sat. Tako dobivate **polaznu vrijednost**: jednostavnu prognozu s kojom možete usporediti model.

## Neke definicije

Kad naiđete na izraz „vremenski niz”, važno je razumjeti njegovu upotrebu u nekoliko različitih konteksta.

🎓 **Vremenski niz**

U matematici, „vremenski niz je niz podatkovnih točaka indeksiranih (ili navedenih ili grafički prikazanih) kronološkim redoslijedom. Najčešće je vremenski niz skup podataka prikupljenih u uzastopnim, jednako razmaknutim vremenskim trenucima.” Primjer vremenskog niza je dnevna zaključna vrijednost indeksa [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Prikazi vremenskih nizova i statističko modeliranje često se upotrebljavaju u obradi signala, vremenskoj prognozi, predviđanju potresa i drugim područjima u kojima se događaji odvijaju, a podatkovne se točke mogu prikazati kroz vrijeme.

🎓 **Analiza vremenskih nizova**

Analiza vremenskih nizova jest analiza prethodno spomenutih podataka vremenskih nizova. Podaci vremenskih nizova mogu imati različite oblike, uključujući „prekinute vremenske nizove”, kojima se otkrivaju obrasci u razvoju vremenskog niza prije i nakon događaja koji ga je prekinuo. Vrsta analize potrebna za vremenski niz ovisi o prirodi podataka. Sami podaci vremenskih nizova mogu biti nizovi brojeva ili znakova.

Analiza koja se provodi primjenjuje različite metode, uključujući metode frekvencijske i vremenske domene te linearne i nelinearne metode. [Saznajte više](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) o brojnim načinima analize ove vrste podataka.

🎓 **Predviđanje vremenskih nizova**

Predviđanje vremenskih nizova upotreba je modela za predviđanje budućih vrijednosti na temelju obrazaca koje pokazuju prethodno prikupljeni podaci. Iako se regresijski modeli mogu upotrijebiti za istraživanje podataka vremenskih nizova, pri čemu su vremenski indeksi varijable x na grafu, takve je podatke najbolje analizirati posebnim vrstama modela.

Podaci vremenskih nizova popis su uređenih opažanja, za razliku od podataka koji se mogu analizirati linearnom regresijom. Najčešći je model ARIMA, kratica od „Autoregressive Integrated Moving Average” (autoregresijski integrirani pomični prosjek).

[ARIMA modeli](https://online.stat.psu.edu/stat510/Lesson01) „povezuju trenutačnu vrijednost niza s prošlim vrijednostima i pogreškama prošlih predviđanja”. Najprikladniji su za analizu podataka vremenske domene, u kojima su podaci poredani vremenskim redoslijedom.

> Postoji nekoliko vrsta ARIMA modela o kojima možete saznati više [ovdje](https://people.duke.edu/~rnau/411arim.htm) i kojima ćete se baviti u sljedećoj lekciji.

U sljedećoj ćete lekciji izraditi ARIMA model upotrebom [jednovarijatnog vremenskog niza](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), koji se usredotočuje na jednu varijablu čija se vrijednost mijenja tijekom vremena. Primjer takve vrste podataka je [ovaj skup podataka](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) koji bilježi mjesečnu koncentraciju CO2 u zvjezdarnici Mauna Loa:

|  CO2   | GodinaMjesec | Godina  | Mjesec |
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

✅ Utvrdite varijablu koja se mijenja tijekom vremena u ovom skupu podataka

## Značajke vremenskih nizova koje treba uzeti u obzir

Pri promatranju podataka vremenskih nizova mogli biste primijetiti da imaju [određene značajke](https://online.stat.psu.edu/stat510/Lesson01) koje trebate uzeti u obzir i ublažiti kako biste bolje razumjeli njihove obrasce. Ako podatke vremenskih nizova promatrate kao mogući „signal” koji želite analizirati, te se značajke mogu smatrati „šumom”. Često ćete taj „šum” morati smanjiti statističkim tehnikama kojima se neutraliziraju neke od tih značajki.

Ovo su pojmovi koje biste trebali poznavati kako biste mogli raditi s vremenskim nizovima:

🎓 **Trendovi**

Trendovi su mjerljiva povećanja i smanjenja tijekom vremena. [Pročitajte više](https://machinelearningmastery.com/time-series-trends-in-python). U kontekstu vremenskih nizova riječ je o tome kako prepoznati trendove u nizu i po potrebi ih ukloniti.

🎓 **[Sezonalnost](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Sezonalnost su periodična kolebanja, primjerice blagdanska navala koja može utjecati na prodaju. [Pogledajte](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) kako različite vrste prikaza pokazuju sezonalnost u podacima.

🎓 **Odstupajuće vrijednosti**

Odstupajuće vrijednosti znatno se razlikuju od uobičajene varijabilnosti podataka.

🎓 **Dugoročni ciklus**

Neovisno o sezonalnosti, podaci mogu pokazivati dugoročni ciklus, kao što je gospodarska kriza koja traje dulje od godinu dana.

🎓 **Konstantna varijanca**

Neki podaci pokazuju konstantna kolebanja tijekom vremena, primjerice potrošnja energije danju i noću.

🎓 **Nagle promjene**

Podaci mogu pokazivati naglu promjenu koju je možda potrebno dodatno analizirati. Primjerice, naglo zatvaranje poduzeća zbog bolesti COVID-19 uzrokovalo je promjene u podacima.

✅ Ovdje je [primjer prikaza vremenskog niza](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) koji prikazuje dnevnu potrošnju valute u igri tijekom nekoliko godina. Možete li u tim podacima prepoznati neku od gore navedenih značajki?

![Potrošnja valute u igri](../../../../translated_images/hr/currency.e7429812bfc8c608.webp)

## Vježba – početak rada s podacima o potrošnji električne energije

Potražimo obrasce u dosadašnjoj potrošnji električne energije koji bi nam mogli pomoći predvidjeti buduću potrošnju.

> Podaci u ovom primjeru preuzeti su iz natjecanja GEFCom2014 za predviđanje. Sastoje se od satnih vrijednosti opterećenja električne mreže i temperature za tri godine, od 2012. do 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli i Rob J. Hyndman, „Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond”, International Journal of Forecasting, sv. 32, br. 3, str. 896–913, srpanj–rujan 2016.

1. U mapi `working` ove lekcije otvorite datoteku _notebook.ipynb_ Započnite dodavanjem biblioteka koje će vam pomoći učitati i vizualizirati podatke

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Napomena: upotrebljavate datoteke iz uključene `common` mape koja postavlja vaše okruženje i preuzima podatke.

2. Zatim pregledajte podatke kao podatkovni okvir pozivom funkcije `load_data()` i `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Vidite da postoje dva stupca koji predstavljaju datum i opterećenje:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Sada prikažite podatke pozivom funkcije `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![grafikon energije](../../../../translated_images/hr/energy-plot.5fdac3f397a910bc.webp)

4. Sada prikažite prvi tjedan srpnja 2014. tako da ga proslijedite kao ulaz funkciji `energy` u `[from date]: [to date]` obliku:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![srpanj](../../../../translated_images/hr/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

U sljedećoj ćete lekciji izraditi ARIMA model za izradu prognoza.

---

## 🚀Izazov

Sastavite popis svih industrija i područja istraživanja kojima bi koristilo predviđanje vremenskih nizova. Možete li se sjetiti primjene tih tehnika u umjetnosti? Ekonometriji? Ekologiji? Trgovini na malo? Industriji? Financijama? U kojem još području?

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Ponavljanje i samostalno učenje

Iako ih ovdje nećemo obrađivati, neuronske se mreže ponekad upotrebljavaju za poboljšanje klasičnih metoda predviđanja vremenskih nizova. Više o njima pročitajte [u ovom članku](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Zadatak

[Vizualizirajte još neke vremenske nizove](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->