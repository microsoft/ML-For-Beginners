# Utangulizi wa utabiri wa mfululizo wa wakati

![Muhtasari wa mfululizo wa wakati katika mchoro wa sketchnote](../../../../translated_images/sw/ml-timeseries.fb98d25f1013fc0c.webp)

> Mchoro wa sketchnote umetengenezwa na [Tomomi Imura](https://www.twitter.com/girlie_mac)

Katika somo hili na linalofuata, utajifunza kidogo kuhusu utabiri wa mfululizo wa wakati, sehemu ya kuvutia na yenye thamani katika mkusanyiko wa ujuzi wa mwanasayansi wa ML, ambayo haijulikani sana kama mada nyingine. Utabiri wa mfululizo wa wakati ni kama 'mpira wa kioo': kulingana na utendaji wa awali wa kigezo kama vile bei, unaweza kutabiri thamani yake inayoweza kutokea baadaye.

[![Utangulizi wa utabiri wa mfululizo wa wakati](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Bofya picha iliyo juu ili kutazama video kuhusu utabiri wa mfululizo wa wakati

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Ni eneo lenye manufaa na la kuvutia, lenye thamani halisi kwa biashara kutokana na matumizi yake ya moja kwa moja katika matatizo ya upangaji bei, hesabu ya bidhaa na masuala ya mnyororo wa ugavi. Ingawa mbinu za ujifunzaji wa kina zimeanza kutumiwa ili kupata maarifa zaidi na kutabiri vyema utendaji wa baadaye, utabiri wa mfululizo wa wakati bado ni eneo linaloathiriwa pakubwa na mbinu za kawaida za ML.

> Mtaala muhimu wa Penn State kuhusu mfululizo wa wakati unaweza kupatikana [hapa](https://online.stat.psu.edu/stat510/Lesson01)

## Utangulizi

Tuseme unasimamia safu ya mita mahiri za maegesho zinazotoa data kuhusu mara ngapi zinatumika na kwa muda gani kadri muda unavyopita.

> Vipi kama ungeweza kutabiri thamani yake ya baadaye kulingana na sheria za ugavi na mahitaji, ukitumia utendaji wa awali wa mita?

Kutabiri kwa usahihi wakati wa kuchukua hatua ili kufikia lengo lako ni changamoto inayoweza kutatuliwa kwa kutumia utabiri wa mfululizo wa wakati. Kuwatoza watu zaidi wakati wa shughuli nyingi wanapotafuta nafasi ya kuegesha hakutawafurahisha, lakini hiyo itakuwa njia ya uhakika ya kupata mapato ya kusafisha barabara!

Hebu tuchunguze baadhi ya aina za algoriti za mfululizo wa wakati na tuanze daftari la kazi ili kusafisha na kuandaa data. Data utakayochanganua imetokana na shindano la utabiri la GEFCom2014. Ina data ya miaka 3 ya mzigo wa umeme wa kila saa na viwango vya joto kati ya 2012 na 2014. Kwa kuzingatia mifumo ya kihistoria ya mzigo wa umeme na joto, unaweza kutabiri thamani za baadaye za mzigo wa umeme.

Katika somo hili, utachora grafu ya mzigo wa kihistoria badala ya kufanya utabiri. Kwa utabiri rahisi wa saa moja mbele, unaweza kutumia mzigo wa saa hii kutabiri mzigo wa saa inayofuata. Hii inakupa **msingi wa kulinganisha**: utabiri rahisi wa kulinganisha modeli nayo.

## Baadhi ya ufafanuzi

Unapokutana na istilahi 'mfululizo wa wakati', unahitaji kuelewa matumizi yake katika miktadha kadhaa tofauti.

🎓 **Mfululizo wa wakati**

Katika hisabati, “mfululizo wa wakati ni mfululizo wa pointi za data zilizopangwa kwa faharasa (au zilizoorodheshwa au kuchorwa kwenye grafu) kwa mpangilio wa wakati. Mara nyingi zaidi, mfululizo wa wakati ni mkusanyiko wa data unaochukuliwa katika nyakati zinazofuatana na zilizo na vipindi sawa.” Mfano wa mfululizo wa wakati ni thamani ya kila siku ya kufunga soko ya [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Matumizi ya grafu za mfululizo wa wakati na uundaji wa modeli za takwimu hupatikana mara nyingi katika uchakataji wa mawimbi, utabiri wa hali ya hewa, utabiri wa matetemeko ya ardhi na nyanja nyingine ambako matukio hutokea na pointi za data zinaweza kuchorwa kadri muda unavyopita.

🎓 **Uchanganuzi wa mfululizo wa wakati**

Uchanganuzi wa mfululizo wa wakati ni uchanganuzi wa data ya mfululizo wa wakati iliyotajwa hapo juu. Data ya mfululizo wa wakati inaweza kuwa na aina mbalimbali, zikiwemo 'mfululizo wa wakati uliokatizwa' unaotambua mifumo katika mabadiliko ya mfululizo wa wakati kabla na baada ya tukio la kukatiza. Aina ya uchanganuzi unaohitajika kwa mfululizo wa wakati hutegemea asili ya data. Data ya mfululizo wa wakati yenyewe inaweza kuwa mfululizo wa nambari au herufi.

Uchanganuzi unaofanywa hutumia mbinu mbalimbali, zikiwemo za kikoa cha masafa na kikoa cha wakati, za mstari na zisizo za mstari, na nyinginezo. [Pata maelezo zaidi](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) kuhusu njia nyingi za kuchanganua aina hii ya data.

🎓 **Utabiri wa mfululizo wa wakati**

Utabiri wa mfululizo wa wakati ni matumizi ya modeli kutabiri thamani za baadaye kwa kuzingatia mifumo iliyoonyeshwa na data iliyokusanywa hapo awali. Ingawa inawezekana kutumia modeli za urejeshi kuchunguza data ya mfululizo wa wakati, kwa kutumia faharasa za wakati kama vigezo vya x kwenye grafu, data hiyo huchanganuliwa vyema zaidi kwa kutumia aina maalum za modeli.

Data ya mfululizo wa wakati ni orodha ya uchunguzi uliopangwa, tofauti na data inayoweza kuchanganuliwa kwa kutumia urejeshi wa mstari. Aina inayotumika zaidi ni ARIMA, kifupi kinachomaanisha “Wastani wa Kusonga Jumuishi wa Kujirudiarudia” (Autoregressive Integrated Moving Average).

[Modeli za ARIMA](https://online.stat.psu.edu/stat510/Lesson01) “huhusisha thamani ya sasa ya mfululizo na thamani za awali pamoja na makosa ya awali ya utabiri.” Zinafaa zaidi kwa kuchanganua data ya kikoa cha wakati, ambapo data hupangwa kulingana na muda.

> Kuna aina kadhaa za modeli za ARIMA, ambazo unaweza kujifunza kuzihusu [hapa](https://people.duke.edu/~rnau/411arim.htm) na ambazo utazigusia katika somo linalofuata.

Katika somo linalofuata, utaunda modeli ya ARIMA ukitumia [Mfululizo wa Wakati wa Kigezo Kimoja](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), unaozingatia kigezo kimoja kinachobadilisha thamani yake kadri muda unavyopita. Mfano wa aina hii ya data ni [seti hii ya data](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) inayorekodi mkusanyiko wa CO2 wa kila mwezi katika Kituo cha Uangalizi cha Mauna Loa:

|  CO2   | MwakaMwezi | Mwaka  | Mwezi |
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

✅ Tambua kigezo kinachobadilika kadri muda unavyopita katika seti hii ya data

## Sifa za data ya mfululizo wa wakati za kuzingatia

Unapotazama data ya mfululizo wa wakati, unaweza kugundua kuwa ina [sifa fulani](https://online.stat.psu.edu/stat510/Lesson01) ambazo unahitaji kuzingatia na kudhibiti ili kuelewa vyema mifumo yake. Ukichukulia data ya mfululizo wa wakati kuwa inaweza kutoa 'ishara' unayotaka kuchanganua, sifa hizi zinaweza kuonekana kama 'kelele'. Mara nyingi utahitaji kupunguza 'kelele' hii kwa kufidia baadhi ya sifa hizi kwa kutumia mbinu za takwimu.

Hapa kuna dhana kadhaa unazopaswa kuzijua ili uweze kufanya kazi na mfululizo wa wakati:

🎓 **Mielekeo**

Mielekeo hufafanuliwa kama ongezeko na upungufu unaoweza kupimwa kadri muda unavyopita. [Soma zaidi](https://machinelearningmastery.com/time-series-trends-in-python). Katika muktadha wa mfululizo wa wakati, hii inahusu jinsi ya kutumia mielekeo katika mfululizo wako wa wakati na, ikihitajika, kuiondoa.

🎓 **[Mabadiliko ya msimu](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Mabadiliko ya msimu hufafanuliwa kama mabadiliko ya mara kwa mara, kama vile ongezeko la shughuli wakati wa likizo ambalo linaweza kuathiri mauzo, kwa mfano. [Tazama](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) jinsi aina mbalimbali za grafu zinavyoonyesha mabadiliko ya msimu katika data.

🎓 **Thamani zisizo za kawaida**

Thamani zisizo za kawaida ziko mbali sana na tofauti za kawaida za data.

🎓 **Mzunguko wa muda mrefu**

Bila kutegemea mabadiliko ya msimu, data inaweza kuonyesha mzunguko wa muda mrefu kama vile mdororo wa kiuchumi unaodumu zaidi ya mwaka mmoja.

🎓 **Tofauti isiyobadilika**

Kadri muda unavyopita, baadhi ya data huonyesha mabadiliko yasiyobadilika, kama vile matumizi ya nishati wakati wa mchana na usiku.

🎓 **Mabadiliko ya ghafla**

Data inaweza kuonyesha mabadiliko ya ghafla yanayohitaji uchanganuzi zaidi. Kwa mfano, kufungwa kwa ghafla kwa biashara kutokana na COVID kulisababisha mabadiliko katika data.

✅ Hapa kuna [grafu ya mfano ya mfululizo wa wakati](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) inayoonyesha kiasi cha sarafu ya ndani ya mchezo kilichotumika kila siku kwa miaka kadhaa. Je, unaweza kutambua sifa zozote zilizoorodheshwa hapo juu katika data hii?

![Matumizi ya sarafu ya ndani ya mchezo](../../../../translated_images/sw/currency.e7429812bfc8c608.webp)

## Zoezi - kuanza na data ya matumizi ya nishati

Hebu tutafute mifumo katika matumizi ya nishati ya awali inayoweza kutusaidia kutabiri matumizi ya baadaye.

> Data katika mfano huu imetokana na shindano la utabiri la GEFCom2014. Ina data ya miaka 3 ya mzigo wa umeme wa kila saa na viwango vya joto kati ya 2012 na 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli na Rob J. Hyndman, “Utabiri wa nishati wa uwezekano: Shindano la Kimataifa la Utabiri wa Nishati la 2014 na baadaye”, International Journal of Forecasting, juz. 32, na. 3, uk. 896-913, Julai-Septemba, 2016.

1. Katika `working` folda ya somo hili, fungua _notebook.ipynb_ faili. Anza kwa kuongeza maktaba zitakazokusaidia kupakia na kuonyesha data kwa grafu

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Kumbuka, unatumia faili kutoka kwenye `common` folda iliyojumuishwa ambayo huweka mazingira yako na kushughulikia upakuaji wa data.

2. Kisha, chunguza data kama dataframe kwa kuita `load_data()` na `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Unaweza kuona kuwa kuna safu wima mbili zinazowakilisha tarehe na mzigo:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Sasa, chora grafu ya data kwa kuita `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![grafu ya nishati](../../../../translated_images/sw/energy-plot.5fdac3f397a910bc.webp)

4. Sasa, chora grafu ya wiki ya kwanza ya Julai 2014 kwa kuiweka kama ingizo kwenye `energy` katika `[from date]: [to date]` muundo:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![Julai](../../../../translated_images/sw/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

Katika somo linalofuata, utaunda modeli ya ARIMA ili kutoa baadhi ya utabiri.

---

## 🚀Changamoto

Tengeneza orodha ya sekta zote na maeneo ya uchunguzi unayoweza kufikiria ambayo yangefaidika na utabiri wa mfululizo wa wakati. Je, unaweza kufikiria matumizi ya mbinu hizi katika sanaa? Katika uchumi wa kiekonometri? Ikolojia? Uuzaji wa rejareja? Viwanda? Fedha? Kwingineko?

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Mapitio na kujisomea

Ingawa hatutazijadili hapa, mitandao ya neva wakati mwingine hutumiwa kuboresha mbinu za kawaida za utabiri wa mfululizo wa wakati. Soma zaidi kuzihusu [katika makala hii](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Kazi ya kufanya

[Onyesha grafu za mfululizo zaidi wa wakati](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->