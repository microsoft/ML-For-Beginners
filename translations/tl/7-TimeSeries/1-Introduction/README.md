# Panimula sa pagtataya ng seryeng pang-oras

![Buod ng seryeng pang-oras sa isang sketchnote](../../../../translated_images/tl/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote ni [Tomomi Imura](https://www.twitter.com/girlie_mac)

Sa araling ito at sa susunod, matututo ka nang kaunti tungkol sa pagtataya ng seryeng pang-oras, isang kawili-wili at mahalagang bahagi ng kasanayan ng isang siyentista sa ML na hindi gaanong kilala kumpara sa ibang paksa. Para itong isang “bolang kristal”: batay sa nakaraang takbo ng isang baryabol gaya ng presyo, mahuhulaan mo ang posibleng halaga nito sa hinaharap.

[![Panimula sa pagtataya ng seryeng pang-oras](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 I-click ang larawan sa itaas para sa isang video tungkol sa pagtataya ng seryeng pang-oras

## [Pagsusulit bago ang leksiyon](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Isa itong kapaki-pakinabang at kawili-wiling larangan na may tunay na halaga para sa negosyo, dahil tuwiran itong magagamit sa mga usapin ng pagtatakda ng presyo, imbentaryo, at supply chain. Nagsimula nang gamitin ang mga teknik ng deep learning upang makakuha ng higit pang kaalaman at mas mahusay na mahulaan ang magiging takbo sa hinaharap, ngunit lubos pa ring nakabatay ang pagtataya ng seryeng pang-oras sa mga klasikong teknik ng ML.

> Makikita [dito](https://online.stat.psu.edu/stat510/Lesson01)

## Panimula

Ipagpalagay na namamahala ka ng hanay ng mga smart parking meter na nagbibigay ng datos tungkol sa dalas at tagal ng paggamit sa mga ito sa paglipas ng panahon.

> Paano kung mahuhulaan mo ang magiging halaga ng metro sa hinaharap batay sa nakaraang takbo nito at sa mga batas ng supply at demand?

Isang hamon ang tumpak na paghula kung kailan kikilos upang makamit ang iyong layunin; makatutulong dito ang pagtataya ng seryeng pang-oras. Hindi matutuwa ang mga tao kung sisingilin sila nang mas mahal sa mga oras na matao at naghahanap sila ng paradahan, pero tiyak na paraan ito upang kumita sa paglilinis ng mga kalye!

Tuklasin natin ang ilang uri ng mga algorithm para sa seryeng pang-oras at magsimula ng notebook upang linisin at ihanda ang ilang datos. Kinuha ang datos na susuriin mo mula sa paligsahan sa pagtataya ng GEFCom2014. Binubuo ito ng tatlong taon ng oras-oras na datos ng karga sa kuryente at temperatura mula 2012 hanggang 2014. Batay sa mga makasaysayang padron ng karga sa kuryente at temperatura, mahuhulaan mo ang mga halaga ng karga sa kuryente sa hinaharap.

Sa araling ito, iguguhit mo ang makasaysayang karga sa halip na gumawa ng pagtataya. Para sa simpleng pagtataya nang isang oras sa hinaharap, maaari mong gamitin ang karga sa kasalukuyang oras bilang hula mo para sa susunod na oras. Nagbibigay ito ng **batayang pagtataya**: isang payak na pagtataya na paghahambingan ng isang modelo.

## Ilang depinisyon

Kapag nakita mo ang terminong “time series,” dapat mong maunawaan ang paggamit nito sa ilang magkakaibang konteksto.

🎓 **Seryeng pang-oras**

Sa matematika, “ang seryeng pang-oras ay isang serye ng mga punto ng datos na iniindise (o inililista o ginuguhit) ayon sa pagkakasunod-sunod ng oras. Karaniwan, ang seryeng pang-oras ay isang sunod-sunod na datos na kinukuha sa magkakasunod at magkakapantay ang agwat na mga punto sa oras.” Halimbawa ng seryeng pang-oras ang pang-araw-araw na pangwakas na halaga ng [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Madalas gamitin ang mga grap ng seryeng pang-oras at estadistikal na pagmomodelo sa pagproseso ng signal, pagtataya ng lagay ng panahon, paghula ng lindol, at iba pang larangang nagaganap ang mga pangyayari at nagagrap ang mga punto ng datos sa paglipas ng panahon.

🎓 **Pagsusuri ng seryeng pang-oras**

Ang pagsusuri ng seryeng pang-oras ay ang pagsusuri sa nabanggit na datos ng seryeng pang-oras. Maaaring magkaroon ng iba't ibang anyo ang datos na ito, kabilang ang “interrupted time series,” na tumutukoy sa mga padron sa pagbabago ng seryeng pang-oras bago at pagkatapos ng isang nakagagambalang pangyayari. Nakabatay sa katangian ng datos ang uri ng pagsusuring kailangan para sa seryeng pang-oras. Maaaring binubuo ang datos ng seryeng pang-oras ng mga sunod-sunod na numero o karakter.

Gumagamit ang pagsusuring isasagawa ng iba't ibang pamamaraan, kabilang ang frequency-domain at time-domain, linear at nonlinear, at iba pa. [Matuto pa](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) tungkol sa maraming paraan ng pagsusuri sa ganitong uri ng datos.

🎓 **Pagtataya ng seryeng pang-oras**

Ang pagtataya ng seryeng pang-oras ay paggamit ng isang modelo upang hulaan ang mga halaga sa hinaharap batay sa mga padron na ipinakita ng datos na nakalap noon. Bagama't maaaring gumamit ng mga regression model upang suriin ang datos ng seryeng pang-oras, kung saan mga indeks ng oras ang mga baryabol na x sa grap, pinakamainam na suriin ang ganitong datos gamit ang mga espesyal na uri ng modelo.

Listahan ng mga obserbasyong nakaayos ayon sa pagkakasunod-sunod ang datos ng seryeng pang-oras, di-gaya ng datos na masusuri sa pamamagitan ng linear regression. Ang pinakakaraniwang uri nito ay ARIMA, daglat ng “Autoregressive Integrated Moving Average.”

[Mga ARIMA model](https://online.stat.psu.edu/stat510/Lesson01) “na nag-uugnay sa kasalukuyang halaga ng isang serye sa mga nakaraang halaga at mga dating error sa pagtataya.” Pinakaangkop ang mga ito sa pagsusuri ng datos na time-domain, kung saan nakaayos ang datos ayon sa panahon.

> May ilang uri ng ARIMA model na maaari mong matutuhan [dito](https://people.duke.edu/~rnau/411arim.htm) at tatalakayin mo sa susunod na aralin.

Sa susunod na aralin, gagawa ka ng ARIMA model gamit ang [Univariate Time Series](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), na nakatuon sa iisang baryabol na nagbabago ang halaga sa paglipas ng panahon. Halimbawa ng ganitong uri ng datos ang [dataset na ito](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) na nagtatala ng buwanang konsentrasyon ng CO2 sa Mauna Loa Observatory:

|  CO2   | TaonBuwan | Taon  | Buwan |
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

✅ Tukuyin ang baryabol na nagbabago sa paglipas ng panahon sa dataset na ito

## Mga katangian ng datos ng seryeng pang-oras na dapat isaalang-alang

Kapag tiningnan mo ang datos ng seryeng pang-oras, maaaring mapansin mong mayroon itong [ilang partikular na katangian](https://online.stat.psu.edu/stat510/Lesson01) na kailangan mong isaalang-alang at tugunan upang mas maunawaan ang mga padron nito. Kung ituturing mo ang datos ng seryeng pang-oras bilang posibleng “signal” na nais mong suriin, maituturing na “ingay” ang mga katangiang ito. Kadalasan, kakailanganin mong bawasan ang “ingay” na ito sa pamamagitan ng pagtugon sa ilan sa mga katangiang ito gamit ang mga estadistikal na teknik.

Narito ang ilang konseptong dapat mong malaman upang makapagtrabaho sa seryeng pang-oras:

🎓 **Mga trend**

Ang mga trend ay mga masusukat na pagtaas at pagbaba sa paglipas ng panahon. [Magbasa pa](https://machinelearningmastery.com/time-series-trends-in-python). Sa konteksto ng seryeng pang-oras, tungkol ito sa kung paano gamitin at, kung kinakailangan, alisin ang mga trend sa iyong seryeng pang-oras.

🎓 **[Pamanahon](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Ang pamanahon ay mga panaka-nakang pagbabago, gaya ng dagsa ng mga mamimili tuwing kapaskuhan na maaaring makaapekto sa benta. [Tingnan](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) kung paano ipinakikita ng iba't ibang uri ng grap ang pamanahon sa datos.

🎓 **Mga outlier**

Malayo ang mga outlier sa karaniwang baryasyon ng datos.

🎓 **Pangmatagalang siklo**

Hiwalay sa pamanahon, maaaring magpakita ang datos ng pangmatagalang siklo, gaya ng pagbagsak ng ekonomiya na tumatagal nang mahigit isang taon.

🎓 **Palagiang baryasyon**

Sa paglipas ng panahon, may datos na nagpapakita ng palagiang pagbabagu-bago, gaya ng paggamit ng enerhiya sa araw at gabi.

🎓 **Biglaang pagbabago**

Maaaring magpakita ang datos ng biglaang pagbabago na nangangailangan ng higit pang pagsusuri. Halimbawa, nagdulot ng mga pagbabago sa datos ang biglaang pagsasara ng mga negosyo dahil sa COVID.

✅ Narito ang isang [halimbawang grap ng seryeng pang-oras](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) na nagpapakita ng ginastos na salaping panglaro bawat araw sa loob ng ilang taon. Matutukoy mo ba sa datos na ito ang alinman sa mga katangiang nakalista sa itaas?

![Paggastos ng salaping panglaro](../../../../translated_images/tl/currency.e7429812bfc8c608.webp)

## Ehersisyo - pagsisimula sa datos ng paggamit ng kuryente

Hanapin natin ang mga padron sa nagdaang paggamit ng kuryente na maaaring makatulong sa paghula sa paggamit nito sa hinaharap.

> Kinuha ang datos sa halimbawang ito mula sa paligsahan sa pagtataya ng GEFCom2014. Binubuo ito ng tatlong taon ng oras-oras na datos ng karga sa kuryente at temperatura mula 2012 hanggang 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli at Rob J. Hyndman, “Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond”, International Journal of Forecasting, tomo 32, blg. 3, pp 896-913, Hulyo-Setyembre, 2016.

1. Sa `working` folder ng araling ito, buksan ang _notebook.ipynb_ file. Magsimula sa pagdaragdag ng mga library na tutulong sa pagkarga at pagguniguni ng datos

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Paalala: ginagamit mo ang mga file mula sa kasamang `common` folder na nagse-set up ng iyong kapaligiran at namamahala sa pag-download ng datos.

2. Susunod, suriin ang datos bilang dataframe sa pamamagitan ng pagtawag sa `load_data()` at `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Makikita mong may dalawang kolum na kumakatawan sa petsa at karga:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Ngayon, iguhit ang datos sa pamamagitan ng pagtawag sa `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![grap ng enerhiya](../../../../translated_images/tl/energy-plot.5fdac3f397a910bc.webp)

4. Ngayon, iguhit ang unang linggo ng Hulyo 2014 sa pamamagitan ng pagbibigay nito bilang input sa `energy` sa `[from date]: [to date]` padron:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![Hulyo](../../../../translated_images/tl/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

Sa susunod na aralin, gagawa ka ng ARIMA model upang makalikha ng ilang pagtataya.

---

## 🚀Hamon

Gumawa ng listahan ng lahat ng industriya at larangang maiisip mong makikinabang sa pagtataya ng seryeng pang-oras. May naiisip ka bang aplikasyon ng mga teknik na ito sa sining? Sa ekonometriya? Ekolohiya? Pagtitingi? Industriya? Pananalapi? Saan pa?

## [Pagsusulit pagkatapos ng leksiyon](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Pagbabalik-aral at sariling pag-aaral

Bagama't hindi natin tatalakayin dito, minsan ay ginagamit ang mga neural network upang pahusayin ang mga klasikong pamamaraan ng pagtataya ng seryeng pang-oras. Magbasa pa tungkol sa mga ito [sa artikulong ito](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Takdang-aralin

[Gumuniguni pa ng ilang seryeng pang-oras](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->