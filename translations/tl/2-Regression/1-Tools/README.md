# Magsimula sa Python at Scikit-learn para sa mga modelo ng regression

![Buod ng mga regression sa isang sketchnote](../../../../translated_images/tl/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote ni [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Available ang araling ito sa R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Panimula

Sa apat na araling ito, matutuklasan mo kung paano bumuo ng mga modelo ng regression. Tatalakayin natin sandali kung para saan ang mga ito. Pero bago ka gumawa ng anuman, tiyaking handa na ang mga tamang tool para makapagsimula!

Sa araling ito, matututuhan mo kung paano:

- I-configure ang iyong computer para sa mga gawain sa machine learning sa lokal na kapaligiran.
- Gumamit ng Jupyter Notebooks.
- Gumamit ng Scikit-learn, pati na ang pag-install nito.
- Suriin ang linear regression sa pamamagitan ng isang praktikal na ehersisyo.

## Mga pag-install at configuration

[![ML para sa mga baguhan - Ihanda ang iyong mga tool para bumuo ng mga modelo ng Machine Learning](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 I-click ang larawan sa itaas para manood ng maikling video na nagpapakita kung paano i-configure ang iyong computer para sa ML.

1. **I-install ang Python**. Tiyaking [Python](https://www.python.org/downloads/) ay naka-install sa iyong computer. Gagamitin mo ang Python para sa maraming gawain sa data science at machine learning. Naka-install na ang Python sa karamihan ng mga computer. Para sa gabay sa pag-set up, sundin ang [tutorial sa Python para sa Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Gayunman, may ilang paggamit ng Python na nangangailangan ng isang bersyon ng software, samantalang ibang bersyon naman ang kailangan ng iba. Dahil dito, mainam na gumamit ng [virtual environment](https://docs.python.org/3/library/venv.html).

2. **I-install ang Visual Studio Code**. Tiyaking naka-install ang Visual Studio Code sa iyong computer. Sundin ang mga tagubiling ito para [i-install ang Visual Studio Code](https://code.visualstudio.com/) para sa pangunahing pag-install. Gagamitin mo ang Python sa Visual Studio Code sa kursong ito, kaya maaaring gusto mong matutuhan kung paano [gumamit ng Python sa Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Maging pamilyar sa Python sa pamamagitan ng pagsunod sa koleksiyong ito ng [mga module para matuto](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![I-set up ang Python gamit ang Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 I-click ang larawan sa itaas para sa isang video: paggamit ng Python sa loob ng VS Code.

3. **I-install ang Scikit-learn**, sa pamamagitan ng pagsunod sa [mga tagubiling ito](https://scikit-learn.org/stable/install.html). Dahil kailangan mong tiyaking Python 3 ang ginagamit mo, inirerekomendang gumamit ka ng virtual environment. Tandaan, kung ini-install mo ang library na ito sa M1 Mac, may mga espesyal na tagubilin sa pahinang naka-link sa itaas.

1. **I-install ang Jupyter Notebook**. Kakailanganin mong [i-install ang Jupyter package](https://pypi.org/project/jupyter/).

## Ang kapaligiran mo para sa pagbuo ng ML

Gagamit ka ng **mga notebook** para buuin ang iyong Python code at lumikha ng mga modelo ng machine learning. Karaniwang tool ang ganitong uri ng file para sa mga data scientist, at makikilala ito sa hulapi o extension nito `.ipynb`.

Ang mga notebook ay interaktibong kapaligiran kung saan puwedeng magsulat ng code ang developer, magdagdag ng mga tala at magsulat ng dokumentasyong nakapalibot sa code. Lubhang kapaki-pakinabang ito para sa mga proyektong nakatuon sa eksperimento o pananaliksik.

[![ML para sa mga baguhan - I-set up ang Jupyter Notebooks para makapagsimulang bumuo ng mga modelo ng regression](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 I-click ang larawan sa itaas para manood ng maikling video na nagpapakita kung paano gawin ang ehersisyong ito.

### Ehersisyo - gumamit ng notebook

Sa folder na ito, makikita mo ang file na _notebook.ipynb_.

1. Buksan ang _notebook.ipynb_ sa Visual Studio Code.

   Magsisimula ang isang Jupyter server kasama ang Python 3+ na tumatakbo. Makakakita ka ng mga bahagi ng notebook na maaaring `run`, mga piraso ng code. Mapapatakbo mo ang isang bloke ng code sa pamamagitan ng pagpili sa icon na kahawig ng play button.

1. Piliin ang `md` icon at magdagdag ng kaunting markdown, at ang sumusunod na teksto **# Maligayang pagdating sa iyong notebook**.

   Pagkatapos, magdagdag ng Python code.

1. I-type ang **print('hello notebook')** sa bloke ng code.
1. Piliin ang arrow para patakbuhin ang code.

   Dapat mong makita ang naka-print na pahayag:

    ```output
    hello notebook
    ```

![VS Code na nakabukas ang isang notebook](../../../../translated_images/tl/notebook.4a3ee31f396b8832.webp)

Maaari mong salitan ang code at mga komento para maipaliwanag sa sarili mo ang notebook.

✅ Mag-isip sandali kung gaano kaiba ang kapaligiran sa trabaho ng isang web developer kumpara sa kapaligiran ng isang data scientist.

## Magsimula sa paggamit ng Scikit-learn

Ngayong naka-set up na ang Python sa iyong lokal na kapaligiran at komportable ka nang gumamit ng Jupyter Notebooks, maging pamilyar na rin tayo sa Scikit-learn (bigkasin ito `sci` tulad ng `science`). Nagbibigay ang Scikit-learn ng [malawak na API](https://scikit-learn.org/stable/modules/classes.html#api-ref) para tulungan kang magsagawa ng mga gawain sa ML.

Ayon sa kanilang [website](https://scikit-learn.org/stable/getting_started.html), “Ang Scikit-learn ay isang open source na library ng machine learning na sumusuporta sa supervised at unsupervised learning. Nagbibigay rin ito ng iba't ibang tool para sa pag-aakma ng modelo, paunang pagproseso ng data, pagpili at pagsusuri ng modelo, at marami pang ibang kagamitan.”

Sa kursong ito, gagamit ka ng Scikit-learn at iba pang tool para bumuo ng mga modelo ng machine learning na nagsasagawa ng mga gawaing tinatawag nating 'tradisyonal na machine learning'. Sadyang hindi natin isinama ang mga neural network at deep learning dahil mas angkop talakayin ang mga ito sa paparating naming kurikulum na 'AI para sa mga Baguhan'.

Madaling gamitin ang Scikit-learn sa pagbuo ng mga modelo at pagsusuri sa mga ito para magamit. Pangunahing nakatuon ito sa paggamit ng numerikal na data at may kasama itong ilang nakahandang dataset na magagamit bilang mga pantulong sa pagkatuto. May kasama rin itong mga paunang binuong modelo na maaaring subukan ng mga estudyante. Suriin natin ang proseso ng pag-load ng naka-package nang data at paggamit ng built-in na estimator para gumawa ng una mong modelo ng ML gamit ang Scikit-learn at ilang batayang data.

## Ehersisyo - ang una mong Scikit-learn notebook

> Hango ang tutorial na ito sa [halimbawa ng linear regression](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) sa website ng Scikit-learn.


[![ML para sa mga baguhan - Ang una mong proyekto ng Linear Regression sa Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 I-click ang larawan sa itaas para manood ng maikling video na nagpapakita kung paano gawin ang ehersisyong ito.

Sa _notebook.ipynb_ file na kaugnay ng araling ito, burahin ang laman ng lahat ng cell sa pamamagitan ng pagpindot sa icon na 'basurahan'.

Sa bahaging ito, gagamit ka ng maliit na dataset tungkol sa diabetes na kasama na sa Scikit-learn para sa pag-aaral. Isipin mong gusto mong subukan ang isang paggamot para sa mga pasyenteng may diabetes. Maaaring makatulong ang mga modelo ng Machine Learning para matukoy kung aling mga pasyente ang mas malamang na tumugon sa paggamot batay sa mga kombinasyon ng mga baryabol. Kahit isang napakasimpleng modelo ng regression, kapag ipinakita sa isang visualisasyon, ay maaaring magpakita ng impormasyon tungkol sa mga baryabol na makatutulong sa pag-aayos ng iyong mga teoretikal na klinikal na pagsubok.

✅ Maraming uri ng pamamaraan ng regression, at nakadepende sa sagot na hinahanap mo kung alin ang pipiliin mo. Kung gusto mong hulaan ang posibleng taas ng isang tao batay sa edad niya, gagamit ka ng linear regression dahil naghahanap ka ng **halagang numerikal**. Kung gusto mong malaman kung dapat bang ituring na vegan ang isang uri ng lutuin o hindi, naghahanap ka ng **pagtatalaga ng kategorya** kaya logistic regression ang gagamitin mo. Marami ka pang matututuhan tungkol sa logistic regression sa susunod. Pag-isipan ang ilang tanong na maaari mong itanong tungkol sa data at kung alin sa mga pamamaraang ito ang mas angkop.

Magsimula na tayo sa gawaing ito.

### Mag-import ng mga library

Para sa gawaing ito, mag-i-import tayo ng ilang library:

- **matplotlib**. Isa itong kapaki-pakinabang na [tool sa paggawa ng graph](https://matplotlib.org/) at gagamitin natin ito para gumawa ng line plot.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) ay kapaki-pakinabang na library para sa paghawak ng numerikal na data sa Python.
- **sklearn**. Ito ang [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) library.

Mag-import ng ilang library na tutulong sa mga gawain mo.

1. Idagdag ang mga import sa pamamagitan ng pag-type ng sumusunod na code:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Sa itaas, ini-import mo ang `matplotlib`, `numpy` at ini-import mo ang `datasets`, `linear_model` at `model_selection` mula sa `sklearn`. `model_selection` ay ginagamit para hatiin ang data sa mga set ng pagsasanay at pagsubok.

### Ang diabetes dataset

Kasama sa built-in na [diabetes dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) ang 442 sample ng data tungkol sa diabetes, na may 10 baryabol ng feature. Kabilang sa ilan sa mga ito ang:

- age: edad sa mga taon
- bmi: body mass index
- bp: karaniwang presyon ng dugo
- s1 tc: T cell (isang uri ng white blood cell)

✅ Kasama sa dataset na ito ang konsepto ng 'sex' bilang baryabol ng feature na mahalaga sa pananaliksik tungkol sa diabetes. Maraming medikal na dataset ang may ganitong uri ng binary classification. Pag-isipan kung paano maaaring hindi maisama sa paggamot ang ilang bahagi ng populasyon dahil sa ganitong pagkakategorya.

Ngayon, i-load ang data na X at y.

> 🎓 Tandaan, supervised learning ito at kailangan natin ng pinangalanang target na 'y'.

Sa isang bagong code cell, i-load ang diabetes dataset sa pamamagitan ng pagtawag sa `load_diabetes()`. Ipinahihiwatig ng input na `return_X_y=True` ay magiging data matrix, at `X` ang `y` ang magiging target ng regression.

1. Magdagdag ng ilang print command para ipakita ang hugis ng data matrix at ang unang elemento nito:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Ang matatanggap mong sagot ay isang tuple. Itatalaga mo ang unang dalawang value ng tuple sa `X` at `y` ayon sa pagkakasunod-sunod. Matuto pa [tungkol sa mga tuple](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Pag-isipan ang ugnayan ng data at ng target ng regression. Hinuhulaan ng linear regression ang mga ugnayan sa pagitan ng feature X at ng target na baryabol na y. Mahahanap mo ba ang [target](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) para sa diabetes dataset sa dokumentasyon? Ano ang ipinakikita ng dataset na ito batay sa target na iyon?

2. Susunod, pumili ng bahagi ng dataset na ito para i-plot sa pamamagitan ng pagpili sa ikatlong column ng dataset. Magagawa mo ito gamit ang `:` operator para piliin ang lahat ng row, at pagkatapos ay piliin ang ikatlong column gamit ang index (2). Maaari mo ring baguhin ang hugis ng data para maging 2D array ito—gaya ng kinakailangan sa pag-plot—gamit ang `reshape(n_rows, n_columns)`. Kung -1 ang halaga ng isa sa mga parameter, awtomatikong kakalkulahin ang katumbas na dimensyon.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ I-print ang data anumang oras para tingnan ang hugis nito.

3. Ngayong handa na ang data para i-plot, tingnan natin kung makatutulong ang makina na matukoy ang lohikal na paghahati sa pagitan ng mga numero sa dataset na ito. Para magawa ito, kailangan mong hatiin ang data na (X) at ang target na (y) sa mga set ng pagsubok at pagsasanay. May simpleng paraan ang Scikit-learn para gawin ito; maaari mong hatiin ang data ng pagsubok sa isang itinakdang punto.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Handa ka na ngayong sanayin ang iyong modelo! I-load ang linear regression model at sanayin ito gamit ang mga set ng pagsasanay na X at y sa pamamagitan ng paggamit ng `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` ay isang function na makikita mo sa maraming library ng ML gaya ng TensorFlow

5. Pagkatapos, gumawa ng hula gamit ang data ng pagsubok at ang function na `predict()`. Gagamitin ito para iguhit ang linya sa pagitan ng mga pangkat ng data

    ```python
    y_pred = model.predict(X_test)
    ```

6. Panahon na para ipakita ang data sa isang plot. Napakakapaki-pakinabang na tool ng Matplotlib para sa gawaing ito. Gumawa ng scatterplot ng lahat ng data ng pagsubok na X at y, at gamitin ang hula para gumuhit ng linya sa pinakaangkop na lugar, sa pagitan ng mga pangkat ng data ng modelo.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![isang scatterplot na nagpapakita ng mga data point tungkol sa diabetes](../../../../translated_images/tl/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Pag-isipan kung ano ang nangyayari rito. May tuwid na linyang dumaraan sa maraming maliliit na tuldok ng data, pero ano nga ba talaga ang ginagawa nito? Nakikita mo ba kung paano mo magagamit ang linyang ito para mahulaan kung saan dapat mapunta kaugnay ng y axis ng plot ang isang bago at hindi pa nakikitang data point? Subukang ilarawan sa mga salita ang praktikal na gamit ng modelong ito.

Binabati kita, binuo mo ang una mong modelo ng linear regression, gumawa ka ng hula gamit ito, at ipinakita mo ito sa isang plot!

---
## 🚀Hamon

Mag-plot ng ibang baryabol mula sa dataset na ito. Pahiwatig: baguhin ang linyang ito: `X = X[:,2]`. Batay sa target ng dataset na ito, ano ang matutuklasan mo tungkol sa paglala ng diabetes bilang sakit?
## [Pagsusulit pagkatapos ng aralin](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Pagbabalik-aral at sariling pag-aaral

Sa tutorial na ito, gumamit ka ng simpleng linear regression sa halip na univariate o multiple linear regression. Magbasa nang kaunti tungkol sa pagkakaiba ng mga pamamaraang ito o panoorin ang [video na ito](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Magbasa pa tungkol sa konsepto ng regression at pag-isipan kung anong mga uri ng tanong ang masasagot ng teknik na ito. Sundin ang [tutorial](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) upang palalimin ang iyong pag-unawa.

## Gawain

[Ibang dataset](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->