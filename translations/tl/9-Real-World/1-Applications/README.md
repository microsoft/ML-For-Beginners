# Panghuling tala: Machine learning sa tunay na mundo


![Buod ng machine learning sa tunay na mundo sa isang sketchnote](../../../../translated_images/tl/ml-realworld.26ee274671615577.webp)
> Sketchnote ni [Tomomi Imura](https://www.twitter.com/girlie_mac)

Sa kurikulum na ito, natutuhan mo ang maraming paraan ng paghahanda ng datos para sa pagsasanay at pagbuo ng mga modelo ng machine learning. Bumuo ka ng serye ng mga klasikong modelo para sa regression, clustering, classification, natural language processing, at time series. Binabati kita! Ngayon, maaaring nagtataka ka kung para saan ang lahat ng ito... ano ang mga aplikasyon ng mga modelong ito sa tunay na mundo?

Bagaman malaki ang interes sa AI sa industriya, na karaniwang gumagamit ng deep learning, may mahahalagang aplikasyon pa rin ang mga klasikong modelo ng machine learning. Maaaring ginagamit mo na nga ang ilan sa mga aplikasyong ito ngayon! Sa araling ito, aalamin mo kung paano ginagamit ng walong magkakaibang industriya at larangan ang mga ganitong uri ng modelo para gawing mas mahusay, maaasahan, matalino, at kapaki-pakinabang sa mga gumagamit ang kanilang mga aplikasyon.

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Pananalapi

Maraming pagkakataon para sa machine learning sa sektor ng pananalapi. Maraming suliranin sa larangang ito ang maaaring imodelo at lutasin gamit ang ML.

### Pagtukoy sa pandaraya sa credit card

Natutuhan natin ang tungkol sa [k-means clustering](../../5-Clustering/2-K-Means/README.md) sa naunang bahagi ng kurso, pero paano ito magagamit sa paglutas ng mga suliraning may kaugnayan sa pandaraya sa credit card?

Kapaki-pakinabang ang k-means clustering sa isang pamamaraan ng pagtukoy sa pandaraya sa credit card na tinatawag na **outlier detection**. Maaaring ipahiwatig ng mga outlier, o mga paglihis sa mga obserbasyon sa isang pangkat ng datos, kung karaniwan ang paggamit sa isang credit card o kung may nangyayaring kakaiba. Gaya ng ipinapakita sa papel na naka-link sa ibaba, maaari mong pagbukud-bukurin ang datos ng credit card gamit ang k-means clustering algorithm at italaga ang bawat transaksyon sa isang cluster batay sa antas ng pagiging outlier nito. Pagkatapos, maaari mong suriin kung aling mga cluster ang may pinakamalaking panganib ng mga mapanlinlang kumpara sa mga lehitimong transaksyon.
[Sanggunian](https://ijariie.com/manuscript/4783)

### Pamamahala ng yaman

Sa pamamahala ng yaman, pinangangasiwaan ng isang indibidwal o kompanya ang mga pamumuhunan para sa mga kliyente nito. Layunin nilang mapanatili at mapalago ang yaman sa pangmatagalan, kaya mahalagang pumili ng mga pamumuhunang mahusay ang performance.

Isang paraan para suriin ang performance ng isang partikular na pamumuhunan ay sa pamamagitan ng statistical regression. [Linear regression](../../2-Regression/1-Tools/README.md) ay isang mahalagang kasangkapan para maunawaan kung paano gumaganap ang isang pondo kumpara sa isang benchmark. Matutukoy rin natin kung makabuluhan sa estadistika ang mga resulta ng regression, o kung gaano kalaki ang magiging epekto ng mga ito sa mga pamumuhunan ng kliyente. Maaari mo pang palawakin ang pagsusuri gamit ang multiple regression, kung saan maisasaalang-alang ang mga karagdagang risk factor. Para sa halimbawa kung paano ito gagana sa isang partikular na pondo, tingnan ang papel sa ibaba tungkol sa pagsusuri ng performance ng pondo gamit ang regression.
[Sanggunian](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Edukasyon

Napakainteresante ring larangan para sa paggamit ng ML ang sektor ng edukasyon. Maraming kawili-wiling suliraning maaaring lutasin, gaya ng pagtukoy sa pandaraya sa mga pagsusulit o sanaysay, o pamamahala sa pagkiling—sinasadya man o hindi—sa proseso ng pagmamarka.

### Paghula sa gawi ng mag-aaral

[Coursera](https://www.coursera.org/), isang online na tagapagbigay ng mga bukas na kurso, ay may mahusay na tech blog kung saan tinatalakay nila ang maraming pasyang may kinalaman sa engineering. Sa case study na ito, iginuhit nila ang isang regression line upang siyasatin kung may ugnayan sa pagitan ng mababang NPS (Net Promoter Score) na marka at pagpapatuloy o paghinto ng pag-aaral sa kurso.
[Sanggunian](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Pagbawas sa pagkiling

[Grammarly](https://grammarly.com), isang katulong sa pagsusulat na sumusuri sa mga pagkakamali sa baybay at balarila, ay gumagamit ng mga sopistikadong [natural language processing system](../../6-NLP/README.md) sa mga produkto nito. Naglathala sila sa kanilang tech blog ng isang kawili-wiling case study tungkol sa kung paano nila hinarap ang pagkiling batay sa kasarian sa machine learning, na natutuhan mo sa ating [panimulang aralin tungkol sa pagiging patas](../../1-Introduction/3-fairness/README.md).
[Sanggunian](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Pagtitingi

Tiyak na makikinabang ang sektor ng pagtitingi sa paggamit ng ML, mula sa paglikha ng mas magandang karanasan ng mamimili hanggang sa pinakamainam na pag-iimbak ng imbentaryo.

### Pag-aangkop ng karanasan ng mamimili

Sa Wayfair, isang kumpanyang nagbebenta ng mga gamit sa bahay gaya ng muwebles, napakahalagang matulungan ang mga mamimili na mahanap ang mga produktong akma sa kanilang panlasa at pangangailangan. Sa artikulong ito, inilalarawan ng mga inhinyero ng kumpanya kung paano nila ginagamit ang ML at NLP upang “ipakita sa mga mamimili ang mga tamang resulta.” Kapansin-pansin, ginawa ang kanilang Query Intent Engine upang gumamit ng entity extraction, pagsasanay ng classifier, pagkuha ng mga asset at opinyon, at sentiment tagging sa mga review ng mamimili. Isa itong klasikong halimbawa ng paggamit ng NLP sa online na pagtitingi.
[Sanggunian](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Pamamahala ng imbentaryo

Lubos na umaasa sa ML para sa mga rekomendasyon at pamamahala ng imbentaryo ang mga makabago at maliksi na kumpanya tulad ng [StitchFix](https://stitchfix.com), isang serbisyong nagpapadala ng kahon ng damit sa mga mamimili. Sa katunayan, nagtutulungan ang kanilang mga styling team at merchandising team: “Sinubukan ng isa sa aming mga data scientist ang isang genetic algorithm at inilapat ito sa mga damit upang hulaan kung anong uri ng kasuotan na wala pa ngayon ang magiging matagumpay. Ipinakita namin ito sa merchandise team at magagamit na nila ito bilang kasangkapan.”
[Sanggunian](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Pangangalagang pangkalusugan

Maaaring gamitin ng sektor ng pangangalagang pangkalusugan ang ML upang pahusayin ang mga gawaing pananaliksik at lutasin ang mga suliranin sa logistik, gaya ng muling pagpapaospital ng mga pasyente o pagpigil sa pagkalat ng mga sakit.

### Pamamahala ng mga klinikal na pagsubok

Pangunahing alalahanin ng mga gumagawa ng gamot ang toxicity sa mga klinikal na pagsubok. Gaano karaming toxicity ang katanggap-tanggap? Sa pag-aaral na ito, humantong ang pagsusuri sa iba't ibang pamamaraan ng klinikal na pagsubok sa pagbuo ng bagong paraan ng paghula sa posibilidad ng mga kalalabasan ng klinikal na pagsubok. Partikular na nagamit nila ang random forest upang makabuo ng isang [classifier](../../4-Classification/README.md) na kayang magbukod sa mga pangkat ng gamot.
[Sanggunian](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Pamamahala sa muling pagpapaospital

Mahal ang pangangalaga sa ospital, lalo na kapag kailangang muling ipaospital ang mga pasyente. Tinatalakay sa papel na ito ang isang kumpanyang gumagamit ng ML upang hulaan ang posibilidad ng muling pagpapaospital gamit ang mga algorithm ng [clustering](../../5-Clustering/README.md) . Tinutulungan ng mga cluster na ito ang mga analyst na “matuklasan ang mga pangkat ng muling pagpapaospital na maaaring may magkakatulad na sanhi.”
[Sanggunian](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Pamamahala sa sakit

Noong pandemya ng COVID-19, inihambing ng mga mananaliksik ang mga modelong SIR, linear regression, logistic-function, at ARIMA upang hulaan ang bilang ng mga kaso.
[Sanggunian](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ekolohiya at berdeng teknolohiya

Binubuo ang kalikasan at ekolohiya ng maraming sensitibong sistema kung saan nagiging mahalaga ang ugnayan ng mga hayop at kalikasan. Mahalagang masukat nang wasto ang mga sistemang ito at tumugon nang naaangkop kapag may nangyari, gaya ng sunog sa kagubatan o pagbaba ng populasyon ng hayop.

### Pamamahala ng kagubatan

Natutuhan mo ang tungkol sa [Reinforcement Learning](../../8-Reinforcement/README.md) sa mga naunang aralin. Malaking tulong ito sa paghula ng mga padron sa kalikasan. Partikular na magagamit ito sa pagsubaybay sa mga suliraning ekolohikal gaya ng sunog sa kagubatan at pagkalat ng mga invasive species. Sa Canada, gumamit ang isang pangkat ng mga mananaliksik ng Reinforcement Learning upang bumuo ng mga modelo ng dinamika ng sunog sa kagubatan mula sa mga satellite image. Gamit ang makabagong “spatially spreading process (SSP)”, itinuring nila ang sunog sa kagubatan bilang “ahente sa anumang selula sa tanawin.” “Kabilang sa mga pagkilos na maaaring gawin ng apoy mula sa isang lokasyon sa anumang oras ang pagkalat pahilaga, patimog, pasilangan, o pakanluran, o ang hindi pagkalat.

Binabaligtad ng pamamaraang ito ang karaniwang setup ng RL dahil ang dinamika ng katumbas na Markov Decision Process (MDP) ay isang kilalang function para sa agarang pagkalat ng sunog sa kagubatan.” Magbasa pa tungkol sa mga klasikong algorithm na ginamit ng pangkat na ito sa link sa ibaba.
[Sanggunian](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Pagsubaybay sa galaw ng mga hayop

Bagaman nagdulot ng rebolusyon ang deep learning sa biswal na pagsubaybay sa galaw ng mga hayop (maaari kang bumuo ng sarili mong [tagasubaybay ng polar bear](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) dito), may gamit pa rin ang klasikong ML sa gawaing ito.

Gumagamit ang mga sensor sa pagsubaybay sa galaw ng mga hayop sa bukid at ng IoT ng ganitong uri ng biswal na pagproseso, ngunit kapaki-pakinabang din ang mas payak na mga pamamaraan ng ML para sa paunang pagproseso ng datos. Halimbawa, sa papel na ito, sinubaybayan at sinuri ang mga tindig ng tupa gamit ang iba't ibang classifier algorithm. Maaaring pamilyar sa iyo ang ROC curve sa pahina 335.
[Sanggunian](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Pamamahala ng enerhiya
  
Sa mga aralin natin tungkol sa [pagtataya ng time series](../../7-TimeSeries/README.md), ginamit natin ang konsepto ng mga smart parking meter upang kumita ang isang bayan sa pamamagitan ng pag-unawa sa supply at demand. Detalyadong tinatalakay sa artikulong ito kung paano pinagsama ang clustering, regression, at pagtataya ng time series upang makatulong sa paghula sa magiging konsumo ng enerhiya sa Ireland batay sa mga smart meter.
[Sanggunian](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Seguro

Isa rin ang sektor ng seguro sa mga gumagamit ng ML upang bumuo at mag-optimize ng mga kapaki-pakinabang na modelong pinansyal at actuarial. 

### Pamamahala ng pabagu-bagong halaga

Ibinabahagi ng MetLife, isang tagapagbigay ng life insurance, kung paano nila sinusuri at pinapagaan ang volatility sa kanilang mga modelong pinansyal. Mapapansin mo sa artikulong ito ang mga biswalisasyon ng binary at ordinal classification. Makakakita ka rin ng mga biswalisasyon ng pagtataya.
[Sanggunian](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (naka-archive na kopya)

## 🎨 Sining, kultura, at panitikan

Maraming kawili-wiling suliranin sa sining, halimbawa sa pamamahayag. Napakalaking suliranin ang pagtukoy sa pekeng balita dahil napatunayang nakaaapekto ito sa opinyon ng mga tao at maaari pa ngang magpabagsak ng mga demokrasya. Maaari ring makinabang ang mga museo sa paggamit ng ML, mula sa paghahanap ng mga ugnayan sa pagitan ng mga artifact hanggang sa pagpaplano ng mga mapagkukunan.

### Pagtukoy sa pekeng balita

Naging parang habulan ng pusa at daga ang pagtukoy sa pekeng balita sa media ngayon. Sa artikulong ito, iminumungkahi ng mga mananaliksik na subukan ang isang sistemang pinagsasama ang ilan sa mga pamamaraan ng ML na pinag-aralan natin at ilunsad ang pinakamahusay na modelo: “Nakabatay ang sistemang ito sa natural language processing upang kumuha ng mga feature mula sa datos, at pagkatapos ay ginagamit ang mga feature na ito sa pagsasanay ng mga machine learning classifier gaya ng Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD), at Logistic Regression(LR)."
[Sanggunian](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Ipinapakita ng artikulong ito kung paanong makapagbibigay ng mga kawili-wiling resulta ang pagsasama-sama ng iba't ibang larangan ng ML, na makatutulong upang mapigilan ang pagkalat ng pekeng balita at ang tunay na pinsalang dulot nito; sa kasong ito, nagsimula ang lahat sa pagkalat ng mga tsismis tungkol sa mga paggamot sa COVID na nag-udyok ng karahasan ng mga mandurumog.

### ML sa museo

Nasa bingit ng rebolusyon sa AI ang mga museo: habang umuunlad ang teknolohiya, nagiging mas madali ang pagkatalogo at pagdi-digitize ng mga koleksiyon at paghahanap ng mga ugnayan sa pagitan ng mga artifact. Tumutulong ang mga proyektong gaya ng [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) na matuklasan ang mga hiwaga ng mga koleksiyong mahirap ma-access, gaya ng Vatican Archives. Ngunit nakikinabang din sa mga modelo ng ML ang aspeto ng pagpapatakbo ng mga museo.

Halimbawa, bumuo ang Art Institute of Chicago ng mga modelo upang hulaan kung ano ang kinaiinteresan ng mga bisita at kung kailan sila dadalo sa mga eksibisyon. Layunin nitong lumikha ng mga karanasang iniangkop at ino-optimize para sa bawat bisita sa tuwing bibisita siya sa museo. “Noong piskal na 2017, nahulaan ng modelo ang bilang ng mga dadalo at pagpasok nang may 1 porsiyento lamang na diperensiya sa katumpakan, ayon kay Andrew Simnick, senior vice president sa Art Institute.”
[Sanggunian](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Pagmemerkado

### Pagse-segment ng mga mamimili

Tinatarget ng pinakamabisang mga estratehiya sa pagmemerkado ang mga mamimili sa iba't ibang paraan batay sa iba't ibang pagpapangkat. Makakatulong ang cluster analysis sa pagtukoy ng mga pangkat ng mamimili para sa mas nakatuong pagmemerkado. Matuto pa sa [pangkalahatang-ideya ng cluster analysis sa pagmemerkado](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Hamon

Tumukoy ng isa pang sektor na nakikinabang sa ilan sa mga pamamaraang natutuhan mo sa kurikulum na ito, at alamin kung paano nito ginagamit ang ML.

## [Pagsusulit pagkatapos ng aralin](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Pagrepaso at sariling pag-aaral

May ilang kawili-wiling video ang data science team ng Wayfair tungkol sa paggamit nila ng ML sa kanilang kumpanya. Sulit na [tingnan](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Takdang-aralin

[Pangangaso ng ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->