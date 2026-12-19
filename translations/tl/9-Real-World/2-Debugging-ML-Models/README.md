# Postscript: Pag-debug ng Modelo sa Machine Learning gamit ang mga bahagi ng Responsible AI dashboard
 

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/)
 
## Panimula

May epekto ang machine learning sa ating pang-araw-araw na buhay. Unti-unting napapasama ang AI sa ilan sa pinakamahahalagang sistemang nakaaapekto sa atin bilang mga indibidwal at sa ating lipunan, mula sa pangangalagang pangkalusugan, pananalapi, edukasyon, at trabaho. Halimbawa, ginagamit ang mga sistema at modelo sa mga pang-araw-araw na gawain sa pagdedesisyon, gaya ng pagsusuri sa kalusugan o pagtukoy ng pandaraya. Dahil dito, kasabay ng pag-unlad ng AI at mabilis nitong paggamit, nagbabago rin ang mga inaasahan ng lipunan at dumarami ang mga regulasyong tumutugon dito. Palagi tayong nakakakita ng mga sitwasyong hindi naaabot ng mga sistema ng AI ang inaasahan; naglalantad ang mga ito ng mga bagong hamon; at nagsisimula nang magtakda ng mga regulasyon ang mga pamahalaan para sa mga solusyon ng AI. Kaya mahalagang suriin ang mga modelong ito upang makapagbigay ang mga ito ng patas, maaasahan, inklusibo, malinaw, at may pananagutang resulta para sa lahat.

Sa kurikulum na ito, titingnan natin ang mga praktikal na tool na magagamit upang matukoy kung may mga isyu sa responsableng paggamit ng AI ang isang modelo. Karaniwang nakabatay sa mga pagkalkulang dami ang mga tradisyonal na pamamaraan ng pag-debug ng machine learning, gaya ng pinagsama-samang katumpakan o karaniwang error loss. Isipin kung ano ang maaaring mangyari kapag kulang sa ilang demograpikong grupo ang datos na ginagamit mo sa pagbuo ng mga modelong ito, gaya ng mga grupo batay sa lahi, kasarian, pananaw sa politika, o relihiyon, o kapag hindi proporsyonal ang representasyon ng mga grupong ito. Paano naman kung ipinapakahulugan ang output ng modelo sa paraang pumapabor sa ilang demograpikong grupo? Maaari itong magdulot ng labis o kulang na representasyon ng mga sensitibong pangkat ng feature na magreresulta sa mga isyu sa pagiging patas, inklusibo, o maaasahan ng modelo. Isa pang salik ay itinuturing na mga black box ang mga modelo ng machine learning, kaya mahirap unawain at ipaliwanag kung ano ang nagtutulak sa mga prediksyon ng modelo. Mga hamong ito ang kinakaharap ng mga data scientist at developer ng AI kapag wala silang sapat na tool upang i-debug at suriin ang pagiging patas o mapagkakatiwalaan ng modelo.

Sa araling ito, matututuhan mo kung paano i-debug ang iyong mga modelo gamit ang:

-	**Pagsusuri ng Error**: tukuyin kung saang bahagi ng distribusyon ng iyong datos mataas ang mga rate ng error ng modelo.
-	**Pangkalahatang-ideya ng Modelo**: magsagawa ng paghahambing na pagsusuri sa iba't ibang pangkat ng datos upang matuklasan ang mga pagkakaiba sa mga sukatan ng performance ng iyong modelo.
-	**Pagsusuri ng Datos**: siyasatin kung saan maaaring sobra o kulang ang representasyon ng iyong datos at kung paano nito maaaring itulak ang modelo na paboran ang isang demograpikong grupo ng datos kaysa sa iba.
-	**Kahalagahan ng Feature**: unawain kung aling mga feature ang nagtutulak sa mga prediksyon ng iyong modelo sa pangkalahatan o sa indibidwal na antas.

## Kinakailangan

Bilang kinakailangan, pakisuri ang aralin [Mga tool ng Responsible AI para sa mga developer](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF tungkol sa mga tool ng Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Pagsusuri ng Error

Kadalasang nakabatay sa mga pagkalkula ng tama kumpara sa maling mga prediksyon ang mga tradisyonal na sukatan ng performance ng modelo na ginagamit sa pagsukat ng katumpakan. Halimbawa, maaaring ituring na mahusay ang performance ng modelong may 89% na katumpakan at 0.001 na error loss. Madalas na hindi pantay-pantay ang distribusyon ng mga error sa pinagbabatayang dataset mo. Maaaring makakuha ang modelo mo ng 89% na marka sa katumpakan, ngunit matuklasan mong may mga bahagi ng datos mo kung saan pumapalya ang modelo nang 42% ng mga pagkakataon. Maaaring magdulot ng mga isyu sa pagiging patas o maaasahan ang mga ganitong pattern ng pagkabigo sa ilang pangkat ng datos. Mahalagang maunawaan kung saang mga bahagi mahusay o hindi mahusay ang performance ng modelo. Maaaring lumabas na mahalagang demograpikong grupo ng datos ang mga bahagi kung saan maraming kamalian ang modelo mo.  

![Suriin at i-debug ang mga error ng modelo](../../../../translated_images/tl/ea-error-distribution.117452e1177c1dd8.webp)

Ipinakikita ng bahagi ng Error Analysis sa RAI dashboard, gamit ang biswalisasyong puno, kung paano naipapamahagi ang mga pagkabigo ng modelo sa iba't ibang pangkat. Kapaki-pakinabang ito sa pagtukoy ng mga feature o bahagi ng dataset mo kung saan mataas ang rate ng error. Kapag nakita mo kung saan nagmumula ang karamihan sa mga kamalian ng modelo, masisimulan mong siyasatin ang ugat ng problema. Maaari ka ring bumuo ng mga pangkat ng datos upang suriin ang mga ito. Nakakatulong ang mga pangkat ng datos na ito sa proseso ng pag-debug upang matukoy kung bakit mahusay ang performance ng modelo sa isang pangkat ngunit maraming error naman sa isa pa.   

![Pagsusuri ng Error](../../../../translated_images/tl/ea-error-cohort.6886209ea5d438c4.webp)

Nakakatulong ang mga biswal na palatandaan sa mapa ng puno na mas mabilis na mahanap ang mga bahaging may problema. Halimbawa, habang mas madilim ang pulang kulay ng isang node sa puno, mas mataas ang rate ng error nito.  

Isa pang biswalisasyon ang heat map na magagamit ng mga user sa pagsisiyasat ng rate ng error gamit ang isa o dalawang feature upang matukoy ang mga nag-aambag sa mga error ng modelo sa buong dataset o sa mga pangkat nito.

![Heatmap ng Pagsusuri ng Error](../../../../translated_images/tl/ea-heatmap.8d27185e28cee383.webp)

Gamitin ang pagsusuri ng error kapag kailangan mong:

* Malalim na maunawaan kung paano naipamamahagi ang mga pagkabigo ng modelo sa dataset at sa iba't ibang dimensyon ng input at feature.
* Himayin ang pinagsama-samang mga sukatan ng performance upang awtomatikong matuklasan ang mga pangkat na may error at makapagbigay ng batayan sa mga naka-target na hakbang sa pag-iwas.

## Pangkalahatang-ideya ng Modelo

Upang suriin ang performance ng isang modelo ng machine learning, kailangang magkaroon ng komprehensibong pag-unawa sa gawi nito. Magagawa ito sa pamamagitan ng pagsusuri ng higit sa isang sukatan, gaya ng rate ng error, katumpakan, recall, precision, o MAE (Mean Absolute Err) upang matukoy ang mga pagkakaiba sa mga sukatan ng performance. Maaaring maganda ang hitsura ng isang sukatan ng performance, ngunit maaaring lumitaw ang mga kamalian sa ibang sukatan. Bukod dito, nakatutulong ang paghahambing sa mga sukatan upang makita ang mga pagkakaiba sa buong dataset o sa mga pangkat, at maunawaan kung saan mahusay o hindi mahusay ang performance ng modelo. Lalo itong mahalaga upang makita ang performance ng modelo sa mga sensitibo kumpara sa mga hindi sensitibong feature (hal., lahi, kasarian, o edad ng pasyente) at matuklasan ang posibleng kawalan ng katarungan sa modelo. Halimbawa, kapag natuklasang mas maraming error ang modelo sa isang pangkat na may mga sensitibong feature, maaaring ipahiwatig nito ang posibleng kawalan ng katarungan sa modelo.

Hindi lamang nakatutulong ang bahagi ng Model Overview sa RAI dashboard sa pagsusuri ng mga sukatan ng performance ng representasyon ng datos sa isang pangkat, kundi nagbibigay rin ito sa mga user ng kakayahang paghambingin ang gawi ng modelo sa iba't ibang pangkat.

![Mga pangkat ng dataset - pangkalahatang-ideya ng modelo sa RAI dashboard](../../../../translated_images/tl/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Binibigyang-daan ng feature-based na pagsusuri ng bahaging ito ang mga user na paliitin ang mga subgroup ng datos sa loob ng isang partikular na feature upang matukoy ang mga anomalya sa detalyadong antas. Halimbawa, may built-in na kakayahan ang dashboard na awtomatikong bumuo ng mga pangkat batay sa feature na pinili ng user (hal., *"time_in_hospital < 3"* o *"time_in_hospital >= 7"*). Dahil dito, maaaring ihiwalay ng user ang isang partikular na feature mula sa mas malaking pangkat ng datos upang makita kung malaki ang impluwensiya nito sa mga maling resulta ng modelo.

![Mga pangkat ng feature - pangkalahatang-ideya ng modelo sa RAI dashboard](../../../../translated_images/tl/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Sinusuportahan ng bahagi ng Model Overview ang dalawang uri ng sukatan ng pagkakaiba:

**Pagkakaiba sa performance ng modelo**: Kinakalkula ng mga hanay ng sukatan na ito ang pagkakaiba (pagitan) ng mga halaga ng napiling sukatan ng performance sa iba't ibang subgroup ng datos. Narito ang ilang halimbawa:

* Pagkakaiba sa rate ng katumpakan
* Pagkakaiba sa rate ng error
* Pagkakaiba sa precision
* Pagkakaiba sa recall
* Pagkakaiba sa mean absolute error (MAE)

**Pagkakaiba sa rate ng pagpili**: Nakapaloob sa sukatan na ito ang pagkakaiba sa rate ng pagpili (paborableng prediksyon) sa iba't ibang subgroup. Halimbawa nito ang pagkakaiba sa mga rate ng pag-apruba ng pautang. Ang rate ng pagpili ay ang bahagi ng mga punto ng datos sa bawat klaseng inuri bilang 1 (sa binary classification) o ang distribusyon ng mga halaga ng prediksyon (sa regression).

## Pagsusuri ng Datos

> “Kung pahihirapan mo nang husto ang datos, aaminin nito ang kahit ano” - Ronald Coase

Matindi man ang pahayag na ito, totoo na maaaring manipulahin ang datos upang suportahan ang anumang konklusyon. Kung minsan, hindi sinasadya ang ganitong manipulasyon. Bilang mga tao, lahat tayo ay may kinikilingan, at madalas ay mahirap mapansin kung kailan tayo nagdadagdag ng pagkiling sa datos. Nanatiling masalimuot na hamon ang pagtiyak ng pagiging patas sa AI at machine learning. 

Malaking blind spot para sa mga tradisyonal na sukatan ng performance ng modelo ang datos. Maaaring mataas ang mga marka mo sa katumpakan, ngunit hindi ito palaging nagpapakita ng nakatagong pagkiling sa datos na maaaring nasa dataset mo. Halimbawa, kung 27% ng mga babaeng empleyado sa isang kumpanya at 73% ng mga lalaking empleyado ang nasa mga ehekutibong posisyon sa dataset, maaaring pangunahing lalaking audience ang puntiryahin ng isang AI model para sa pag-aanunsiyo ng trabaho kapag sinanay ito sa datos na ito. Dahil sa kawalan ng balanse sa datos, nagkaroon ng pagkiling ang prediksyon ng modelo pabor sa isang kasarian. Ipinakikita nito ang isyu sa pagiging patas: may pagkiling batay sa kasarian ang modelo ng AI.  

Nakakatulong ang bahagi ng Data Analysis sa RAI dashboard na matukoy ang mga bahaging sobra o kulang ang representasyon sa dataset. Tinutulungan nito ang mga user na masuri ang ugat ng mga error at isyu sa pagiging patas na dulot ng kawalan ng balanse sa datos o kakulangan ng representasyon ng isang partikular na pangkat ng datos. Dahil dito, naibibiswalisa ng mga user ang mga dataset batay sa mga hinulaang at aktuwal na resulta, pangkat ng error, at partikular na feature. Kung minsan, kapag natuklasang kulang ang representasyon ng isang pangkat ng datos, maaari ring mabunyag na hindi mahusay na natututo ang modelo, kaya mataas ang mga kamalian nito. Hindi lamang usapin ng pagiging patas ang pagkakaroon ng pagkiling sa datos ng modelo; ipinakikita rin nitong hindi inklusibo o maaasahan ang modelo.

![Bahagi ng Data Analysis sa RAI Dashboard](../../../../translated_images/tl/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Gamitin ang pagsusuri ng datos kapag kailangan mong:

* Suriin ang mga estadistika ng iyong dataset sa pamamagitan ng pagpili ng iba't ibang filter upang hatiin ang datos sa iba't ibang dimensyon (na tinatawag ding mga pangkat).
* Unawain ang distribusyon ng iyong dataset sa iba't ibang pangkat at grupo ng feature.
* Tukuyin kung ang mga natuklasan mo tungkol sa pagiging patas, pagsusuri ng error, at sanhi (na nagmula sa iba pang bahagi ng dashboard) ay resulta ng distribusyon ng dataset mo.
* Magpasya kung saang mga bahagi mangongolekta ng mas maraming datos upang mabawasan ang mga error na nagmumula sa mga isyu sa representasyon, ingay sa label, ingay sa feature, pagkiling sa label, at mga katulad na salik.

## Pagpapakahulugan sa Modelo

Karaniwang mga black box ang mga modelo ng machine learning. Maaaring mahirap unawain kung aling mahahalagang feature ng datos ang nagtutulak sa prediksyon ng modelo. Mahalagang maging malinaw kung bakit gumagawa ng isang partikular na prediksyon ang modelo. Halimbawa, kung hinuhulaan ng isang sistema ng AI na nanganganib na muling maospital sa loob ng wala pang 30 araw ang isang pasyenteng may diyabetis, dapat nitong maipakita ang sumusuportang datos na naging batayan ng prediksyon. Nagbibigay ng mga palatandaan mula sa sumusuportang datos upang matulungan ang mga clinician o ospital na gumawa ng mga desisyong may sapat na kaalaman. Bukod dito, kapag naipapaliwanag kung bakit gumawa ng prediksyon ang modelo para sa isang indibidwal na pasyente, nagkakaroon ng pananagutan alinsunod sa mga regulasyon sa kalusugan. Kapag gumagamit ka ng mga modelo ng machine learning sa mga paraang nakaaapekto sa buhay ng mga tao, napakahalagang maunawaan at maipaliwanag kung ano ang nakaaapekto sa gawi ng modelo. Nakakatulong ang pagpapaliwanag at pagpapakahulugan sa modelo upang masagot ang mga tanong sa mga sitwasyong gaya ng:

* Pag-debug ng modelo: Bakit nagkamali ang modelo ko? Paano ko mapapahusay ang modelo ko?
* Pagtutulungan ng tao at AI: Paano ko mauunawaan at mapagkakatiwalaan ang mga desisyon ng modelo?
* Pagsunod sa regulasyon: Natutugunan ba ng modelo ko ang mga legal na kinakailangan?

Tinutulungan ka ng bahagi ng Feature Importance sa RAI dashboard na i-debug at lubos na maunawaan kung paano gumagawa ng mga prediksyon ang isang modelo. Kapaki-pakinabang din itong tool para sa mga propesyonal sa machine learning at mga tagapagpasya upang ipaliwanag at ipakita ang katibayan ng mga feature na nakaaapekto sa gawi ng modelo para sa pagsunod sa regulasyon. Pagkatapos, maaaring suriin ng mga user ang mga paliwanag sa pangkalahatan at sa indibidwal na antas upang mapatunayan kung aling mga feature ang nagtutulak sa prediksyon ng modelo. Inililista ng mga paliwanag sa pangkalahatang antas ang mga pangunahing feature na nakaapekto sa kabuuang prediksyon ng modelo. Ipinakikita naman ng mga paliwanag sa indibidwal na antas kung aling mga feature ang nagbunga ng prediksyon ng modelo para sa isang partikular na kaso. Nakatutulong din ang pagsusuri sa mga paliwanag sa indibidwal na antas sa pag-debug o pag-audit ng isang partikular na kaso upang higit na maunawaan at maipaliwanag kung bakit tama o mali ang prediksyon ng modelo. 

![Bahagi ng Feature Importance sa RAI dashboard](../../../../translated_images/tl/9-feature-importance.cd3193b4bba3fd4b.webp)

* Mga paliwanag sa pangkalahatang antas: Halimbawa, anong mga feature ang nakaaapekto sa pangkalahatang gawi ng modelo para sa muling pagpapaospital dahil sa diyabetis?
* Mga paliwanag sa indibidwal na antas: Halimbawa, bakit hinulaan na muling maaospital o hindi maaospital sa loob ng 30 araw ang isang pasyenteng may diyabetis, mahigit 60 taong gulang, at dati nang naospital?

Sa proseso ng pag-debug at pagsusuri sa performance ng modelo sa iba't ibang pangkat, ipinakikita ng Feature Importance kung gaano kalaki ang epekto ng isang feature sa bawat pangkat. Nakakatulong ito sa pagtuklas ng mga anomalya kapag inihahambing ang antas ng impluwensiya ng feature sa mga maling prediksyon ng modelo. Maipakikita ng bahagi ng Feature Importance kung aling mga halaga sa isang feature ang positibo o negatibong nakaapekto sa resulta ng modelo. Halimbawa, kung gumawa ng maling prediksyon ang modelo, binibigyang-daan ka ng bahaging ito na suriin nang mas detalyado at matukoy kung aling mga feature o halaga ng feature ang nagtulak sa prediksyon. Hindi lamang ito nakatutulong sa pag-debug; nagbibigay rin ito ng linaw at pananagutan sa mga sitwasyon ng pag-audit. Panghuli, makakatulong ang bahaging ito sa pagtukoy ng mga isyu sa pagiging patas. Halimbawa, kung malaki ang impluwensiya ng isang sensitibong feature gaya ng etnisidad o kasarian sa prediksyon ng modelo, maaari itong magpahiwatig ng pagkiling batay sa lahi o kasarian sa modelo.

![Kahalagahan ng feature](../../../../translated_images/tl/9-features-influence.3ead3d3f68a84029.webp)

Gamitin ang pagpapakahulugan kapag kailangan mong:

* Tukuyin kung gaano mapagkakatiwalaan ang mga prediksyon ng iyong sistema ng AI sa pamamagitan ng pag-unawa kung aling mga feature ang pinakamahalaga sa mga prediksyon.
* Simulan ang pag-debug ng modelo sa pamamagitan muna ng pag-unawa rito at pagtukoy kung gumagamit ito ng makabuluhang feature o umaasa lamang sa mga huwad na ugnayan.
* Tuklasin ang mga posibleng pinagmumulan ng kawalan ng katarungan sa pamamagitan ng pag-unawa kung ibinabatay ng modelo ang mga prediksyon sa mga sensitibong feature o sa mga feature na lubos na nauugnay sa mga ito.
* Buuin ang tiwala ng mga user sa mga desisyon ng modelo sa pamamagitan ng paggawa ng mga paliwanag sa indibidwal na antas na nagpapakita ng mga resulta nito.
* Kumpletuhin ang pag-audit sa regulasyon ng isang sistema ng AI upang mapatunayan ang mga modelo at masubaybayan ang epekto ng mga desisyon ng modelo sa mga tao.

## Konklusyon

Mga praktikal na tool ang lahat ng bahagi ng RAI dashboard na tutulong sa iyong bumuo ng mga modelo ng machine learning na hindi gaanong nakapipinsala at higit na mapagkakatiwalaan ng lipunan. Pinahuhusay nito ang pag-iwas sa mga banta sa karapatang pantao; sa pagtatangi o pagbubukod sa ilang grupo sa mga oportunidad sa buhay; at sa panganib ng pisikal o sikolohikal na pinsala. Nakakatulong din ito na buuin ang tiwala sa mga desisyon ng modelo sa pamamagitan ng paggawa ng mga paliwanag sa indibidwal na antas na nagpapakita ng mga resulta nito. Maaaring uriin ang ilan sa mga posibleng pinsala bilang:

- **Paglalaan**, halimbawa, kung pinapaboran ang isang kasarian o etnisidad kaysa sa iba.
- **Kalidad ng serbisyo**. Kung sasanayin mo ang datos para sa isang partikular na sitwasyon lamang ngunit mas masalimuot ang realidad, hindi magiging mahusay ang performance ng serbisyo.
- **Pagkakahon sa estereotipo**. Pag-uugnay ng isang partikular na grupo sa mga katangiang itinakda na.
- **Pagsira sa dangal**. Hindi makatarungang pagpuna at paglalagay ng bansag sa isang bagay o tao.
- **Sobra o kulang na representasyon**. Ang ideya ay hindi nakikita ang isang partikular na grupo sa isang partikular na propesyon, at nakadaragdag sa pinsala ang anumang serbisyo o tungkuling patuloy na nagtataguyod nito.

### Dashboard ng Azure RAI
 
[Dashboard ng Azure RAI](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) ay binuo gamit ang mga open-source na tool na nilikha ng mga nangungunang institusyong akademiko at organisasyon, kabilang ang Microsoft, at mahalaga ang mga ito para mas maunawaan ng mga data scientist at developer ng AI ang gawi ng modelo at matuklasan at mabawasan ang mga hindi kanais-nais na isyu mula sa mga modelo ng AI.

- Alamin kung paano gamitin ang iba't ibang bahagi sa pamamagitan ng pagtingin sa [dokumentasyon](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Tingnan ang ilang [halimbawang notebook](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) para sa pag-debug ng mas maraming sitwasyon ng responsableng AI sa Azure Machine Learning. 
  
---
## 🚀 Hamon 
 
Para maiwasang maipasok ang mga pagkiling sa estadistika o datos sa simula pa lang, dapat nating: 

- tiyaking may pagkakaiba-iba ng pinagmulan at pananaw ang mga taong gumagawa sa mga sistema 
- mamuhunan sa mga dataset na nagpapakita ng pagkakaiba-iba ng ating lipunan 
- bumuo ng mas mahuhusay na paraan para matukoy at maitama ang pagkiling kapag nangyari ito 

Mag-isip ng mga totoong sitwasyon kung saan nakikita ang kawalang-katarungan sa pagbuo at paggamit ng modelo. Ano pa ang dapat nating isaalang-alang? 

## [Pagsusulit pagkatapos ng aralin](https://ff-quizzes.netlify.app/en/ml/)
## Pagbabalik-aral at Sariling Pag-aaral 
 
Sa araling ito, natutuhan mo ang ilan sa mga praktikal na tool para maisama ang responsableng AI sa machine learning.  

Panoorin ang workshop na ito para mas mapalalim ang pag-unawa sa mga paksa: 

- Dashboard ng Responsableng AI: Iisang lugar para maisagawa ang RAI sa praktika nina Besmira Nushi at Mehrnoosh Sameki

[![Dashboard ng Responsableng AI: Iisang lugar para maisagawa ang RAI sa praktika](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 I-click ang larawan sa itaas para manood ng video: Dashboard ng Responsableng AI: Iisang lugar para maisagawa ang RAI sa praktika nina Besmira Nushi at Mehrnoosh Sameki
 
Sumangguni sa mga sumusunod na materyal para matuto pa tungkol sa responsableng AI at kung paano bumuo ng mga modelong higit na mapagkakatiwalaan: 

- Mga tool ng dashboard ng RAI ng Microsoft para sa pag-debug ng mga modelo ng ML: [Mga mapagkukunan tungkol sa mga tool ng Responsableng AI](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Tuklasin ang toolkit ng Responsableng AI: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Sentro ng mapagkukunan ng RAI ng Microsoft: [Mga Mapagkukunan tungkol sa Responsableng AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Pangkat ng pananaliksik ng FATE ng Microsoft: [FATE: Pagiging Makatarungan, Pananagutan, Transparency, at Etika sa AI - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Takdang-aralin

[Tuklasin ang dashboard ng RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->