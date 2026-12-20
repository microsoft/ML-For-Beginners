# Mga Teknik ng Machine Learning

Ibang-iba ang proseso ng pagbuo, paggamit, at pagpapanatili ng mga modelo ng machine learning at ng datos na ginagamit ng mga ito kumpara sa maraming iba pang daloy ng pagbuo. Sa araling ito, lilinawin natin ang prosesong ito at ilalatag ang mga pangunahing teknik na kailangan mong malaman. Gagawin mo ang mga sumusunod:

- Unawain sa pangkalahatang antas ang mga prosesong pinagbabatayan ng machine learning.
- Pag-aralan ang mga pangunahing konsepto gaya ng 'mga modelo', 'mga prediksyon', at 'datos sa pagsasanay'.

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![ML para sa mga nagsisimula - Mga Teknik ng Machine Learning](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 I-click ang larawan sa itaas para sa maikling bidyong nagpapaliwanag sa araling ito.

## Panimula

Sa pangkalahatang antas, ang proseso ng paglikha ng machine learning (ML) ay binubuo ng ilang hakbang:

1. **Magpasya kung anong tanong ang sasagutin**. Kadalasang nagsisimula ang mga proseso ng ML sa pagtatanong ng isang bagay na hindi masasagot ng simpleng conditional program o rule-based engine. Madalas na umiikot ang mga tanong na ito sa mga prediksyong batay sa kalipunan ng datos.
2. **Mangolekta at maghanda ng datos**. Kailangan mo ng datos upang masagot ang iyong tanong. Ang kalidad at, kung minsan, dami ng datos mo ang magtatakda kung gaano kahusay mong masasagot ang orihinal mong tanong. Mahalagang bahagi ng yugtong ito ang pagsasalarawan sa datos. Kabilang din dito ang paghahati sa datos bilang pangkat ng pagsasanay at pangkat ng pagsubok upang makabuo ng modelo.
3. **Pumili ng paraan ng pagsasanay**. Depende sa tanong mo at sa katangian ng datos mo, kailangan mong piliin kung paano mo sasanayin ang isang modelo upang pinakamahusay nitong maipakita ang datos mo at makagawa ng mga tumpak na prediksyon batay rito. Bahagi ito ng proseso mo sa ML na nangangailangan ng natatanging kadalubhasaan at, kadalasan, malaking halaga ng pag-eeksperimento.
4. **Sanayin ang modelo**. Gamit ang datos mo sa pagsasanay, gagamit ka ng iba't ibang algorithm upang sanayin ang isang modelo na kumilala ng mga padron sa datos. Maaaring gumamit ang modelo ng mga panloob na timbang na maaaring iakma upang bigyang-priyoridad ang ilang bahagi ng datos kaysa sa iba at makabuo ng mas mahusay na modelo.
5. **Suriin ang modelo**. Gumamit ng datos na hindi pa nito nakita kailanman (ang datos mo sa pagsubok) mula sa nakalap mong datos upang makita kung kumusta ang paggana ng modelo.
6. **I-tune ang mga parameter**. Batay sa pagganap ng modelo mo, maaari mong ulitin ang proseso gamit ang iba't ibang parameter o baryabol na kumokontrol sa kilos ng mga algorithm na ginamit sa pagsasanay sa modelo.
7. **Gumawa ng prediksyon**. Gumamit ng mga bagong input upang subukan ang katumpakan ng modelo mo.

## Anong tanong ang dapat itanong

Partikular na mahusay ang mga computer sa pagtuklas ng mga nakatagong padron sa datos. Lubhang kapaki-pakinabang ito para sa mga mananaliksik na may mga tanong tungkol sa isang partikular na larangan na hindi madaling masagot sa pamamagitan ng paglikha ng rule engine na nakabatay sa mga kondisyon. Halimbawa, para sa isang gawaing pang-aktuwaryo, maaaring makabuo ang isang data scientist ng mga tuntuning sariling ginawa tungkol sa dami ng namamatay sa mga naninigarilyo kumpara sa mga hindi naninigarilyo.

Gayunman, kapag isinama sa kalkulasyon ang marami pang ibang baryabol, maaaring maging mas episyente ang isang modelo ng ML sa paghula ng mga rate ng pagkamatay sa hinaharap batay sa nakaraang kasaysayan ng kalusugan. Mas magaan na halimbawa ang paghula ng lagay ng panahon sa buwan ng Abril sa isang partikular na lugar batay sa datos gaya ng latitud, longitud, pagbabago ng klima, layo sa karagatan, mga padron ng jet stream, at marami pang iba.

✅ Nagbibigay ang [slide deck na ito](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) tungkol sa mga modelo ng lagay ng panahon ng pananaw mula sa kasaysayan sa paggamit ng ML sa pagsusuri ng lagay ng panahon.  

## Mga gawaing dapat tapusin bago magsimula

Bago mo simulang buuin ang modelo mo, may ilang gawaing kailangan mong tapusin. Upang masubukan ang tanong mo at makabuo ng haypotesis batay sa mga prediksyon ng modelo, kailangan mong tukuyin at i-configure ang ilang elemento.

### Datos

Upang masagot nang may katiyakan ang tanong mo, kailangan mo ng sapat na dami ng tamang uri ng datos. May dalawang bagay kang kailangang gawin sa puntong ito:

- **Mangolekta ng datos**. Isaisip ang nakaraang aralin tungkol sa pagiging patas sa pagsusuri ng datos at maingat na mangolekta ng datos. Alamin ang mga pinagmulan ng datos na ito, ang anumang likas na pagkiling na maaaring taglay nito, at itala ang pinagmulan nito.
- **Ihanda ang datos**. May ilang hakbang sa proseso ng paghahanda ng datos. Maaaring kailanganin mong pagsama-samahin at i-normalize ang datos kung nagmula ito sa iba't ibang pinagmulan. Mapapahusay mo ang kalidad at dami ng datos sa pamamagitan ng iba't ibang paraan, gaya ng pag-convert ng mga string tungo sa mga numero (gaya ng ginagawa natin sa [Clustering](../../5-Clustering/1-Visualize/README.md)). Maaari ka ring bumuo ng bagong datos batay sa orihinal (gaya ng ginagawa natin sa [Classification](../../4-Classification/1-Introduction/README.md)). Maaari mong linisin at i-edit ang datos (gaya ng gagawin natin bago ang [Web App](../../3-Web-App/README.md) na aralin). Sa huli, maaaring kailanganin mo ring i-randomize at i-shuffle ito, depende sa mga teknik mo sa pagsasanay.

✅ Pagkatapos mangolekta at magproseso ng datos, maglaan ng sandali upang tingnan kung ang anyo nito ay magbibigay-daan sa pagsagot sa nilalayon mong tanong. Maaaring hindi mahusay na magamit ang datos sa gawaing itinakda mo, gaya ng matutuklasan natin sa mga aralin tungkol sa [Clustering](../../5-Clustering/1-Visualize/README.md) .!

### Mga Feature at Target

Ang isang [feature](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) ay isang nasusukat na katangian ng datos mo. Sa maraming dataset, ipinapakita ito bilang pamagat ng kolum gaya ng 'petsa', 'laki' o 'kulay'. Ang baryabol na feature mo, na karaniwang kinakatawan bilang `X` sa code, ang input na baryabol na gagamitin sa pagsasanay ng modelo.

Ang target ay ang bagay na sinusubukan mong hulaan. Ang target, na karaniwang kinakatawan bilang `y` sa code, ang sagot sa tanong na sinusubukan mong itanong sa datos mo: sa Disyembre, anong **kulay** ng mga kalabasa ang pinakamura? Sa San Francisco, aling mga lugar ang may pinakamagandang real estate **presyo**? Minsan, tinatawag ding label attribute ang target.

### Pagpili ng baryabol na feature

🎓 **Pagpili at Pagkuha ng Feature** Paano mo malalaman kung aling baryabol ang pipiliin sa pagbuo ng modelo? Malamang na dadaan ka sa proseso ng pagpili o pagkuha ng feature upang piliin ang mga tamang baryabol para sa modelong may pinakamahusay na pagganap. Gayunman, hindi magkapareho ang mga ito: "Lumilikha ang pagkuha ng feature ng mga bagong feature mula sa mga function ng orihinal na feature, samantalang nagbabalik ang pagpili ng feature ng isang subset ng mga feature." ([pinagmulan](https://wikipedia.org/wiki/Feature_selection))

### Isalarawan ang datos mo

Mahalagang bahagi ng mga kagamitan ng isang data scientist ang kakayahang magsalarawan ng datos gamit ang ilang mahusay na library gaya ng Seaborn o MatPlotLib. Maaaring makatulong ang biswal na pagpapakita ng datos mo upang matuklasan ang mga nakatagong ugnayan na magagamit mo. Maaari ring makatulong ang mga pagsasalarawan mo upang matuklasan ang pagkiling o hindi balanseng datos (gaya ng matutuklasan natin sa [Classification](../../4-Classification/2-Classifiers-1/README.md)).

### Hatiin ang dataset mo

Bago magsanay, kailangan mong hatiin ang dataset mo sa dalawa o higit pang bahaging magkakaiba ang laki ngunit mahusay pa ring kumakatawan sa datos.

- **Pagsasanay**. Ipinapasaklaw ang bahaging ito ng dataset sa modelo mo upang sanayin ito. Binubuo ng set na ito ang malaking bahagi ng orihinal na dataset.
- **Pagsubok**. Ang test dataset ay isang hiwalay na pangkat ng datos, na kadalasang kinukuha mula sa orihinal na datos, na ginagamit mo upang kumpirmahin ang pagganap ng nabuong modelo.
- **Pagpapatunay**. Ang validation set ay isang mas maliit at hiwalay na pangkat ng mga halimbawa na ginagamit mo upang i-tune ang mga hyperparameter o arkitektura ng modelo para mapahusay ito. Depende sa laki ng datos mo at sa tanong na itinatanong mo, maaaring hindi mo kailangang buuin ang ikatlong set na ito (gaya ng binanggit namin sa [Time Series Forecasting](../../7-TimeSeries/1-Introduction/README.md)).

## Pagbuo ng modelo

Gamit ang datos mo sa pagsasanay, layunin mong bumuo ng modelo, o estadistikal na representasyon ng datos mo, sa pamamagitan ng iba't ibang algorithm upang **sanayin** ito. Inilalantad ng pagsasanay sa modelo ang datos dito at binibigyang-daan itong gumawa ng mga palagay tungkol sa mga nakikitang padron na natutuklasan nito, pinapatunayan, at tinatanggap o tinatanggihan.

### Magpasya sa paraan ng pagsasanay

Depende sa tanong mo at sa katangian ng datos mo, pipili ka ng paraan ng pagsasanay dito. Sa pagdaan sa [dokumentasyon ng Scikit-learn](https://scikit-learn.org/stable/user_guide.html) —na ginagamit natin sa kursong ito—maaari mong tuklasin ang maraming paraan ng pagsasanay sa modelo. Depende sa karanasan mo, maaaring kailanganin mong sumubok ng ilang magkakaibang paraan upang makabuo ng pinakamahusay na modelo. Malamang na dadaan ka sa prosesong sinusuri ng mga data scientist ang pagganap ng modelo sa pamamagitan ng pagpapasok dito ng datos na hindi pa nito nakikita, pagsuri sa katumpakan, pagkiling, at iba pang suliraning nagpapababa sa kalidad, at pagpili ng pinakaangkop na paraan ng pagsasanay para sa gawaing kinakaharap.

### Sanayin ang isang modelo

Kapag hawak mo na ang datos mo sa pagsasanay, handa ka nang i-'fit' ito upang lumikha ng modelo. Mapapansin mong makikita mo sa maraming library ng ML ang code na 'model.fit'—sa puntong ito mo ipinapasok ang baryabol na feature bilang hanay ng mga value (karaniwang 'X') at isang baryabol na target (karaniwang 'y').

### Suriin ang modelo

Kapag nakumpleto na ang proseso ng pagsasanay (maaaring mangailangan ito ng maraming pag-ulit, o 'epoch', upang sanayin ang isang malaking modelo), masusuri mo na ang kalidad ng modelo sa pamamagitan ng paggamit ng test data upang tantiyahin ang pagganap nito. Bahagi ito ng orihinal na datos na hindi pa nasusuri ng modelo. Maaari kang maglabas ng talahanayan ng mga sukatan tungkol sa kalidad ng modelo mo.

🎓 **Pagkakabagay ng modelo**

Sa konteksto ng machine learning, tumutukoy ang pagkakabagay ng modelo sa katumpakan ng pinagbabatayang function ng modelo habang sinusubukan nitong suriin ang datos na hindi pa nito alam.

🎓 **Hindi sapat ang pagkakabagay** at **sobra ang pagkakabagay** ay karaniwang mga suliraning nagpapababa sa kalidad ng modelo, dahil maaaring hindi sapat o sobra naman ang pagkakabagay ng modelo sa datos. Dahil dito, ang mga prediksyon ng modelo ay maaaring masyadong malapit o napakalayo sa datos nito sa pagsasanay. Masyadong mahusay ang mga prediksyon ng sobrang nabagay na modelo sa datos ng pagsasanay dahil natutuhan nito nang husto ang mga detalye at ingay sa datos. Hindi tumpak ang modelong kulang ang pagkakabagay dahil hindi nito masuri nang wasto ang datos nito sa pagsasanay o ang datos na hindi pa nito 'nakikita'.

![modelong sobra ang pagkakabagay](../../../../translated_images/tl/overfitting.1c132d92bfd93cb6.webp)
> Infographic ni [Jen Looper](https://twitter.com/jenlooper)

## Pag-tune ng mga parameter

Kapag nakumpleto na ang paunang pagsasanay, obserbahan ang kalidad ng modelo at pag-isipang pagandahin ito sa pamamagitan ng pagbabago sa mga 'hyperparameter' nito. Magbasa pa tungkol sa prosesong ito [sa dokumentasyon](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Prediksyon

Ito ang sandaling maaari kang gumamit ng ganap na bagong datos upang subukan ang katumpakan ng modelo mo. Sa isang 'applied' na sitwasyon ng ML, kung saan bumubuo ka ng mga web asset para magamit ang modelo sa produksyon, maaaring kabilang sa prosesong ito ang pangangalap ng input ng user (halimbawa, pagpindot sa isang button) upang magtakda ng baryabol at ipadala ito sa modelo para sa inference o pagsusuri.

Sa mga araling ito, matutuklasan mo kung paano gamitin ang mga hakbang na ito upang maghanda, bumuo, sumubok, magsuri, at gumawa ng mga prediksyon—lahat ng gawain ng isang data scientist at higit pa—habang nagpapatuloy ka sa paglalakbay mo tungo sa pagiging isang 'full stack' na inhinyero ng ML.

---

## 🚀Hamunin ang sarili

Gumuhit ng flow chart na nagpapakita ng mga hakbang na ginagawa ng isang practitioner ng ML. Nasaan ka sa proseso sa ngayon? Saang bahagi mo inaasahang mahihirapan? Ano ang tila madali para sa iyo?

## [Pagsusulit pagkatapos ng aralin](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Pagbabalik-aral at Sariling Pag-aaral

Maghanap online ng mga panayam sa mga data scientist na nagkukuwento tungkol sa kanilang pang-araw-araw na gawain. Narito ang [isa](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Takdang-Aralin

[Interbyuhin ang isang data scientist](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->