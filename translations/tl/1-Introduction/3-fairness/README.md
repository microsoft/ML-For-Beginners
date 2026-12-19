# Pagbuo ng mga solusyon sa Machine Learning gamit ang responsableng AI
 
![Buod ng responsableng AI sa Machine Learning sa anyong sketchnote](../../../../translated_images/tl/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote ni [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Pagsusulit bago ang leksiyon](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Panimula

Sa kurikulum na ito, sisimulan mong tuklasin kung paano naaapektuhan ng machine learning ang ating pang-araw-araw na buhay. Kahit sa ngayon, ginagamit na ang mga system at modelo sa mga pang-araw-araw na gawain sa pagpapasya, gaya ng pagsusuri sa kalusugan, pag-apruba ng pautang, o pagtukoy ng panloloko. Kaya mahalagang gumana nang maayos ang mga modelong ito upang makapagbigay ng mga resultang mapagkakatiwalaan. Tulad ng anumang software application, maaaring hindi matugunan ng mga AI system ang mga inaasahan o maghatid ang mga ito ng hindi kanais-nais na resulta. Kaya mahalagang maunawaan at maipaliwanag ang gawi ng isang AI model. 

Isipin kung ano ang maaaring mangyari kapag kulang sa ilang demograpikong pangkat ang datos na ginagamit mo sa pagbuo ng mga modelong ito, gaya ng mga batay sa lahi, kasarian, pananaw sa politika, o relihiyon, o kung hindi pantay ang representasyon ng mga pangkat na iyon. Paano kung ang resulta ng modelo ay ipakahulugang pumapabor sa ilang demograpikong pangkat? Ano ang magiging epekto nito sa application? At ano naman ang mangyayari kapag nakapipinsala sa mga tao ang hindi kanais-nais na resulta ng modelo? Sino ang mananagot sa gawi ng mga AI system? Ilan lamang ito sa mga tanong na tatalakayin natin sa kurikulum na ito. 

Sa araling ito, ikaw ay: 

- Magkakaroon ng kamalayan sa kahalagahan ng pagiging patas sa machine learning at sa mga pinsalang kaugnay ng pagiging hindi patas.
- Magiging pamilyar sa pagsusuri ng mga outlier at di-pangkaraniwang sitwasyon upang matiyak ang pagiging maaasahan at kaligtasan
- Mauunawaan ang pangangailangang bigyang-kakayahan ang lahat sa pamamagitan ng pagdidisenyo ng mga sistemang inklusibo
- Susuriin kung gaano kahalaga ang pagprotekta sa pagkapribado at seguridad ng datos at ng mga tao
- Makikita ang kahalagahan ng paraang “glass box” upang maipaliwanag ang gawi ng mga AI model
- Tandaan na mahalaga ang pananagutan upang makabuo ng tiwala sa mga AI system

## Paunang kailangan

Bilang paunang kailangan, pakikumpleto ang Learn Path na “Responsible AI Principles” at panoorin ang video sa ibaba tungkol sa paksang ito:

Matuto pa tungkol sa Responsible AI sa pamamagitan ng pagsunod sa [Learning Path](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Pamamaraan ng Microsoft sa Responsableng AI](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 I-click ang larawan sa itaas para sa video: Pamamaraan ng Microsoft sa Responsableng AI

## Pagiging patas

Dapat patas ang pagtrato ng mga AI system sa lahat at iwasang magdulot ng magkakaibang epekto sa magkakatulad na pangkat ng mga tao. Halimbawa, kapag nagbibigay ng gabay ang mga AI system tungkol sa medikal na paggamot, mga aplikasyon sa pautang, o trabaho, dapat pare-pareho ang mga rekomendasyong ibinibigay ng mga ito sa lahat ng may magkakatulad na sintomas, kalagayang pinansyal, o propesyonal na kwalipikasyon. Bawat isa sa atin ay may namamanang pagkiling na nakaaapekto sa ating mga pasya at kilos. Maaaring makita ang mga pagkiling na ito sa datos na ginagamit natin sa pagsasanay ng mga AI system. Kung minsan, hindi sinasadyang nagaganap ang ganitong pagmamanipula. Madalas ay mahirap mapansin kung kailan tayo nagpapasok ng pagkiling sa datos. 

**“Kawalang-katarungan”** ay nagdudulot ng mga negatibong epekto, o “pinsala,” sa isang pangkat ng mga tao, gaya ng mga pangkat na tinutukoy batay sa lahi, kasarian, edad, o kapansanan. Maaaring uriin ang mga pangunahing pinsalang may kaugnayan sa pagiging patas bilang: 

- **Paglalaan**, halimbawa, kapag pinapaboran ang isang kasarian o etnisidad kaysa sa iba.
- **Kalidad ng serbisyo**. Kapag sinanay ang modelo gamit ang datos para sa isang partikular na sitwasyon ngunit mas masalimuot ang realidad, hindi magiging mahusay ang serbisyo. Halimbawa, may dispenser ng sabon na hindi nakakakilala sa mga taong maitim ang balat. [Sanggunian](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Paninira**. Ang di-makatarungang pagpuna at paglalagay ng bansag sa isang bagay o tao. Halimbawa, tanyag na maling nilagyan ng teknolohiya sa paglalagay ng label sa larawan ang mga larawan ng mga taong maitim ang balat bilang mga gorilya.
- **Labis o kulang na representasyon**. Nangangahulugan ito na hindi nakikita ang isang partikular na pangkat sa isang partikular na propesyon, at nakadaragdag sa pinsala ang anumang serbisyo o tungkuling patuloy na nagtataguyod nito.
- **Pagkakahon sa stereotype**. Pag-uugnay sa isang pangkat ng mga katangiang itinalaga na rito. Halimbawa, maaaring magkaroon ng mga kamalian ang isang sistema ng pagsasalin sa pagitan ng Ingles at Turkish dahil sa mga salitang may stereotype na kaugnay ng kasarian.

![salin sa Turkish](../../../../translated_images/tl/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> salin sa Turkish

![salin pabalik sa Ingles](../../../../translated_images/tl/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> salin pabalik sa Ingles

Sa pagdidisenyo at pagsubok ng mga AI system, kailangan nating tiyaking patas ang AI at hindi ito nakaprogramang gumawa ng mga may pagkiling o mapanuring desisyon, na ipinagbabawal din sa mga tao. Nanatiling masalimuot na hamong sosyoteknikal ang pagtiyak ng pagiging patas sa AI at machine learning. 

### Pagiging maaasahan at kaligtasan

Upang makabuo ng tiwala, kailangang maaasahan, ligtas, at pare-pareho ang mga AI system sa normal at di-inaasahang mga kalagayan. Mahalagang malaman kung paano kikilos ang mga AI system sa iba’t ibang sitwasyon, lalo na sa mga outlier. Sa pagbuo ng mga solusyon sa AI, kailangang pagtuunan nang husto kung paano haharapin ang napakaraming kalagayang maaaring makaharap ng mga solusyong ito. Halimbawa, dapat unahin ng isang self-driving car ang kaligtasan ng mga tao. Dahil dito, kailangang isaalang-alang ng AI na nagpapatakbo sa kotse ang lahat ng posibleng sitwasyong maaari nitong maranasan, gaya ng pagmamaneho sa gabi, sa panahon ng pagkulog at pagkidlat o blizzard, mga batang tumatakbo sa kalsada, mga alagang hayop, mga ginagawang kalsada, at iba pa. Ipinakikita ng kakayahan ng AI system na mapagkakatiwalaan at ligtas na humarap sa napakaraming kundisyon kung gaano kahusay na napag-isipan ng data scientist o developer ng AI ang mga ito sa pagdidisenyo o pagsubok ng system.  

> [🎥 I-click dito para sa video: Pagiging maaasahan at kaligtasan sa AI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Pagiging inklusibo

Dapat idisenyo ang mga AI system upang makaugnayan at bigyang-kakayahan ang lahat. Sa pagdidisenyo at pagpapatupad ng mga AI system, tinutukoy at inaalis ng mga data scientist at developer ng AI ang mga posibleng hadlang sa system na maaaring hindi sinasadyang magbukod ng mga tao. Halimbawa, may 1 bilyong taong may kapansanan sa buong mundo. Dahil sa pag-unlad ng AI, mas madali na silang nakaaakses ng maraming impormasyon at oportunidad sa pang-araw-araw na buhay. Sa pag-aalis ng mga hadlang, nagkakaroon ng mga oportunidad na mag-imbento at bumuo ng mga produktong AI na nagbibigay ng mas mahusay na karanasan at kapaki-pakinabang sa lahat. 

> [🎥 I-click dito para sa video: Pagiging inklusibo sa AI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Seguridad at pagkapribado 

Dapat maging ligtas ang mga AI system at igalang ang pagkapribado ng mga tao. Hindi gaanong nagtitiwala ang mga tao sa mga sistemang naglalagay sa panganib ng kanilang pagkapribado, impormasyon, o buhay. Umaasa tayo sa datos upang makalikha ng pinakamahuhusay na resulta kapag nagsasanay ng mga machine learning model. Sa paggawa nito, kailangang isaalang-alang ang pinagmulan at integridad ng datos. Halimbawa, datos ba ito na isinumite ng mga user o datos na makukuha ng publiko? Kasunod nito, habang ginagamit ang datos, napakahalagang bumuo ng mga AI system na kayang protektahan ang kumpidensiyal na impormasyon at lumaban sa mga pag-atake. Habang nagiging laganap ang AI, lalong nagiging mahalaga at masalimuot ang pagprotekta sa pagkapribado at pagseseguro ng mahahalagang personal at pangnegosyong impormasyon. Nangangailangan ng partikular na masusing pansin ang mga isyu sa pagkapribado at seguridad ng datos sa AI dahil mahalaga ang pag-akses sa datos upang makagawa ang mga AI system ng tumpak at may-kabatirang mga prediksyon at desisyon tungkol sa mga tao. 

> [🎥 I-click dito para sa video: Seguridad sa AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Bilang isang industriya, malaki na ang ating pagsulong sa pagkapribado at seguridad, na malaki ang naitulong ng mga regulasyong gaya ng GDPR (Pangkalahatang Regulasyon sa Proteksiyon ng Datos). 
- Gayunman, sa mga AI system, dapat nating kilalanin ang tensiyon sa pagitan ng pangangailangan ng mas maraming personal na datos upang gawing mas personal at mahusay ang mga system, at ng pagkapribado. 
- Tulad noong nagsimulang lumitaw ang mga computer na magkakaugnay sa pamamagitan ng internet, nakikita rin natin ang matinding pagdami ng mga isyu sa seguridad na may kaugnayan sa AI. 
- Kasabay nito, nakita rin nating ginagamit ang AI upang pahusayin ang seguridad. Halimbawa, AI heuristics na ang nagpapatakbo sa karamihan ng makabagong anti-virus scanner sa kasalukuyan. 
- Kailangan nating tiyaking maayos na naiaangkop sa isa’t isa ang ating mga proseso sa Data Science at ang pinakabagong mga kasanayan sa pagkapribado at seguridad. 


### Transparency
Dapat madaling maunawaan ang mga AI system. Mahalagang bahagi ng transparency ang pagpapaliwanag sa gawi ng mga AI system at ng mga bahagi ng mga ito. Upang higit na maunawaan ang mga AI system, kailangang maunawaan ng mga stakeholder kung paano at bakit gumagana ang mga ito upang matukoy nila ang mga posibleng problema sa performance, alalahanin sa kaligtasan at pagkapribado, pagkiling, mga gawaing nagbubukod, o mga di-sinasadyang resulta. Naniniwala rin kami na dapat maging tapat at bukas ang mga gumagamit ng AI system tungkol sa kung kailan, bakit, at paano nila pinipiling gamitin ang mga ito, gayundin tungkol sa mga limitasyon ng mga sistemang ginagamit nila. Halimbawa, kung gumagamit ang isang bangko ng AI system upang suportahan ang mga pasya nito sa pagpapautang sa mga mamimili, mahalagang suriin ang mga resulta at unawain kung aling datos ang nakaaapekto sa mga rekomendasyon ng system. Nagsisimula nang magpatupad ng mga regulasyon sa AI ang mga pamahalaan sa iba’t ibang industriya, kaya kailangang ipaliwanag ng mga data scientist at organisasyon kung natutugunan ng isang AI system ang mga kinakailangan ng regulasyon, lalo na kapag may di-kanais-nais na resulta. 

> [🎥 I-click dito para sa video: Transparency sa AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Dahil napakasalimuot ng mga AI system, mahirap unawain kung paano gumagana ang mga ito at bigyang-kahulugan ang mga resulta. 
- Naaapektuhan ng kakulangan sa pag-unawang ito kung paano pinangangasiwaan, pinatatakbo, at idinadokumento ang mga system na ito. 
- Higit sa lahat, naaapektuhan ng kakulangan sa pag-unawang ito ang mga pasyang ginagawa batay sa mga resultang inilalabas ng mga system na ito. 

### Pananagutan 
 
Dapat managot ang mga taong nagdidisenyo at nagpapatupad ng mga AI system sa pagpapatakbo ng mga sistemang ito. Partikular na mahalaga ang pananagutan sa mga teknolohiyang ginagamit sa sensitibong larangan, gaya ng pagkilala sa mukha. Kamakailan, lumaki ang pangangailangan para sa teknolohiya ng pagkilala sa mukha, lalo na mula sa mga organisasyong nagpapatupad ng batas na nakakakita sa potensiyal nito sa mga gamit gaya ng paghahanap sa mga nawawalang bata. Gayunman, maaaring gamitin ng pamahalaan ang mga teknolohiyang ito upang ilagay sa panganib ang mga pangunahing kalayaan ng mga mamamayan nito, halimbawa, sa pamamagitan ng tuloy-tuloy na pagsubaybay sa mga partikular na indibidwal. Kaya kailangang managot ang mga data scientist at organisasyon sa epekto ng kanilang AI system sa mga indibidwal o sa lipunan.

[![Nagbabala ang Nangungunang Mananaliksik sa AI tungkol sa Malawakang Pagsubaybay Gamit ang Pagkilala sa Mukha](../../../../translated_images/tl/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 I-click ang larawan sa itaas para sa video: Mga Babala tungkol sa Malawakang Pagsubaybay Gamit ang Pagkilala sa Mukha 

Sa huli, isa sa pinakamahahalagang tanong para sa ating henerasyon—ang unang henerasyong nagpapakilala ng AI sa lipunan—ay kung paano matitiyak na mananatiling may pananagutan sa mga tao ang mga computer at kung paano matitiyak na mananagot sa lahat ang mga taong nagdidisenyo ng mga computer.

## Pagtatasa ng epekto 

Bago magsanay ng machine learning model, mahalagang magsagawa ng pagtatasa ng epekto upang maunawaan ang layunin ng AI system; ang nilalayong gamit nito; kung saan ito gagamitin; at kung sino ang makikipag-ugnayan dito. Makakatulong ang mga ito sa tagasuri(mga) o mga tagasubok na sumusuri sa system upang malaman kung aling mga salik ang dapat isaalang-alang sa pagtukoy ng mga posibleng panganib at inaasahang kahihinatnan.

Ang mga sumusunod ang dapat pagtuunan kapag nagsasagawa ng pagtatasa ng epekto:

* **Masamang epekto sa mga indibidwal**.  Mahalagang malaman ang anumang paghihigpit o kinakailangan, hindi suportadong paggamit, o kilalang limitasyong humahadlang sa performance ng system upang matiyak na hindi ito gagamitin sa paraang makapipinsala sa mga indibidwal.
* **Mga kinakailangan sa datos**.  Kapag nauunawaan kung paano at saan gagamit ng datos ang system, matutukoy ng mga tagasuri ang mga kinakailangan sa datos na dapat mong tandaan (hal., mga regulasyon sa datos ng GDPR o HIPAA). Dagdag pa rito, suriin kung sapat ang pinagmulan o dami ng datos para sa pagsasanay.
* **Buod ng epekto**.  Magtipon ng listahan ng mga posibleng pinsalang maaaring idulot ng paggamit sa system. Sa buong siklo ng buhay ng ML, suriin kung nabawasan o natugunan ang mga natukoy na isyu.
* **Mga naaangkop na layunin** para sa bawat isa sa anim na pangunahing prinsipyo. Suriin kung natutugunan ang mga layunin ng bawat prinsipyo at kung may mga kakulangan.


## Pag-debug gamit ang responsableng AI  

Tulad ng pag-debug ng software application, kailangang tukuyin at lutasin ang mga problema sa AI system. Maraming salik ang maaaring maging dahilan kung bakit hindi gumagana ang isang modelo ayon sa inaasahan o nang responsable. Mga pinagsama-samang sukat na kwantitatibo ng performance ng modelo ang karamihan sa tradisyonal na sukatan ng performance ng modelo, kaya hindi sapat ang mga ito upang suriin kung paano nilalabag ng modelo ang mga prinsipyo ng responsableng AI. Bukod dito, black box ang isang machine learning model kaya mahirap unawain kung ano ang nagdudulot ng resulta nito o magpaliwanag kapag nagkamali ito. Sa bandang huli ng kursong ito, matututuhan natin kung paano gamitin ang dashboard ng Responsible AI upang tumulong sa pag-debug ng mga AI system. Nagbibigay ang dashboard ng komprehensibong kasangkapan para magawa ng mga data scientist at developer ng AI ang sumusunod:

* **Pagsusuri ng mga error**.  Upang matukoy ang distribusyon ng mga error ng modelo na maaaring makaapekto sa pagiging patas o maaasahan ng system.
* **Pangkalahatang-ideya ng modelo**. Upang malaman kung saan may pagkakaiba-iba sa performance ng modelo sa iba’t ibang pangkat ng datos.
* **Pagsusuri ng datos**.  Upang maunawaan ang distribusyon ng datos at matukoy ang anumang posibleng pagkiling sa datos na maaaring magdulot ng mga isyu sa pagiging patas, pagiging inklusibo, at pagiging maaasahan.
* **Pagpapakahulugan sa modelo**. Upang maunawaan kung ano ang nakaaapekto o nakaiimpluwensiya sa mga prediksyon ng modelo. Nakakatulong ito sa pagpapaliwanag ng gawi ng modelo, na mahalaga para sa transparency at pananagutan.


## 🚀 Hamon 
 
Upang maiwasang makapagdulot ng pinsala sa simula pa lamang, dapat nating: 

- tiyakin na may iba’t ibang pinagmulan at pananaw ang mga taong gumagawa sa mga system 
- mamuhunan sa mga dataset na nagpapakita ng pagkakaiba-iba ng ating lipunan 
- bumuo ng mas mahusay na mga pamamaraan sa buong siklo ng buhay ng machine learning upang matukoy at maitama ang iresponsableng AI kapag nangyari ito 

Mag-isip ng mga totoong sitwasyon kung saan malinaw na hindi mapagkakatiwalaan ang isang modelo sa pagbuo at paggamit nito. Ano pa ang dapat nating isaalang-alang? 

## [Pagsusulit pagkatapos ng leksiyon](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Pagrepaso at sariling pag-aaral 
 
Sa araling ito, natutuhan mo ang ilang pangunahing konsepto ng pagiging patas at kawalang-katarungan sa machine learning.  
 
Panoorin ang workshop na ito upang mas malalim na talakayin ang mga paksa: 

- Pagsusulong ng responsableng AI: Pagsasagawa ng mga prinsipyo nina Besmira Nushi, Mehrnoosh Sameki at Amit Sharma

[![Responsible AI Toolbox: Isang open-source na framework para sa pagbuo ng responsableng AI](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 I-click ang larawan sa itaas para manood ng video: RAI Toolbox: Isang open-source na framework para sa pagbuo ng responsableng AI nina Besmira Nushi, Mehrnoosh Sameki, at Amit Sharma

Basahin din: 

- Resource center ng RAI ng Microsoft: [Mga Resource para sa Responsableng AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Pangkat ng pananaliksik ng FATE ng Microsoft: [FATE: Pagiging Makatarungan, Pananagutan, Transparency, at Etika sa AI - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Repository ng Responsible AI Toolbox sa GitHub](https://github.com/microsoft/responsible-ai-toolbox)

Basahin ang tungkol sa mga tool ng Azure Machine Learning para matiyak ang pagiging makatarungan:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Takdang-aralin

[Tuklasin ang RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->