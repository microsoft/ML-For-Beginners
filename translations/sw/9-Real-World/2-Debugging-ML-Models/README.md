# Maelezo ya baada ya somo: Utatuzi wa hitilafu za modeli katika ujifunzaji wa mashine kwa kutumia vipengele vya dashibodi ya Responsible AI
 

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/)
 
## Utangulizi

Ujifunzaji wa mashine unaathiri maisha yetu ya kila siku. AI inazidi kutumika katika baadhi ya mifumo muhimu zaidi inayotuathiri sisi binafsi na jamii yetu, kuanzia huduma za afya, fedha, elimu hadi ajira. Kwa mfano, mifumo na modeli hutumika katika kazi za kila siku za kufanya maamuzi, kama vile utambuzi wa magonjwa au kugundua ulaghai. Kwa hiyo, maendeleo ya AI pamoja na kuongezeka kwa kasi kwa matumizi yake yanaambatana na matarajio ya kijamii yanayobadilika na kanuni zinazozidi kuongezeka. Tunaona mara kwa mara maeneo ambayo mifumo ya AI bado haifikii matarajio; huibua changamoto mpya; na serikali zinaanza kudhibiti suluhu za AI. Kwa hiyo, ni muhimu modeli hizi zichanganuliwe ili kutoa matokeo yaliyo ya haki, ya kuaminika, jumuishi, yenye uwazi na yanayowajibika kwa kila mtu.

Katika mtaala huu, tutaangalia zana za vitendo zinazoweza kutumiwa kutathmini iwapo modeli ina matatizo yanayohusiana na Responsible AI. Mbinu za kawaida za utatuzi wa hitilafu za ujifunzaji wa mashine kwa kawaida hutegemea hesabu za kiasi kama vile usahihi wa jumla au wastani wa upotevu wa hitilafu. Fikiria kinachoweza kutokea wakati data unayotumia kuunda modeli hizi haina baadhi ya makundi ya watu, kama vile kwa misingi ya rangi, jinsia, mtazamo wa kisiasa au dini, au inapowakilisha makundi hayo kwa kiasi kisicho sawia. Vipi ikiwa matokeo ya modeli yatatafsiriwa kwa namna inayopendelea kundi fulani la watu? Hili linaweza kusababisha uwakilishi wa kupita kiasi au pungufu wa makundi haya ya vipengele nyeti, na hivyo kuleta matatizo ya haki, ujumuishi au kutegemewa kwa modeli. Jambo lingine ni kwamba modeli za ujifunzaji wa mashine huchukuliwa kuwa masanduku meusi, jambo linalofanya iwe vigumu kuelewa na kueleza kinachoongoza utabiri wa modeli. Haya yote ni changamoto zinazowakabili wanasayansi wa data na watengenezaji wa AI wanapokosa zana zinazofaa za kutatua hitilafu na kutathmini haki au uaminifu wa modeli.

Katika somo hili, utajifunza kuhusu utatuzi wa hitilafu za modeli zako kwa kutumia:

-	**Uchanganuzi wa Hitilafu**: kutambua maeneo katika usambazaji wa data yako ambako modeli ina viwango vya juu vya hitilafu.
-	**Muhtasari wa Modeli**: kufanya uchanganuzi wa kulinganisha katika makundi mbalimbali ya data ili kugundua tofauti katika vipimo vya utendaji wa modeli yako.
-	**Uchanganuzi wa Data**: kuchunguza maeneo ambayo data yako inaweza kuwakilishwa kwa kupita kiasi au pungufu, jambo linaloweza kuielekeza modeli yako kupendelea kundi moja la watu badala ya jingine.
-	**Umuhimu wa Vipengele**: kuelewa ni vipengele vipi vinavyoongoza utabiri wa modeli yako kwa kiwango cha jumla au cha eneo husika.

## Sharti la Awali

Kama sharti la awali, tafadhali pitia [Zana za Responsible AI kwa watengenezaji](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF kuhusu Zana za Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Uchanganuzi wa Hitilafu

Vipimo vya kawaida vya utendaji wa modeli vinavyotumika kupima usahihi kwa kiasi kikubwa ni hesabu zinazotegemea utabiri sahihi dhidi ya usio sahihi. Kwa mfano, kubaini kuwa modeli ina usahihi wa 89% na upotevu wa hitilafu wa 0.001 kunaweza kuchukuliwa kuwa utendaji mzuri. Mara nyingi, hitilafu hazisambazwi kwa usawa katika mkusanyiko wako wa data. Unaweza kupata alama ya usahihi wa modeli ya 89%, lakini ugundue kuwa kuna maeneo tofauti ya data yako ambako modeli inashindwa 42% ya wakati. Matokeo ya mifumo hii ya kushindwa kwa baadhi ya makundi ya data yanaweza kusababisha matatizo ya haki au kutegemewa. Ni muhimu kuelewa maeneo ambako modeli inafanya vizuri au vibaya. Maeneo ya data yenye idadi kubwa ya makosa katika modeli yako huenda yakawa kundi muhimu la watu.  

![Changanua na utatue hitilafu za modeli](../../../../translated_images/sw/ea-error-distribution.117452e1177c1dd8.webp)

Kipengele cha Uchanganuzi wa Hitilafu kwenye dashibodi ya RAI huonyesha jinsi kushindwa kwa modeli kunavyosambaa katika makundi mbalimbali kwa kutumia taswira ya mti. Hii husaidia kutambua vipengele au maeneo yenye kiwango cha juu cha hitilafu katika mkusanyiko wako wa data. Kwa kuona hitilafu nyingi za modeli zinatoka wapi, unaweza kuanza kuchunguza chanzo chake. Unaweza pia kuunda makundi ya data ili kuyachanganua. Makundi haya ya data husaidia katika mchakato wa kutatua hitilafu na kubaini kwa nini utendaji wa modeli ni mzuri katika kundi moja, lakini una hitilafu katika jingine.   

![Uchanganuzi wa Hitilafu](../../../../translated_images/sw/ea-error-cohort.6886209ea5d438c4.webp)

Viashiria vya kuona kwenye ramani ya mti husaidia kutambua maeneo yenye matatizo kwa haraka zaidi. Kwa mfano, kadiri rangi nyekundu ya kifundo cha mti inavyokuwa nzito, ndivyo kiwango cha hitilafu kinavyokuwa juu.  

Ramani ya joto ni kipengele kingine cha taswira ambacho watumiaji wanaweza kutumia kuchunguza kiwango cha hitilafu kwa kutumia kipengele kimoja au viwili ili kutafuta chanzo cha hitilafu za modeli katika mkusanyiko mzima wa data au makundi yake.

![Ramani ya Joto ya Uchanganuzi wa Hitilafu](../../../../translated_images/sw/ea-heatmap.8d27185e28cee383.webp)

Tumia uchanganuzi wa hitilafu unapohitaji:

* Kuelewa kwa kina jinsi kushindwa kwa modeli kunavyosambazwa katika mkusanyiko wa data na katika vipimo kadhaa vya ingizo na vipengele.
* Kuvunja vipimo vya jumla vya utendaji ili kugundua kiotomatiki makundi yenye hitilafu na kuelekeza hatua zako mahususi za kupunguza matatizo.

## Muhtasari wa Modeli

Kutathmini utendaji wa modeli ya ujifunzaji wa mashine kunahitaji kuelewa tabia yake kwa ujumla. Hili linaweza kufanywa kwa kukagua zaidi ya kipimo kimoja, kama vile kiwango cha hitilafu, usahihi, kiwango cha urejeshaji, usahihi wa matokeo, au MAE (Hitilafu ya Wastani Kabisa) ili kupata tofauti kati ya vipimo vya utendaji. Kipimo kimoja cha utendaji kinaweza kuonekana kizuri sana, lakini makosa yanaweza kudhihirika katika kipimo kingine. Aidha, kulinganisha vipimo ili kubaini tofauti katika mkusanyiko mzima wa data au makundi husaidia kubaini maeneo ambako modeli inafanya vizuri au vibaya. Hili ni muhimu hasa katika kuona utendaji wa modeli kwenye vipengele nyeti dhidi ya visivyo nyeti (kwa mfano, rangi ya ngozi, jinsia au umri wa mgonjwa) ili kufichua ukosefu wa haki unaoweza kuwepo kwenye modeli. Kwa mfano, kugundua kuwa modeli ina hitilafu zaidi katika kundi lenye vipengele nyeti kunaweza kufichua ukosefu wa haki unaoweza kuwepo kwenye modeli.

Kipengele cha Muhtasari wa Modeli kwenye dashibodi ya RAI husaidia si tu kuchanganua vipimo vya utendaji wa uwakilishi wa data katika kundi, bali pia huwapa watumiaji uwezo wa kulinganisha tabia ya modeli katika makundi mbalimbali.

![Makundi ya mkusanyiko wa data - muhtasari wa modeli katika dashibodi ya RAI](../../../../translated_images/sw/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Kipengele cha uchanganuzi unaotegemea vipengele huruhusu watumiaji kupunguza wigo hadi vikundi vidogo vya data ndani ya kipengele fulani ili kutambua hitilafu kwa undani. Kwa mfano, dashibodi ina uwezo uliojengewa ndani wa kutengeneza kiotomatiki makundi kwa kipengele kilichochaguliwa na mtumiaji (kwa mfano, *"time_in_hospital < 3"* au *"time_in_hospital >= 7"*). Hili humwezesha mtumiaji kutenga kipengele fulani kutoka kwenye kundi kubwa la data ili kuona kama ndicho kinachoathiri kwa kiasi kikubwa matokeo yenye hitilafu ya modeli.

![Makundi ya vipengele - muhtasari wa modeli katika dashibodi ya RAI](../../../../translated_images/sw/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Kipengele cha Muhtasari wa Modeli kinaunga mkono aina mbili za vipimo vya tofauti:

**Tofauti katika utendaji wa modeli**: Seti hizi za vipimo hukokotoa tofauti (tofauti) katika thamani za kipimo cha utendaji kilichochaguliwa katika vikundi vidogo vya data. Hii hapa mifano michache:

* Tofauti katika kiwango cha usahihi
* Tofauti katika kiwango cha hitilafu
* Tofauti katika usahihi wa matokeo
* Tofauti katika kiwango cha urejeshaji
* Tofauti katika hitilafu ya wastani kabisa (MAE)

**Tofauti katika kiwango cha uteuzi**: Kipimo hiki kinajumuisha tofauti katika kiwango cha uteuzi (utabiri unaopendelewa) miongoni mwa vikundi vidogo. Mfano mmoja ni tofauti katika viwango vya kuidhinisha mikopo. Kiwango cha uteuzi humaanisha sehemu ya pointi za data katika kila darasa zilizoainishwa kama 1 (katika uainishaji wa jozi) au usambazaji wa thamani za utabiri (katika urejeshi).

## Uchanganuzi wa Data

> "Ukiitesa data kwa muda mrefu wa kutosha, itakiri chochote" - Ronald Coase

Kauli hii inaonekana kali, lakini ni kweli kwamba data inaweza kubadilishwa ili kuunga mkono hitimisho lolote. Wakati mwingine udanganyifu huo unaweza kutokea bila kukusudia. Sisi sote tuna upendeleo kama binadamu, na mara nyingi ni vigumu kutambua kwa makusudi tunapoingiza upendeleo kwenye data. Kuhakikisha haki katika AI na ujifunzaji wa mashine bado ni changamoto tata. 

Data ni sehemu kubwa isiyoonekana katika vipimo vya kawaida vya utendaji wa modeli. Unaweza kuwa na alama za juu za usahihi, lakini hilo haliakisi kila wakati upendeleo wa msingi katika data ambao unaweza kuwepo kwenye mkusanyiko wako wa data. Kwa mfano, ikiwa mkusanyiko wa data wa wafanyakazi una wanawake 27% katika nafasi za watendaji wakuu katika kampuni na wanaume 73% katika kiwango hicho hicho, modeli ya AI ya kutangaza kazi iliyofunzwa kwa data hii inaweza kulenga zaidi hadhira ya wanaume kwa nafasi za kazi za ngazi ya juu. Kutokuwiana huku kwa data kuliielekeza modeli kutoa utabiri unaopendelea jinsia moja. Hili linaonyesha tatizo la haki ambapo modeli ya AI ina upendeleo wa kijinsia.  

Kipengele cha Uchanganuzi wa Data kwenye dashibodi ya RAI husaidia kutambua maeneo ambayo uwakilishi katika mkusanyiko wa data umezidi au kupungua. Huwasaidia watumiaji kubaini chanzo cha hitilafu na matatizo ya haki yanayotokana na kutokuwiana kwa data au kutowakilishwa kwa kundi fulani la data. Hili huwapa watumiaji uwezo wa kuona mkusanyiko wa data kwa misingi ya matokeo yaliyotabiriwa na halisi, makundi ya hitilafu na vipengele maalumu. Wakati mwingine, kugundua kundi la data lisilowakilishwa vya kutosha kunaweza pia kufichua kuwa modeli haijifunzi vizuri, na hivyo kusababisha makosa mengi. Kuwa na modeli yenye upendeleo wa data si tatizo la haki tu, bali pia huonyesha kuwa modeli si jumuishi wala ya kuaminika.

![Kipengele cha Uchanganuzi wa Data kwenye Dashibodi ya RAI](../../../../translated_images/sw/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Tumia uchanganuzi wa data unapohitaji:

* Kuchunguza takwimu za mkusanyiko wako wa data kwa kuchagua vichujio mbalimbali ili kugawa data yako katika vipimo tofauti (pia huitwa makundi).
* Kuelewa usambazaji wa mkusanyiko wako wa data katika makundi na vikundi mbalimbali vya vipengele.
* Kubaini kama matokeo yako kuhusu haki, uchanganuzi wa hitilafu na usababishaji (yaliyotokana na vipengele vingine vya dashibodi) yanatokana na usambazaji wa mkusanyiko wako wa data.
* Kuamua maeneo ya kukusanya data zaidi ili kupunguza hitilafu zinazotokana na matatizo ya uwakilishi, kelele za lebo, kelele za vipengele, upendeleo wa lebo na mambo mengine yanayofanana.

## Ufafanuzi wa Modeli

Modeli za ujifunzaji wa mashine kwa kawaida ni masanduku meusi. Kuelewa ni vipengele vipi muhimu vya data vinavyoongoza utabiri wa modeli kunaweza kuwa changamoto. Ni muhimu kuweka wazi sababu inayofanya modeli itoe utabiri fulani. Kwa mfano, mfumo wa AI ukitabiri kuwa mgonjwa wa kisukari yuko katika hatari ya kulazwa tena hospitalini ndani ya siku zisizozidi 30, unapaswa kuweza kutoa data inayounga mkono utabiri huo. Kuwa na viashiria vya data vinavyounga mkono utabiri huleta uwazi na kuwasaidia wahudumu wa afya au hospitali kufanya maamuzi yaliyo na taarifa za kutosha. Aidha, kuweza kueleza kwa nini modeli ilitoa utabiri kwa mgonjwa mmoja mmoja huwezesha uwajibikaji kwa mujibu wa kanuni za afya. Unapotumia modeli za ujifunzaji wa mashine kwa njia zinazoathiri maisha ya watu, ni muhimu kuelewa na kueleza kinachoathiri tabia ya modeli. Ufafanuzi na uelewekaji wa modeli husaidia kujibu maswali katika hali kama hizi:

* Utatuzi wa hitilafu za modeli: Kwa nini modeli yangu ilifanya kosa hili? Ninawezaje kuboresha modeli yangu?
* Ushirikiano kati ya binadamu na AI: Ninawezaje kuelewa na kuamini maamuzi ya modeli?
* Uzingatiaji wa kanuni: Je, modeli yangu inatimiza masharti ya kisheria?

Kipengele cha Umuhimu wa Vipengele kwenye dashibodi ya RAI hukusaidia kutatua hitilafu na kupata uelewa wa kina wa jinsi modeli inavyotoa utabiri. Pia ni zana muhimu kwa wataalamu wa ujifunzaji wa mashine na watoa maamuzi kueleza na kuonyesha ushahidi wa vipengele vinavyoathiri tabia ya modeli kwa ajili ya uzingatiaji wa kanuni. Kisha, watumiaji wanaweza kuchunguza maelezo ya jumla na ya eneo husika ili kuthibitisha ni vipengele vipi vinavyoongoza utabiri wa modeli. Maelezo ya jumla huorodhesha vipengele vikuu vilivyoathiri utabiri wa jumla wa modeli. Maelezo ya eneo husika huonyesha vipengele vilivyosababisha modeli kutoa utabiri kwa kisa mahususi. Uwezo wa kutathmini maelezo ya eneo husika pia husaidia katika kutatua hitilafu au kukagua kisa mahususi ili kuelewa na kutafsiri vyema kwa nini modeli ilitoa utabiri sahihi au usio sahihi. 

![Kipengele cha Umuhimu wa Vipengele kwenye dashibodi ya RAI](../../../../translated_images/sw/9-feature-importance.cd3193b4bba3fd4b.webp)

* Maelezo ya jumla: Kwa mfano, ni vipengele vipi vinavyoathiri tabia ya jumla ya modeli ya kulazwa tena hospitalini kwa wagonjwa wa kisukari?
* Maelezo ya eneo husika: Kwa mfano, kwa nini mgonjwa wa kisukari mwenye umri wa zaidi ya miaka 60 na historia ya kulazwa hospitalini alitabiriwa kulazwa tena au kutolazwa tena hospitalini ndani ya siku 30?

Katika mchakato wa kutatua hitilafu kwa kuchunguza utendaji wa modeli katika makundi mbalimbali, Umuhimu wa Vipengele huonyesha kiwango ambacho kipengele kinaathiri makundi hayo. Husaidia kufichua hitilafu unapolinganisha kiwango cha ushawishi wa kipengele katika kusababisha utabiri usio sahihi wa modeli. Kipengele cha Umuhimu wa Vipengele kinaweza kuonyesha thamani zipi za kipengele ziliathiri matokeo ya modeli kwa njia chanya au hasi. Kwa mfano, ikiwa modeli ilitoa utabiri usio sahihi, kipengele hiki hukuwezesha kuchunguza kwa undani na kubaini ni vipengele au thamani zipi za vipengele zilizoongoza utabiri huo. Kiwango hiki cha undani hakisaidii tu katika kutatua hitilafu, bali pia huleta uwazi na uwajibikaji wakati wa ukaguzi. Hatimaye, kipengele hiki kinaweza kukusaidia kutambua matatizo ya haki. Kwa mfano, ikiwa kipengele nyeti kama vile kabila au jinsia kina ushawishi mkubwa katika kuongoza utabiri wa modeli, hilo linaweza kuashiria upendeleo wa rangi au jinsia katika modeli.

![Umuhimu wa vipengele](../../../../translated_images/sw/9-features-influence.3ead3d3f68a84029.webp)

Tumia ufafanuzi unapohitaji:

* Kubaini jinsi utabiri wa mfumo wako wa AI unavyoweza kuaminika kwa kuelewa ni vipengele vipi vilivyo muhimu zaidi katika utabiri huo.
* Kukabiliana na utatuzi wa hitilafu za modeli yako kwa kuielewa kwanza na kubaini iwapo modeli inatumia vipengele vinavyofaa au uhusiano wa uongo tu.
* Kufichua vyanzo vinavyoweza kusababisha ukosefu wa haki kwa kuelewa iwapo modeli inategemeza utabiri wake kwenye vipengele nyeti au vipengele vinavyohusiana sana navyo.
* Kujenga imani ya watumiaji katika maamuzi ya modeli yako kwa kutengeneza maelezo ya eneo husika yanayoonyesha matokeo yake.
* Kukamilisha ukaguzi wa kanuni wa mfumo wa AI ili kuthibitisha modeli na kufuatilia athari za maamuzi ya modeli kwa binadamu.

## Hitimisho

Vipengele vyote vya dashibodi ya RAI ni zana za vitendo zinazokusaidia kuunda modeli za ujifunzaji wa mashine ambazo hazina madhara mengi na zinaaminika zaidi na jamii. Husaidia kuboresha uzuiaji wa vitisho kwa haki za binadamu; ubaguzi au kutengwa kwa baadhi ya makundi kwenye fursa za maisha; na hatari ya madhara ya kimwili au kisaikolojia. Pia husaidia kujenga imani katika maamuzi ya modeli yako kwa kutengeneza maelezo ya eneo husika yanayoonyesha matokeo yake. Baadhi ya madhara yanayoweza kutokea yanaweza kuainishwa kama:

- **Ugawaji**, ikiwa, kwa mfano, jinsia au kabila moja linapendelewa kuliko jingine.
- **Ubora wa huduma**. Ukifundisha data kwa hali moja mahususi ilhali hali halisi ni changamano zaidi, huduma hiyo itafanya kazi vibaya.
- **Ubaguzi wa kimtazamo**. Kuhusisha kundi fulani na sifa zilizopangiwa mapema.
- **Kudhalilisha**. Kukosoa na kuweka lebo kwa kitu au mtu isivyo haki.
- **Uwakilishi kupita kiasi au pungufu**. Wazo ni kwamba kundi fulani halionekani katika taaluma fulani, na huduma au kazi yoyote inayoendelea kuendeleza hali hiyo inachangia madhara.

### Dashibodi ya Azure RAI
 
[Dashibodi ya Azure RAI](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) imejengwa kwa kutumia zana huria zilizotengenezwa na taasisi na mashirika mashuhuri ya kitaaluma, yakiwemo Microsoft. Zana hizi ni muhimu kwa wanasayansi wa data na watengenezaji wa AI ili kuelewa vyema tabia ya modeli, kugundua na kupunguza matatizo yasiyotakikana yanayotokana na modeli za AI.

- Jifunze jinsi ya kutumia vipengele mbalimbali kwa kuangalia [hati za](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Angalia baadhi ya [daftari za mfano za dashibodi ya RAI](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) kwa ajili ya kutatua hitilafu katika hali mbalimbali za AI inayowajibika kwenye Azure Machine Learning. 
  
---
## 🚀 Changamoto 
 
Ili kuzuia upendeleo wa takwimu au data kujitokeza tangu mwanzo, tunapaswa: 

- kuhakikisha watu wanaofanya kazi kwenye mifumo wana asili na mitazamo mbalimbali 
- kuwekeza katika seti za data zinazoakisi utofauti wa jamii yetu 
- kubuni mbinu bora zaidi za kugundua na kurekebisha upendeleo unapotokea 

Fikiria hali halisi ambapo ukosefu wa haki unaonekana katika ujenzi na utumiaji wa modeli. Ni mambo gani mengine tunayopaswa kuzingatia? 

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/)
## Marudio na Kujisomea 
 
Katika somo hili, umejifunza baadhi ya zana za vitendo za kujumuisha AI inayowajibika katika ujifunzaji wa mashine.  

Tazama warsha hii ili kuchunguza mada hizi kwa undani zaidi: 

- Dashibodi ya AI inayowajibika: Kituo kimoja cha kuwezesha matumizi ya RAI kwa vitendo, na Besmira Nushi na Mehrnoosh Sameki

[![Dashibodi ya AI inayowajibika: Kituo kimoja cha kuwezesha matumizi ya RAI kwa vitendo](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Bofya picha iliyo hapo juu ili kutazama video: Dashibodi ya AI inayowajibika: Kituo kimoja cha kuwezesha matumizi ya RAI kwa vitendo, na Besmira Nushi na Mehrnoosh Sameki
 
Rejelea nyenzo zifuatazo ili kujifunza zaidi kuhusu AI inayowajibika na jinsi ya kujenga modeli zinazoaminika zaidi: 

- Zana za dashibodi ya RAI ya Microsoft za kutatua hitilafu katika modeli za ML: [Nyenzo kuhusu zana za AI inayowajibika](https://aka.ms/rai-dashboard)

- Chunguza zana za AI inayowajibika: [Github](https://github.com/microsoft/responsible-ai-toolbox)

- Kituo cha nyenzo za RAI cha Microsoft: [Nyenzo za AI inayowajibika – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Kikundi cha utafiti cha FATE cha Microsoft: [FATE: Haki, Uwajibikaji, Uwazi na Maadili katika AI - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Kazi ya nyumbani

[Chunguza dashibodi ya RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->