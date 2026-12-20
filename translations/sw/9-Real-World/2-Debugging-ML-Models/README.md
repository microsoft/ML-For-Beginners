# Maelezo ya ziada: Utatuzi wa hitilafu za modeli katika ujifunzaji wa mashine kwa kutumia vipengele vya dashibodi ya AI inayowajibika
 

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/)
 
## Utangulizi

Ujifunzaji wa mashine unaathiri maisha yetu ya kila siku. AI inazidi kutumika katika baadhi ya mifumo muhimu zaidi inayotuathiri sisi kama watu binafsi na jamii yetu, kuanzia huduma za afya, fedha, elimu hadi ajira. Kwa mfano, mifumo na modeli hutumika katika kazi za kila siku za kufanya maamuzi, kama vile utambuzi wa magonjwa au ugunduzi wa ulaghai. Kwa sababu hiyo, maendeleo ya AI pamoja na kuenea kwake kwa kasi yanakabiliwa na matarajio yanayobadilika ya jamii na kanuni zinazoongezeka. Tunaendelea kuona maeneo ambako mifumo ya AI haifikii matarajio; inafichua changamoto mpya; na serikali zinaanza kudhibiti suluhu za AI. Kwa hiyo, ni muhimu modeli hizi zichanganuliwe ili kutoa matokeo ya haki, yanayotegemeka, jumuishi, yenye uwazi na yanayowajibika kwa kila mtu.

Katika mtaala huu, tutaangalia zana za vitendo zinazoweza kutumiwa kutathmini kama modeli ina matatizo yanayohusu AI inayowajibika. Mbinu za kawaida za utatuzi wa hitilafu za ujifunzaji wa mashine huwa zinategemea hesabu za kiasi, kama vile usahihi wa jumla au wastani wa upotevu wa hitilafu. Fikiria kinachoweza kutokea ikiwa data unayotumia kujenga modeli hizi haina makundi fulani ya watu, kama vile yanayotegemea rangi, jinsia, mitazamo ya kisiasa au dini, au iwakilishi wa makundi hayo si wa uwiano. Vipi ikiwa matokeo ya modeli yatafasiriwa kana kwamba yanapendelea kundi fulani la watu? Hili linaweza kusababisha uwakilishi mkubwa au mdogo kupita kiasi wa makundi haya ya vipengele nyeti, na hivyo kuleta matatizo ya haki, ujumuishi au utegemezi katika modeli. Jambo jingine ni kwamba modeli za ujifunzaji wa mashine huchukuliwa kuwa masanduku meusi, jambo linalofanya iwe vigumu kuelewa na kueleza kinachosababisha utabiri wa modeli. Haya yote ni changamoto zinazowakabili wanasayansi wa data na wasanidi wa AI wanapokosa zana zinazofaa za kutatua hitilafu na kutathmini haki au uaminifu wa modeli.

Katika somo hili, utajifunza kuhusu utatuzi wa hitilafu za modeli zako kwa kutumia:

-	**Uchanganuzi wa Hitilafu**: kutambua maeneo katika mgawanyo wa data yako ambako modeli ina viwango vya juu vya hitilafu.
-	**Muhtasari wa Modeli**: kufanya uchanganuzi linganishi katika makundi mbalimbali ya data ili kugundua tofauti katika vipimo vya utendaji wa modeli yako.
-	**Uchanganuzi wa Data**: kuchunguza maeneo ambako uwakilishi wa data yako unaweza kuwa mkubwa au mdogo kupita kiasi na kuifanya modeli yako kupendelea kundi moja la watu kuliko jingine.
-	**Umuhimu wa Vipengele**: kuelewa ni vipengele vipi vinavyoathiri utabiri wa modeli yako kwa ujumla au katika hali mahususi.

## Sharti la Awali

Kama sharti la awali, tafadhali pitia somo la [Zana za AI inayowajibika kwa wasanidi](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![Picha ya GIF kuhusu Zana za AI inayowajibika](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Uchanganuzi wa Hitilafu

Vipimo vya kawaida vya utendaji wa modeli vinavyotumika kupima usahihi mara nyingi ni hesabu zinazotegemea utabiri sahihi dhidi ya usio sahihi. Kwa mfano, kubaini kwamba modeli ina usahihi wa 89% na upotevu wa hitilafu wa 0.001 kunaweza kuchukuliwa kuwa utendaji mzuri. Hitilafu mara nyingi hazisambazwi kwa usawa katika mkusanyiko msingi wa data yako. Unaweza kupata alama ya usahihi wa modeli ya 89%, lakini ukagundua kuwa kuna maeneo tofauti ya data yako ambako modeli inashindwa 42% ya wakati. Matokeo ya mifumo hii ya kushindwa katika makundi fulani ya data yanaweza kusababisha matatizo ya haki au utegemezi. Ni muhimu kuelewa maeneo ambako modeli inafanya vizuri au vibaya. Maeneo ya data yenye idadi kubwa ya makosa katika modeli yako yanaweza kuwa yanawakilisha kundi muhimu la watu.  

![Changanua na utatue hitilafu za modeli](../../../../translated_images/sw/ea-error-distribution.117452e1177c1dd8.webp)

Kipengele cha Uchanganuzi wa Hitilafu kwenye dashibodi ya RAI kinaonyesha kwa taswira ya mti jinsi kushindwa kwa modeli kunavyosambazwa katika makundi mbalimbali ya data. Hii husaidia kutambua vipengele au maeneo yenye kiwango kikubwa cha hitilafu katika mkusanyiko wako wa data. Kwa kuona hitilafu nyingi za modeli zinatoka wapi, unaweza kuanza kuchunguza chanzo kikuu. Unaweza pia kuunda makundi ya data ya kuyachanganua. Makundi haya ya data husaidia katika utatuzi wa hitilafu ili kubaini kwa nini utendaji wa modeli ni mzuri katika kundi moja lakini una makosa katika jingine.   

![Uchanganuzi wa Hitilafu](../../../../translated_images/sw/ea-error-cohort.6886209ea5d438c4.webp)

Viashiria vya kuona kwenye ramani ya mti husaidia kupata maeneo yenye matatizo kwa haraka zaidi. Kwa mfano, kadiri rangi nyekundu ya kifundo cha mti inavyokuwa nyeusi zaidi, ndivyo kiwango cha hitilafu kinavyokuwa kikubwa.  

Ramani ya joto ni kipengele kingine cha taswira ambacho watumiaji wanaweza kutumia kuchunguza kiwango cha hitilafu kwa kutumia kipengele kimoja au viwili, ili kupata chanzo cha hitilafu za modeli katika mkusanyiko mzima wa data au katika makundi yake.

![Ramani ya Joto ya Uchanganuzi wa Hitilafu](../../../../translated_images/sw/ea-heatmap.8d27185e28cee383.webp)

Tumia uchanganuzi wa hitilafu unapohitaji:

* Kuelewa kwa kina jinsi hitilafu za modeli zinavyosambazwa katika mkusanyiko wa data na katika vipimo kadhaa vya ingizo na vipengele.
* Kugawanya vipimo vya jumla vya utendaji ili kugundua kiotomatiki makundi yenye hitilafu na kukusaidia kuchukua hatua za kupunguza matatizo kwa kulenga maeneo husika.

## Muhtasari wa Modeli

Kutathmini utendaji wa modeli ya ujifunzaji wa mashine kunahitaji kuelewa tabia yake kwa ujumla. Hili linaweza kufanywa kwa kupitia zaidi ya kipimo kimoja, kama vile kiwango cha hitilafu, usahihi, urejeshaji, usahihi bainifu au MAE (Wastani wa Hitilafu Kabisa) ili kupata tofauti kati ya vipimo vya utendaji. Kipimo kimoja cha utendaji kinaweza kuonekana kizuri, lakini makosa yakabainika katika kipimo kingine. Zaidi ya hayo, kulinganisha vipimo ili kubaini tofauti katika mkusanyiko mzima wa data au makundi husaidia kufichua maeneo ambako modeli inafanya vizuri au vibaya. Hili ni muhimu hasa katika kuona utendaji wa modeli kwa vipengele nyeti dhidi ya visivyo nyeti (k.m., rangi, jinsia au umri wa mgonjwa) ili kufichua uwezekano wa modeli kutokuwa ya haki. Kwa mfano, kugundua kuwa modeli ina makosa mengi zaidi katika kundi lenye vipengele nyeti kunaweza kufichua uwezekano wa modeli kutokuwa ya haki.

Kipengele cha Muhtasari wa Modeli kwenye dashibodi ya RAI husaidia kuchanganua vipimo vya utendaji wa uwakilishi wa data katika kundi, na pia huwapa watumiaji uwezo wa kulinganisha tabia ya modeli katika makundi mbalimbali.

![Makundi ya mkusanyiko wa data - muhtasari wa modeli katika dashibodi ya RAI](../../../../translated_images/sw/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Kipengele cha uchanganuzi unaotegemea vipengele huruhusu watumiaji kupunguza wigo hadi vikundi vidogo vya data ndani ya kipengele fulani ili kutambua hitilafu kwa undani. Kwa mfano, dashibodi ina uwezo wa ndani wa kutengeneza kiotomatiki makundi kwa kipengele kilichochaguliwa na mtumiaji (k.m., *"time_in_hospital < 3"* au *"time_in_hospital >= 7"*). Hii humwezesha mtumiaji kutenga kipengele fulani kutoka kwenye kundi kubwa la data ili kuona kama ndicho kinachosababisha matokeo yenye hitilafu ya modeli.

![Makundi ya vipengele - muhtasari wa modeli katika dashibodi ya RAI](../../../../translated_images/sw/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Kipengele cha Muhtasari wa Modeli kinaauni aina mbili za vipimo vya tofauti:

**Tofauti katika utendaji wa modeli**: Seti hizi za vipimo hukokotoa tofauti (tofauti) katika thamani za kipimo cha utendaji kilichochaguliwa katika vikundi vidogo vya data. Hapa kuna mifano michache:

* Tofauti katika kiwango cha usahihi
* Tofauti katika kiwango cha hitilafu
* Tofauti katika usahihi bainifu
* Tofauti katika urejeshaji
* Tofauti katika wastani wa hitilafu kamili (MAE)

**Tofauti katika kiwango cha uteuzi**: Kipimo hiki huonyesha tofauti ya kiwango cha uteuzi (utabiri unaopendelewa) katika vikundi vidogo. Mfano mmoja ni tofauti ya viwango vya kuidhinisha mikopo. Kiwango cha uteuzi humaanisha sehemu ya pointi za data katika kila darasa zilizoainishwa kuwa 1 (katika uainishaji wa aina mbili) au mgawanyo wa thamani za utabiri (katika urejeshaji).

## Uchanganuzi wa Data

> “Ukiitesa data vya kutosha, itakiri chochote” - Ronald Coase

Kauli hii inaonekana kali, lakini ni kweli kwamba data inaweza kubadilishwa ili kuunga mkono hitimisho lolote. Wakati mwingine, mabadiliko hayo yanaweza kutokea bila kukusudia. Sisi sote tuna upendeleo wa kibinadamu, na mara nyingi ni vigumu kutambua kwa makusudi wakati tunapoingiza upendeleo kwenye data. Kuhakikisha haki katika AI na ujifunzaji wa mashine bado ni changamoto ngumu. 

Data ni sehemu kubwa isiyoonekana katika vipimo vya kawaida vya utendaji wa modeli. Unaweza kuwa na alama za juu za usahihi, lakini hilo haliakisi kila mara upendeleo wa msingi uliopo kwenye mkusanyiko wako wa data. Kwa mfano, ikiwa mkusanyiko wa data wa wafanyakazi katika kampuni una wanawake 27% na wanaume 73% katika nyadhifa za juu za uongozi, modeli ya AI ya kutangaza kazi iliyofunzwa kwa data hiyo inaweza kulenga zaidi wanaume kwa nafasi za kazi za ngazi ya juu. Kukosekana kwa usawa huu katika data kulipotosha utabiri wa modeli na kuifanya ipendelee jinsia moja. Hili linaonyesha tatizo la haki, ambapo modeli ya AI ina upendeleo wa kijinsia.  

Kipengele cha Uchanganuzi wa Data kwenye dashibodi ya RAI husaidia kutambua maeneo yenye uwakilishi mkubwa au mdogo kupita kiasi katika mkusanyiko wa data. Huwasaidia watumiaji kubaini chanzo kikuu cha hitilafu na matatizo ya haki yanayotokana na kutokuwa na uwiano kwa data au kukosekana kwa uwakilishi wa kundi fulani la data. Hili huwapa watumiaji uwezo wa kuonyesha mkusanyiko wa data kwa kutumia matokeo yaliyotabiriwa na halisi, makundi ya hitilafu na vipengele mahususi. Wakati mwingine, kugundua kundi la data lisilowakilishwa vya kutosha kunaweza pia kufichua kuwa modeli haijifunzi vizuri, na hivyo kusababisha makosa mengi. Kuwa na modeli yenye upendeleo wa data si suala la haki tu; kunaonyesha pia kuwa modeli haina ujumuishi wala utegemezi.

![Kipengele cha Uchanganuzi wa Data kwenye Dashibodi ya RAI](../../../../translated_images/sw/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Tumia uchanganuzi wa data unapohitaji:

* Kuchunguza takwimu za mkusanyiko wako wa data kwa kuchagua vichujio tofauti ili kugawa data yako katika vipimo mbalimbali (pia huitwa makundi).
* Kuelewa mgawanyo wa mkusanyiko wako wa data katika makundi na vikundi mbalimbali vya vipengele.
* Kubaini kama matokeo yako kuhusu haki, uchanganuzi wa hitilafu na visababishi (yaliyotokana na vipengele vingine vya dashibodi) yanasababishwa na mgawanyo wa mkusanyiko wako wa data.
* Kuamua ni maeneo gani ya kukusanya data zaidi ili kupunguza hitilafu zinazotokana na matatizo ya uwakilishi, kelele za lebo, kelele za vipengele, upendeleo wa lebo na mambo yanayofanana.

## Ufasirikaji wa Modeli

Modeli za ujifunzaji wa mashine mara nyingi huwa masanduku meusi. Kuelewa ni vipengele vipi muhimu vya data vinavyoathiri utabiri wa modeli kunaweza kuwa kugumu. Ni muhimu kuwa na uwazi kuhusu sababu inayofanya modeli itoe utabiri fulani. Kwa mfano, ikiwa mfumo wa AI unatabiri kuwa mgonjwa wa kisukari yuko katika hatari ya kulazwa tena hospitalini ndani ya siku zisizozidi 30, unapaswa kuweza kutoa data inayounga mkono utabiri huo. Viashiria vya data inayounga mkono huleta uwazi na kuwasaidia matabibu au hospitali kufanya maamuzi yenye taarifa za kutosha. Zaidi ya hayo, kuweza kueleza kwa nini modeli ilitabiri jambo fulani kuhusu mgonjwa mmoja mmoja huwezesha uwajibikaji katika kufuata kanuni za afya. Unapotumia modeli za ujifunzaji wa mashine kwa njia zinazoathiri maisha ya watu, ni muhimu kuelewa na kueleza kinachoathiri tabia ya modeli. Ufafanuzi na ufasirikaji wa modeli husaidia kujibu maswali katika hali kama hizi:

* Utatuzi wa hitilafu za modeli: Kwa nini modeli yangu ilifanya kosa hili? Ninawezaje kuboresha modeli yangu?
* Ushirikiano kati ya binadamu na AI: Ninawezaje kuelewa na kuamini maamuzi ya modeli?
* Uzingatiaji wa kanuni: Je, modeli yangu inatimiza matakwa ya kisheria?

Kipengele cha Umuhimu wa Vipengele kwenye dashibodi ya RAI hukusaidia kutatua hitilafu na kupata uelewa wa kina kuhusu jinsi modeli inavyotoa utabiri. Pia ni zana muhimu kwa wataalamu wa ujifunzaji wa mashine na watoa maamuzi kueleza na kuonyesha ushahidi wa vipengele vinavyoathiri tabia ya modeli kwa ajili ya kufuata kanuni. Kisha, watumiaji wanaweza kuchunguza maelezo ya jumla na ya mahali mahususi ili kuthibitisha ni vipengele vipi vinavyoathiri utabiri wa modeli. Maelezo ya jumla huorodhesha vipengele vikuu vilivyoathiri utabiri wa jumla wa modeli. Maelezo ya mahali mahususi huonyesha vipengele vilivyosababisha utabiri wa modeli kwa hali moja moja. Uwezo wa kutathmini maelezo ya mahali mahususi pia husaidia katika kutatua hitilafu au kukagua hali fulani ili kuelewa na kufasiri vyema zaidi kwa nini modeli ilitoa utabiri sahihi au usio sahihi. 

![Kipengele cha Umuhimu wa Vipengele kwenye dashibodi ya RAI](../../../../translated_images/sw/9-feature-importance.cd3193b4bba3fd4b.webp)

* Maelezo ya jumla: Kwa mfano, ni vipengele vipi vinavyoathiri tabia ya jumla ya modeli ya kutabiri kulazwa tena hospitalini kwa wagonjwa wa kisukari?
* Maelezo ya mahali mahususi: Kwa mfano, kwa nini mgonjwa wa kisukari mwenye umri wa zaidi ya miaka 60 na historia ya kulazwa hospitalini alitabiriwa kulazwa tena hospitalini ndani ya siku 30 au kutolazwa tena?

Katika mchakato wa kutatua hitilafu kwa kuchunguza utendaji wa modeli katika makundi mbalimbali, Umuhimu wa Vipengele huonyesha kiwango cha athari ya kipengele katika makundi hayo. Husaidia kufichua hitilafu unapolinganisha kiwango cha ushawishi wa kipengele katika kusababisha utabiri wenye hitilafu wa modeli. Kipengele cha Umuhimu wa Vipengele kinaweza kuonyesha ni thamani zipi za kipengele zilizoathiri matokeo ya modeli kwa njia chanya au hasi. Kwa mfano, ikiwa modeli ilitoa utabiri usio sahihi, kipengele hiki hukuwezesha kuchunguza kwa undani na kubaini vipengele au thamani za vipengele zilizosababisha utabiri huo. Kiwango hiki cha undani husaidia si tu katika kutatua hitilafu bali pia huleta uwazi na uwajibikaji wakati wa ukaguzi. Hatimaye, kipengele hiki kinaweza kukusaidia kutambua matatizo ya haki. Kwa mfano, ikiwa kipengele nyeti kama vile kabila au jinsia kina ushawishi mkubwa katika utabiri wa modeli, huenda hii ikaashiria upendeleo wa rangi au jinsia katika modeli.

![Umuhimu wa vipengele](../../../../translated_images/sw/9-features-influence.3ead3d3f68a84029.webp)

Tumia ufasirikaji unapohitaji:

* Kubaini kiwango cha uaminifu wa utabiri wa mfumo wako wa AI kwa kuelewa vipengele vilivyo muhimu zaidi katika utabiri huo.
* Kuanza kutatua hitilafu za modeli yako kwa kuielewa kwanza na kubaini kama inatumia vipengele vinavyofaa au inategemea tu uhusiano wa kupotosha.
* Kufichua vyanzo vinavyoweza kusababisha ukosefu wa haki kwa kuelewa kama modeli inategemeza utabiri wake kwenye vipengele nyeti au vipengele vinavyohusiana kwa karibu navyo.
* Kujenga imani ya watumiaji katika maamuzi ya modeli yako kwa kutoa maelezo ya mahali mahususi yanayoonyesha matokeo yake.
* Kukamilisha ukaguzi wa udhibiti wa mfumo wa AI ili kuthibitisha modeli na kufuatilia athari za maamuzi ya modeli kwa watu.

## Hitimisho

Vipengele vyote vya dashibodi ya RAI ni zana za vitendo zinazokusaidia kujenga modeli za ujifunzaji wa mashine ambazo hazina madhara mengi na zinaaminika zaidi na jamii. Vinaboresha uzuiaji wa vitisho kwa haki za binadamu; ubaguzi au kutengwa kwa makundi fulani kwenye fursa za maisha; na hatari ya madhara ya kimwili au kisaikolojia. Pia vinasaidia kujenga imani katika maamuzi ya modeli yako kwa kutoa maelezo ya mahali mahususi yanayoonyesha matokeo yake. Baadhi ya madhara yanayoweza kutokea yanaweza kuainishwa kama:

- **Ugawaji**, kwa mfano, ikiwa jinsia au kabila moja linapendelewa kuliko jingine.
- **Ubora wa huduma**. Ukifundisha modeli kwa hali moja mahususi ilhali uhalisia una changamano zaidi, matokeo yake ni huduma yenye utendaji duni.
- **Ubaguzi wa kimtazamo**. Kuhusisha kundi fulani na sifa zilizowekwa mapema.
- **Kudhalilisha**. Kukosoa na kuweka lebo kwa kitu au mtu kwa njia isiyo ya haki.
- **Uwakilishi wa kupita kiasi au pungufu**. Wazo ni kwamba kundi fulani halionekani katika taaluma fulani, na huduma au utendaji wowote unaoendeleza hali hiyo unachangia madhara.

### Dashibodi ya Azure RAI
 
[Dashibodi ya Azure RAI](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) imejengwa kwa kutumia zana huria zilizotengenezwa na taasisi na mashirika mashuhuri ya kitaaluma, yakiwemo Microsoft, ambazo ni muhimu kwa wanasayansi wa data na watengenezaji wa AI ili kuelewa vyema tabia ya modeli, kugundua na kupunguza matatizo yasiyotakikana yanayotokana na modeli za AI.

- Jifunze jinsi ya kutumia vipengele mbalimbali kwa kuangalia [nyaraka](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Angalia baadhi ya [daftari za mfano](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) za kutatua hitilafu zinazohusiana na hali za AI inayowajibika zaidi katika Azure Machine Learning. 
  
---
## 🚀 Changamoto 
 
Ili kuzuia upendeleo wa takwimu au data usijitokeze tangu mwanzo, tunapaswa: 

- kuhakikisha watu wanaofanya kazi kwenye mifumo wana asili na mitazamo mbalimbali 
- kuwekeza katika seti za data zinazoakisi utofauti wa jamii yetu 
- kubuni mbinu bora zaidi za kugundua na kurekebisha upendeleo unapotokea 

Fikiria hali halisi ambapo ukosefu wa haki unaonekana katika uundaji na matumizi ya modeli. Ni mambo gani mengine tunayopaswa kuzingatia? 

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/)
## Mapitio na Kujisomea 
 
Katika somo hili, umejifunza baadhi ya zana za vitendo za kujumuisha AI inayowajibika katika ujifunzaji wa mashine.  

Tazama warsha hii ili kujifunza zaidi kuhusu mada hizi: 

- Dashibodi ya AI Inayowajibika: Kituo kimoja cha kutekeleza RAI kwa vitendo, na Besmira Nushi na Mehrnoosh Sameki

[![Dashibodi ya AI Inayowajibika: Kituo kimoja cha kutekeleza RAI kwa vitendo](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Bofya picha iliyo hapo juu kutazama video: Dashibodi ya AI Inayowajibika: Kituo kimoja cha kutekeleza RAI kwa vitendo, na Besmira Nushi na Mehrnoosh Sameki
 
Rejelea nyenzo zifuatazo ili ujifunze zaidi kuhusu AI inayowajibika na jinsi ya kujenga modeli zinazoaminika zaidi: 

- Zana za dashibodi ya RAI ya Microsoft za kutatua hitilafu katika modeli za ML: [Nyenzo kuhusu zana za AI inayowajibika](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Gundua kifurushi cha zana za AI inayowajibika: [Github](https://github.com/microsoft/responsible-ai-toolbox)

- Kituo cha rasilimali za RAI cha Microsoft: [Nyenzo za AI Inayowajibika – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Kikundi cha utafiti cha FATE cha Microsoft: [FATE: Haki, Uwajibikaji, Uwazi na Maadili katika AI - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Kazi ya kufanya

[Gundua dashibodi ya RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->