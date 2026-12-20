# Pagsasalin at pagsusuri ng damdamin gamit ang ML

Sa mga nakaraang aralin, natutuhan mo kung paano bumuo ng isang payak na bot gamit ang `TextBlob`, isang library na gumagamit ng ML sa likod ng mga eksena para magsagawa ng mga pangunahing gawain sa NLP gaya ng pagkuha ng mga pariralang pangngalan. Isa pang mahalagang hamon sa computational linguistics ang tumpak na _pagsasalin_ ng pangungusap mula sa isang sinasalita o pasulat na wika tungo sa iba.

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Napakahirap na problema ang pagsasalin, na lalo pang pinahihirap ng katotohanang may libo-libong wika at maaaring magkaiba nang husto ang mga tuntunin sa balarila ng bawat isa. Isang paraan ay gawing estrukturang hindi nakadepende sa wika ang pormal na mga tuntunin ng balarila ng isang wika, gaya ng Ingles, at pagkatapos ay isalin ito sa pamamagitan ng pag-convert pabalik sa ibang wika. Ibig sabihin, susundin mo ang mga hakbang na ito:

1. **Pagkilala**. Kilalanin o lagyan ng tag ang mga salita sa pinagmulang wika bilang mga pangngalan, pandiwa, at iba pa.
2. **Pagbuo ng salin**. Gumawa ng tuwirang salin ng bawat salita ayon sa anyo ng target na wika.

### Halimbawang pangungusap, mula Ingles tungong Irish

Sa wikang 'Ingles', ang pangungusap na _Masaya ang pakiramdam ko_ ay may tatlong salita sa ganitong pagkakasunod-sunod:

- **simuno** (ako)
- **pandiwa** (pakiramdam)
- **pang-uri** (masaya)

Gayunman, sa wikang 'Irish', ibang-iba ang estruktura ng balarila ng kaparehong pangungusap—ang mga damdaming gaya ng "*masaya*" o "*malungkot*" ay ipinahahayag bilang nasa *iyo* .

Ang pariralang Ingles na `I feel happy` sa Irish ay magiging `Tá athas orm`. Ang *literal na* salin ay magiging `Happy is upon me`.

Sasabihin ng isang nagsasalita ng Irish na nagsasalin sa Ingles na `I feel happy`, hindi `Happy is upon me`, dahil nauunawaan niya ang kahulugan ng pangungusap kahit magkaiba ang mga salita at estruktura nito.

Ganito ang pormal na pagkakasunod-sunod ng pangungusap sa Irish:

- **pandiwa** (Tá o is)
- **pang-uri** (athas, o masaya)
- **simuno** (orm, o nasa akin)

## Pagsasalin

Maaaring salita lamang ang isalin ng isang payak na programa sa pagsasalin at hindi pansinin ang estruktura ng pangungusap.

✅ Kung natuto ka ng pangalawa (o pangatlo o higit pang) wika noong nasa hustong gulang ka na, maaaring nagsimula ka sa pag-iisip sa sarili mong wika at pagsasalin sa isip ng konsepto nang paisa-isang salita tungo sa ikalawang wika, bago bigkasin ang salin mo. Ganyan din ang ginagawa ng mga payak na programa sa pagsasalin ng computer. Mahalagang malampasan ang yugtong ito upang maging matatas!

Ang payak na pagsasalin ay nagdudulot ng maling (at kung minsan ay nakatatawang) salin: `I feel happy` literal na isinasalin bilang `Mise bhraitheann athas` sa Irish. Ibig sabihin nito ay (literal na) `me feel happy` at hindi ito wastong pangungusap sa Irish. Bagaman sinasalita ang Ingles at Irish sa dalawang islang magkalapit, magkaibang-magkaiba ang mga wikang ito at magkaiba ang estruktura ng balarila ng mga ito.

> Maaari kang manood ng ilang video tungkol sa mga tradisyong pangwika ng Irish, gaya ng [video na ito](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Mga pamamaraan ng machine learning

Sa ngayon, natutuhan mo ang paraang gumagamit ng mga pormal na tuntunin sa pagpoproseso ng natural na wika. Isa pang paraan ang huwag pansinin ang kahulugan ng mga salita at _sa halip, gumamit ng machine learning upang makakita ng mga padron_. Maaari itong gumana sa pagsasalin kung marami kang tekstong (isang *korpus*) o mga teksto (*mga korpus*) sa parehong pinagmulan at target na wika.

Halimbawa, isaalang-alang ang *Pride and Prejudice*, isang kilalang nobelang Ingles na isinulat ni Jane Austen noong 1813. Kung titingnan mo ang aklat sa Ingles at ang salin nito ng tao sa *Pranses*, makakakita ka ng mga parirala sa isa na _isinasalin ayon sa idyoma_ sa isa pa. Gagawin mo ito sa ilang sandali.

Halimbawa, kapag ang isang pariralang Ingles gaya ng `I have no money` ay isinalin nang literal sa Pranses, maaari itong maging `Je n'ai pas de monnaie`. Nakalilito ang "Monnaie", isang maling katumbas sa Pranses, dahil hindi magkapareho ang kahulugan ng 'money' at 'monnaie'. Mas angkop na salin na maaaring piliin ng isang tao ang `Je n'ai pas d'argent`, dahil mas naipahihiwatig nito ang kahulugang wala kang pera (sa halip na 'baryang sukli', na siyang kahulugan ng 'monnaie').

![monnaie](../../../../translated_images/tl/monnaie.606c5fa8369d5c3b.webp)

> Larawan ni [Jen Looper](https://twitter.com/jenlooper)

Kung may sapat na salin ng tao ang isang ML model na magagamit sa pagbuo ng modelo, mapagbubuti nito ang katumpakan ng mga salin sa pamamagitan ng pagtukoy sa mga karaniwang padron sa mga tekstong dati nang isinalin ng mga bihasang tagapagsalita ng parehong wika.

### Opsyonal na ehersisyo — pagsasalin ng makina

`TextBlob.translate()` ay inalis sa TextBlob 0.18.0. Ginagamit ng mga lokal na ehersisyo sa pagsusuri ng damdamin sa ibaba ang `TextBlob` at hindi nangangailangan ng serbisyo sa pagsasalin. Kung gusto mong magsaliksik tungkol sa pagsasalin ng makina, maaari mong piliing gamitin ang `GoogleTranslator` mula sa library na `deep-translator` .

Opsyonal ang pagsasalin nang live. Kung may internet access ka at magagamit ang Google Translate, i-install ang mga library sa aktibong Python environment mo:

```bash
python -m pip install deep-translator textblob
```

Subukan ang sikat na unang linya ng **Pride and Prejudice**. Kapag pinatakbo ang halimbawang ito, ipapadala ang pangungusap sa panlabas na serbisyo sa pagsasalin ng Google. Kaya gamitin lamang ang nailathalang tekstong ito ni Jane Austen, at huwag gumamit ng personal, pribado o sensitibong teksto:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Maaaring makagawa ang Google Translate ng saling gaya ng: "C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!". Halimbawang paglalarawan lamang ito, hindi resulta ng kasalukuyan mong pagpapatakbo; maaaring magbago ang eksaktong resulta habang ina-update ang serbisyo.

Ihambing ito sa saling Pranses ng aklat noong 1932 nina V. Leconte at Ch. Pressoir:

"C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles."

May mga detalyeng wala sa orihinal na pangungusap ang bersiyon noong 1932. Gamitin ang mga halimbawang ito upang pag-isipan kung paano naaapektuhan ng mga pagpili sa pagsasalin ang kahulugan at konteksto; hindi laging mas mahusay ang salin ng makina kaysa sa salin ng tao, o kabaliktaran.

> Ano ang nangyayari rito? Sa likod ng mga eksena, `GoogleTranslator` ginagamit ang Google Translate, isang sopistikadong AI na kayang magsuri ng milyun-milyong parirala upang hulaan ang pinakamainam na mga string para sa gawaing kasalukuyang ginagawa. Nangangailangan ang halimbawang ito ng koneksyon sa internet, pero hindi ng API key. Ipinapadala nito ang teksto sa panlabas na serbisyo, kaya huwag gumamit ng sensitibo o pribadong teksto. Maaaring makaapekto sa ehersisyo ang availability ng serbisyo at mga limitasyon sa dalas ng paggamit.

Kung hindi mo ma-access ang Google Translate, o hindi ito magagamit o nalilimitahan ang paggamit dito, laktawan ang live na halimbawa at gamitin ang dalawang halimbawang nasa itaas. Hindi mo kailangang marunong ng Pranses o mag-install ng library: sinasabi ng pangungusap sa Ingles na inaasahang gugustuhin ng isang mayamang lalaking walang asawa ang isang asawa. Inilalarawan pa sa sipi noong 1932 kung paanong itinuturing ng mga kapitbahay na maaaring mapangasawa ng kanilang mga anak na babae ang lalaki. Makakatulong ang kontekstong ito sa pagtalakay sa kahulugan, pero hindi sapat ang haba lamang upang patunayan ang katumpakan o tono. Pagkatapos, pag-isipan ang mga sumusunod:

- Aling mga ideya mula sa pangungusap sa Ingles ang makikita sa bawat halimbawa? Anong karagdagang ideya ang nasa sipi noong 1932?
- Paano naaapektuhan ng idinagdag na kontekstong iyon ang kahulugan at katumpakan? Ano ang mapapansin mo sa haba at pagkakabuo ng mga parirala? Aling mga paghatol tungkol sa eksaktong kahulugan o tono ang mangangailangan ng kaalaman sa Pranses?
- Ano ang mapapansin mo sa haba at pagkakabuo ng mga parirala? Aling mga paghatol tungkol sa eksaktong kahulugan o tono ang mangangailangan ng kaalaman sa Pranses?
- Awtomatiko bang nagiging mas mahusay ang isang salin kapag dinagdagan ng mga detalye? Bakit oo o bakit hindi?

✅ Kung magagamit ang live na pagsasalin, sumubok pa ng ilang pangungusap. Ihambing ang mga resulta sa mga ibinigay na halimbawa at talakayin kung kailan maaaring maging kapaki-pakinabang ang iba't ibang pagpili sa pagsasalin.

## Pagsusuri ng damdamin

Isa pang larangan kung saan mahusay gumana ang machine learning ay ang pagsusuri ng damdamin. Sa paraang hindi gumagamit ng ML, matutukoy ang mga salitang at pariralang 'positibo' at 'negatibo'. Pagkatapos, kapag may bagong teksto, kukuwentahin ang kabuuang halaga ng mga positibo, negatibo at neutral na salita upang matukoy ang pangkalahatang damdamin. 

Madaling malinlang ang paraang ito, gaya ng maaaring nakita mo sa gawaing Marvin—ang pangungusap `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` ay isang mapanuyang pangungusap na nagpapahayag ng negatibong damdamin, pero tinutukoy ng simpleng algorithm na positibo ang 'great', 'wonderful' at 'glad', at negatibo naman ang 'waste', 'lost' at 'dark'. Naiimpluwensiyahan ng magkakasalungat na salitang ito ang pangkalahatang damdamin.

✅ Huminto sandali at pag-isipan kung paano tayo nagpapahayag ng panunuya bilang mga taong nagsasalita. Malaki ang papel ng pagbabago ng tono. Subukang bigkasin sa iba't ibang paraan ang pariralang "Well, that film was awesome" upang matuklasan kung paano naipahihiwatig ng boses mo ang kahulugan.

### Mga pamamaraan ng ML

Sa pamamaraan ng ML, manu-manong mangangalap ng mga tekstong negatibo at positibo—mga tweet, review ng pelikula o anumang tekstong binigyan ng marka ng tao *at* nakasulat na opinyon. Pagkatapos, maaaring gamitin ang mga teknik ng NLP sa mga opinyon at marka upang lumitaw ang mga padron (hal., mas madalas lumitaw ang pariralang 'karapat-dapat sa Oscar' sa mga positibong review ng pelikula kaysa sa mga negatibo, o mas madalas gamitin ang 'gourmet' kaysa sa 'nakakadiri' sa mga positibong review ng restawran).

> ⚖️ **Halimbawa**: Kung nagtatrabaho ka sa tanggapan ng isang politiko at may bagong batas na tinatalakay, maaaring magpadala ang mga nasasakupan ng mga email na sumusuporta o tumututol sa partikular na bagong batas. Ipagpalagay nating inatasan kang basahin ang mga email at pagbukud-bukurin ang mga ito sa dalawang pangkat, *pabor* at *tutol*. Kung napakaraming email, maaaring mahirapan kang basahin ang lahat ng ito. Hindi ba't maganda kung kayang basahin ng bot ang lahat para sa iyo, unawain ang mga ito at sabihin kung saang pangkat nabibilang ang bawat email? 
> 
> Isang paraan upang magawa ito ay ang paggamit ng Machine Learning. Sasanayin mo ang modelo gamit ang bahagi ng mga email na *tumututol* at bahagi ng mga email na *pumapabor* . Karaniwang iuugnay ng modelo ang mga parirala at salita sa panig ng tumututol at sa panig ng pumapabor, *ngunit hindi nito mauunawaan ang nilalaman*, malalaman lamang nito na mas malamang lumitaw ang ilang salita at padron sa isang email na *tumututol* o *pumapabor* . Maaari mo itong subukan sa ilang email na hindi mo ginamit sa pagsasanay ng modelo at tingnan kung kapareho ng naging pasya mo ang konklusyon nito. Pagkatapos, kapag nasiyahan ka na sa katumpakan ng modelo, mapoproseso mo ang mga susunod na email nang hindi na kailangang basahin ang bawat isa.

✅ Kahawig ba ng mga prosesong ginamit mo sa mga nakaraang aralin ang prosesong ito?

## Ehersisyo — mga pangungusap na nagpapahayag ng damdamin

Sinusukat ang damdamin gamit ang *polarity* na mula -1 hanggang 1; nangangahulugan ang -1 na pinakanegatibo ang damdamin, at nangangahulugan ang 1 na pinakapositibo ito. Sinusukat din ang damdamin gamit ang markang 0–1 para sa obhetibidad (0) at subhetibidad (1).

Balikan ang nobela ni Jane Austen na *Pride and Prejudice*. Makukuha ang teksto rito sa [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Nagpapakita ang halimbawang nasa ibaba ng maikling programang sumusuri sa damdamin sa una at huling mga pangungusap ng aklat, at nagpapakita ng polarity at subhetibidad ng damdamin nito/at marka ng obhetibidad.

Tumatakbo nang lokal ang ehersisyong ito gamit ang TextBlob, na kasama sa [mga kinakailangan ng kurso](../../../../requirements.txt). Kung ehersisyong ito lang ang gagawin mo, i-install ito gamit ang `python -m pip install textblob` sa aktibong environment mo. Hindi mo kailangang i-download ang aklat o `deep-translator` tasahin ang damdamin ng dalawang pangungusap na ito.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Basahin ang `polarity` at `subjectivity` mga halagang naka-print sa tabi ng bawat pangungusap. Aling pangungusap ang minarkahan ng TextBlob bilang mas positibo? Ihambing ang pinili nito sa pagbasa mo sa mga salitang *swerte* at *pinakamainit na pasasalamat*.

## Hamon — suriin ang polarity ng damdamin

Gawain mong tukuyin, gamit ang polarity ng damdamin, kung ang *Pride and Prejudice* ay may mas maraming lubos na positibong pangungusap kaysa sa lubos na negatibong pangungusap. Para sa gawaing ito, maaari mong ipagpalagay na lubos na positibo o negatibo ang markang polarity na 1 o -1, ayon sa pagkakasunod.

**Mga hakbang:**

1. Piliin ang **Plain Text UTF-8** sa pahina ng aklat sa [Project Gutenberg](https://www.gutenberg.org/ebooks/1342). I-save ito bilang `pride.txt` sa tabi ng notebook na patatakbuhin mo. Alisin ang metadata sa simula at dulo, at iwan lamang ang teksto ng aklat. Para sa ehersisyong ito na gumagamit ng buong aklat, kailangan din ng TextBlob ang English sentence tokenizer ng NLTK: patakbuhin ang `python -m nltk.downloader punkt_tab` nang isang beses sa aktibong environment mo.
2. Buksan ang file sa Python at kunin ang nilalaman nito bilang string
3. Gumawa ng TextBlob gamit ang string ng aklat
4. Suriin sa isang loop ang bawat pangungusap sa aklat
   1. Kung 1 o -1 ang polarity, itago ang pangungusap sa array o listahan ng mga positibo o negatibong mensahe
5. Sa dulo, ilimbag ang lahat ng positibo at negatibong pangungusap (nang magkakahiwalay) pati ang bilang ng bawat isa.

Narito ang isang halimbawang [solusyon](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Pagsusuri ng kaalaman

1. Nakabatay ang damdamin sa mga salitang ginamit sa pangungusap, pero *nauunawaan* ba ng code ang mga salita?
2. Sa palagay mo ba ay tumpak ang polarity ng damdamin, o sa madaling salita, *sumasang-ayon* ka ba sa mga markang ito?
   1. Partikular na, sumasang-ayon o hindi ka ba sa itinuturing na lubos na **positibong** polarity ng mga sumusunod na pangungusap?
      * “Napakahusay na ama ang mayroon kayo, mga dalaga!” sabi niya nang maisara ang pinto.
      * “Tapos ka na palagay ko sa pagsusuri kay G. Darcy,” sabi ni Miss Bingley; “at ano naman ang naging resulta, kung maaari kong itanong?” “Lubos akong nakumbinsi nito na walang kapintasan si G. Darcy.
      * Kaygandang mangyari ng ganitong mga bagay!
      * Lubha kong kinamumuhian ang ganitong uri ng bagay.
      * Mahusay na tagapangasiwa si Charlotte, sa palagay ko.
      * “Talagang kahali-halina ito!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Ang susunod na 3 pangungusap ay namarkahan bilang may ganap na positibong damdamin, ngunit sa masusing pagbasa, hindi naman positibo ang mga ito. Bakit inakala ng pagsusuri ng damdamin na positibo ang mga pangungusap na ito?
      * Napakasaya ko kapag natapos na ang pamamalagi niya sa Netherfield!” “Sana ay may masabi ako upang maaliw ka,” sagot ni Elizabeth; “ngunit wala talaga iyon sa aking kapangyarihan.
      * Kung makita lamang kitang kasing saya!
      * Napakalaki ng aming dalamhati, mahal kong Lizzy.
   3. Sumasang-ayon ka ba o hindi sa ganap na **negatibong** polarity ng mga sumusunod na pangungusap?
      - Nandidiri ang lahat sa kaniyang kayabangan.
      - “Gusto kong malaman kung paano siya kumikilos kapag may mga estranghero.” “Malalaman mo rin—ngunit paghandaan mo ang isang bagay na talagang kakila-kilabot.”
      - Kakila-kilabot para kay Elizabeth ang paghinto.
      - Kakila-kilabot iyon!

✅ Mauunawaan ng sinumang tagahanga ni Jane Austen na madalas niyang gamitin ang kaniyang mga aklat upang punahin ang mas katawa-tawang aspekto ng lipunang Ingles noong panahon ng Regency. Si Elizabeth Bennett, ang pangunahing tauhan sa *Pride and Prejudice*, ay masugid na tagamasid ng lipunan (tulad ng may-akda) at madalas na hitik sa mga pahiwatig ang kaniyang pananalita. Maging si Mr. Darcy (ang iniibig sa kuwento) ay nakapansin sa mapaglaro at mapang-asar na paggamit ni Elizabeth ng pananalita: “Matagal na kitang nakikilala upang malaman na labis kang nasisiyahang magpahayag paminsan-minsan ng mga opinyong hindi mo naman talaga pinaniniwalaan.”

---

## 🚀Hamon

Mapagbubuti mo pa ba si Marvin sa pamamagitan ng pagkuha ng iba pang katangian mula sa input ng user?

## [Pagsusulit pagkatapos ng lektura](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Pagbabalik-aral at Sariling Pag-aaral

Maraming paraan upang tantiyahin ang damdamin mula sa teksto. Isipin ang mga aplikasyon sa negosyo na maaaring gumamit ng paraang ito at kung paano maaaring magkamali ang mga ito. Balikan ang mga *Pride and Prejudice* halimbawa sa itaas: anong konteksto o pahiwatig ang hindi napapansin ng iskor na nakabatay sa mga salita?

## Takdang-aralin 

[Kalayaang patula](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->