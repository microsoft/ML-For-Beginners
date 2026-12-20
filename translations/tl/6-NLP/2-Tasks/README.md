# Mga karaniwang gawain at teknik sa pagproseso ng natural na wika

Para sa karamihan ng *pagproseso ng natural na wika* na gawain, kailangang hati-hatiin at suriin ang tekstong ipoproseso, at itago o iugnay sa mga tuntunin at dataset ang mga resulta. Nagbibigay-daan ang mga gawaing ito sa programmer na mahinuha ang _kahulugan_ o _layunin_ o ang _dalas_ lamang ng mga termino at salita sa isang teksto.

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Tuklasin natin ang mga karaniwang teknik na ginagamit sa pagproseso ng teksto. Kapag pinagsama sa machine learning, nakatutulong ang mga teknik na ito para mahusay mong masuri ang malalaking dami ng teksto. Gayunman, bago ilapat ang ML sa mga gawaing ito, unawain muna natin ang mga problemang kinakaharap ng isang espesyalista sa NLP.

## Mga karaniwang gawain sa NLP

May iba't ibang paraan para suriin ang tekstong ginagawa mo. May mga gawaing maaari mong isagawa, at sa pamamagitan ng mga ito ay mauunawaan mo ang teksto at makabubuo ng mga konklusyon. Karaniwan mong isinasagawa ang mga gawaing ito nang sunod-sunod.

### Tokenization

Malamang na unang ginagawa ng karamihan sa mga algorithm ng NLP ang paghahati ng teksto sa mga token o salita. Bagaman simple ito pakinggan, nagiging mahirap ito dahil kailangang isaalang-alang ang bantas at ang mga pananda ng salita at pangungusap sa iba't ibang wika. Maaaring kailanganin mong gumamit ng iba't ibang paraan para matukoy ang mga hangganan.

![tokenization](../../../../translated_images/tl/tokenization.1641a160c66cd2d9.webp)
> Pag-tokenize ng isang pangungusap mula sa **Pride and Prejudice**. Infograpiko ni [Jen Looper](https://twitter.com/jenlooper)

### Mga embedding

[Mga word embedding](https://wikipedia.org/wiki/Word_embedding) ay isang paraan para gawing numerikal ang datos ng teksto mo. Isinasagawa ang mga embedding sa paraang pinagsasama-sama ang mga salitang magkahawig ang kahulugan o madalas gamitin nang magkasama.

![mga word embedding](../../../../translated_images/tl/embedding.2cf8953c4b3101d1.webp)
> “Lubos kong iginagalang ang mga nerbiyos mo; dati ko nang kaibigan ang mga ito.” — Mga word embedding para sa isang pangungusap sa **Pride and Prejudice**. Infograpiko ni [Jen Looper](https://twitter.com/jenlooper)

✅ Subukan [ang kawili-wiling tool na ito](https://projector.tensorflow.org/) para mag-eksperimento sa mga word embedding. Kapag nag-click sa isang salita, makikita ang mga kumpol ng magkakahawig na salita: nakapangkat ang 'toy' kasama ng 'disney', 'lego', 'playstation', at 'console'.

### Pag-parse at paglalagay ng mga tag ng bahagi ng pananalita

Maaaring lagyan ng tag ang bawat salitang na-tokenize bilang bahagi ng pananalita—pangngalan, pandiwa, o pang-uri. Maaaring lagyan ng POS tag ang pangungusap na `the quick red fox jumped over the lazy brown dog` bilang fox = pangngalan, jumped = pandiwa.

![pag-parse](../../../../translated_images/tl/parse.d0c5bbe1106eae8f.webp)

> Pag-parse ng isang pangungusap mula sa **Pride and Prejudice**. Infograpiko ni [Jen Looper](https://twitter.com/jenlooper)

Ang pag-parse ay pagtukoy kung aling mga salita sa isang pangungusap ang magkakaugnay—halimbawa, ang `the quick red fox jumped` ay isang pagkakasunod-sunod na pang-uri-pangngalan-pandiwa, na naiiba sa `lazy brown dog` pagkakasunod-sunod.  

### Dalas ng mga salita at parirala

Isang kapaki-pakinabang na proseso kapag sinusuri ang malaking kalipunan ng teksto ang paggawa ng diksyunaryo ng bawat salitang o pariralang interesado kang subaybayan, kasama ang dalas ng paglitaw nito. Ang pariralang `the quick red fox jumped over the lazy brown dog` ay may dalas na 2 para sa the.

Tingnan natin ang halimbawang teksto kung saan bibilangin natin ang dalas ng mga salita. Taglay ng tula ni Rudyard Kipling na The Winners ang sumusunod na taludtod:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Dahil maaaring hindi isaalang-alang o isaalang-alang ng dalas ng parirala ang malaking titik ayon sa pangangailangan, ang pariralang `a friend` ay may dalas na 2 at ang `the` ay may dalas na 6, at ang `travels` ay 2.

### Mga N-gram

Maaaring hatiin ang isang teksto sa mga pagkakasunod-sunod ng mga salitang may takdang haba: isang salita (unigram), dalawang salita (bigram), tatlong salita (trigram) o anumang bilang ng salita (n-gram).

Halimbawa, ang `the quick red fox jumped over the lazy brown dog` na may markang n-gram na 2 ay nagbibigay ng mga sumusunod na n-gram:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Mas madaling mailarawan ito bilang kahong dumudulas sa ibabaw ng pangungusap. Narito ang halimbawa para sa mga n-gram na may 3 salita; naka-bold ang n-gram sa bawat pangungusap:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![gumagalaw na window ng mga n-gram](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Halaga ng n-gram na 3: Infograpiko ni [Jen Looper](https://twitter.com/jenlooper)

### Pagkuha ng pariralang pangngalan

Sa karamihan ng mga pangungusap, may pangngalang nagsisilbing simuno o layon ng pangungusap. Sa Ingles, madalas itong makilala dahil nauunahan ito ng 'a', 'an', o 'the'. Karaniwang gawain sa NLP ang pagtukoy sa simuno o layon ng pangungusap sa pamamagitan ng 'pagkuha sa pariralang pangngalan', kapag sinusubukang unawain ang kahulugan ng pangungusap.

✅ Sa pangungusap na “Hindi ko matukoy ang oras, o ang lugar, o ang hitsura o mga salitang naglatag ng pundasyon. Matagal na iyon. Nasa kalagitnaan na ako bago ko nalaman na nagsimula na pala ako,” matutukoy mo ba ang mga pariralang pangngalan?

Sa pangungusap na `the quick red fox jumped over the lazy brown dog` may 2 pariralang pangngalan: **quick red fox** at **lazy brown dog**.

### Pagsusuri ng damdamin

Maaaring suriin ang damdaming ipinahihiwatig ng pangungusap o teksto, o kung gaano ito *positibo* o *negatibo* . Sinusukat ang damdamin batay sa *polarity* at *pagiging obhetibo/o subhetibo*. Sinusukat ang polarity mula -1.0 hanggang 1.0 (mula negatibo hanggang positibo) at mula 0.0 hanggang 1.0 (mula pinak obhetibo hanggang pinakasubhetibo).

✅ Sa susunod, matututuhan mong may iba't ibang paraan para tukuyin ang damdamin gamit ang machine learning. Ang isang paraan ay ang paggamit ng listahan ng mga salita at pariralang inuri ng isang eksperto bilang positibo o negatibo, at ilapat ang modelong iyon sa teksto para kalkulahin ang marka ng polarity. Nakikita mo ba kung paano ito gagana sa ilang sitwasyon, ngunit hindi gaanong gagana sa iba?

Natututuhan ng mga tool ng NLP ang mga padron mula sa tekstong ginamit sa pagbuo sa mga ito, kaya maaaring magkakaiba ang paggana ng mga ito sa iba't ibang wika, diyalekto, at kontekstong pangkultura. Maaaring hindi mapansin ng marka ng damdamin ang panunuya, idyoma, pagtanggi, o nakapaligid na usapan. Ituring ang marka bilang pahiwatig na dapat siyasatin, hindi bilang paghatol sa isang tao.

### Pagbabago ng anyo ng salita

Nagbibigay-daan ang inflection na kunin ang isahan o maramihang anyo ng isang salita.

### Lemmatization

Ang *lemma* ay ang ugat o pangunahing anyo ng isang pangkat ng mga salita, gaya ng *flew*, *flies*, *flying* na may lemma na pandiwang *fly*.

Mayroon ding mga kapaki-pakinabang na database para sa mga mananaliksik ng NLP, kapansin-pansin dito ang:

### WordNet

[WordNet](https://wordnet.princeton.edu/) ay isang database ng mga salita, kasingkahulugan, kasalungat, at marami pang detalye para sa bawat salita sa maraming iba't ibang wika. Lubhang kapaki-pakinabang ito sa pagbuo ng mga salin, spell checker, o anumang uri ng tool para sa wika.

## Mga library ng NLP

Mabuti na lang at hindi mo kailangang ikaw mismo ang gumawa ng lahat ng teknik na ito, dahil may mahuhusay na Python library na mas nagpapadali sa paggamit nito para sa mga developer na hindi espesyalisado sa pagproseso ng natural na wika o machine learning. Maglalaman ang mga susunod na aralin ng higit pang halimbawa ng mga ito, ngunit dito ay matututuhan mo ang ilang kapaki-pakinabang na halimbawa para makatulong sa susunod na gawain.

### Ehersisyo — paggamit ng `TextBlob` library

Gumamit tayo ng library na tinatawag na TextBlob dahil naglalaman ito ng mga kapaki-pakinabang na API para sa mga ganitong gawain. “Nakatuntong” ang TextBlob “sa balikat ng mga higanteng [NLTK](https://nltk.org) at [pattern](https://github.com/clips/pattern), at maayos na gumagana kasama ng dalawa.” Marami itong naka-embed na ML sa API nito.

> Tandaan: May kapaki-pakinabang na gabay na [Mabilisang Pagsisimula](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) para sa TextBlob, na inirerekomenda para sa mga bihasang developer ng Python 

Kapag sinusubukang tukuyin ang mga *pariralang pangngalan*, nag-aalok ang TextBlob ng ilang opsyon ng extractor para hanapin ang mga pariralang pangngalan. 

1. Tingnan ang `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > Ano ang nangyayari rito? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) ay “isang extractor ng pariralang pangngalan na gumagamit ng chunk parsing na sinanay gamit ang training corpus ng ConLL-2000.” Tumutukoy ang ConLL-2000 sa 2000 Conference on Computational Natural Language Learning. Bawat taon, nagdaos ang kumperensiya ng workshop para lutasin ang isang mahirap na problema sa NLP; noong 2000, chunking ng pangngalan ang paksa. Sinanay ang isang modelo gamit ang Wall Street Journal, kung saan “ginamit ang mga seksyon 15–18 bilang datos ng pagsasanay (211727 token) at seksiyon 20 bilang datos ng pagsubok (47377 token)”. Mababasa mo ang [papel tungkol sa shared task](https://aclanthology.org/W00-0726/) at ang [mga resulta](https://ifarm.nl/erikt/research/np-chunking.html).

### Hamon — pagbutihin ang iyong bot gamit ang NLP

Sa nakaraang aralin, bumuo ka ng napakasimpleng bot para sa tanong-sagot. Ngayon, gagawin mong mas madamayin nang kaunti si Marvin sa pamamagitan ng pagsusuri sa damdaming ipinahihiwatig ng iyong input at pag-print ng tugong tugma rito. Kakailanganin mo ring tumukoy ng `noun_phrase` at magtanong tungkol dito.

Mga hakbang sa pagbuo ng mas mahusay na bot na nakikipag-usap:

1. Mag-print ng mga tagubiling nagpapayo sa user kung paano makipag-ugnayan sa bot
2. Simulan ang loop 
   1. Tanggapin ang input ng user
   2. Kung hiniling ng user na lumabas, lumabas
   3. Iproseso ang input ng user at tukuyin ang angkop na tugon batay sa damdamin
   4. Kung may matukoy na pariralang pangngalan sa damdamin, gawin itong maramihan at humingi ng karagdagang input tungkol sa paksang iyon
   5. I-print ang tugon
3. bumalik sa hakbang 2 ng loop

Narito ang code snippet para tukuyin ang damdamin gamit ang TextBlob. Tandaan na apat lang ang *antas* ng tugon batay sa damdamin (maaari kang magdagdag pa kung gusto mo):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Narito ang ilang halimbawang output bilang gabay (ang input ng user ay nasa mga linyang nagsisimula sa >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

Isang posibleng solusyon sa gawain ay [narito](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Pagsusuri ng Kaalaman

1. Sa palagay mo ba, maaaring “mapaniwala” ng mga madamaying tugon ang isang tao na talagang naunawaan siya ng bot?
2. Mas nagiging “kapani-paniwala” ba ang bot kapag natutukoy ang pariralang pangngalan?
3. Bakit kapaki-pakinabang na kunin ang “pariralang pangngalan” mula sa isang pangungusap?

---

Ipatupad ang bot sa naunang pagsusuri ng kaalaman at subukan ito sa isang kaibigan. Malilinlang ba siya nito? Magagawa mo bang mas “kapani-paniwala” ang bot mo?

## 🚀Hamon

Pumili ng gawain sa naunang pagsusuri ng kaalaman at subukang ipatupad ito. Subukan ang bot sa isang kaibigan. Malilinlang ba siya nito? Magagawa mo bang mas “kapani-paniwala” ang bot mo?

## [Pagsusulit pagkatapos ng aralin](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Pagbabalik-aral at Sariling Pag-aaral

Sa susunod na ilang aralin, higit pa kayong matututo tungkol sa pagsusuri ng damdamin. Magsaliksik tungkol sa kawili-wiling teknik na ito sa mga artikulong gaya ng mga ito sa [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Takdang-Aralin 

[Pasagutin ang bot sa pamamagitan ng pagsasalita](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->