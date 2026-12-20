# Levinud loomuliku keele töötlemise ülesanded ja tehnikad

Enamiku *loomuliku keele töötlemise* ülesannete puhul tuleb töödeldav tekst osadeks jagada, seda uurida ning tulemused salvestada või reeglite ja andmekogumitega ristviidata. Need ülesanded võimaldavad programmeerijal tuletada _tähenduse_ või _kavatsuse_ või üksnes _sageduse_ tekstis esinevate terminite ja sõnade sageduse.

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Tutvume teksti töötlemisel kasutatavate levinud tehnikatega. Koos masinõppega aitavad need tehnikad suuri tekstikoguseid tõhusalt analüüsida. Enne ML-i rakendamist nendele ülesannetele tutvume aga probleemidega, millega NLP spetsialist kokku puutub.

## NLP levinud ülesanded

Töödeldava teksti analüüsimiseks on erinevaid võimalusi. On ülesandeid, mida saad täita, ja nende kaudu saad tekstist paremini aru ning teha järeldusi. Tavaliselt täidad neid ülesandeid kindlas järjestuses.

### Tokeniseerimine

Tõenäoliselt peavad enamik NLP-algoritme kõigepealt jagama teksti tokeniteks ehk sõnadeks. See näib lihtne, kuid kirjavahemärkide ning eri keelte sõna- ja lauseeraldajatega arvestamine võib selle keeruliseks muuta. Piiride määramiseks võib olla vaja kasutada mitmesuguseid meetodeid.

![tokeniseerimine](../../../../translated_images/et/tokenization.1641a160c66cd2d9.webp)
> Lausest tokeniseerimine teosest **Uhkus ja eelarvamus**. Infograafika autor [Jen Looper](https://twitter.com/jenlooper)

### Sõnavektorid

[Sõnavektorid](https://wikipedia.org/wiki/Word_embedding) on viis tekstandmete arvuliseks teisendamiseks. Sõnavektorid koostatakse nii, et sarnase tähendusega või sageli koos kasutatavad sõnad koonduvad kokku.

![sõnavektorid](../../../../translated_images/et/embedding.2cf8953c4b3101d1.webp)
> „Ma pean teie närvidest väga lugu, need on mu vanad sõbrad.” – Lausest koostatud sõnavektorid teosest **Uhkus ja eelarvamus**. Infograafika autor [Jen Looper](https://twitter.com/jenlooper)

✅ Proovi [seda huvitavat tööriista](https://projector.tensorflow.org/) sõnavektoritega katsetamiseks. Sõnal klõpsates kuvatakse sarnaste sõnade rühmad: „toy” koondub sõnadega „disney”, „lego”, „playstation” ja „console”.

### Süntaktiline analüüs ja sõnaliikide märgendamine

Iga tokeniseeritud sõna saab märgendada sõnaliigina – nimi-, tegu- või omadussõnana. Lause `the quick red fox jumped over the lazy brown dog` võib saada sõnaliigimärgised: fox = nimisõna, jumped = tegusõna.

![süntaktiline analüüs](../../../../translated_images/et/parse.d0c5bbe1106eae8f.webp)

> Lause süntaktiline analüüs teosest **Uhkus ja eelarvamus**. Infograafika autor [Jen Looper](https://twitter.com/jenlooper)

Süntaktiline analüüs tuvastab, millised sõnad on lauses omavahel seotud – näiteks `the quick red fox jumped` on omadussõna-nimisõna-tegusõna jada, mis erineb `lazy brown dog` jadast.  

### Sõnade ja fraaside sagedused

Suure tekstikogumi analüüsimisel on kasulik koostada sõnastik kõigist huvipakkuvatest sõnadest või fraasidest ning märkida, kui sageli need esinevad. Fraasi `the quick red fox jumped over the lazy brown dog` sõnasagedus on „the” puhul 2.

Vaatame näiteteksti, kus loendame sõnade sagedust. Rudyard Kiplingi luuletus „The Winners” sisaldab järgmist salmi:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Kuna fraaside sageduste arvestamisel saab vajaduse korral eirata tõstutundlikkust või seda arvesse võtta, on fraasi `a friend` sagedus 2 ja `the` sagedus 6 ning `travels` sagedus 2.

### N-grammid

Teksti saab jagada kindla pikkusega sõnajärjenditeks: üks sõna on (unigramm), kaks sõna (bigramm), kolm sõna (trigramm) või mis tahes arv sõnu (n-gramm).

Näiteks `the quick red fox jumped over the lazy brown dog` annab n-grammi skooriga 2 järgmised n-grammid:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Seda võib olla lihtsam kujutleda lausest üle libiseva kastina. Siin on näide kolme sõnaga n-grammidest: n-gramm on igas lauses paksus kirjas:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![n-grammide libisev aken](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> N-grammi väärtus 3: infograafika autor [Jen Looper](https://twitter.com/jenlooper)

### Nimisõnafraasi eraldamine

Enamikus lausetes on nimisõna, mis on lause alus või sihitis. Inglise keeles tunneb selle sageli ära sellele eelnevate artiklite „a”, „an” või „the” järgi. Lause aluse või sihitise tuvastamine nimisõnafraasi eraldamise teel on NLP-s levinud ülesanne, kui püütakse lause tähendust mõista.

✅ Kas suudad lauses „I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.” nimisõnafraasid tuvastada?

Lauses `the quick red fox jumped over the lazy brown dog` on 2 nimisõnafraasi: **quick red fox** ja **lazy brown dog**.

### Sentimentanalüüs

Lauset või teksti saab analüüsida sentimenti ehk seda, kui *positiivne* või *negatiivne* see on. Sentimenti mõõdetakse *polaarsuse* ja *objektiivsuse/subjektiivsuse*. Polaarsust mõõdetakse vahemikus -1,0 kuni 1,0 (negatiivsest positiivseni) ja vahemikus 0,0 kuni 1,0 (kõige objektiivsemast kõige subjektiivsemaks).

✅ Hiljem saad teada, et masinõppe abil sentimenti määramiseks on erinevaid viise. Üks võimalus on koostada inimspetsialisti märgendatud positiivsete ja negatiivsete sõnade ning fraaside loend ja rakendada seda mudelit tekstile polaarsusskoori arvutamiseks. Kas mõistad, miks see mõnes olukorras toimib ja teises halvemini?

NLP-tööriistad õpivad mustreid tekstidest, mille põhjal need on loodud, seega võivad need eri keelte, murrete ja kultuurikontekstide puhul erinevalt toimida. Sentimendiskoor ei pruugi tabada irooniat, idioome, eitust ega vestluse konteksti. Käsitle skoori vihjena, mida edasi uurida, mitte hinnanguna inimese kohta.

### Sõnamuutmine

Sõnamuutmine võimaldab võtta sõna ja leida selle ainsuse või mitmuse vormi.

### Lemmatiseerimine

Sõna *lemma* on sõnade rühma tüvi ehk märksõna, näiteks *flew*, *flies*, *flying* lemma on tegusõna *fly*.

NLP-uurijale on saadaval ka kasulikke andmebaase, eelkõige:

### WordNet

[WordNet](https://wordnet.princeton.edu/) on andmebaas, mis sisaldab paljude eri keelte sõnu, sünonüüme, antonüüme ja palju muud teavet iga sõna kohta. See on väga kasulik tõlgete, õigekirjakontrollide ja mis tahes tüüpi keeletööriistade loomisel.

## NLP teegid

Õnneks ei pea sa kõiki neid tehnikaid ise rakendama, sest saadaval on suurepärased Pythoni teegid, mis muudavad need palju kättesaadavamaks ka arendajatele, kes pole spetsialiseerunud loomuliku keele töötlemisele ega masinõppele. Järgmised õppetunnid sisaldavad nende kohta rohkem näiteid, kuid siin õpid kasulikke näiteid, mis aitavad järgmise ülesandega toime tulla.

### Harjutus – teegi `TextBlob` kasutamine

Kasutame teeki TextBlob, sest see sisaldab kasulikke API-sid sedalaadi ülesannete lahendamiseks. TextBlob „toetub hiiglaste õlgadele: [NLTK](https://nltk.org) ja [pattern](https://github.com/clips/pattern)ning töötab mõlemaga hästi.” Selle API-sse on põimitud märkimisväärne hulk masinõpet.

> Märkus: TextBlobi jaoks on saadaval kasulik [kiirjuhend](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) , mida soovitatakse kogenud Pythoni arendajatele 

Kui püüad tuvastada *nimisõnafraase*, pakub TextBlob nimisõnafraaside leidmiseks mitut eraldajat. 

1. Vaata `ConllExtractor`.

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

    > Mis siin toimub? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) on „nimisõnafraaside eraldaja, mis kasutab ConLL-2000 õppekorpuse põhjal treenitud fraasistruktuuri analüüsi.” ConLL-2000 viitab 2000. aasta arvutusliku loomuliku keele õppimise konverentsile. Igal aastal korraldas konverents töötuba mõne keerulise NLP-probleemi lahendamiseks ning 2000. aastal oli selleks nimisõnafraaside eraldamine. Mudel treeniti ajalehe Wall Street Journal põhjal, kasutades „jaotisi 15–18 treeningandmetena (211727 tokenit) ja jaotist 20 testandmetena (47377 tokenit)”. Saad lugeda [ühisülesande artiklit](https://aclanthology.org/W00-0726/) ja [tulemusi](https://ifarm.nl/erikt/research/np-chunking.html).

### Väljakutse – täienda oma vestlusrobotit NLP abil

Eelmises õppetunnis ehitasid väga lihtsa küsimuste ja vastuste vestlusroboti. Nüüd muudad Marvini veidi empaatilisemaks, analüüsides kasutaja sisendi sentimenti ja kuvades sellele vastava vastuse. Samuti pead tuvastama `noun_phrase` ning selle kohta küsima.

Parema vestlusroboti loomise etapid:

1. Kuva juhised selle kohta, kuidas kasutaja peaks robotiga suhtlema
2. Alusta tsüklit 
   1. Võta vastu kasutaja sisend
   2. Kui kasutaja soovib väljuda, siis välju
   3. Töötle kasutaja sisendit ja määra sobiv sentimenti väljendav vastus
   4. Kui sentimenti väljendavas sisendis tuvastatakse nimisõnafraas, muuda see mitmusesse ja küsi selle teema kohta lisateavet
   5. Kuva vastus
3. mine tagasi 2. sammu juurde

Siin on koodinäide sentimenti määramiseks TextBlobi abil. Pane tähele, et olemas on ainult neli *astet* sentimenti väljendava vastuse jaoks (soovi korral võid neid rohkem lisada):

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

Siin on juhiseks mõned näidisväljundid (kasutaja sisend on ridadel, mis algavad märgiga >):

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

Üks võimalik lahendus ülesandele on [siin](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Teadmiste kontroll

1. Kas arvad, et empaatilised vastused võiksid panna kellegi uskuma, et robot mõistab teda tegelikult?
2. Kas nimisõnafraasi tuvastamine muudab roboti usutavamaks?
3. Miks võiks nimisõnafraasi eraldamine lausest kasulik olla?

---

Rakenda robot eelmises teadmiste kontrollis ja katseta seda sõbra peal. Kas robot suudab teda ära petta? Kas saad muuta oma roboti usutavamaks?

## 🚀Väljakutse

Võta eelmise teadmiste kontrolli ülesanne ja proovi seda rakendada. Katseta robotit sõbra peal. Kas see suudab teda ära petta? Kas saad muuta oma roboti usutavamaks?

## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Kordamine ja iseseisev õpe

Järgmistes õppetundides õpid sentimentanalüüsi kohta rohkem. Uuri seda huvitavat tehnikat näiteks järgmistes artiklites: [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Ülesanne 

[Pane vestlusrobot vastama](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->