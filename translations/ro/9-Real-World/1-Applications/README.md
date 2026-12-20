# Postscript: Învățarea automată în lumea reală


![Rezumat al învățării automate în lumea reală, sub forma unei schițe vizuale](../../../../translated_images/ro/ml-realworld.26ee274671615577.webp)
> Schiță vizuală de [Tomomi Imura](https://www.twitter.com/girlie_mac)

În acest program de studiu, ai învățat multe metode de pregătire a datelor pentru antrenare și de creare a modelelor de învățare automată. Ai construit o serie de modele clasice de regresie, clusterizare, clasificare, procesare a limbajului natural și serii temporale. Felicitări! Acum poate te întrebi la ce folosesc toate acestea... care sunt aplicațiile reale ale acestor modele?

Deși AI-ul, care folosește de obicei învățarea profundă, a stârnit mult interes în industrie, există încă aplicații valoroase pentru modelele clasice de învățare automată. Poate chiar folosești unele dintre aceste aplicații astăzi! În această lecție, vei explora modul în care opt industrii și domenii de specialitate diferite folosesc aceste tipuri de modele pentru a-și face aplicațiile mai performante, mai fiabile, mai inteligente și mai valoroase pentru utilizatori.

## [Chestionar înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finanțe

Sectorul financiar oferă multe oportunități pentru învățarea automată. Multe probleme din acest domeniu se pretează la modelare și rezolvare cu ajutorul învățării automate.

### Detectarea fraudelor cu carduri de credit

Am învățat despre [clusterizarea k-means](../../5-Clustering/2-K-Means/README.md) mai devreme în curs, dar cum poate fi folosită pentru a rezolva probleme legate de fraudele cu carduri de credit?

Clusterizarea k-means este utilă în cadrul unei tehnici de detectare a fraudelor cu carduri de credit numite **detectarea valorilor aberante**. Valorile aberante, adică abaterile observate într-un set de date, ne pot spune dacă un card de credit este folosit în mod obișnuit sau dacă se întâmplă ceva neobișnuit. După cum se arată în lucrarea de mai jos, poți sorta datele despre cardurile de credit folosind un algoritm de clusterizare k-means și poți atribui fiecare tranzacție unui cluster în funcție de cât de mult pare să fie o valoare aberantă. Apoi, poți evalua clusterele cu cel mai mare risc pentru a distinge tranzacțiile frauduloase de cele legitime.
[Referință](https://ijariie.com/manuscript/4783)

### Gestionarea averii

În gestionarea averii, o persoană sau o firmă administrează investițiile în numele clienților săi. Rolul său este să păstreze și să sporească averea pe termen lung, așadar este esențial să aleagă investiții cu performanțe bune.

O modalitate de a evalua performanța unei anumite investiții este regresia statistică. [Regresia liniară](../../2-Regression/1-Tools/README.md) este un instrument valoros pentru a înțelege performanța unui fond în raport cu un anumit indice de referință. Putem deduce și dacă rezultatele regresiei sunt semnificative statistic sau în ce măsură ar influența investițiile unui client. Ai putea chiar să-ți extinzi analiza folosind regresia multiplă, care ia în considerare factori de risc suplimentari. Pentru un exemplu despre cum ar funcționa aceasta pentru un anumit fond, consultă lucrarea de mai jos despre evaluarea performanței fondurilor prin regresie.
[Referință](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Educație

Sectorul educațional este, de asemenea, un domeniu foarte interesant în care se poate aplica învățarea automată. Există probleme interesante de rezolvat, cum ar fi detectarea fraudării la teste sau în eseuri ori gestionarea prejudecăților, intenționate sau nu, în procesul de corectare.

### Prezicerea comportamentului elevilor

[Coursera](https://www.coursera.org/), un furnizor de cursuri online deschise, are un blog tehnic excelent în care discută numeroase decizii de inginerie. În acest studiu de caz, au reprezentat o dreaptă de regresie pentru a explora o posibilă corelație între un NPS scăzut (Scorul Net Promoter) și rata de continuare sau abandonare a cursului.
[Referință](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Reducerea prejudecăților

[Grammarly](https://grammarly.com), un asistent de scriere care verifică greșelile de ortografie și gramatică, folosește sisteme sofisticate de [procesare a limbajului natural](../../6-NLP/README.md) în produsele sale. Au publicat un studiu de caz interesant pe blogul lor tehnic despre modul în care au abordat prejudecățile de gen în învățarea automată, subiect despre care ai învățat în lecția noastră introductivă despre [echitate](../../1-Introduction/3-fairness/README.md).
[Referință](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Comerț cu amănuntul

Sectorul comerțului cu amănuntul poate beneficia cu siguranță de utilizarea învățării automate, de la crearea unei experiențe mai bune pentru clienți până la optimizarea stocurilor.

### Personalizarea experienței clienților

La Wayfair, o companie care vinde articole pentru casă, precum mobilierul, este esențial să-i ajute pe clienți să găsească produsele potrivite gusturilor și nevoilor lor. În acest articol, inginerii companiei descriu cum folosesc învățarea automată și NLP pentru a „afișa rezultatele potrivite pentru clienți”. În special, Query Intent Engine a fost conceput pentru a folosi extragerea entităților, antrenarea clasificatoarelor, extragerea caracteristicilor și a opiniilor, precum și etichetarea sentimentului în recenziile clienților. Acesta este un exemplu clasic al modului în care funcționează NLP în comerțul online.
[Referință](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Gestionarea stocurilor

Companii inovatoare și agile precum [StitchFix](https://stitchfix.com), un serviciu care trimite articole vestimentare consumatorilor în cutii, se bazează în mare măsură pe învățarea automată pentru recomandări și gestionarea stocurilor. De fapt, echipele de stilisti colaborează cu echipele de merchandising: „unul dintre specialiștii noștri în date a experimentat cu un algoritm genetic și l-a aplicat articolelor vestimentare pentru a prezice ce articol vestimentar, care încă nu există, ar avea succes. Am prezentat ideea echipei de merchandising, iar acum o poate folosi ca instrument.”
[Referință](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Asistență medicală

Sectorul asistenței medicale poate folosi învățarea automată pentru a optimiza activitățile de cercetare, dar și probleme logistice precum reinternarea pacienților sau oprirea răspândirii bolilor.

### Gestionarea studiilor clinice

Toxicitatea în studiile clinice este o preocupare majoră pentru producătorii de medicamente. Câtă toxicitate este tolerabilă? În acest studiu, analiza diverselor metode de studiu clinic a dus la dezvoltarea unei noi abordări pentru prezicerea probabilității rezultatelor studiilor clinice. Mai exact, au reușit să folosească păduri aleatoare pentru a crea un [clasificator](../../4-Classification/README.md) capabil să distingă între grupuri de medicamente.
[Referință](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Gestionarea reinternărilor în spitale

Îngrijirea spitalicească este costisitoare, mai ales când pacienții trebuie reinternați. Această lucrare prezintă o companie care folosește învățarea automată pentru a prezice probabilitatea reinternării cu ajutorul algoritmilor de [clusterizare](../../5-Clustering/README.md) . Aceste clustere îi ajută pe analiști să „descopere grupuri de reinternări care ar putea avea o cauză comună”.
[Referință](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Gestionarea bolilor

În timpul pandemiei de COVID-19, cercetătorii au comparat modelele SIR, de regresie liniară, cu funcție logistică și ARIMA pentru a prognoza numărul de cazuri.
[Referință](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ecologie și tehnologii ecologice

Natura și ecologia cuprind multe sisteme sensibile, în care interacțiunea dintre animale și natură este esențială. Este important să putem măsura cu precizie aceste sisteme și să acționăm în mod adecvat dacă se întâmplă ceva, cum ar fi un incendiu de pădure sau o scădere a populației de animale.

### Gestionarea pădurilor

Ai învățat despre [învățarea prin recompensă](../../8-Reinforcement/README.md) în lecțiile anterioare. Aceasta poate fi foarte utilă pentru a prezice tipare în natură. Mai exact, poate fi folosită pentru a urmări probleme ecologice, precum incendiile de pădure și răspândirea speciilor invazive. În Canada, un grup de cercetători a folosit învățarea prin recompensă pentru a construi modele ale dinamicii incendiilor forestiere pe baza imaginilor satelitare. Folosind un „proces de răspândire spațială (SSP)” inovator, ei au reprezentat un incendiu de pădure ca „agentul din orice celulă a peisajului”. „Setul de acțiuni pe care le poate întreprinde incendiul dintr-o anumită locație, în orice moment, include răspândirea spre nord, sud, est sau vest ori nerăspândirea.”

Această abordare inversează configurația obișnuită a învățării prin recompensă, deoarece dinamica procesului decizional Markov corespunzător (MDP) este o funcție cunoscută pentru răspândirea imediată a incendiului.” Citește mai multe despre algoritmii clasici folosiți de acest grup accesând linkul de mai jos.
[Referință](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Detectarea mișcărilor animalelor

Deși învățarea profundă a revoluționat urmărirea vizuală a mișcărilor animalelor (poți construi propriul [sistem de urmărire a urșilor polari](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) aici), învățarea automată clasică încă își are locul în această sarcină.

Senzorii pentru urmărirea mișcărilor animalelor de fermă și IoT folosesc acest tip de procesare vizuală, însă tehnicile mai simple de învățare automată sunt utile pentru preprocesarea datelor. De exemplu, în această lucrare, posturile oilor au fost monitorizate și analizate folosind diverși algoritmi de clasificare. Poate recunoști curba ROC de la pagina 335.
[Referință](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Gestionarea energiei
  
În lecțiile noastre despre [prognozarea seriilor temporale](../../7-TimeSeries/README.md), am menționat conceptul contoarelor inteligente de parcare, care pot genera venituri pentru un oraș prin înțelegerea cererii și a ofertei. Acest articol discută în detaliu cum au fost combinate clusterizarea, regresia și prognozarea seriilor temporale pentru a ajuta la prezicerea consumului viitor de energie în Irlanda, pe baza contoarelor inteligente.
[Referință](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Asigurări

Sectorul asigurărilor este un alt domeniu care folosește învățarea automată pentru a construi și optimiza modele financiare și actuariale viabile. 

### Gestionarea volatilității

MetLife, un furnizor de asigurări de viață, explică deschis modul în care analizează și atenuează volatilitatea în modelele sale financiare. În acest articol vei observa reprezentări vizuale ale clasificării binare și ordinale. Vei descoperi și reprezentări vizuale ale prognozelor.
[Referință](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (copie arhivată)

## 🎨 Arte, cultură și literatură

În domeniul artelor, de exemplu în jurnalism, există multe probleme interesante. Detectarea știrilor false este o problemă majoră, deoarece s-a dovedit că acestea influențează opinia oamenilor și chiar răstoarnă democrații. Și muzeele pot beneficia de utilizarea învățării automate, de la găsirea legăturilor dintre artefacte până la planificarea resurselor.

### Detectarea știrilor false

Detectarea știrilor false a devenit un joc de-a șoarecele și pisica în mass-media de astăzi. În acest articol, cercetătorii sugerează că poate fi testat un sistem care combină mai multe tehnici de învățare automată studiate de noi, iar apoi poate fi implementat cel mai bun model: „Acest sistem se bazează pe procesarea limbajului natural pentru a extrage caracteristici din date, iar apoi aceste caracteristici sunt folosite la antrenarea clasificatoarelor de învățare automată, precum Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)și Logistic Regression(LR)."
[Referință](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Acest articol arată cum combinarea diferitelor domenii ale învățării automate poate produce rezultate interesante, care pot ajuta la oprirea răspândirii știrilor false și a pagubelor reale pe care le provoacă; în acest caz, factorul declanșator a fost răspândirea zvonurilor despre tratamente împotriva COVID-ului, care au provocat violențe în masă.

### Învățarea automată în muzee

Muzeele se află în pragul unei revoluții AI, în care catalogarea și digitalizarea colecțiilor, precum și găsirea legăturilor dintre artefacte devin mai ușoare pe măsură ce tehnologia avansează. Proiecte precum [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) contribuie la dezvăluirea misterelor colecțiilor inaccesibile, precum Arhivele Vaticanului. Însă modelele de învățare automată sunt benefice și pentru aspectul comercial al muzeelor.

De exemplu, Art Institute of Chicago a construit modele pentru a prezice ce interesează publicul și când va vizita acesta expozițiile. Scopul este crearea unor experiențe personalizate și optimizate pentru vizitatori, de fiecare dată când aceștia vin la muzeu. „În anul fiscal 2017, modelul a prezis numărul de vizitatori și de admiteri cu o precizie de 99%, spune Andrew Simnick, vicepreședinte senior la Art Institute.”
[Referință](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentarea clienților

Cele mai eficiente strategii de marketing vizează clienții în moduri diferite, în funcție de diverse grupări. Analiza clusterelor poate ajuta la identificarea grupurilor de clienți pentru un marketing mai bine direcționat. Află mai multe în această [prezentare generală a analizei clusterelor în marketing](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Provocare

Identifică un alt sector care beneficiază de unele dintre tehnicile învățate în acest program de studiu și descoperă cum folosește învățarea automată.

## [Chestionar după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Recapitulare și studiu individual

Echipa de știința datelor de la Wayfair a realizat mai multe videoclipuri interesante despre modul în care folosește învățarea automată în companie. Merită să [arunci o privire](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Temă

[O vânătoare de comori în lumea învățării automate](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->