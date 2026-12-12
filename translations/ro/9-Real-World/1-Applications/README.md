# Post-scriptum: Învățarea automată în lumea reală


![Rezumat ilustrat despre învățarea automată în lumea reală](../../../../translated_images/ro/ml-realworld.26ee274671615577.webp)
> Schiță realizată de [Tomomi Imura](https://www.twitter.com/girlie_mac)

În acest curriculum, ai învățat multe moduri de a pregăti datele pentru antrenare și de a crea modele de învățare automată. Ai construit o serie de modele clasice de regresie, grupare, clasificare, procesare a limbajului natural și serii temporale. Felicitări! Acum poate te întrebi la ce folosesc toate acestea... care sunt aplicațiile reale ale acestor modele?

Deși AI-ul, care se bazează de obicei pe învățarea profundă, a stârnit mult interes în industrie, există încă aplicații valoroase pentru modelele clasice de învățare automată. Poate chiar folosești unele dintre aceste aplicații în prezent! În această lecție, vei explora modul în care opt industrii și domenii diferite folosesc aceste tipuri de modele pentru a-și face aplicațiile mai performante, mai fiabile, mai inteligente și mai valoroase pentru utilizatori.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finanțe

Sectorul financiar oferă multe oportunități pentru învățarea automată. Multe probleme din acest domeniu se pretează modelării și rezolvării cu ajutorul învățării automate.

### Detectarea fraudelor cu carduri de credit

Am învățat despre [gruparea k-means](../../5-Clustering/2-K-Means/README.md) mai devreme în curs, dar cum poate fi folosită pentru a rezolva probleme legate de fraudele cu carduri de credit?

Gruparea k-means este utilă într-o tehnică de detectare a fraudelor cu carduri de credit numită **detectarea valorilor aberante**. Valorile aberante sau abaterile din observațiile unui set de date ne pot indica dacă un card de credit este folosit în mod obișnuit sau dacă se întâmplă ceva neobișnuit. După cum se arată în lucrarea de mai jos, poți sorta datele despre cardurile de credit folosind un algoritm de grupare k-means și poți atribui fiecare tranzacție unui grup, în funcție de cât de mult pare să fie o valoare aberantă. Apoi, poți evalua grupurile cu cel mai mare risc pentru a identifica tranzacțiile frauduloase și pe cele legitime.
[Referință](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf)

### Gestionarea averii

În gestionarea averii, o persoană sau o firmă administrează investiții în numele clienților săi. Scopul este să mențină și să sporească averea pe termen lung, așa că este esențial să aleagă investiții cu rezultate bune.

O modalitate de a evalua performanța unei anumite investiții este regresia statistică. [Regresia liniară](../../2-Regression/1-Tools/README.md) este un instrument valoros pentru a înțelege performanța unui fond în raport cu un anumit indicator de referință. De asemenea, putem deduce dacă rezultatele regresiei sunt semnificative statistic sau în ce măsură ar afecta investițiile unui client. Îți poți extinde analiza folosind regresia multiplă, care permite luarea în considerare a unor factori de risc suplimentari. Pentru un exemplu despre cum ar funcționa aceasta pentru un anumit fond, consultă lucrarea de mai jos despre evaluarea performanței fondurilor cu ajutorul regresiei.
[Referință](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Educație

Și sectorul educațional este un domeniu foarte interesant în care se poate aplica învățarea automată. Există probleme interesante de abordat, precum detectarea copierii la teste sau eseuri și gestionarea prejudecăților, intenționate sau nu, în procesul de corectare.

### Prezicerea comportamentului elevilor

[Coursera](https://coursera.com), o platformă online care oferă cursuri deschise, are un blog tehnic excelent, în care discută numeroase decizii de inginerie. În acest studiu de caz, au trasat o linie de regresie pentru a încerca să exploreze existența unei corelații între un scor NPS scăzut (Scorul Net Promoter) și păstrarea cursanților sau abandonarea cursului.
[Referință](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Reducerea prejudecăților

[Grammarly](https://grammarly.com), un asistent de scriere care verifică greșelile de ortografie și gramatică, folosește sisteme sofisticate de [procesare a limbajului natural](../../6-NLP/README.md) în produsele sale. Pe blogul lor tehnic au publicat un studiu de caz interesant despre modul în care au abordat prejudecățile de gen în învățarea automată, despre care ai învățat în lecția noastră introductivă despre [echitate](../../1-Introduction/3-fairness/README.md).
[Referință](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Comerț cu amănuntul

Sectorul comerțului cu amănuntul poate beneficia cu siguranță de utilizarea învățării automate, de la crearea unei experiențe mai bune pentru clienți până la aprovizionarea optimă cu produse.

### Personalizarea experienței clientului

La Wayfair, o companie care vinde produse pentru casă, precum mobilierul, este esențial să-i ajute pe clienți să găsească produsele potrivite gusturilor și nevoilor lor. În acest articol, inginerii companiei descriu cum folosesc învățarea automată și procesarea limbajului natural pentru a „afișa rezultatele potrivite pentru clienți”. În special, motorul lor Query Intent a fost construit pentru a folosi extragerea entităților, antrenarea clasificatoarelor, extragerea atributelor și a opiniilor și etichetarea sentimentului în recenziile clienților. Acesta este un exemplu clasic de utilizare a procesării limbajului natural în comerțul online.
[Referință](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Gestionarea stocurilor

Companii inovatoare și flexibile precum [StitchFix](https://stitchfix.com), un serviciu de cutii cu haine livrate consumatorilor, se bazează în mare măsură pe învățarea automată pentru recomandări și gestionarea stocurilor. De fapt, echipele lor de stil lucrează împreună cu echipele de merchandising: „unul dintre cercetătorii noștri de date a experimentat cu un algoritm genetic și l-a aplicat articolelor vestimentare pentru a prezice ce articol vestimentar, încă inexistent, ar avea succes. Am prezentat ideea echipei de merchandising, iar acum o pot folosi ca instrument.”
[Referință](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Sănătate

Sectorul sănătății poate folosi învățarea automată pentru a optimiza activitățile de cercetare și a rezolva probleme logistice, precum readmiterea pacienților sau oprirea răspândirii bolilor.

### Gestionarea studiilor clinice

Toxicitatea în studiile clinice este o preocupare majoră pentru producătorii de medicamente. Ce nivel de toxicitate este tolerabil? În acest studiu, analiza diferitelor metode de studiu clinic a dus la dezvoltarea unei noi abordări pentru prezicerea probabilității rezultatelor studiilor clinice. Mai exact, au reușit să folosească pădurea aleatoare pentru a crea un [clasificator](../../4-Classification/README.md) care poate distinge între grupuri de medicamente.
[Referință](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Gestionarea readmiterilor în spital

Îngrijirea spitalicească este costisitoare, mai ales atunci când pacienții trebuie să fie readmiși. Această lucrare prezintă o companie care folosește învățarea automată pentru a prezice probabilitatea readmiterii cu ajutorul algoritmilor de [grupare](../../5-Clustering/README.md) . Aceste grupuri îi ajută pe analiști să „descopere grupuri de readmiteri care ar putea avea o cauză comună”.
[Referință](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Gestionarea bolilor

Pandemia recentă a scos în evidență modul în care învățarea automată poate contribui la oprirea răspândirii bolilor. În acest articol, vei recunoaște utilizarea ARIMA, a curbelor logistice, a regresiei liniare și a SARIMA. „Această lucrare încearcă să calculeze rata de răspândire a virusului și, astfel, să prezică decesele, vindecările și cazurile confirmate, pentru a ne ajuta să ne pregătim mai bine și să supraviețuim.”
[Referință](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7979218/)

## 🌲 Ecologie și tehnologii ecologice

Natura și ecologia cuprind multe sisteme sensibile, în care interacțiunile dintre animale și natură sunt esențiale. Este important să putem măsura aceste sisteme cu precizie și să acționăm în mod adecvat dacă se întâmplă ceva, cum ar fi un incendiu de pădure sau scăderea populației de animale.

### Gestionarea pădurilor

Ai învățat despre [învățarea prin recompensă](../../8-Reinforcement/README.md) în lecțiile anterioare. Aceasta poate fi foarte utilă pentru a prezice tipare în natură. În special, poate fi folosită pentru a urmări probleme ecologice precum incendiile de pădure și răspândirea speciilor invazive. În Canada, un grup de cercetători a folosit învățarea prin recompensă pentru a construi modele ale dinamicii incendiilor forestiere pe baza imaginilor din satelit. Folosind un „proces cu răspândire spațială” inovator (SSP)”, au reprezentat un incendiu de pădure ca „agentul aflat în orice celulă a peisajului”. „Printre acțiunile pe care le poate întreprinde incendiul dintr-o anumită locație și la un anumit moment se numără răspândirea spre nord, sud, est sau vest, ori nerăspândirea.”

Această abordare inversează configurația obișnuită a învățării prin recompensă, deoarece dinamica procesului decizional Markov corespunzător (MDP) este o funcție cunoscută pentru răspândirea imediată a incendiului.” Citește mai multe despre algoritmii clasici folosiți de acest grup accesând linkul de mai jos.
[Referință](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Detectarea mișcării animalelor

Deși învățarea profundă a revoluționat urmărirea vizuală a mișcărilor animalelor (îți poți construi propriul [sistem de urmărire a urșilor polari](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) aici), învățarea automată clasică își păstrează locul în această activitate.

Senzorii pentru urmărirea mișcărilor animalelor de fermă și IoT folosesc acest tip de procesare vizuală, însă tehnicile mai simple de învățare automată sunt utile pentru preprocesarea datelor. De exemplu, în această lucrare, pozițiile oilor au fost monitorizate și analizate folosind diverși algoritmi de clasificare. Poate vei recunoaște curba ROC de la pagina 335.
[Referință](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Gestionarea energiei
  
În lecțiile noastre despre [prognozarea seriilor temporale](../../7-TimeSeries/README.md), am invocat conceptul contoarelor inteligente de parcare, care generează venituri pentru un oraș pe baza înțelegerii cererii și ofertei. Acest articol discută în detaliu cum gruparea, regresia și prognozarea seriilor temporale s-au combinat pentru a prezice consumul viitor de energie în Irlanda, pe baza datelor contoarelor inteligente.
[Referință](https://www-cdn.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Asigurări

Sectorul asigurărilor este un alt domeniu care folosește învățarea automată pentru a construi și optimiza modele financiare și actuariale viabile. 

### Gestionarea volatilității

MetLife, un furnizor de asigurări de viață, explică deschis modul în care analizează și atenuează volatilitatea modelelor sale financiare. În acest articol vei observa reprezentări vizuale ale clasificării binare și ordinale. Vei descoperi și reprezentări vizuale ale prognozelor.
[Referință](https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf)

## 🎨 Arte, cultură și literatură

În domeniul artelor, de exemplu în jurnalism, există multe probleme interesante. Detectarea știrilor false este o problemă majoră, deoarece s-a demonstrat că acestea influențează opinia oamenilor și chiar pot răsturna democrații. Muzeele pot beneficia, de asemenea, de utilizarea învățării automate în activități precum identificarea legăturilor dintre artefacte și planificarea resurselor.

### Detectarea știrilor false

Detectarea știrilor false a devenit un joc de-a șoarecele și pisica în mass-media de astăzi. În acest articol, cercetătorii propun testarea unui sistem care combină mai multe tehnici de învățare automată studiate de noi și implementarea celui mai bun model: „Acest sistem se bazează pe procesarea limbajului natural pentru a extrage caracteristici din date, iar apoi aceste caracteristici sunt folosite pentru antrenarea clasificatoarelor de învățare automată, precum Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)și Logistic Regression(LR)."
[Referință](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Acest articol arată cum combinarea diferitelor domenii ale învățării automate poate da rezultate interesante, care pot contribui la oprirea răspândirii știrilor false și a producerii unor daune reale; în acest caz, motivul a fost răspândirea zvonurilor despre tratamentele pentru COVID, care au provocat violențe colective.

### Învățarea automată în muzee

Muzeele se află în pragul unei revoluții AI, în care catalogarea și digitalizarea colecțiilor și identificarea legăturilor dintre artefacte devin mai ușoare pe măsură ce tehnologia avansează. Proiecte precum [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) contribuie la dezvăluirea misterelor colecțiilor inaccesibile, precum Arhivele Vaticanului. Însă și activitatea comercială a muzeelor beneficiază de modelele de învățare automată.

De exemplu, Institutul de Artă din Chicago a construit modele pentru a prezice ce interesează publicul și când va vizita acesta expozițiile. Scopul este de a crea experiențe personalizate și optimizate pentru vizitatori de fiecare dată când aceștia vin la muzeu. „În anul fiscal 2017, modelul a prezis numărul de vizitatori și de intrări cu o precizie de 99%, spune Andrew Simnick, vicepreședinte senior la Institutul de Artă.”
[Referință](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentarea clienților

Cele mai eficiente strategii de marketing se adresează clienților în moduri diferite, pe baza mai multor categorii. Acest articol discută utilizarea algoritmilor de grupare pentru a sprijini marketingul diferențiat. Marketingul diferențiat ajută companiile să-și sporească recunoașterea mărcii, să ajungă la mai mulți clienți și să câștige mai mulți bani.
[Referință](https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/)

## 🚀 Provocare

Identifică un alt sector care beneficiază de unele dintre tehnicile învățate în acest curriculum și află cum folosește învățarea automată.

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Recapitulare și studiu individual

Echipa de știința datelor de la Wayfair are câteva videoclipuri interesante despre modul în care folosește învățarea automată în companie. Merită [să arunci o privire](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Temă

[O vânătoare de comori în domeniul învățării automate](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->