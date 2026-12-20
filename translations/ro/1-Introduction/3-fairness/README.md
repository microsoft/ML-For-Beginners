# Crearea de soluții de învățare automată cu IA responsabilă
 
![Rezumat ilustrat al IA responsabile în învățarea automată](../../../../translated_images/ro/ml-fairness.ef296ebec6afc98a.webp)
> Schiță de [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introducere

În această programă, veți începe să descoperiți cum învățarea automată ne influențează și ne poate influența viața de zi cu zi. Chiar și în prezent, sistemele și modelele participă la luarea deciziilor cotidiene, cum ar fi diagnosticarea medicală, aprobarea împrumuturilor sau detectarea fraudelor. Prin urmare, este important ca aceste modele să funcționeze bine și să ofere rezultate demne de încredere. La fel ca orice aplicație software, sistemele IA pot să nu corespundă așteptărilor sau să producă rezultate nedorite. De aceea, este esențial să putem înțelege și explica comportamentul unui model IA. 

Gândiți-vă ce s-ar putea întâmpla dacă datele pe care le folosiți pentru a crea aceste modele nu includ anumite categorii demografice, cum ar fi cele definite prin rasă, gen, orientare politică sau religie, ori reprezintă în mod disproporționat astfel de categorii. Ce se întâmplă dacă rezultatul modelului este interpretat astfel încât să favorizeze o anumită categorie demografică? Care sunt consecințele pentru aplicație? În plus, ce se întâmplă atunci când modelul produce un rezultat negativ și dăunează oamenilor? Cine răspunde pentru comportamentul sistemelor IA? Acestea sunt câteva dintre întrebările pe care le vom explora în această programă. 

În această lecție, veți: 

- Conștientiza importanța echității în învățarea automată și a prejudiciilor asociate lipsei de echitate.
- Vă familiariza cu practica explorării valorilor atipice și a scenariilor neobișnuite pentru a asigura fiabilitatea și siguranța
- Înțelege necesitatea de a-i sprijini pe toți prin proiectarea unor sisteme incluzive
- Explora importanța protejării confidențialității și securității datelor și a oamenilor
- Observa importanța abordării de tip „cutie de sticlă” pentru a explica comportamentul modelelor IA
- Ține cont de faptul că responsabilitatea este esențială pentru a crea încredere în sistemele IA

## Cerință preliminară

Ca cerință preliminară, parcurgeți traseul de învățare „Principiile IA responsabile” și urmăriți videoclipul de mai jos, pe aceeași temă:

Aflați mai multe despre IA responsabilă urmând acest [traseu de învățare](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Abordarea Microsoft privind IA responsabilă](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Faceți clic pe imaginea de mai sus pentru a viziona videoclipul: Abordarea Microsoft privind IA responsabilă

## Echitate

Sistemele IA ar trebui să trateze pe toată lumea în mod echitabil și să evite să afecteze diferit grupuri similare de persoane. De exemplu, atunci când sistemele IA oferă recomandări privind tratamente medicale, cereri de împrumut sau angajări, ar trebui să facă aceleași recomandări tuturor persoanelor cu simptome, situații financiare sau calificări profesionale similare. Fiecare dintre noi poartă cu sine prejudecăți moștenite, care ne influențează deciziile și acțiunile. Aceste prejudecăți pot fi prezente în datele pe care le folosim pentru a antrena sistemele IA. Uneori, această influență apare fără intenție. Adesea, este dificil să ne dăm seama în mod conștient când introducem prejudecăți în date. 

**“Lipsa de echitate”** include efecte negative sau „prejudicii” asupra unui grup de persoane, cum ar fi cele definite prin rasă, gen, vârstă sau dizabilitate. Principalele prejudicii asociate lipsei de echitate pot fi clasificate astfel: 

- **Alocare**, de exemplu, dacă un gen sau un grup etnic este favorizat în detrimentul altuia.
- **Calitatea serviciilor**. Dacă antrenați modelul cu date pentru un anumit scenariu, dar realitatea este mult mai complexă, serviciul va funcționa slab. De exemplu, un dozator de săpun pentru mâini care nu reușea să detecteze persoanele cu pielea închisă la culoare. [Referință](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Denigrare**. A critica și a eticheta în mod nedrept ceva sau pe cineva. De exemplu, o tehnologie de etichetare a imaginilor a clasificat în mod notoriu, în mod eronat, imagini cu persoane cu pielea închisă la culoare drept imagini cu gorile.
- **Reprezentare excesivă sau insuficientă**. Ideea este că un anumit grup nu este văzut într-o anumită profesie, iar orice serviciu sau funcție care continuă să promoveze această imagine contribuie la prejudiciu.
- **Stereotipizare**. Asocierea unui anumit grup cu atribute prestabilite. De exemplu, un sistem de traducere automată între engleză și turcă poate produce inexactități din cauza cuvintelor cu asocieri stereotipe legate de gen.

![traducere în turcă](../../../../translated_images/ro/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> traducere în turcă

![traducere înapoi în engleză](../../../../translated_images/ro/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> traducere înapoi în engleză

Atunci când proiectăm și testăm sisteme IA, trebuie să ne asigurăm că acestea sunt echitabile și nu sunt programate să ia decizii părtinitoare sau discriminatorii, decizii pe care nici oamenii nu au voie să le ia. Asigurarea echității în IA și învățarea automată rămâne o provocare sociotehnică complexă. 

### Fiabilitate și siguranță

Pentru a crea încredere, sistemele IA trebuie să fie fiabile, sigure și consecvente în condiții normale și neașteptate. Este important să știm cum se vor comporta sistemele IA în diverse situații, mai ales în cazuri atipice. La crearea soluțiilor IA, trebuie să ne concentrăm în mod considerabil asupra modului de gestionare a unei game largi de împrejurări cu care s-ar putea confrunta aceste soluții. De exemplu, siguranța oamenilor trebuie să fie prioritatea principală a unei mașini autonome. Prin urmare, IA care controlează mașina trebuie să ia în considerare toate scenariile posibile, precum condusul pe timp de noapte, furtunile sau viscolele, copiii care aleargă pe stradă, animalele de companie, lucrările rutiere etc. Măsura în care un sistem IA poate gestiona în mod fiabil și sigur o gamă largă de condiții reflectă nivelul de anticipare luat în calcul de specialistul în știința datelor sau de dezvoltatorul IA în timpul proiectării ori testării sistemului.  

> [🎥 Faceți clic aici pentru a viziona videoclipul: Fiabilitatea și siguranța în IA](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Incluziune

Sistemele IA ar trebui proiectate astfel încât să implice și să sprijine pe toată lumea. Atunci când proiectează și implementează sisteme IA, specialiștii în știința datelor și dezvoltatorii IA identifică și elimină potențialele bariere din sistem, care ar putea exclude oamenii fără intenție. De exemplu, în întreaga lume există un miliard de persoane cu dizabilități. Datorită progreselor IA, acestea pot accesa mai ușor, în viața de zi cu zi, o gamă largă de informații și oportunități. Eliminarea barierelor creează oportunități de inovare și de dezvoltare a unor produse IA cu experiențe mai bune, de care să beneficieze toată lumea. 

> [🎥 Faceți clic aici pentru a viziona videoclipul: Incluziunea în IA](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Securitate și confidențialitate 

Sistemele IA ar trebui să fie sigure și să respecte confidențialitatea oamenilor. Oamenii au mai puțină încredere în sistemele care le pun în pericol confidențialitatea, informațiile sau viața. Atunci când antrenăm modele de învățare automată, folosim date pentru a obține cele mai bune rezultate. În acest proces, trebuie să luăm în considerare originea și integritatea datelor. De exemplu, au fost datele furnizate de utilizatori sau erau disponibile public? Apoi, în timp ce lucrăm cu datele, este esențial să dezvoltăm sisteme IA care pot proteja informațiile confidențiale și rezista atacurilor. Pe măsură ce IA devine tot mai răspândită, protejarea confidențialității și securizarea informațiilor personale și de afaceri importante devin tot mai esențiale și mai complexe. Problemele de confidențialitate și securitate a datelor necesită o atenție deosebită în cazul IA, deoarece accesul la date este esențial pentru ca sistemele IA să facă predicții și să ia decizii exacte și bine fundamentate despre oameni. 

> [🎥 Faceți clic aici pentru a viziona videoclipul: Securitatea în IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Ca industrie, am făcut progrese semnificative în domeniul confidențialității și securității, impulsionate în mare măsură de reglementări precum GDPR (Regulamentul general privind protecția datelor). 
- Totuși, în cazul sistemelor IA, trebuie să recunoaștem tensiunea dintre nevoia de mai multe date personale, pentru a face sistemele mai personalizate și mai eficiente, și protejarea confidențialității. 
- Așa cum s-a întâmplat la apariția computerelor conectate la internet, observăm și o creștere accentuată a numărului de probleme de securitate asociate IA. 
- În același timp, am văzut că IA este folosită pentru a îmbunătăți securitatea. De exemplu, în prezent, majoritatea programelor antivirus moderne se bazează pe euristici IA. 
- Trebuie să ne asigurăm că procesele noastre de știința datelor se îmbină armonios cu cele mai recente practici de confidențialitate și securitate. 


### Transparență
Sistemele IA ar trebui să fie ușor de înțeles. O parte esențială a transparenței constă în explicarea comportamentului sistemelor IA și al componentelor acestora. Pentru a înțelege mai bine sistemele IA, părțile interesate trebuie să priceapă cum și de ce funcționează acestea, astfel încât să poată identifica eventualele probleme de performanță, preocupări legate de siguranță și confidențialitate, prejudecăți, practici de excludere sau rezultate neintenționate. De asemenea, credem că persoanele care folosesc sisteme IA ar trebui să comunice deschis și onest când, de ce și cum aleg să le implementeze, precum și care sunt limitările sistemelor pe care le folosesc. De exemplu, dacă o bancă folosește un sistem IA pentru a-și susține deciziile privind împrumuturile acordate clienților, este important să analizeze rezultatele și să înțeleagă ce date influențează recomandările sistemului. Guvernele încep să reglementeze IA în diverse industrii, așa că specialiștii în știința datelor și organizațiile trebuie să explice dacă un sistem IA respectă cerințele de reglementare, mai ales atunci când rezultatul este nedorit. 

> [🎥 Faceți clic aici pentru a viziona videoclipul: Transparența în IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Deoarece sistemele IA sunt atât de complexe, este greu să înțelegem cum funcționează și cum să interpretăm rezultatele. 
- Această lipsă de înțelegere afectează modul în care sunt gestionate, operaționalizate și documentate aceste sisteme. 
- Mai important, această lipsă de înțelegere afectează deciziile luate pe baza rezultatelor produse de aceste sisteme. 

### Responsabilitate 
 
Persoanele care proiectează și implementează sisteme IA trebuie să răspundă pentru modul în care funcționează sistemele lor. Responsabilitatea este deosebit de importantă în cazul tehnologiilor utilizate în situații sensibile, precum recunoașterea facială. Recent, cererea de tehnologii de recunoaștere facială a crescut, în special din partea organizațiilor de aplicare a legii, care văd potențialul acestei tehnologii în utilizări precum găsirea copiilor dispăruți. Cu toate acestea, guvernele ar putea folosi aceste tehnologii pentru a pune în pericol libertățile fundamentale ale cetățenilor, de exemplu, permițând supravegherea continuă a anumitor persoane. Prin urmare, specialiștii în știința datelor și organizațiile trebuie să răspundă pentru impactul sistemelor lor IA asupra indivizilor și societății.

[![Un cercetător de frunte în domeniul IA avertizează asupra supravegherii în masă prin recunoaștere facială](../../../../translated_images/ro/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Faceți clic pe imaginea de mai sus pentru a viziona videoclipul: Avertismente privind supravegherea în masă prin recunoaștere facială 

În cele din urmă, una dintre cele mai importante întrebări pentru generația noastră, prima care aduce IA în societate, este cum să ne asigurăm că sistemele informatice vor rămâne responsabile față de oameni și că persoanele care proiectează sisteme informatice vor răspunde în fața tuturor celorlalți.

## Evaluarea impactului 

Înainte de a antrena un model de învățare automată, este important să realizați o evaluare a impactului pentru a înțelege scopul sistemului IA, utilizarea preconizată, locul în care va fi implementat și persoanele care vor interacționa cu sistemul. Aceste informații sunt utile pentru evaluator(ii) sau testerii care evaluează sistemul, ajutându-i să știe ce factori trebuie să ia în considerare atunci când identifică riscurile potențiale și consecințele preconizate.

Iată câteva domenii de interes atunci când realizați o evaluare a impactului:

* **Impactul negativ asupra persoanelor**.  Este esențial să cunoașteți orice restricții sau cerințe, utilizări neacceptate ori limitări cunoscute care împiedică performanța sistemului, pentru a vă asigura că acesta nu este folosit într-un mod care ar putea dăuna persoanelor.
* **Cerințe privind datele**.  Înțelegerea modului și a locului în care sistemul va folosi datele le permite evaluatorilor să identifice cerințele privind datele de care ar trebui să țineți cont, (de exemplu, reglementările privind datele din GDPR sau HIPAA). În plus, analizați dacă sursa sau cantitatea de date este suficientă pentru antrenare.
* **Rezumatul impactului**.  Întocmiți o listă cu potențialele prejudicii care ar putea apărea în urma utilizării sistemului. Pe parcursul ciclului de viață al ML, verificați dacă problemele identificate sunt atenuate sau soluționate.
* **Obiective aplicabile** pentru fiecare dintre cele șase principii fundamentale. Evaluați dacă obiectivele fiecărui principiu sunt îndeplinite și dacă există lacune.


## Depanarea cu IA responsabilă  

La fel ca depanarea unei aplicații software, depanarea unui sistem IA este un proces necesar pentru identificarea și soluționarea problemelor din sistem. Există mulți factori care pot face ca un model să nu funcționeze conform așteptărilor sau în mod responsabil. Majoritatea valorilor tradiționale de performanță a modelelor sunt agregări cantitative ale performanței, insuficiente pentru a analiza modul în care un model încalcă principiile IA responsabile. În plus, un model de învățare automată este o cutie neagră, ceea ce face dificilă înțelegerea factorilor care îi determină rezultatul sau explicarea greșelilor pe care le face. Mai târziu, în acest curs, vom învăța să folosim tabloul de bord IA responsabilă pentru a ajuta la depanarea sistemelor IA. Tabloul de bord le oferă specialiștilor în știința datelor și dezvoltatorilor IA un instrument cuprinzător pentru a efectua:

* **Analiza erorilor**.  Identificarea distribuției erorilor modelului, care poate afecta echitatea sau fiabilitatea sistemului.
* **Prezentarea generală a modelului**. Descoperirea diferențelor dintre performanța modelului pentru diferite grupuri de date.
* **Analiza datelor**.  Înțelegerea distribuției datelor și identificarea potențialelor prejudecăți din date, care ar putea cauza probleme de echitate, incluziune și fiabilitate.
* **Interpretabilitatea modelului**. Înțelegerea factorilor care afectează sau influențează predicțiile modelului. Acest lucru ajută la explicarea comportamentului modelului, aspect important pentru transparență și responsabilitate.


## 🚀 Provocare 
 
Pentru a preveni apariția prejudiciilor încă de la început, ar trebui să: 

- asigurăm diversitatea experiențelor și perspectivelor în rândul persoanelor care lucrează la sisteme 
- investim în seturi de date care reflectă diversitatea societății noastre 
- dezvoltăm metode mai bune de detectare și corectare a IA iresponsabile pe tot parcursul ciclului de viață al învățării automate, atunci când aceasta apare 

Gândiți-vă la scenarii din viața reală în care lipsa de fiabilitate a unui model este evidentă în timpul construirii și utilizării acestuia. Ce altceva ar trebui să luăm în considerare? 

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Recapitulare și studiu individual 
 
În această lecție, ați învățat câteva noțiuni de bază despre conceptele de echitate și lipsă de echitate în învățarea automată.  
 
Urmăriți acest atelier pentru a aprofunda subiectele: 

- În căutarea IA responsabile: transpunerea principiilor în practică, de Besmira Nushi, Mehrnoosh Sameki și Amit Sharma

[![Responsible AI Toolbox: un cadru open-source pentru dezvoltarea unei inteligențe artificiale responsabile](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Faceți clic pe imaginea de mai sus pentru a viziona videoclipul: RAI Toolbox: un cadru open-source pentru dezvoltarea unei inteligențe artificiale responsabile, de Besmira Nushi, Mehrnoosh Sameki și Amit Sharma

De asemenea, citiți: 

- Centrul de resurse Microsoft pentru IA responsabilă: [Resurse pentru IA responsabilă – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupul de cercetare FATE al Microsoft: [FATE: echitate, responsabilitate, transparență și etică în IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Depozitul GitHub Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Aflați despre instrumentele Azure Machine Learning pentru asigurarea echității:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Temă

[Explorați RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->