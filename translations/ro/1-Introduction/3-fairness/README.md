# Crearea de soluții de învățare automată cu IA responsabilă
 
![Rezumat al IA responsabile în învățarea automată, sub formă de sketchnote](../../../../translated_images/ro/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote de [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introducere

În această programă, vei începe să descoperi cum învățarea automată ne influențează și ne poate influența viața de zi cu zi. Chiar și acum, sistemele și modelele sunt implicate în luarea zilnică a deciziilor, de exemplu în diagnosticarea bolilor, aprobarea împrumuturilor sau detectarea fraudelor. Prin urmare, este important ca aceste modele să funcționeze bine și să ofere rezultate de încredere. La fel ca orice aplicație software, sistemele de IA pot să nu îndeplinească așteptările sau să aibă rezultate nedorite. De aceea, este esențial să putem înțelege și explica comportamentul unui model de IA. 

Imaginează-ți ce s-ar putea întâmpla dacă datele folosite pentru a construi aceste modele nu includ anumite grupuri demografice, de exemplu în funcție de rasă, gen, opinie politică sau religie, ori dacă acestea sunt reprezentate disproporționat. Ce se întâmplă dacă rezultatul modelului este interpretat astfel încât să favorizeze un anumit grup demografic? Care sunt consecințele pentru aplicație? În plus, ce se întâmplă când modelul produce un rezultat negativ și dăunează oamenilor? Cine răspunde pentru comportamentul sistemelor de IA? Acestea sunt câteva dintre întrebările pe care le vom explora în această programă. 

În această lecție, vei: 

- Înțelege mai bine importanța echității în învățarea automată și prejudiciile asociate lipsei de echitate.
- Te familiariza cu practica de a explora valorile aberante și situațiile neobișnuite pentru a asigura fiabilitatea și siguranța.
- Înțelege necesitatea de a le oferi tuturor oportunități prin proiectarea unor sisteme incluzive.
- Explora importanța protejării confidențialității și securității datelor și a oamenilor.
- Înțelege importanța unei abordări de tip „cutie de sticlă” pentru explicarea comportamentului modelelor de IA.
- Ține cont de faptul că responsabilitatea este esențială pentru a construi încrederea în sistemele de IA.

## Cerințe preliminare

Ca cerință preliminară, parcurge Learn Path „Principiile IA responsabile” și urmărește videoclipul de mai jos despre acest subiect:

Află mai multe despre IA responsabilă urmând această [rută de învățare](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Abordarea Microsoft privind IA responsabilă](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Fă clic pe imaginea de mai sus pentru a viziona videoclipul: Abordarea Microsoft privind IA responsabilă

## Echitate

Sistemele de IA ar trebui să îi trateze pe toți în mod echitabil și să evite să afecteze diferit grupuri de oameni aflați în situații similare. De exemplu, atunci când sistemele de IA oferă recomandări privind tratamente medicale, cereri de împrumut sau angajare, acestea ar trebui să facă aceleași recomandări tuturor persoanelor cu simptome, situații financiare sau calificări profesionale similare. Fiecare dintre noi, ca om, poartă cu sine prejudecăți moștenite, care ne influențează deciziile și acțiunile. Aceste prejudecăți pot fi prezente în datele pe care le folosim pentru a antrena sistemele de IA. Uneori, astfel de manipulări pot avea loc neintenționat. Adesea este dificil să ne dăm seama în mod conștient când introducem prejudecăți în date. 

**“Nedreptatea”** include efecte negative sau „prejudicii” pentru un grup de persoane, cum ar fi cele definite în funcție de rasă, gen, vârstă sau dizabilitate. Principalele prejudicii asociate echității pot fi clasificate astfel: 

- **Alocare**, dacă, de exemplu, este favorizat un gen sau un grup etnic în detrimentul altuia.
- **Calitatea serviciului**. Dacă antrenezi modelul pe date pentru un singur scenariu specific, în timp ce realitatea este mult mai complexă, serviciul va avea performanțe slabe. De exemplu, un dozator de săpun lichid care nu reușea să detecteze persoanele cu pielea închisă la culoare. [Referință](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Denigrare**. A critica și a eticheta în mod nedrept un lucru sau o persoană. De exemplu, o tehnologie de etichetare a imaginilor a etichetat în mod infam imagini cu persoane cu pielea închisă la culoare drept imagini cu gorile.
- **Supra- sau subreprezentare**. Ideea este că un anumit grup nu este văzut într-o anumită profesie, iar orice serviciu sau funcție care continuă să promoveze acest lucru contribuie la prejudicii.
- **Stereotipizare**. Asocierea unui anumit grup cu atribute prestabilite. De exemplu, un sistem de traducere lingvistică între engleză și turcă poate produce inexactități din cauza cuvintelor cu asocieri stereotipe legate de gen.

![traducere în turcă](../../../../translated_images/ro/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> traducere în turcă

![traducere înapoi în engleză](../../../../translated_images/ro/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> traducere înapoi în engleză

Atunci când proiectăm și testăm sisteme de IA, trebuie să ne asigurăm că acestea sunt echitabile și nu sunt programate să ia decizii părtinitoare sau discriminatorii, decizii pe care nici oamenii nu au voie să le ia. Asigurarea echității în IA și învățarea automată rămâne o provocare sociotehnică complexă. 

### Fiabilitate și siguranță

Pentru a câștiga încrederea oamenilor, sistemele de IA trebuie să fie fiabile, sigure și consecvente în condiții normale și neașteptate. Este important să știm cum se vor comporta sistemele de IA într-o varietate de situații, mai ales în cazurile atipice. Atunci când construim soluții de IA, trebuie să acordăm o atenție deosebită modului în care acestea vor gestiona o gamă largă de circumstanțe pe care le-ar putea întâlni. De exemplu, o mașină autonomă trebuie să acorde prioritate siguranței oamenilor. Prin urmare, IA care controlează mașina trebuie să ia în considerare toate scenariile posibile, cum ar fi deplasarea pe timp de noapte, furtunile sau viscolele, copiii care aleargă pe stradă, animalele de companie, lucrările rutiere etc. Măsura în care un sistem de IA poate gestiona în mod fiabil și sigur o gamă largă de condiții reflectă cât de bine au anticipat aceste situații specialistul în știința datelor sau dezvoltatorul de IA în timpul proiectării și testării sistemului.  

> [🎥 Fă clic aici pentru a viziona videoclipul: Fiabilitate și siguranță în IA](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Incluziune

Sistemele de IA ar trebui proiectate astfel încât să implice și să sprijine pe toată lumea. Atunci când proiectează și implementează sisteme de IA, specialiștii în știința datelor și dezvoltatorii de IA identifică și elimină potențialele bariere din sistem care ar putea exclude oamenii în mod neintenționat. De exemplu, în întreaga lume există un miliard de persoane cu dizabilități. Datorită progreselor în IA, acestea pot accesa mai ușor o gamă largă de informații și oportunități în viața de zi cu zi. Eliminarea barierelor creează oportunități de inovare și de dezvoltare a unor produse de IA care oferă experiențe mai bune și sunt benefice pentru toată lumea. 

> [🎥 Fă clic aici pentru a viziona videoclipul: Incluziunea în IA](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Securitate și confidențialitate 

Sistemele de IA ar trebui să fie sigure și să respecte confidențialitatea oamenilor. Oamenii au mai puțină încredere în sistemele care le pun în pericol confidențialitatea, informațiile sau viața. Atunci când antrenăm modele de învățare automată, ne bazăm pe date pentru a obține cele mai bune rezultate. În acest proces, trebuie să luăm în considerare proveniența și integritatea datelor. De exemplu, au fost datele trimise de utilizatori sau erau disponibile public? Apoi, în timp ce lucrăm cu datele, este esențial să dezvoltăm sisteme de IA care pot proteja informațiile confidențiale și rezista atacurilor. Pe măsură ce IA devine tot mai răspândită, protejarea confidențialității și securizarea informațiilor personale și comerciale importante devin tot mai esențiale și mai complexe. Problemele legate de confidențialitate și securitatea datelor necesită o atenție deosebită în cazul IA, deoarece accesul la date este esențial pentru ca sistemele de IA să facă predicții și să ia decizii corecte și informate despre oameni. 

> [🎥 Fă clic aici pentru a viziona videoclipul: Securitatea în IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Ca industrie, am făcut progrese semnificative în domeniul confidențialității și securității, impulsionate în mare măsură de reglementări precum GDPR (Regulamentul general privind protecția datelor). 
- Totuși, în cazul sistemelor de IA trebuie să recunoaștem tensiunea dintre nevoia de mai multe date personale pentru a face sistemele mai personalizate și mai eficiente și protejarea confidențialității. 
- La fel cum s-a întâmplat odată cu apariția computerelor conectate la internet, observăm și acum o creștere semnificativă a numărului de probleme de securitate asociate IA. 
- În același timp, am văzut că IA este folosită pentru a îmbunătăți securitatea. De exemplu, în prezent, majoritatea programelor antivirus moderne folosesc euristici bazate pe IA. 
- Trebuie să ne asigurăm că procesele noastre de știința datelor se îmbină armonios cu cele mai recente practici de confidențialitate și securitate. 


### Transparență
Sistemele de IA ar trebui să fie ușor de înțeles. O parte esențială a transparenței constă în explicarea comportamentului sistemelor de IA și al componentelor acestora. Pentru a înțelege mai bine sistemele de IA, părțile interesate trebuie să priceapă cum și de ce funcționează acestea, astfel încât să poată identifica potențialele probleme de performanță, preocupări legate de siguranță și confidențialitate, prejudecăți, practici de excludere sau rezultate neintenționate. De asemenea, considerăm că utilizatorii sistemelor de IA ar trebui să comunice cu onestitate și deschidere când, de ce și cum aleg să le implementeze, precum și care sunt limitările sistemelor pe care le folosesc. De exemplu, dacă o bancă folosește un sistem de IA pentru a-și susține deciziile privind acordarea de împrumuturi clienților, este important să examineze rezultatele și să înțeleagă ce date influențează recomandările sistemului. Guvernele încep să reglementeze IA în diverse industrii, așadar specialiștii în știința datelor și organizațiile trebuie să explice dacă un sistem de IA respectă cerințele de reglementare, mai ales atunci când apare un rezultat nedorit. 

> [🎥 Fă clic aici pentru a viziona videoclipul: Transparența în IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Deoarece sistemele de IA sunt atât de complexe, este dificil să înțelegem cum funcționează și să interpretăm rezultatele. 
- Această lipsă de înțelegere influențează modul în care sunt gestionate, operaționalizate și documentate aceste sisteme. 
- Mai important, această lipsă de înțelegere influențează deciziile luate pe baza rezultatelor generate de aceste sisteme. 

### Responsabilitate 
 
Persoanele care proiectează și implementează sisteme de IA trebuie să răspundă pentru modul în care funcționează acestea. Responsabilitatea este deosebit de importantă în cazul tehnologiilor cu utilizări sensibile, precum recunoașterea facială. În ultima vreme, cererea pentru tehnologia de recunoaștere facială a crescut, mai ales în rândul organizațiilor de aplicare a legii, care văd potențialul acesteia în utilizări precum găsirea copiilor dispăruți. Totuși, aceste tehnologii ar putea fi folosite de un guvern pentru a pune în pericol libertățile fundamentale ale cetățenilor, de exemplu permițând supravegherea continuă a anumitor persoane. Prin urmare, specialiștii în știința datelor și organizațiile trebuie să fie responsabili pentru impactul sistemelor lor de IA asupra indivizilor și societății.

[![Un cercetător de frunte în domeniul IA avertizează asupra supravegherii în masă prin recunoaștere facială](../../../../translated_images/ro/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Fă clic pe imaginea de mai sus pentru a viziona videoclipul: Avertismente privind supravegherea în masă prin recunoaștere facială 

În cele din urmă, una dintre cele mai importante întrebări pentru generația noastră — prima generație care aduce IA în societate — este cum ne asigurăm că sistemele informatice vor răspunde în continuare în fața oamenilor și că persoanele care le proiectează vor răspunde în fața tuturor celorlalți.

## Evaluarea impactului 

Înainte de a antrena un model de învățare automată, este important să efectuăm o evaluare a impactului pentru a înțelege scopul sistemului de IA, utilizarea intenționată, locul în care va fi implementat și cine va interacționa cu sistemul. Aceste informații îi ajută pe evaluator(i) sau pe testeri să știe ce factori trebuie să ia în considerare atunci când identifică riscurile potențiale și consecințele preconizate.

Iată câteva aspecte care trebuie analizate în cadrul unei evaluări a impactului:

* **Impactul negativ asupra indivizilor**.  Este esențial să se cunoască toate restricțiile sau cerințele, utilizările nesusținute și limitările cunoscute care împiedică performanța sistemului, pentru a se asigura că acesta nu este folosit într-un mod care ar putea dăuna oamenilor.
* **Cerințe privind datele**.  Înțelegerea modului și locului în care sistemul va folosi datele le permite evaluatorilor să analizeze cerințele privind datele de care ar trebui să țină cont (de exemplu, reglementările GDPR sau HIPAA privind datele). În plus, trebuie să se examineze dacă sursa sau cantitatea de date este suficientă pentru antrenare.
* **Rezumatul impactului**.  Întocmește o listă cu potențialele prejudicii care ar putea rezulta din utilizarea sistemului. Pe parcursul ciclului de viață al ML, verifică dacă problemele identificate sunt atenuate sau abordate.
* **Obiective aplicabile** pentru fiecare dintre cele șase principii fundamentale. Evaluează dacă obiectivele fiecărui principiu sunt îndeplinite și dacă există lacune.


## Depanarea cu ajutorul IA responsabile  

La fel ca depanarea unei aplicații software, depanarea unui sistem de IA este un proces necesar pentru identificarea și rezolvarea problemelor din sistem. Există mulți factori care pot face ca un model să nu funcționeze așa cum era de așteptat sau într-un mod responsabil. Majoritatea indicatorilor tradiționali de performanță a modelelor sunt valori agregate cantitative, insuficiente pentru a analiza modul în care un model încalcă principiile IA responsabile. În plus, un model de învățare automată este o cutie neagră, ceea ce face dificilă înțelegerea factorilor care determină rezultatul său sau explicarea unei greșeli. Mai târziu, în acest curs, vom învăța cum să folosim tabloul de bord Responsible AI pentru a depana sistemele de IA. Tabloul de bord oferă specialiștilor în știința datelor și dezvoltatorilor de IA un instrument cuprinzător pentru a efectua:

* **Analiza erorilor**.  Pentru a identifica distribuția erorilor modelului care pot afecta echitatea sau fiabilitatea sistemului.
* **Prezentarea generală a modelului**. Pentru a descoperi disparitățile de performanță ale modelului între diferite grupuri de date.
* **Analiza datelor**.  Pentru a înțelege distribuția datelor și a identifica eventualele prejudecăți din date care ar putea cauza probleme de echitate, incluziune și fiabilitate.
* **Interpretabilitatea modelului**. Pentru a înțelege ce afectează sau influențează predicțiile modelului. Acest lucru ajută la explicarea comportamentului modelului, aspect important pentru transparență și responsabilitate.


## 🚀 Provocare 
 
Pentru a preveni apariția prejudiciilor încă de la început, ar trebui să: 

- ne asigurăm că printre persoanele care lucrează la sisteme există o diversitate de experiențe și perspective 
- investim în seturi de date care reflectă diversitatea societății noastre 
- dezvoltăm metode mai bune, aplicabile pe tot parcursul ciclului de viață al învățării automate, pentru a detecta și corecta IA iresponsabilă atunci când apare 

Gândește-te la scenarii din viața reală în care lipsa de fiabilitate a unui model este evidentă în construirea și utilizarea acestuia. Ce altceva ar trebui să luăm în considerare? 

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Recapitulare și studiu individual 
 
În această lecție, ai învățat câteva noțiuni de bază despre conceptele de echitate și lipsă de echitate în învățarea automată.  
 
Urmărește acest atelier pentru a aprofunda subiectele: 

- În căutarea IA responsabile: de la principii la practică, de Besmira Nushi, Mehrnoosh Sameki și Amit Sharma

[![Responsible AI Toolbox: un cadru open-source pentru dezvoltarea inteligenței artificiale responsabile](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Faceți clic pe imaginea de mai sus pentru a viziona un videoclip: RAI Toolbox: un cadru open-source pentru dezvoltarea inteligenței artificiale responsabile, de Besmira Nushi, Mehrnoosh Sameki și Amit Sharma

De asemenea, citiți: 

- Centrul de resurse RAI al Microsoft: [Resurse pentru inteligența artificială responsabilă – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupul de cercetare FATE al Microsoft: [FATE: Echitate, responsabilitate, transparență și etică în IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Depozitul GitHub Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Citiți despre instrumentele Azure Machine Learning pentru asigurarea echității:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Temă

[Explorați RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->