# Postscript: Depanarea modelelor în învățarea automată folosind componentele tabloului de bord Responsible AI
 

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/)
 
## Introducere

Învățarea automată ne influențează viața de zi cu zi. Inteligența artificială își face loc în unele dintre cele mai importante sisteme care ne afectează atât pe noi, ca indivizi, cât și societatea, în domenii precum sănătatea, finanțele, educația și ocuparea forței de muncă. De exemplu, sistemele și modelele sunt implicate în sarcini cotidiene de luare a deciziilor, precum diagnosticarea bolilor sau detectarea fraudelor. În consecință, progresele în IA, împreună cu adoptarea accelerată a acesteia, sunt însoțite de așteptări sociale în continuă schimbare și de reglementări tot mai numeroase. Vedem constant situații în care sistemele de IA nu îndeplinesc așteptările; acestea scot la iveală provocări noi, iar guvernele încep să reglementeze soluțiile de IA. Prin urmare, este important ca aceste modele să fie analizate pentru a oferi tuturor rezultate echitabile, fiabile, incluzive, transparente și responsabile.

În acest curriculum, vom analiza instrumente practice care pot fi folosite pentru a evalua dacă un model are probleme legate de IA responsabilă. Tehnicile tradiționale de depanare a învățării automate se bazează, de regulă, pe calcule cantitative, precum acuratețea agregată sau pierderea medie a erorii. Imaginați-vă ce se poate întâmpla când datele folosite pentru a construi aceste modele nu includ anumite categorii demografice, precum cele definite de rasă, gen, opinii politice sau religie, ori reprezintă în mod disproporționat astfel de categorii. Dar dacă rezultatul modelului este interpretat în favoarea unei anumite categorii demografice? Acest lucru poate duce la o suprareprezentare sau subreprezentare a acestor grupuri definite de caracteristici sensibile, provocând probleme de echitate, incluziune sau fiabilitate ale modelului. Un alt factor este că modelele de învățare automată sunt considerate cutii negre, ceea ce face dificilă înțelegerea și explicarea factorilor care determină predicția unui model. Toate acestea sunt provocări cu care se confruntă specialiștii în știința datelor și dezvoltatorii de IA atunci când nu au instrumente adecvate pentru a depana și evalua echitatea sau fiabilitatea unui model.

În această lecție, veți învăța să depanați modelele folosind:

-	**Analiza erorilor**: identificați unde în distribuția datelor există rate ridicate de eroare ale modelului.
-	**Prezentarea generală a modelului**: efectuați analize comparative între cohorte de date diferite pentru a descoperi discrepanțe între valorile de performanță ale modelului.
-	**Analiza datelor**: investigați unde datele ar putea fi suprareprezentate sau subreprezentate, ceea ce poate determina modelul să favorizeze un grup demografic în detrimentul altuia.
-	**Importanța caracteristicilor**: înțelegeți care caracteristici determină predicțiile modelului la nivel global sau local.

## Condiție prealabilă

Ca pregătire, parcurgeți materialul de recapitulare [Instrumente Responsible AI pentru dezvoltatori](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF despre instrumentele Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analiza erorilor

Valorile tradiționale de performanță a modelului folosite pentru măsurarea acurateței se bazează în principal pe calcule ale predicțiilor corecte față de cele incorecte. De exemplu, se poate considera că un model are performanțe bune dacă este precis în 89% din cazuri și are o pierdere a erorii de 0,001. Erorile nu sunt adesea distribuite uniform în setul de date subiacent. Puteți obține un scor de acuratețe a modelului de 89%, dar să descoperiți că există regiuni diferite ale datelor în care modelul greșește în 42% din cazuri. Consecințele acestor tipare de eșec pentru anumite grupuri de date pot duce la probleme de echitate sau fiabilitate. Este esențial să înțelegeți zonele în care modelul funcționează bine și pe cele în care nu funcționează bine. Regiunile de date în care modelul înregistrează un număr mare de inexactități se pot dovedi a corespunde unui grup demografic important.  

![Analizați și depanați erorile modelului](../../../../translated_images/ro/ea-error-distribution.117452e1177c1dd8.webp)

Componenta Analiza erorilor din tabloul de bord RAI ilustrează, printr-o vizualizare sub formă de arbore, modul în care eșecurile modelului sunt distribuite între diverse cohorte. Aceasta este utilă pentru identificarea caracteristicilor sau zonelor în care setul de date are o rată ridicată de eroare. Observând de unde provin majoritatea inexactităților modelului, puteți începe să investigați cauza principală. De asemenea, puteți crea cohorte de date pentru analiză. Aceste cohorte facilitează procesul de depanare, ajutându-vă să determinați de ce modelul funcționează bine într-o cohortă, dar dă rezultate eronate în alta.   

![Analiza erorilor](../../../../translated_images/ro/ea-error-cohort.6886209ea5d438c4.webp)

Indicatorii vizuali de pe harta arborescentă ajută la localizarea mai rapidă a zonelor cu probleme. De exemplu, cu cât nuanța de roșu a unui nod al arborelui este mai închisă, cu atât rata de eroare este mai mare.  

Harta termică este o altă funcționalitate de vizualizare pe care utilizatorii o pot folosi pentru a investiga rata de eroare folosind una sau două caracteristici și pentru a identifica factorii care contribuie la erorile modelului în întregul set de date sau în anumite cohorte.

![Hartă termică pentru analiza erorilor](../../../../translated_images/ro/ea-heatmap.8d27185e28cee383.webp)

Folosiți analiza erorilor atunci când trebuie să:

* Înțelegeți în profunzime cum sunt distribuite eșecurile modelului în setul de date și de-a lungul mai multor dimensiuni de intrare și caracteristici.
* Descompuneți valorile agregate de performanță pentru a descoperi automat cohorte cu erori și a vă orienta măsurile de remediere specifice.

## Prezentarea generală a modelului

Evaluarea performanței unui model de învățare automată necesită înțelegerea cuprinzătoare a comportamentului său. Acest lucru se poate obține examinând mai multe valori, precum rata de eroare, acuratețea, rata de regăsire, precizia sau MAE (Eroarea medie absolută) pentru a identifica discrepanțe între valorile de performanță. O valoare de performanță poate părea excelentă, dar o altă valoare poate scoate la iveală inexactități. În plus, compararea valorilor pentru a identifica discrepanțe în întregul set de date sau între cohorte ajută la evidențierea zonelor în care modelul funcționează bine sau nu. Acest lucru este deosebit de important pentru a observa performanța modelului în cazul caracteristicilor sensibile, comparativ cu cele nesensibile (de exemplu, rasa, genul sau vârsta pacientului) și pentru a descoperi posibila lipsă de echitate a modelului. De exemplu, descoperirea faptului că modelul produce mai multe erori într-o cohortă cu caracteristici sensibile poate indica o posibilă lipsă de echitate a modelului.

Componenta Prezentarea generală a modelului din tabloul de bord RAI nu ajută doar la analizarea valorilor de performanță pentru reprezentarea datelor într-o cohortă, ci le oferă utilizatorilor și posibilitatea de a compara comportamentul modelului între cohorte diferite.

![Cohorte ale setului de date – prezentarea generală a modelului în tabloul de bord RAI](../../../../translated_images/ro/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Funcționalitatea de analiză bazată pe caracteristici a componentei le permite utilizatorilor să restrângă subgrupurile de date din cadrul unei anumite caracteristici pentru a identifica anomalii la un nivel detaliat. De exemplu, tabloul de bord poate genera automat cohorte pentru o caracteristică selectată de utilizator (de exemplu, *"time_in_hospital < 3"* sau *"time_in_hospital >= 7"*). Astfel, utilizatorul poate izola o anumită caracteristică dintr-un grup mai mare de date pentru a vedea dacă aceasta influențează în mod decisiv rezultatele eronate ale modelului.

![Cohorte de caracteristici – prezentarea generală a modelului în tabloul de bord RAI](../../../../translated_images/ro/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Componenta Prezentarea generală a modelului acceptă două categorii de valori ale discrepanțelor:

**Discrepanțe în performanța modelului**: Aceste seturi de valori calculează discrepanța (diferența) dintre valorile indicatorului de performanță selectat pentru diferite subgrupuri de date. Iată câteva exemple:

* Discrepanța ratei de acuratețe
* Discrepanța ratei de eroare
* Discrepanța preciziei
* Discrepanța ratei de regăsire
* Discrepanța erorii medii absolute (MAE)

**Discrepanța ratei de selecție**: Această valoare reprezintă diferența dintre ratele de selecție (predicție favorabilă) între subgrupuri. Un exemplu este discrepanța dintre ratele de aprobare a împrumuturilor. Rata de selecție reprezintă fracția punctelor de date din fiecare clasă clasificate ca 1 (în clasificarea binară) sau distribuția valorilor prezise (în regresie).

## Analiza datelor

> „Dacă torturezi datele suficient de mult, vor mărturisi orice” – Ronald Coase

Afirmația pare extremă, dar este adevărat că datele pot fi manipulate pentru a susține orice concluzie. Uneori, o astfel de manipulare se poate produce fără intenție. Ca oameni, avem cu toții prejudecăți și adesea ne este greu să ne dăm seama în mod conștient când introducem prejudecăți în date. Asigurarea echității în IA și învățarea automată rămâne o provocare complexă. 

Datele reprezintă un punct nevralgic major pentru valorile tradiționale de performanță a modelului. Puteți obține scoruri ridicate de acuratețe, dar acestea nu reflectă întotdeauna prejudecățile de fond din datele setului de date. De exemplu, dacă într-un set de date despre angajații unei companii femeile ocupă 27% dintre pozițiile executive, iar bărbații 73% dintre pozițiile de același nivel, un model de IA pentru publicitatea locurilor de muncă, antrenat pe aceste date, poate viza în principal un public masculin pentru posturile de conducere. Acest dezechilibru al datelor a influențat predicția modelului în favoarea unui gen. Situația evidențiază o problemă de echitate: modelul de IA este afectat de prejudecăți de gen.  

Componenta Analiza datelor din tabloul de bord RAI ajută la identificarea zonelor în care setul de date este suprareprezentat sau subreprezentat. Aceasta îi ajută pe utilizatori să diagnosticheze cauza principală a erorilor și a problemelor de echitate provocate de dezechilibrele datelor sau de lipsa reprezentării unui anumit grup de date. Utilizatorii pot astfel să vizualizeze seturile de date în funcție de rezultatele prezise și reale, grupurile de erori și anumite caracteristici. Uneori, descoperirea unui grup de date subreprezentat poate dezvălui și faptul că modelul nu învață eficient, ceea ce explică numărul mare de inexactități. Prejudecățile din datele unui model nu reprezintă doar o problemă de echitate, ci arată și că modelul nu este incluziv sau fiabil.

![Componenta Analiza datelor din tabloul de bord RAI](../../../../translated_images/ro/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Folosiți analiza datelor atunci când trebuie să:

* Explorați statisticile setului de date selectând filtre diferite pentru a împărți datele în funcție de dimensiuni diferite (cunoscute și ca cohorte).
* Înțelegeți distribuția setului de date între cohorte și grupuri de caracteristici diferite.
* Determinați dacă rezultatele referitoare la echitate, analiza erorilor și cauzalitate (obținute din alte componente ale tabloului de bord) sunt consecința distribuției setului de date.
* Decideți în ce zone trebuie colectate mai multe date pentru a remedia erorile cauzate de probleme de reprezentare, zgomot în etichete, zgomot în caracteristici, prejudecăți în etichete și factori similari.

## Interpretabilitatea modelului

Modelele de învățare automată tind să fie cutii negre. Poate fi dificil să înțelegem care caracteristici-cheie ale datelor determină predicția unui model. Este important să explicăm de ce un model face o anumită predicție. De exemplu, dacă un sistem de IA prezice că un pacient diabetic riscă să fie reinternat în spital în mai puțin de 30 de zile, acesta ar trebui să poată furniza date justificative care au condus la predicție. Indicatorii de susținere bazați pe date asigură transparența și îi ajută pe clinicieni sau pe reprezentanții spitalelor să ia decizii bine fundamentate. În plus, posibilitatea de a explica de ce un model a făcut o predicție pentru un anumit pacient asigură responsabilitatea în raport cu reglementările din domeniul sănătății. Atunci când folosiți modele de învățare automată în moduri care afectează viețile oamenilor, este esențial să înțelegeți și să explicați ce influențează comportamentul unui model. Explicabilitatea și interpretabilitatea modelului ajută la găsirea răspunsurilor la întrebări în scenarii precum:

* Depanarea modelului: De ce a făcut modelul meu această greșeală? Cum îmi pot îmbunătăți modelul?
* Colaborarea dintre oameni și IA: Cum pot înțelege și avea încredere în deciziile modelului?
* Conformitatea cu reglementările: Îndeplinește modelul meu cerințele legale?

Componenta Importanța caracteristicilor din tabloul de bord RAI vă ajută să depanați modelul și să înțelegeți cuprinzător cum face acesta predicții. Este, de asemenea, un instrument util pentru specialiștii în învățarea automată și factorii de decizie, care le permite să explice și să demonstreze ce caracteristici influențează comportamentul unui model în scopul conformității cu reglementările. Apoi, utilizatorii pot explora explicații atât globale, cât și locale pentru a valida caracteristicile care determină predicția modelului. Explicațiile globale enumeră principalele caracteristici care au influențat predicția generală a modelului. Explicațiile locale arată care caracteristici au determinat predicția modelului pentru un anumit caz. Posibilitatea de a evalua explicațiile locale este utilă și pentru depanarea sau auditarea unui anumit caz, ajutând la înțelegerea și interpretarea motivelor pentru care modelul a făcut o predicție corectă sau incorectă. 

![Componenta Importanța caracteristicilor din tabloul de bord RAI](../../../../translated_images/ro/9-feature-importance.cd3193b4bba3fd4b.webp)

* Explicații globale: De exemplu, ce caracteristici influențează comportamentul general al unui model care prezice reinternarea în spital a pacienților cu diabet?
* Explicații locale: De exemplu, de ce s-a prezis că un pacient diabetic cu vârsta de peste 60 de ani și cu internări anterioare va fi sau nu va fi reinternat în spital în următoarele 30 de zile?

În procesul de depanare, când examinați performanța unui model între cohorte diferite, Importanța caracteristicilor arată nivelul de impact pe care îl are o caracteristică în fiecare cohortă. Aceasta ajută la dezvăluirea anomaliilor prin compararea influenței pe care caracteristica o are asupra predicțiilor eronate ale modelului. Componenta Importanța caracteristicilor poate arăta ce valori ale unei caracteristici au influențat pozitiv sau negativ rezultatul modelului. De exemplu, dacă modelul a făcut o predicție incorectă, componenta vă permite să analizați în detaliu și să identificați caracteristicile sau valorile acestora care au determinat predicția. Acest nivel de detaliu ajută nu doar la depanare, ci asigură și transparență și responsabilitate în situațiile de audit. În cele din urmă, componenta vă poate ajuta să identificați probleme de echitate. De exemplu, dacă o caracteristică sensibilă, precum etnia sau genul, influențează puternic predicția modelului, acesta poate fi un semn al unor prejudecăți rasiale sau de gen în model.

![Importanța caracteristicilor](../../../../translated_images/ro/9-features-influence.3ead3d3f68a84029.webp)

Folosiți interpretabilitatea atunci când trebuie să:

* Determinați cât de fiabile sunt predicțiile sistemului de IA, înțelegând care caracteristici sunt cele mai importante pentru acestea.
* Abordați depanarea modelului înțelegându-l mai întâi și identificând dacă acesta folosește caracteristici relevante sau doar corelații false.
* Descoperiți posibilele surse de lipsă de echitate, înțelegând dacă modelul își bazează predicțiile pe caracteristici sensibile sau pe caracteristici puternic corelate cu acestea.
* Câștigați încrederea utilizatorilor în deciziile modelului generând explicații locale care să le ilustreze rezultatele.
* Finalizați un audit de reglementare al unui sistem de IA pentru a valida modelele și a monitoriza impactul deciziilor acestora asupra oamenilor.

## Concluzie

Toate componentele tabloului de bord RAI sunt instrumente practice care vă ajută să creați modele de învățare automată mai puțin dăunătoare și mai demne de încredere pentru societate. Acestea contribuie la prevenirea amenințărilor la adresa drepturilor omului, a discriminării sau excluderii anumitor grupuri de la oportunități în viață și a riscului de vătămare fizică sau psihologică. De asemenea, ajută la construirea încrederii în deciziile modelului, generând explicații locale care să le ilustreze rezultatele. Unele dintre posibilele prejudicii pot fi clasificate astfel:

- **Alocare**, de exemplu, dacă un gen sau o etnie este favorizat(ă) în detrimentul altuia/alteia.
- **Calitatea serviciilor**. Dacă antrenați modelul pentru un anumit scenariu, dar realitatea este mult mai complexă, serviciul va avea performanțe slabe.
- **Stereotipizare**. Asocierea unui anumit grup cu atribute prestabilite.
- **Denigrare**. A critica și a eticheta în mod nedrept un lucru sau o persoană.
- **Supra- sau subreprezentare**. Ideea este că un anumit grup nu este reprezentat într-o anumită profesie, iar orice serviciu sau funcție care continuă să promoveze acest lucru contribuie la prejudiciu.

### Tabloul de bord Azure RAI
 
[Tabloul de bord Azure RAI](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) este construit pe baza unor instrumente open-source dezvoltate de instituții și organizații academice de top, inclusiv Microsoft; acestea sunt esențiale pentru oamenii de știință specializați în date și dezvoltatorii de inteligență artificială, ajutându-i să înțeleagă mai bine comportamentul modelelor și să descopere și să atenueze problemele nedorite ale modelelor de inteligență artificială.

- Aflați cum să utilizați diferitele componente consultând documentația tabloului de bord RAI [documentația](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Consultați câteva [notebookuri demonstrative](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) pentru depanarea unor scenarii de inteligență artificială mai responsabilă în Azure Machine Learning. 
  
---
## 🚀 Provocare 
 
Pentru a preveni introducerea prejudecăților statistice sau a celor din date încă de la început, ar trebui să: 

- asigurăm diversitatea experiențelor și perspectivelor persoanelor care lucrează la sisteme 
- investim în seturi de date care reflectă diversitatea societății noastre 
- dezvoltăm metode mai bune de detectare și corectare a prejudecăților atunci când apar 

Gândiți-vă la situații din viața reală în care nedreptatea este evidentă în construirea și utilizarea modelelor. Ce altceva ar trebui să luăm în considerare? 

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/)
## Recapitulare și studiu individual 
 
În această lecție, ați învățat câteva instrumente practice pentru integrarea inteligenței artificiale responsabile în învățarea automată.  

Urmăriți acest atelier pentru a aprofunda subiectele: 

- Tabloul de bord Responsible AI: soluția completă pentru aplicarea practică a RAI, de Besmira Nushi și Mehrnoosh Sameki

[![Tabloul de bord Responsible AI: soluția completă pentru aplicarea practică a RAI](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Faceți clic pe imaginea de mai sus pentru a viziona videoclipul: Tabloul de bord Responsible AI: soluția completă pentru aplicarea practică a RAI, de Besmira Nushi și Mehrnoosh Sameki
 
Consultați următoarele materiale pentru a afla mai multe despre inteligența artificială responsabilă și despre cum să creați modele mai fiabile: 

- Instrumentele tabloului de bord RAI de la Microsoft pentru depanarea modelelor de învățare automată: [Resurse despre instrumentele Responsible AI](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Explorați setul de instrumente Responsible AI: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Centrul de resurse RAI al Microsoft: [Resurse Responsible AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupul de cercetare FATE al Microsoft: [FATE: Echitate, responsabilitate, transparență și etică în inteligența artificială – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Temă

[Explorați tabloul de bord RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->