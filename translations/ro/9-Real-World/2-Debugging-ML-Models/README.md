# Post-scriptum: depanarea modelelor în învățarea automată folosind componentele tabloului de bord Responsible AI
 

## [Chestionar înainte de lecție](https://ff-quizzes.netlify.app/en/ml/)
 
## Introducere

Învățarea automată ne influențează viața de zi cu zi. Inteligența artificială își face loc în unele dintre cele mai importante sisteme care ne afectează atât pe noi, ca indivizi, cât și societatea, de la sănătate, finanțe, educație și ocuparea forței de muncă. De exemplu, sistemele și modelele sunt implicate în sarcini zilnice de luare a deciziilor, precum diagnosticarea afecțiunilor sau detectarea fraudelor. În consecință, progresele în domeniul inteligenței artificiale, împreună cu adoptarea accelerată, sunt însoțite de așteptări sociale în continuă evoluție și de reglementări tot mai stricte ca răspuns la acestea. Observăm constant situații în care sistemele de inteligență artificială continuă să nu se ridice la nivelul așteptărilor; ele scot la iveală noi provocări, iar guvernele încep să reglementeze soluțiile de inteligență artificială. Prin urmare, este important ca aceste modele să fie analizate pentru a oferi tuturor rezultate echitabile, fiabile, incluzive, transparente și responsabile.

În acest curriculum, vom analiza instrumente practice care pot fi folosite pentru a evalua dacă un model are probleme legate de inteligența artificială responsabilă. Tehnicile tradiționale de depanare a învățării automate se bazează, de regulă, pe calcule cantitative, precum acuratețea agregată sau eroarea medie. Imaginați-vă ce se poate întâmpla atunci când datele pe care le folosiți pentru a construi aceste modele nu includ anumite categorii demografice, precum cele definite de rasă, gen, opinii politice sau religie, ori le reprezintă în mod disproporționat. Dar dacă rezultatul modelului este interpretat astfel încât să favorizeze o anumită categorie demografică? Acest lucru poate duce la supra- sau subreprezentarea acestor grupuri definite de caracteristici sensibile, generând probleme de echitate, incluziune sau fiabilitate ale modelului. Un alt factor este că modelele de învățare automată sunt considerate cutii negre, ceea ce face dificilă înțelegerea și explicarea factorilor care determină predicția unui model. Toate acestea sunt provocări cu care se confruntă specialiștii în știința datelor și dezvoltatorii de inteligență artificială atunci când nu dispun de instrumente adecvate pentru a depana și evalua echitatea sau fiabilitatea unui model.

În această lecție, veți învăța să vă depanați modelele folosind:

-	**Analiza erorilor**: identificați zonele din distribuția datelor în care modelul are rate mari de eroare.
-	**Prezentare generală a modelului**: efectuați analize comparative pentru diferite cohorte de date, ca să descoperiți disparități în valorile de performanță ale modelului.
-	**Analiza datelor**: investigați posibila supra- sau subreprezentare a datelor, care poate determina modelul să favorizeze o categorie demografică în detrimentul alteia.
-	**Importanța caracteristicilor**: înțelegeți care caracteristici determină predicțiile modelului la nivel global sau local.

## Cerințe preliminare

Ca material preliminar, parcurgeți recenzia [Instrumente Responsible AI pentru dezvoltatori](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF despre instrumentele Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analiza erorilor

Valorile tradiționale de performanță a modelului folosite pentru măsurarea acurateței sunt, în mare parte, calcule bazate pe predicții corecte și incorecte. De exemplu, un model cu o acuratețe de 89% și o eroare de 0,001 poate fi considerat performant. Erorile nu sunt adesea distribuite uniform în setul de date subiacent. Un model poate avea un scor de acuratețe de 89%, dar puteți descoperi că există regiuni diferite ale datelor în care modelul eșuează în 42% dintre cazuri. Consecințele acestor tipare de eșec pentru anumite grupuri de date pot duce la probleme de echitate sau fiabilitate. Este esențial să înțelegeți zonele în care modelul funcționează bine sau nu. Regiunile de date în care modelul are multe inexactități se pot dovedi a corespunde unei categorii demografice importante.  

![Analizați și depanați erorile modelului](../../../../translated_images/ro/ea-error-distribution.117452e1177c1dd8.webp)

Componenta Analiza erorilor din tabloul de bord RAI ilustrează, printr-o vizualizare arborescentă, modul în care eșecurile modelului sunt distribuite între diverse cohorte. Acest lucru este util pentru identificarea caracteristicilor sau zonelor din setul de date în care rata de eroare este ridicată. Observând de unde provin majoritatea inexactităților modelului, puteți începe să investigați cauza principală. De asemenea, puteți crea cohorte de date pentru analiză. Aceste cohorte de date ajută la depanare, pentru a determina de ce performanța modelului este bună într-o cohortă, dar deficitară în alta.   

![Analiza erorilor](../../../../translated_images/ro/ea-error-cohort.6886209ea5d438c4.webp)

Indicatorii vizuali din harta arborescentă ajută la localizarea mai rapidă a zonelor cu probleme. De exemplu, cu cât nuanța de roșu a unui nod din arbore este mai închisă, cu atât rata de eroare este mai mare.  

Harta termică este o altă funcționalitate de vizualizare pe care utilizatorii o pot folosi pentru a investiga rata de eroare cu ajutorul uneia sau a două caracteristici și pentru a găsi factorii care contribuie la erorile modelului în întregul set de date sau în anumite cohorte.

![Hartă termică pentru analiza erorilor](../../../../translated_images/ro/ea-heatmap.8d27185e28cee383.webp)

Folosiți analiza erorilor atunci când doriți să:

* Înțelegeți în profunzime distribuția eșecurilor modelului într-un set de date și pe mai multe dimensiuni de intrare și caracteristici.
* Descompuneți valorile agregate de performanță pentru a descoperi automat cohorte cu erori și a stabili măsuri de atenuare specifice.

## Prezentare generală a modelului

Evaluarea performanței unui model de învățare automată necesită o înțelegere cuprinzătoare a comportamentului său. Pentru aceasta, puteți analiza mai multe valori, precum rata de eroare, acuratețea, rata de reamintire, precizia sau MAE (Eroare absolută medie) pentru a identifica disparitățile dintre valorile de performanță. O valoare de performanță poate părea excelentă, dar inexactitățile pot ieși la iveală într-o altă valoare. În plus, compararea valorilor pentru a identifica disparitățile din întregul set de date sau dintre cohorte ajută la evidențierea zonelor în care modelul funcționează bine sau nu. Acest lucru este deosebit de important pentru a observa performanța modelului în funcție de caracteristici sensibile și nesensibile (de exemplu, rasa, genul sau vârsta pacientului) și pentru a descoperi posibile probleme de echitate ale modelului. De exemplu, dacă se descoperă că modelul face mai multe erori într-o cohortă care are caracteristici sensibile, acest lucru poate dezvălui posibile probleme de echitate ale modelului.

Componenta Prezentare generală a modelului din tabloul de bord RAI nu ajută doar la analizarea valorilor de performanță pentru reprezentarea datelor dintr-o cohortă, ci le oferă utilizatorilor și posibilitatea de a compara comportamentul modelului între cohorte diferite.

![Cohorte ale setului de date – prezentarea generală a modelului în tabloul de bord RAI](../../../../translated_images/ro/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Funcționalitatea de analiză bazată pe caracteristici a componentei le permite utilizatorilor să restrângă subgrupurile de date din cadrul unei anumite caracteristici pentru a identifica anomalii la un nivel detaliat. De exemplu, tabloul de bord generează automat cohorte pentru o caracteristică selectată de utilizator (de exemplu, *"time_in_hospital < 3"* sau *"time_in_hospital >= 7"*). Astfel, utilizatorul poate izola o anumită caracteristică dintr-un grup mai mare de date pentru a vedea dacă aceasta influențează în mod semnificativ rezultatele eronate ale modelului.

![Cohorte de caracteristici – prezentarea generală a modelului în tabloul de bord RAI](../../../../translated_images/ro/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Componenta Prezentare generală a modelului acceptă două categorii de indicatori ai disparităților:

**Disparități în performanța modelului**: Aceste grupuri de valori calculează disparitatea (diferența) dintre valorile indicatorului de performanță selectat pentru diferite subgrupuri de date. Iată câteva exemple:

* Disparitatea ratei de acuratețe
* Disparitatea ratei de eroare
* Disparitatea preciziei
* Disparitatea ratei de reamintire
* Disparitatea erorii absolute medii (MAE)

**Disparitatea ratei de selecție**: Această valoare reprezintă diferența dintre ratele de selecție (predicție favorabilă) între subgrupuri. Un exemplu este disparitatea dintre ratele de aprobare a împrumuturilor. Rata de selecție reprezintă fracțiunea punctelor de date din fiecare clasă clasificate ca 1 (în clasificarea binară) sau distribuția valorilor prezise (în regresie).

## Analiza datelor

> „Dacă torturezi datele suficient de mult, vor mărturisi orice” – Ronald Coase

Afirmația pare extremă, dar este adevărat că datele pot fi manipulate pentru a susține orice concluzie. Uneori, o astfel de manipulare se poate produce fără intenție. Ca oameni, avem cu toții prejudecăți și, de multe ori, ne este greu să ne dăm seama în mod conștient când introducem prejudecăți în date. Asigurarea echității în inteligența artificială și învățarea automată rămâne o provocare complexă. 

Datele reprezintă un punct orb major pentru valorile tradiționale de performanță a modelelor. Este posibil să obțineți scoruri ridicate de acuratețe, dar acestea nu reflectă întotdeauna prejudecățile subiacente din setul de date. De exemplu, dacă 27% dintre angajații aflați în funcții executive într-o companie sunt femei, iar 73% sunt bărbați, un model de inteligență artificială pentru publicitatea locurilor de muncă, antrenat pe aceste date, ar putea viza în principal publicul masculin pentru posturile de conducere. Acest dezechilibru al datelor a distorsionat predicția modelului în favoarea unui gen. Acest lucru scoate la iveală o problemă de echitate: existența unei prejudecăți de gen în modelul de inteligență artificială.  

Componenta Analiza datelor din tabloul de bord RAI ajută la identificarea zonelor în care setul de date este suprareprezentat sau subreprezentat. Ea ajută utilizatorii să diagnosticheze cauza principală a erorilor și a problemelor de echitate introduse de dezechilibrele datelor sau de lipsa reprezentării unui anumit grup de date. Astfel, utilizatorii pot vizualiza seturile de date în funcție de rezultate prezise și reale, grupuri de erori și caracteristici specifice. Uneori, descoperirea unui grup de date subreprezentat poate dezvălui și faptul că modelul nu învață corespunzător, de unde și numărul mare de inexactități. Un model care prezintă prejudecăți în date nu ridică doar o problemă de echitate, ci arată și că modelul nu este incluziv sau fiabil.

![Componenta Analiza datelor din tabloul de bord RAI](../../../../translated_images/ro/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Folosiți analiza datelor atunci când doriți să:

* Explorați statisticile setului de date selectând filtre diferite pentru a împărți datele în funcție de dimensiuni diferite (cunoscute și ca cohorte).
* Înțelegeți distribuția setului de date între cohorte și grupuri de caracteristici diferite.
* Determinați dacă rezultatele privind echitatea, analiza erorilor și cauzalitatea (obținute din alte componente ale tabloului de bord) se datorează distribuției setului de date.
* Decideți în ce zone să colectați mai multe date pentru a atenua erorile cauzate de probleme de reprezentare, zgomot în etichete, zgomot în caracteristici, prejudecăți în etichete și factori similari.

## Interpretabilitatea modelului

Modelele de învățare automată tind să fie cutii negre. Poate fi dificil să înțelegeți care caracteristici-cheie ale datelor determină predicția unui model. Este important să explicați de ce un model face o anumită predicție. De exemplu, dacă un sistem de inteligență artificială prezice că un pacient diabetic riscă să fie reinternat într-un spital în mai puțin de 30 de zile, ar trebui să poată furniza date justificative care au condus la predicție. Indicatorii bazați pe date justificative oferă transparență și îi ajută pe medici sau pe spitale să ia decizii bine informate. În plus, posibilitatea de a explica de ce un model a făcut o predicție pentru un anumit pacient asigură responsabilitatea în raport cu reglementările din domeniul sănătății. Atunci când folosiți modele de învățare automată în moduri care afectează viețile oamenilor, este esențial să înțelegeți și să explicați ce influențează comportamentul unui model. Explicabilitatea și interpretabilitatea modelelor ajută la răspunsul unor întrebări precum:

* Depanarea modelului: De ce a făcut modelul meu această greșeală? Cum îmi pot îmbunătăți modelul?
* Colaborarea om-inteligență artificială: Cum pot înțelege și avea încredere în deciziile modelului?
* Conformitatea cu reglementările: Îndeplinește modelul meu cerințele legale?

Componenta Importanța caracteristicilor din tabloul de bord RAI vă ajută să depanați un model și să înțelegeți în profunzime modul în care acesta face predicții. Este, de asemenea, un instrument util pentru specialiștii în învățarea automată și factorii de decizie, care pot explica și demonstra ce caracteristici influențează comportamentul unui model în scopul conformității cu reglementările. Apoi, utilizatorii pot explora explicațiile globale și locale pentru a valida care caracteristici determină predicția modelului. Explicațiile globale enumeră caracteristicile principale care au influențat predicția generală a modelului. Explicațiile locale arată care caracteristici au condus la predicția modelului într-un anumit caz. Posibilitatea de a evalua explicațiile locale este utilă și pentru depanarea sau auditarea unui caz specific, ca să înțelegeți și să interpretați mai bine de ce modelul a făcut o predicție corectă sau incorectă. 

![Componenta Importanța caracteristicilor din tabloul de bord RAI](../../../../translated_images/ro/9-feature-importance.cd3193b4bba3fd4b.webp)

* Explicații globale: De exemplu, ce caracteristici influențează comportamentul general al unui model care prezice reinternarea în spital a pacienților cu diabet?
* Explicații locale: De exemplu, de ce s-a prezis că un pacient diabetic de peste 60 de ani, cu internări anterioare, va fi sau nu va fi reinternat într-un spital în decurs de 30 de zile?

În procesul de depanare, când examinați performanța unui model în diferite cohorte, Importanța caracteristicilor arată nivelul de impact pe care îl are o caracteristică în fiecare cohortă. Aceasta ajută la identificarea anomaliilor atunci când comparați nivelul de influență pe care îl are caracteristica asupra predicțiilor eronate ale modelului. Componenta Importanța caracteristicilor poate arăta ce valori ale unei caracteristici au influențat pozitiv sau negativ rezultatul modelului. De exemplu, dacă modelul a făcut o predicție incorectă, componenta vă permite să analizați în detaliu și să identificați caracteristicile sau valorile caracteristicilor care au determinat predicția. Acest nivel de detaliu ajută nu doar la depanare, ci oferă și transparență și responsabilitate în situații de audit. În cele din urmă, componenta vă poate ajuta să identificați probleme de echitate. De exemplu, dacă o caracteristică sensibilă, precum etnia sau genul, influențează puternic predicția modelului, acesta ar putea fi un semn al unei prejudecăți rasiale sau de gen în model.

![Importanța caracteristicilor](../../../../translated_images/ro/9-features-influence.3ead3d3f68a84029.webp)

Folosiți interpretabilitatea atunci când doriți să:

* Determinați cât de fiabile sunt predicțiile sistemului de inteligență artificială, înțelegând care caracteristici sunt cele mai importante pentru acestea.
* Abordați depanarea modelului începând prin a-l înțelege și prin a identifica dacă folosește caracteristici relevante sau doar corelații false.
* Descoperiți posibile surse de inechitate, înțelegând dacă modelul își bazează predicțiile pe caracteristici sensibile sau pe caracteristici puternic corelate cu acestea.
* Câștigați încrederea utilizatorilor în deciziile modelului generând explicații locale care să le ilustreze rezultatele.
* Efectuați un audit de reglementare al unui sistem de inteligență artificială pentru a valida modelele și a monitoriza impactul deciziilor acestora asupra oamenilor.

## Concluzie

Toate componentele tabloului de bord RAI sunt instrumente practice care vă ajută să creați modele de învățare automată mai puțin dăunătoare și mai demne de încredere pentru societate. Acestea contribuie la prevenirea amenințărilor la adresa drepturilor omului, a discriminării sau excluderii anumitor grupuri de la oportunități în viață și a riscului de vătămare fizică sau psihologică. De asemenea, ajută la consolidarea încrederii în deciziile modelului prin generarea unor explicații locale care să le ilustreze rezultatele. Unele dintre prejudiciile posibile pot fi clasificate astfel:

- **Alocare**, de exemplu, dacă un gen sau o etnie este favorizat(ă) în detrimentul altuia.
- **Calitatea serviciilor**. Dacă antrenați modelul pe baza datelor dintr-un singur scenariu specific, deși realitatea este mult mai complexă, rezultatul va fi un serviciu cu performanțe slabe.
- **Stereotipizare**. Asocierea unui anumit grup cu atribute prestabilite.
- **Denigrare**. A critica și a eticheta în mod nedrept un lucru sau o persoană.
- **Supra- sau subreprezentare**. Ideea este că un anumit grup nu este reprezentat într-o anumită profesie, iar orice serviciu sau funcție care continuă să promoveze acest lucru contribuie la prejudicii.

### Tabloul de bord Azure RAI
 
[Tabloul de bord Azure RAI](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) este construit pe baza unor instrumente open-source dezvoltate de instituții academice și organizații de renume, inclusiv Microsoft, care îi ajută pe specialiștii în știința datelor și pe dezvoltatorii de IA să înțeleagă mai bine comportamentul modelelor și să identifice și să atenueze problemele nedorite ale modelelor de IA.

- Aflați cum să utilizați diferitele componente consultând [documentația](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Consultați câteva [notebookuri demonstrative](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) pentru depanarea unor scenarii de IA mai responsabilă în Azure Machine Learning. 
  
---
## 🚀 Provocare 
 
Pentru a preveni introducerea prejudecăților statistice sau a celor legate de date încă de la început, ar trebui să: 

- asigurăm diversitatea de experiențe și perspective în rândul persoanelor care lucrează la sisteme 
- investim în seturi de date care reflectă diversitatea societății noastre 
- dezvoltăm metode mai bune de detectare și corectare a prejudecăților atunci când apar 

Gândiți-vă la scenarii din viața reală în care nedreptatea este evidentă în construirea și utilizarea modelelor. Ce altceva ar trebui să luăm în considerare? 

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/)
## Recapitulare și studiu individual 
 
În această lecție, ați învățat câteva instrumente practice pentru integrarea IA responsabile în învățarea automată.  

Urmăriți acest atelier pentru a aprofunda subiectele: 

- Tabloul de bord pentru IA responsabilă: soluția completă pentru operaționalizarea IA responsabile în practică, de Besmira Nushi și Mehrnoosh Sameki

[![Tabloul de bord pentru IA responsabilă: soluția completă pentru operaționalizarea IA responsabile în practică](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Faceți clic pe imaginea de mai sus pentru a viziona videoclipul: Tabloul de bord pentru IA responsabilă: soluția completă pentru operaționalizarea IA responsabile în practică, de Besmira Nushi și Mehrnoosh Sameki
 
Consultați următoarele materiale pentru a afla mai multe despre IA responsabilă și despre construirea unor modele mai demne de încredere: 

- Instrumentele tabloului de bord RAI de la Microsoft pentru depanarea modelelor ML: [Resurse despre instrumentele pentru IA responsabilă](https://aka.ms/rai-dashboard)

- Explorați setul de instrumente pentru IA responsabilă: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Centrul de resurse RAI al Microsoft: [Resurse despre IA responsabilă – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupul de cercetare FATE al Microsoft: [FATE: echitate, responsabilitate, transparență și etică în IA – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Temă

[Explorați tabloul de bord RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->