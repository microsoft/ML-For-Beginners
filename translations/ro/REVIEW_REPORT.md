# Revizuirea stării repository-ului

Data revizuirii: **9 decembrie 2026**. Baseline-ul original: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Remedierile ulterioare și validările candidaților au folosit ramurile identificate individual, descrise mai jos; aceasta este **nu** o certificare unică și completă, după remedieri, pentru fiecare tutorial.

Revizuirea a urmat `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, și `TROUBLESHOOTING.md`. Checkout-ul parțial a exclus fișierele generate `translations/` și `translated_images/`. Remedierile vizează doar sursele în limba engleză; traducerile generate ale curriculumului trebuie resincronizate prin Co-op Translator. Autorii existenți, mulțumirile, licențele și substituenții exercițiilor pentru cursanți au fost păstrați.

## 1. Rezumat executiv

**Starea generală: 5/10, provizoriu.** Aceasta este o apreciere a responsabilului de mentenanță, nu un scor statistic al calității. Execuția, acuratețea tehnică, linkurile, validarea securității și automatizarea mentenanței primesc fiecare 1/2: s-au verificat îmbunătățiri semnificative, dar niciunul dintre aceste domenii nu este complet clarificat. Scorul nu trebuie interpretat ca aprobare pentru lansare.

Registrul inițial al execuțiilor conține **51 de notebookuri: 20 au trecut, 22 au eșuat, iar 9 au fost blocate deoarece R nu era disponibil**. Dintre cele 42 de notebookuri Python, 20 s-au executat cu succes inițial; exercițiile necompletate sunt incluse în aceste totaluri brute. Rerulări specifice au verificat ulterior soluțiile reparate, structura inițială restaurată, predicțiile Flask reale, inferența ONNX, aplicația de chestionar și navigarea Docsify. Un starter gol care trece este doar o verificare rapidă a execuției parserului/nu finalizarea lecției.

Au fost deschise nouă PR-uri de remediere specifice. Ulterior, GitHub a raportat că toate nouă au fost îmbinate; aceste îmbinări au avut loc în afara comenzilor de îmbinare ale acestei sesiuni. Toate cele 25 de PR-uri deschise preexistente au primit recenzii cu verificarea head-ului; două recenzii de execuție au fost actualizate după încheierea execuțiilor lor îndelungate. Cele șapte issue-uri inițiale rămân deschise, cu decizii și comentarii redactate mai jos.

### Primele 10 riscuri și decizii rămase

1. **Scurgerea datelor de evaluare:** datele de clasificare sunt reechilibrate înainte de împărțirea în seturi de antrenare și/testare în sursa originală. #1069 este corecția substanțială; validarea combinată Python cu #1070 a trecut, dar necesită în continuare revizuirea responsabilului de mentenanță.
2. **Calificare incompletă între limbaje:** nouă notebookuri R și nouă surse Rmd nu au fost executate și/randate. Compatibilitatea pachetelor R și HTML-ul generat cu R nu pot fi certificate pe baza execuțiilor Python.
3. **API-uri vechi de învățare prin consolidare:** #soluția Gymnasium din 1087 se execută, dar migrarea rămâne într-un PR funcțional existent care necesită revizuire. O rulare stocastică a avut o recompensă medie de 190.17; aceasta nu a demonstrat că CartPole-v1 a fost rezolvat.
4. **Restanțe de securitate nerezolvate:** baseline-ul conținea 26 de alerte Dependabot și 60 de alerte de scanare a codului. Auditurile locale curate ale mediilor selectate nu închid aceste alerte și nu demonstrează siguranța întregului repository.
5. **HTML R generat:** 57 de alerte de scanare a codului privesc HTML R generat/și conținutul furnizorului. Regenerează cu un lanț de instrumente R acceptat și rescanează; nu edita manual bibliotecile/minificate.
6. **Cerințe externe privind datele:** soluțiile pentru recenziile hoteliere necesită setul de date Kaggle obținut separat și fișierele derivate. Nu s-au ocolit cerințele de autentificare, licențiere sau descărcare a setului de date.
7. **Semantica ARIMA:** compatibilitatea tensorului/orară este reparată, dar corecțiile axelor orizontului din README/din #1072 rămân o decizie de revizuire separată. Nu îmbina tabelul cu ținte suplimentare din #1065.
8. **Restanțe privind linkurile:** 29 de ținte externe unice au returnat inițial 404/410, iar 32 nu au putut fi verificate. Unsprezece endpointuri retrase ale chestionarelor R au fost înlocuite, dar verificarea completă a linkurilor nu a fost rerulată pe o singură revizie finală combinată.
9. **Porți automate incomplete:** fluxurile de compilare actuale nu califică fiecare soluție Python și/R, cerință privind setul de date și link la fiecare PR. Îmbinarea automată în repository este dezactivată; nu a fost ocolită.
10. **Proveniența lansării încă folosește artefacte șablon:** conexiunea de ieșire SLSA este reparată, dar fluxul de lucru creează în continuare artefacte substituent. Un responsabil de mentenanță trebuie să selecteze subiecte reale pentru lansare sau să retragă șablonul nefolosit.

### Mediul și acoperirea

| Domeniu | Rezultat măsurat |
|---|---|
| Python | Mediu izolat Python 3.11.14; execuția sursei în copii temporare |
| Stivă de bază testată | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Alte medii de execuție testate | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / containerul | `Rscript` indisponibil; motorul Linux Docker indisponibil. Nu se afirmă că s-a compilat cu R 4.x sau devcontainer |
| Integritatea chestionarelor | 52 de ID-uri de chestionar în engleză, 156 de întrebări, exact o cheie de răspuns per întrebare |
| Inventarul linkurilor | 1.409 de apariții de linkuri extrase; 570 de URL-uri externe unice: 509 valide, 29 HTTP 404/410, 32 blocate/neverificate; patru ținte interne lipsesc cu adevărat |
| Docsify | Versiunea 4.13.1 a fost randată; bara laterală rădăcină avea 19 linkuri; navigarea lecției regression-tools a fost randată cu 15 linkuri în bara laterală și ID-urile de chestionar 9/10 |
| Revizuirea conținutului | Revizuire tehnică specifică a eșecurilor, API-urilor, ordinii evaluării, semanticii prognozelor și chestionarelor; nu este o verificare independentă exhaustivă a fiecărei afirmații în proză, diagrame sau atribuiri de autor |

Dependențe/inventarul de importuri include ajutoarele Python și celulele notebookurilor, manifestul cerințelor Python, ambele manifeste npm/fișierele lock și declarațiile bibliotecilor R. Numărătorile și API-urile învechite de mai jos sunt mai fiabile decât presupunerea că fiecare dependență declarată este fixată independent la o versiune sau testată.

## 2. Rezultate pentru fiecare lecție

Tabelul face distincția între o soluție executată și un starter care conține exerciții. **R blocat** înseamnă că nici notebookul R, nici fișierul Rmd corespunzător nu au fost calificate. **N/A** înseamnă că nu există un notebook corespunzător în lecția respectivă, nu că proza sa a fost certificată independent.

Coloana linkuri defecte numără țintele externe unice care au returnat 404/410 în instantaneul original din arborele lecției. Valoarea zero nu exclude solicitări blocate, conținut soft-404, linkuri generice către pagina principală a chestionarului sau ținte interne lipsă. Toate cele 26 de perechi de chestionare din README-urile lecțiilor în engleză evaluate au fost reparate și verificate față de titlurile live din #1097.

| Lecție | Rulări (Py/R) | Probleme de acuratețe / limite | API-uri învechite | Linkuri defecte, baseline | Acțiune |
|---|---|---|---|---:|---|
| 1. Introducere în ML | N/A / N/A | Trei concepte din chestionar necesitau formulări mai precise; nu se afirmă că tot ML-ul simulează un creier | Niciuna identificată în revizuirea specifică a prozei | 0 | #1104 modifică patru șiruri de chestionar în engleză |
| 2. Istoria ML | N/A / N/A | Nu a fost identificat niciun defect tehnic specific; afirmațiile istorice nu au fost verificate exhaustiv din surse | N/A | 0 | Linkurile chestionarului au fost reparate; păstrează verificarea ulterioară a conținutului |
| 3. Echitate | N/A / N/A | Înlocuirile resurselor de IA responsabilă au fost rezolvate independent | Destinații de resurse retrase | 0 | #1046 a fost revizuit; îmbinarea automată a fost respinsă de politica repository-ului |
| 4. Tehnici ML | N/A / N/A | Nu a fost identificat niciun defect specific; nu este o certificare completă a acurateței | N/A | 0 | Linkurile chestionarului au fost reparate |
| 5. Instrumente de regresie | Soluția a trecut; verificarea rapidă a starterului restaurat a trecut / R blocat | Starterul gol trebuie să rămână un exercițiu, nu o soluție copiată | Niciuna care să blocheze soluția Python | 1 | #1096 a fost îmbinat; validarea R este încă necesară |
| 6. Date de regresie | Starterul Python/soluția a trecut / R blocat | Nu a fost identificat niciun defect nou de execuție | Nu s-a identificat niciun API Python care să blocheze | 0 | Păstrează distincția dintre rezultatul soluției și exercițiul pentru începători |
| 7. Regresie / liniară polinomială | Python a trecut / R blocat | Înlocuirea propusă în #1057 indică o secțiune despre transformarea logaritmică | Link către resursă, nu API de model | 3 | A fost publicată o sugestie de ancoră polinomială în text; #1048 acoperă mai multe linkuri R/imagini |
| 8. Regresie logistică | Python a trecut / R blocat | Nu a fost identificat niciun defect nou de execuție | Ținta documentației pandas eliminată necesită o înlocuire potrivită | 1 | Păstrează semantica modelului; finalizează calificarea R și/a linkurilor |
| 9. Aplicație web UFO | Soluția a trecut; verificarea rapidă a starterului a trecut / N/A | Predicția reală/testele ordinii caracteristicilor au trecut după remedierea validării/configurării; nu se afirmă acuratețea | Avertismentele rămân în notebookul de antrenare nemodificat | 0 | #1096 și #1100 au fost îmbinate |
| 10. Introducere în clasificare | Soluția a trecut; a fost rerulată și cu remedierile candidate / R blocat | SMOTE trebuie aplicat după împărțirea datelor originale; vechiul CSV echilibrat trebuie regenerat | Corectarea ordinii evaluării, nu doar a sintaxei | 2 | #1069 a fost revizuit; patru rulări combinate ale soluției Python au trecut |
| 11. Primii clasificatori | Baseline-ul a eșuat; soluția candidată a trecut / R blocat | Păstrează intenția OvR explicită eliminând argumentul învechit | Eliminat `multi_class` | 3 | #1070 + #Rularea combinată cu 1069 a trecut; nu este o execuție CI independentă pentru capul PR-ului |
| 12. Mai mulți clasificatori | Soluția a trecut; rerularea candidatului a trecut / R blocat | Moștenește problema ordinii de evaluare a/datelor de clasificare | Nu a fost identificat niciun API separat care să blocheze | 2 | #1069; calificarea R și a linkurilor sursă este încă necesară |
| 13. Clasificare aplicată | Soluția a trecut; inferența ONNX nativă și în browser a trecut / N/A | Aceeași problemă de scurgere a datelor; verificarea rapidă a inferenței nu validează acuratețea | Mediul de execuție CDN existent pentru browser a încărcat și modelul | 0 | #1069 a fost revizuit; vectorul de sos de soia a fost produs `japanese` în ambele medii de execuție |
| 14. Vizualizarea grupării | Baseline-ul a eșuat; soluția completă reparată a trecut / R blocat | Limitează corelația la caracteristici numerice | `corr` tipuri mixte; seaborn `FacetGrid(size=...)` | 3 | #1098 a fost îmbinat; invariantele numerice/ale graficului au trecut |
| 15. K-means | Baseline-ul a eșuat; soluția completă reparată a trecut / R blocat | Notebookul de test clasifică incorect o țintă continuă; nu a fost reproiectat intenționat | seaborn pozițional `lineplot`; celula de proză este marcată drept Python | 2 | #1098 a fost îmbinat; verificările cotului/și ale grupurilor au trecut; pentru notebookul de test este necesară o decizie de modelare |
| 16. Introducere în NLP | N/A / N/A | Resursele NLTK trebuie instalate pe lângă pachetele Python | Corpus/cerințe privind resursele | 0 | Nu considera instalarea pachetelor echivalentă cu instalarea corpusului |
| 17. Sarcini NLP | N/A / N/A | Nu se afirmă că exemplele doar în proză au fost executate | Corpus extern retras/țintă de resursă | 1 | Selectează cu atenție resursa de înlocuire |
| 18. Traducere / a sentimentului | Baseline-ului îi lipsea textul local; toate cele șase celule ale soluției au trecut ulterior, după instalarea cerințelor preliminare / N/A | Carte din domeniul public + `punkt_tab` necesare; serviciul de traducere de înlocuire a impus limitarea numărului de solicitări | Eliminat `TextBlob.translate()` din proză | 0 | #1071/#1062 a fost revizuit; aprobarea dependenței rămâne nerezolvată în privat |
| 19. Recenzii hoteliere 1 | Verificarea rapidă a starterului a trecut; soluția a fost blocată de o cerință preliminară / N/A | Este necesar setul de date Kaggle; soluția completă nu a fost calificată | Nicio concluzie despre API în afara blocajului privind datele | 0 | #1096 a fost îmbinat; obține setul de date permis și rerulează |
| 20. Recenzii hoteliere 2 | Verificarea rapidă a starterului a trecut; trei soluții au fost blocate de cerințe preliminare / N/A | Sursa/sunt necesare date hoteliere filtrate; acuratețea rezultatului nu a fost verificată | Nicio concluzie despre API în afara blocajului privind datele | 0 | #1096 a fost îmbinat; execută toate etapele după pregătirea permisă a datelor |
| 21. Introducere în serii temporale | Baseline-ul a eșuat; soluția completă reparată a trecut în 46.25s / N/A | S-a verificat păstrarea exactă a intrării de 26,304 rânduri | Frecvență orară cu majuscule | 0 | #1101 a fost îmbinat; au fost acoperite toate copiile helper-ului |
| 22. ARIMA | Baseline-ul a eșuat; soluția completă de compatibilitate a trecut în 581.67s / N/A | Orizontul/din proză/problema axelor rămâne separată; MAPE raportat depinde de rulare | `H` frecvență, eliminată `as_matrix` | 0 | #1101 a fost îmbinat; #1072 a fost revizuit, #1065 a solicitat modificări |
| 23. SVR | Baseline-ul a eșuat; soluția a trecut în 45.81s / N/A | Notebookul de lucru se oprește intenționat la `x_train, y_train = None`; nu este un defect al unei soluții complete | Eliminat `as_matrix`, valori implicite orare | 0 | #1101 a fost îmbinat; avertismentul privind numele caracteristicilor rămâne |
| 24. Învățare Q | Baseline-ul a eșuat; ambele soluții candidate au trecut / N/A | Principalul a durat 78.5s, tema 156.9s; timpii și rezultatele stocastice nu sunt garanții deterministe | Eliminat `np.float`; indentarea README | 0 | #1088 a fost revizuit cu dovezi ale rulării complete finale |
| 25. Gym | Baseline-ul a eșuat; soluția completă candidată a trecut în 1,207.9s / N/A | 100,000 de episoade de antrenare; recompensa medie la evaluare 190.17/100 de episoade, nu o afirmație că sarcina a fost rezolvată | Gym la Gymnasium; reset/step/render API-uri | 1 | #1087 a fost revizuit; consolidează #1082; interfața desktop nu a fost verificată |
| 26. Aplicații din lumea reală | N/A / N/A | Nu a fost identificat niciun defect tehnic specific | Implementare retrasă/resurse de segmentare | 2 | Linkurile chestionarului au fost reparate; selecția resurselor rămâne de făcut |
| Post-scriptum suplimentar de depanare | N/A / N/A | Nu există o pereche de chestionar definită în engleză; nu inventa și nu reutiliza ID-uri de evaluare fără legătură | N/A | 0 | Responsabilul curriculumului trebuie să decidă dacă aceasta este o lecție evaluată sau un post-scriptum neevaluat |
| Supliment: elemente fundamentale PyTorch | Notebookul complet a trecut în 18,6 s / N/A | Execuția nu reprezintă o certificare completă a conținutului pedagogic/conținutului | Nicio API blocantă în PyTorch-ul testat | Consultați inventarul rădăcină | Păstrați separat de cele 26 de evaluări clasice de ML |

Toate cele 27 de fișiere README/postscript ale lecțiilor aveau marcaje de/provocare/revizuire sau verificare a cunoștințelor. Această verificare structurală nu dovedește calitatea sau caracterul complet al fiecărui exercițiu. Navigarea din rădăcină enumeră 25 de lecții numerotate și două postscripturi, în timp ce depozitul descrie 26 de lecții evaluate; clarificați această prezentare fără a modifica creditele autorilor sau a inventa evaluări.

### Verificări ale aplicației

Reparația Flask are zece teste specifice care exercită un model antrenat din notebookul soluției propriu-zise, într-un arbore de date temporar. Acestea acoperă caracteristici valide/reordonate/zecimale, cardinalitate exactă, valori lipsă/suplimentare/duplicate/nenumerice/nefinite/intrări în afara intervalului, limite inclusive, localizarea modelului dintr-un director de lucru diferit, instrucțiuni pentru cazul în care modelul lipsește și pornire directă non-debug. Fișierul pickle vechi, urmărit în controlul versiunilor, nu a fost înlocuit și nici prezentat drept model portabil.

Modelul ONNX de clasificare aplicată s-a încărcat în ONNX Runtime 1.32.0 și a returnat `thai` pentru o intrare de verificare rapidă cu vector zero float32 de forma `(1, 380)`. Aplicația reală din browser și-a încărcat, de asemenea, runtime-ul CDN/modelul: selectarea sosului de soia a produs `japanese`, în acord cu inferența nativă când caracteristica 327 este activată. Selectarea goală a produs mesajul de validare așteptat, fără erori de inferență înregistrate. Acestea sunt verificări rapide de încărcare/intrare/ieșire și interfață, nu verificări ale acurateței sau ale tuturor combinațiilor posibile de intrări.

## 3. Triajul problemelor

Toate cele șapte probleme deschise au fost preluate cu `gh issue list --state open --limit 500` și câmpuri structurate. Toate șapte sunt valide față de baza inițială relevantă; niciuna nu a fost închisă în tăcere ca depășită și nici declarată rezolvată doar pentru că există un PR candidat.

Următoarele comentarii sunt ciorne, nu comentarii publicate la probleme. Etichetele sunt recomandări, nu afirmații că etichetele au fost aplicate. Informațiile despre vulnerabilități nu au ce căuta în aceste comentarii publice la probleme.

| # | Titlu | Categorie | Reproducere / stare | Acțiune recomandată |
|---|---|---|---|---|
| #1084 | Linkul către setul de date al temei nu funcționează (Licență poetică / Emily Dickinson) | Link defect / cerință preliminară privind datele | Validă; endpointul de înlocuire PoetryDB a returnat 446 de înregistrări de poezii, iar verificarea rapidă locală a sentimentelor a trecut | Link #1085; revizuire de către responsabil, apoi închidere după îmbinare/confirmată |
| #1081 | 8-Reinforcement/2-Gym învechit | Defecțiune / dependență | Eșec API vechi valid; #candidatul 1087 se execută integral | Consolidați #1087/#1082; nu îmbinați automat migrarea |
| #1063 | 7-TimeSeries/2-erori ARIMA | Conținut / corectitudinea prognozei | Orizont valid/problemă de grafic, independentă de compatibilitatea reparată cu pandas | Revizuiți #1072; preferați-l în locul lui #1065; mențineți deschis până la verificarea remedierii semantice |
| #1061 | funcția translate nu a fost găsită în textblob | Defecțiune / API eliminată | Validă cu versiunea curentă TextBlob; înlocuitorul propus a fost limitat de frecvența solicitărilor | Consolidați #1071/#1062; decizia privind dependența rămâne privată |
| #1059 | multi_class folosită în tutorial, depreciată în sklearn 1.5 | Defecțiune / API eliminată | Soluția curentă a eșuat; candidatul explicit OvR a trecut | Revizuiți #1070 cu #1069; preferați-l în locul lui #1060 |
| #1056 | Linkul exemplului de regresie polinomială este învechit | Link defect | Valid; pagina nouă propusă rezolvă problema, dar secțiunea ei secundară este greșită | Aplicați sugestia în linie la #1057; sarcină documentară restrânsă potrivită, cu un PR activ deja deschis |
| #1055 | SMOTE înainte de train_test_split contaminează evaluarea | Conținut / corectitudinea evaluării | Validă; eșantioanele sintetice nu trebuie să ajungă în distribuția de testare | Revizuiți #1069, regenerați datele și revizuiți metricile; nu este o modificare de modelare potrivită pentru good-first-issue |

**Ciornă pentru #1084:** „Vă mulțumim că ați semnalat acest lucru. Linkul către corpusul temei trebuie înlocuit. Am verificat endpointul PoetryDB propus în #1085: JSON-ul expune titlurile și versurile poeziilor, iar exemplul TextBlob de analiză a sentimentelor din fișierul salvat/funcționează. Vă rugăm să revizuiți această înlocuire restrânsă; problema ar trebui să rămână deschisă până când actualizarea temei este îmbinată și confirmată.”

**Ciornă pentru #1081:** „Confirmat cu dependențele curente. Soluția completă #1087 rulează acum cu Gymnasium, inclusiv cele 100 000 de episoade de antrenare și ieșirea GIF într-un mediu fără interfață grafică. Aceasta validează execuția, nu scorul de rezolvare a sarcinii sau redarea pe desktop. Vă rugăm să consolidați modificările suprapuse din #1082 și să închideți această problemă doar după ce migrarea a fost revizuită și îmbinată.”

**Ciornă pentru #1063:** „Confirmat. Reparațiile de compatibilitate din #1101 nu rezolvă, prin ele însele, semantica țintei prognozei și a graficului din README. #1072 abordează aceste preocupări; #1065 adaugă, în schimb, o țintă suplimentară pentru un orizont de trei pași. Vă rugăm să verificați orizonturile 1 și 3 și să mențineți README-ul și soluția consecvente înainte de a închide această problemă.”

**Ciornă pentru #1061:** „Confirmat: TextBlob-ul curent nu mai expune translate(). #1071 oferă o dependență separată pentru traducere, în timp ce #1062 face apelul vechi neexecutabil. Cererea către serviciul de înlocuire a fost limitată în timpul revizuirii, așa că nu este prezentată ca fiind complet calificată. Vă rugăm să stabiliți o abordare susținută pentru serviciul opțional înainte de a închide această problemă.”

**Ciornă pentru #1059:** „Confirmat în mediul scikit-learn curent. Cu #1070 și corectarea separată a ordinii evaluării din #1069 aplicate împreună, toate cele patru soluții Python de clasificare se execută. Acestea sunt dovezi bazate pe patch-ul combinat, nu pe CI-ul independent al ramurilor de PR. Vă rugăm să revizuiți modificarea explicită OneVsRestClassifier în loc să păstrați apelul principal învechit.”

**Ciornă pentru #1056:** „Confirmat. Pagina de înlocuire propusă în #1057 există, dar fragmentul ei duce la transformarea logaritmică, nu la exemplele polinomiale. O sugestie în linie indică acum secțiunea activă polynomial-regression-examples. Vă rugăm să aplicați această corectare restrânsă și să permiteți resincronizarea traducerilor generate din engleză.”

**Ciornă pentru #1055:** „Confirmat. Împărțirea după supraeșantionare compromite distribuția de evaluare. #1069 mută supraeșantionarea în datele de antrenare; toate cele patru notebookuri cu soluții Python se execută împreună cu acesta și #1070. Vă rugăm să regenerați CSV-ul original curățat și dezechilibrat, în loc să reutilizați un artefact echilibrat anterior, și să revizuiți metricile obținute pe setul reținut pentru testare înainte de a închide această problemă.”

## 4. Revizuirea cererilor de integrare

Inventarul original folosea `gh pr list --state open --limit 200`. Toate cele 25 de PR-uri existente au fost revizuite în privința scopului, reviziei ramurii, verificărilor, CLA, conflictelor, stării de îmbinare, traducerilor generate și vechimii. Recenziile au fost publicate numai după confirmarea faptului că PR-ul era încă deschis la ramura inspectată; ancora greșită pentru polinoame a primit o sugestie reală în linie pe GitHub./Coloana CI de mai jos conține verificările raportate de GitHub în instantaneul capturat. O verificare CLA sau CodeQL reușită nu înseamnă că notebookul a fost executat. Metadatele inițiale de îmbinare indicau că se putea îmbina, dar era blocat de cerința unei recenzii; răspunsurile ulterioare ale listării au returnat uneori

; aceasta nu dovedește că un conflict sau o cerință de revizuire a dispărut./Vechimea și inactivitatea sunt diferențe de zile calendaristice UTC până la 9 decembrie 2026, calculate folosind momentele de creare `UNKNOWN`și actualizare capturate înainte de publicarea acestor recenzii. Nu reprezintă măsurători ale orelor scurse și nici un motiv pentru a închide automat o remediere validă.

Vechimea și inactivitatea sunt diferențe de zile calendaristice UTC până la 9 decembrie 2026, folosind momentele de creare/și actualizare capturate înainte de publicarea acestor recenzii. Nu sunt măsurători ale orelor scurse și nici un motiv pentru a închide automat o remediere altminteri validă.

<!-- PR_TABLE -->

| # | Titlu | Vechime / zile de inactivitate | Instantaneu CI | Risc | Decizie / recenzie efectivă |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Remediază np.float eliminat și eroarea de indentare din 1-QLearning | 8 / 8 | licență/cla: SUCCESS | Modificare funcțională a lecției | Candidatul complet a trecut; revizuire umană; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrează lecția 2-Gym de la Gym vechi la Gymnasium | 8 / 8 | licență/cla: SUCCESS | Migrare funcțională; învățare nedeterministă | Candidatul complet a trecut; consolidați #1082; revizuire umană; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Remediază încărcarea datelor orare în pandas 3 | 8 / 8 | licență/cla: SUCCESS | Acoperire parțială a compatibilității | Se recomandă închiderea; înlocuit de cel îmbinat #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Restabilește un corpus de poezii descărcabil pentru tema de analiză a sentimentelor NLP | 13 / 13 | licență/cla: SUCCESS | Modificare restrânsă a resursei de date și a documentației | Endpoint/sentimentul local a fost verificat; decizia responsabilului; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Actualizare a codului din README pentru clustering | 19 / 19 | licență/cla: SUCCESS | Domeniu de lucru mixt; notebook invalid | S-au solicitat modificări; împărțiți/eliminați modificările înlocuite; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrează exemplele Gym la Gymnasium | 31 / 18 | licență/cla: QUEUED | Migrare funcțională suprapusă | Consolidați cu #1087; ramura distinctă nu a fost executată; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | întreținere(i18n): sincronizează traducerile cu cele mai recente modificări ale sursei | 33 / 32 | Analiză (acțiuni): SUCCESS; Analiză (javascript-typescript): SUCCESS; Analiză (python): SUCCESS; licență/cla: QUEUED; CodeQL: SUCCESS | Traduceri generate; în afara domeniului de editare | Revizuire de către responsabilul traducerilor; fără îmbinare automată; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Corectează țintele prognozei ARIMA și axele graficului | 33 / 0 | Analiză (acțiuni): SUCCESS; Analiză (javascript-typescript): SUCCESS; Analiză (python): SUCCESS; CodeQL: SUCCESS; licență/cla: SUCCESS | Corectitudinea prognozei | Validarea orizontului sugerat/și a graficului; revizuire umană; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Înlocuiește API-ul de traducere TextBlob eliminat | 33 / 0 | Analiză (acțiuni): SUCCESS; Analiză (javascript-typescript): SUCCESS; Analiză (python): SUCCESS; CodeQL: SUCCESS; licență/cla: SUCCESS | Serviciu nou/dependență; limitarea frecvenței solicitărilor la runtime | Modificările sugerate; decizia privată privind dependența este în așteptare; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Înlocuiește parametrul LogisticRegression depreciat multi_class parametru | 33 / 0 | Analiză (acțiuni): SUCCESS; Analiză (javascript-typescript): SUCCESS; Analiză (python): SUCCESS; CodeQL: SUCCESS; licență/cla: SUCCESS | API eliminată; păstrați semantica OvR | Execuțiile Python combinate au trecut; revizuire umană; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Aplică SMOTE numai după împărțirea datelor de antrenare și testare | 33 / 0 | Analiză (acțiuni): SUCCESS; Analiză (javascript-typescript): SUCCESS; Analiză (python): SUCCESS; CodeQL: SUCCESS; licență/cla: SUCCESS | Scurgere de date în evaluare / metrici | Execuțiile Python combinate au trecut; revizuire umană/R; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Corectează tabelul de rezultate și graficul lecției ARIMA | 33 / 33 | licență/cla: SUCCESS | A patra țintă este incorectă | S-au solicitat modificări; preferați #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Remediază exemplul TextBlob translate din 3-Translation-Sentiment | 35 / 33 | licență/cla: SUCCESS | Exercițiul rămâne neexecutabil | Consolidați abordarea susținută cu #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Remediere: multi_class defecțiune cauzată de parametrul depreciat | 38 / 32 | licență/cla: SUCCESS | Apelul principal învechit este păstrat | S-au solicitat modificări; preferați #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Remediază linkul defect către exemplele de regresie polinomială (#1056) | 41 / 33 | licență/cla: SUCCESS | Destinație către secțiunea secundară greșită | S-au solicitat modificări; înlocuirea în linie a fost publicată; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licență/cla: QUEUED | Proiect rădăcină fără legătură și neintegrat | Se recomandă închiderea sau o propunere separată cu domeniu bine definit; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Remediază notebookul gol restabilind o structură JSON validă (#1010) | 62 / 33 | licență/cla: QUEUED | Soluția completă înlocuiește exercițiul destinat cursantului | Se recomandă închiderea; înlocuit de #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Remediază căile și linkurile defecte ale imaginilor din notebookurile cu soluții R | 63 / 33 | licență/cla: SUCCESS | Linkuri din documentația surselor R | Rebazați; redarea R nu este disponibilă; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Direcționează linkul către exemplele de regresie polinomială STAT 501 spre pagina curentă | 72 / 33 | licență/cla: SUCCESS | Traduceri generate; secțiune secundară greșită | S-au solicitat modificări; consolidați remedierea în engleză; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Înlocuiește linkul retras Microsoft Responsible AI | 72 / 26 | licență/cla: SUCCESS | Modificare minoră a linkului către resursă | Îmbinarea automată cu condiții de protecție a fost respinsă; decizia responsabilului; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | remediază utilizarea depreciată a pandas as_matrix utilizare | 88 / 33 | licență/cla: SUCCESS | Parțială/modificare duplicată a funcției auxiliare | Se recomandă închiderea; înlocuit de #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Adăugați în README ghidul rapid GitHub Codespaces și foaia de parcurs a traseelor curriculare | 88 / 33 | licență/cla: SUCCESS | configurare substanțială/adăugare la foaia de parcurs | Se recomandă separarea/clarificarea cerințelor; revizuire de către responsabil; [COMENTARIU](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | remediază(documentația): actualizează formatarea textului din notebookul 2-Regression tools | 90 / 33 | licență/cla: QUEUED | Exemplul complet înlocuiește conținutul inițial | Se recomandă închiderea; înlocuit de #1096; [COMENTARIU](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Înlocuiește as_matrix() cu to_numpy() pentru tablouri | 121 / 33 | licență/cla: SUCCESS | Modificare duplicată a funcției helper centrale | Se recomandă închiderea; înlocuit de #1101; [COMENTARIU](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Înlocuiește as_matrix() cu to_numpy() pentru compatibilitate | 121 / 33 | licență/cla: SUCCESS | O singură funcție helper locală | Se recomandă închiderea; înlocuit de #1101; [COMENTARIU](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Acțiuni de îmbinare

Singura încercare de îmbinare a fost protejată de o verificare `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, după verificarea domeniului său restrâns și a destinațiilor de înlocuire. GitHub a respins-o deoarece îmbinarea automată nu este activată pentru acest depozit. Nu a urmat nicio îmbinare imediată, utilizare a unei API alternative de îmbinare, încărcare forțată sau ocolire a protecțiilor.

În această sesiune nu au fost îmbinate automat nicio migrare de versiune majoră, modificare a fluxului de lucru, PR de traducere generat sau modificare substanțială de modelare. Ulterior, GitHub a raportat îmbinarea unor PR-uri de remediere nou deschise; stările lor curente sunt prezentate mai jos, fără a atribui aceste acțiuni externe de îmbinare acestei evaluări.

## 5. Constatări și limite de securitate

Înregistrările sensibile ale scanerelor și cercetarea aplicabilității au fost păstrate în artefacte private ale sesiunii. Nu au fost publicate detalii despre vulnerabilități în probleme publice. Proiectul privat de triere orientat către MSRC **nu este** un aviz transmis și nu susține că rezultatele scanerului au fost validate drept vulnerabilități exploatabile.

La momentul de referință existau **26 de alerte Dependabot deschise** (3 critice, 8 ridicate, 13 medii, 2 scăzute), **60 de alerte de scanare a codului deschise** (43 ridicate, 17 medii), iar răspunsul API capturat nu conținea înregistrări de alerte de scanare a secretelor. Numărătorile scanerelor diferite se suprapun și nu trebuie însumate pentru a obține numărul vulnerabilităților exploatabile distincte. Un răspuns gol de la scanarea secretelor nu dovedește că nu există secrete în istoric.

| Severitate | Domeniu | Constatare / starea dovezilor | Remediere sau acțiune următoare | PR |
|---|---|---|---|---|
| CRITICĂ / RIDICATĂ / MEDIE / SCĂZUTĂ, atribuită de scaner | Alerte de dependențe | 26 de alerte la momentul de referință; nu s-a stabilit dacă sunt afectate toate componentele depozitului sau dacă alertele au fost închise | Rescanați grafurile după îmbinare; triați în privat alertele rămase, specifice manifestelor | #1102 înlocuiește graful chestionarului, nu toate dependențele depozitului |
| RIDICATĂ / MEDIE, atribuită de scaner | Scanarea codului | 60 de alerte la momentul de referință; 57 privesc HTML R generat/conținut furnizat de terți | Regenerați cu un lanț de instrumente R acceptat și rescanați; evaluați în privat înregistrările first-party rămase | Fără respingere globală sau modificare manuală a bibliotecilor minificate |
| Constatare a auditului dependențelor, nu afirmație privind exploatarea | Graful npm al chestionarului | Auditul inițial: 41 de constatări; noul graf blocat: zero raportate | Instalarea curată, compilarea, lintul, testele direcționate și verificarea completă în browser au trecut | #1102 |
| Întărire de securitate, SCĂZUTĂ | Domeniile tokenurilor fluxurilor de lucru existente | Blocare/Fluxul de compilare SLSA nu avea domenii minime explicite | Lucrarea de blocare a problemelor limitată la scrierea problemelor; valoarea implicită a compilării setată la numai citire; domeniile existente de proveniență păstrate | #1103 |
| Corectitudine, SCĂZUTĂ / integritate | Ieșirea fluxului de proveniență | Pasul de hash emitea o cheie diferită de cea folosită de consumatorul ieșirii lucrării | Conectați cheia `digests` emisă și verificați hashurile reale ale fișierelor | #1103; subiectele reale ale versiunii lansate necesită încă o decizie |
| Întărire de securitate; nu s-a stabilit nicio exploatare la distanță | Tutorial Flask local | Intrările/de configurare/comportamentul de depanare era fragil; s-a observat doar încărcarea locală a unui model de încredere | Caracteristici finite/denumite, cu interval verificat, erori explicite, cale deterministă către model și pornire fără modul de depanare | #1100 |
| Aplicabilitate neconfirmată | Dependență opțională, doar pentru validare | Intervalul deschis dintr-un aviz istoric a generat un semnal suplimentar; nu s-a stabilit caracterul malițios al versiunilor ulterioare | Adăugarea a fost eliminată fără suprimarea avizului; auditul mediului restaurat raportează zero; urmărirea privată a fost păstrată | În această evaluare nu s-a adăugat nicio dependență nouă în urma experimentului |
| Neverificat | Instrumente PDF din rădăcina depozitului | Auditul npm din rădăcina depozitului a eșuat cu „must provide string spec” atât prin încercările la registrul configurat, cât și prin cele directe | Repararea/reproducerea separată a auditului/grafului de instrumente; nu este un rezultat curat | Urmărire de către responsabil |

Toate cele cinci fluxuri de lucru curente inspectate foloseau deja referințe la acțiuni bazate pe SHA-ul commitului. Nu s-a stabilit nicio `pull_request_target` utilizare a interpolării directe în comenzi shell a expresiilor din evenimente nefiabile și nici altă utilizare de acest fel. Aceasta nu reprezintă o garanție cuprinzătoare pentru modificări viitoare ale fluxurilor de lucru sau pentru componentele interne ale acțiunilor terțe.

Rapoartele finale din mediul izolat `pip-audit` indică zero vulnerabilități cunoscute **după eliminarea dependenței opționale folosite doar pentru validare**. Acest lucru nu dovedește că execuția anterioară a fost sigură, nu stabilește proveniența artefactelor, nu auditează toate instalările posibile ale cursanților și nu înlocuiește trierea alertelor GitHub. Creați din nou medii de validare temporare înainte de alte lucrări cu dependențe nefiabile.

### Formatul rezumatului evaluării de securitate

Observația de întărire confirmată de mai jos are severitate scăzută; nu este o vulnerabilitate exploatabilă nou demonstrată. Înregistrările provenite doar de la scanere sunt păstrate separat de această observație la nivel de cod sursă.

| # | Severitate | Fișier | Linii | Vulnerabilitate | Grad de încredere |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ SCĂZUTĂ | `.github/workflows/lock.yml` | 10-11, domeniu de aplicare fixat | Lipseau domenii minime explicite ale tokenului; corectat | 10/10 pentru observația de configurare |

Responsabilul a selectat „Fix all issues” în timpul evaluării. Remedierile cu domeniu limitat de mai sus au fost implementate; aplicabilitatea nerezolvată a scanerelor, regenerarea R și calificarea mediului rămân explicit deschise, fără a fi prezentate drept vulnerabilități remediate.

## 6. PR-uri de remediere deschise

Fiecare remediere folosește o ramură separată/tematică și păstrează șablonul complet al depozitului pentru PR-uri de traducere, cu context N/A. Sursa în engleză a chestionarului din `quiz-app/src/assets/translations/en.json` nu este o traducere generată în rădăcina depozitului. Fișierele sursă ale chestionarului în alte limbi nu au fost modificate.

Stările de mai jos sunt instantanee curente, nu promisiuni privind stările viitoare. Dovezile complete și limitele rămase sunt descrise în corpul fiecărui PR; raportul trebuie actualizat, în loc să se considere tacit că toate modificările ulterioare ale depozitului fac parte din această evaluare.

<!-- FIX_PR_TABLE -->

| PR | Temă | Stare curentă | Validare |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Restaurarea celor patru notebookuri inițiale goale valide | ÎMBINAT | Patru verificări rapide cu nbformat/link/și nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Adăugarea de linkuri pentru cele 26 de perechi de chestionare din README în engleză | ÎMBINAT | 52 de titluri active/ID-uri; listă de permisiuni exactă, limitată la conținut |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Compatibilitatea pandas/și seaborn pentru clustering | ÎMBINAT | Două soluții complete și verificarea graficului/invariantele clusterelor |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Repararea linkurilor vechi către chestionare în sursele R în engleză | ÎMBINAT | 14 fișiere / 22 de înlocuiri; 11 titluri active ale endpointurilor |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Intrările de predicție Flask și configurarea locală | ÎMBINAT | 10 teste de regresie pe modelul real |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Compatibilitatea funcției helper/de serii temporale cu încărcătorul | ÎMBINAT | Cinci funcții helper, trei teste direcționate, trei soluții complete |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Alinierea versiunii Vue a/runtime-ului/pentru compilare | ÎMBINAT | Instalare curată, audit, teste/lint/compilare și verificare completă a DOM-ului |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Domeniile fluxului de lucru și ieșirea de proveniență | ÎMBINAT | Pipeline Bash real pentru hashuri și invariante YAML/de fixare a versiunilor |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Acuratețea chestionarelor introductive în engleză | ÎMBINAT | Doar patru șiruri; integritatea chestionarelor/lint/compilare |

Verificări-cheie ale rezultatelor:

- Patru fișiere inițiale de zero octeți au devenit notebookuri valide, goale, în formatul 4. Toate patru au trecut verificările rapide nbformat și nbconvert; nu au fost copiate în exerciții soluții complete sau seturi de date externe.
- Toate cele 52 de endpointuri de chestionar evaluate din README în engleză au returnat HTTP 200 **și antetul H1 așteptat pentru chestionar**, nu doar o pagină de rezervă SPA. Urmărirea surselor R a remediat 22 de înlocuiri în 14 fișiere și a verificat toate cele 11 titluri distincte ale endpointurilor; nu s-a afirmat că s-a executat R.
- Ambele soluții de clustering s-au executat după remedierile pentru corelațiile numerice, seaborn modern și tipurile de celule. Au fost verificate zece valori de cot și atribuirea completă a trei clustere.
- Toate cele cinci funcții helper ale încărcătoarelor de serii temporale/au păstrat valorile orare exacte și invariantele tensorilor, inclusiv pentru mai multe orizonturi. Cele trei soluții complete au trecut; limitele filtrelor existente pentru avertismentele privind numele caracteristicilor și/covarianța/sunt consemnate în #1101.
- Verificarea finală a DOM-ului pentru chestionarele de producție a parcurs toate cele 52 de chestionare în engleză, 156 de clicuri pe răspunsul corect, 52 de verificări ale feedbackului pentru răspunsuri greșite, câte un chestionar în fiecare dintre cele șapte localizări, resetările rutelor, inițializarea directă a localizării franceze, soluția de rezervă pentru cheile localizărilor moștenite și randarea rutelor necunoscute. Și implementarea într-un subdirector a afișat conținut în franceză cu baza corectă a routerului/și a resurselor statice.
- Corecția ulterioară a celor patru șiruri pentru acuratețea chestionarului a trecut testele de integritate, lintul și compilarea. Nu trebuie afirmat în mod eronat că verificarea anterioară în browser a celor 52 de chestionare a avut loc după aceste modificări ulterioare de formulare.

## 7. Decizii și urmărire de către responsabili umani

Această evaluare nu a închis probleme în mod tacit, nu a șters ramurile altor colaboratori, nu a modificat atribuirea autorilor/sau licențierea și nu a editat manual traducerile generate. Elementele rămase reprezintă limite reale de validare și/responsabilitate, nu afirmații că o condiție prealabilă absentă este neapărat un defect de cod.

Următoarea calificare ar trebui să folosească o singură revizie combinată, după ce remedierile revizuite sunt îmbinate. Nu calculați un nou rezultat complet favorabil însumând rulări din ramuri, medii, seturi de date și politici de execuție diferite.

| Decizie / lucru | Rezultatul necesar |
|---|---|
| Modelarea clasificării | Revizuiți #1069/#1070 împreună, regenerați fișierul CSV sursă dezechilibrat, rulați din nou Python și R și evaluați metricile pe datele de test separate |
| Semantica ARIMA | Revizuiți #1072 după #1101; testați orizonturile 1/și 3, precum și graficele; închideți alternativa incorectă a țintei suplimentare numai după ce s-a ajuns la un acord |
| Migrarea învățării prin consolidare | Consolidați #1087/#1082, inspectați randarea pe desktop, documentați performanța învățării nedeterministice; luați în considerare #separat 1088 |
| Exercițiu de traducere | Alegeți un serviciu opțional acceptat/depunerea după revizuirea privată a dependențelor și tratarea limitelor de solicitări; consolidați #1071/#1062 |
| Lanțul de instrumente R | Furnizați R 4.x, pachetele CRAN și un kernel R pentru Jupyter; executați nouă notebookuri R și redați toate cele nouă surse Rmd |
| HTML R generat | Regenerați și rescanați; păstrați în privat dovezile privind aplicabilitatea scanerelor |
| Seturi de date hoteliere | Obțineți datele conform termenilor lor, generați fișierele filtrate necesare, apoi executați toate etapele analizelor recenziilor hoteliere |
| Linkuri către resurse/interne lipsă | Revizuiți #1048, aplicați #corecția în linie din 1057 și selectați atent resursele externe rămase, enumerate în anexă |
| Structura evaluării | Decideți dacă depanarea este evaluată; reconciliați cele 25 de lecții numerotate plus post-scriptumurile cu prezentarea celor 26 de evaluări; sincronizați deliberat sursa chestionarelor localizate |
| Lansare/Instrumente PDF | Înlocuiți subiectele substitutive SLSA cu artefacte reale sau eliminați șablonul nefolosit; reproduceți/auditul compilării PDF din rădăcina depozitului înainte de a afirma că aceasta este acceptată |
| Politica de îmbinare | Păstrați interdicția actuală sau activați explicit îmbinarea automată prin politica obișnuită a depozitului; nu ocoliți niciodată politica |
| Completitudinea conținutului | Finalizați revizuirea independentă a graficelor/textelor/autorilor/și disponibilității Python-R; scanările markerilor structurali și execuția nu certifică fiecare explicație |

### CI recomandată, neimplementată și neîmbinată

Propuneți un PR separat/pentru fluxul săptămânal de calificare, pe `pull_request` și cu un program săptămânal, permisiuni implicite doar pentru citire, acțiuni fixate prin SHA, concurență limitată/și limite de timp, precum și încărcarea dovezilor privind eșecurile. Ar trebui să ruleze instalarea curată a chestionarelor/testele/lintul/compilarea și verificările activelor generate, verificările linkurilor, soluțiile Python complete prin nbconvert și notebookurile R/și fișierele Rmd într-o lucrare configurată pentru R 4.x.

Clasificați separat substituenții din materialele inițiale și soluțiile complete. Precizați explicit cerințele privind seturile de date externe și folosiți date de test permise din cache sau lucrări dedicate cu acces la date; nu creați niciodată un rezultat favorabil prin omiterea celulelor de cod eșuate, suprimarea globală a avertismentelor sau utilizarea tacită a unui alt set de date. Păstrați acreditările și seturile de date cu acces restricționat în afara execuției PR-urilor din forkuri. Acest flux de lucru umbrelă este doar o propunere; #1103 modifică două fluxuri de lucru existente, nu acest nou control propus.

## Anexă cu dovezi și dependențe

Dovezile într-un format lizibil automat sunt păstrate în artefacte private ale sesiunii: inventarul de bază, toate cele 51 de rezultate ale notebookurilor/duratele/jurnalele, rezultatele linkurilor extrase, rezultatele finale din browser, rulările PR-urilor candidate, verificările hashurilor fluxurilor de lucru, versiunile dependențelor/rezultatele învechite și ID-urile recenziilor publicate. Datele JSON brute ale alertelor de securitate, notele private ale avizelor și datele descărcate din corpusuri **nu sunt** incluse în acest raport.

Secțiunile generate de mai jos expun doar dovezi de execuție/privind dependențele/și linkurile, care nu sunt sensibile. O verificare blocată sau eșuată este păstrată în mod intenționat, nu înlocuită cu un rezumat care pare să indice succesul.

<!-- GENERATED_EVIDENCE -->

### A. Inventarul dependențelor și deciziile privind versiunile

Importurile Python de mai jos sunt asociate distribuțiilor, acolo unde este cazul. Modulele din biblioteca standard și cele locale depozitului sunt separate; un inventar lexical al importurilor nu poate identifica toate dependențele încărcate dinamic. Versiunile instalate descriu mediul izolat al evaluării, nu un fișier universal de blocare a versiunilor inclus în depozit.

Inventarul [de dependențe lizibil automat](../../REVIEW_DEPENDENCIES.json) include mapări de importuri pe sursă/și pachete R, fiecare intrare din ambele fișiere de blocare npm (fără acreditări pentru registru/URL-uri), manifeste directe, cerințe și mediul de validare izolat. Valorile SHA-256 ale fișierelor de blocare asociază inventarul cu fișierele inspectate.

| Import rădăcină | Distribuție / versiune instalată | Fișiere sursă |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | biblioteca standard Python | 1 |
| `collections` | biblioteca standard Python | 5 |
| `common` | modul local din depozit | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | biblioteca standard Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | biblioteca standard Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | biblioteca standard Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | biblioteca standard Python | 2 |
| `random` | biblioteca standard Python | 8 |
| `rlboard` | modul local din depozit | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | biblioteca standard Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | biblioteca standard Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | biblioteca standard Python | 4 |
| `zipfile` | biblioteca standard Python | 4 |

Singurul fișier de cerințe Python urmărit găsit în domeniul analizat este `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, toate fără versiuni fixate. Alte lecții se bazează pe instrucțiuni/de import, nu pe un fișier de blocare partajat complet.

**Inventarul pachetelor R directe:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Versiunile și/starea de învechire nu au fost verificate în absența R; pachetele tranzitive instalate de aceste meta-pachete nu sunt fixate separat aici.

| manifest npm | Dependență directă | Interval declarat |
|---|---|---|
| `package.json` (depDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependențe) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependențe) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependențe) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Au fost inventariate atât fișierul de blocare din rădăcină, cât și cele pentru quiz. Manifestul PDF din rădăcină declară docsify-to-pdf 0.0.5; registrul a indicat, de asemenea, că 0.0.5 este cea mai recentă versiune, ceea ce nu demonstrează că graful tranzitiv sau execuția PDF sunt sigure. Eșecul auditului rămâne nerezolvat.

| Dependența quizului raportată de npm outdated | Curentă | Dorită | Cea mai recentă versiune din registru |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/compilatorul 3.6 RC și Vue I18n 12 alpha nu au fost adoptate. Router 5 și ESLint 10 sunt candidați suplimentari pentru versiuni majore, neactualizați în mod tacit și neprezentați ca fiind testați prin validarea cu Router 4 / ESLint 9. Toate intervalele declarate existente au fost respectate. Singurul pachet Python instalat raportat ca învechit a fost mpmath 1.3.0, față de 1.4.1; SymPy instalat necesită `mpmath>=1.1.0,<1.4`, astfel că o actualizare fără discernământ ar încălca această constrângere.

**Interfețe depreciate/și eliminate reproduse:** sklearn `multi_class`; pandas orar `H` și `as_matrix`; NumPy `np.float`; tipuri mixte `corr`; seaborn `FacetGrid(size=...)` și poziționale `lineplot`; TextBlob `translate`; contracte vechi de resetare Gym/pas/redare. Nu a existat nicio `mean_squared_error(squared=...)` apelare în sursele inspectate pentru seriile temporale în limba engleză, așadar nu a fost făcută nicio înlocuire speculativă.

**Dependențe/CDN pentru browser:** Docsify 4.13.1 a fost observat în timpul execuției. Fișierul HTML pentru bucătărie face referire la ONNX Runtime Web 1.9.0. Aplicația efectivă din browser a încărcat acel runtime/pentru model, a respins selecția goală și a returnat japanese pentru soy sauce, în concordanță cu inferența ONNX nativă. Aceste teste sumare nu demonstrează toate combinațiile, acuratețea, integritatea CDN-ului sau compatibilitatea cu versiunile viitoare ale browserului.

### B. Registrul de execuție al notebookurilor originale

Acestea sunt rezultatele de referință originale, nu totaluri actualizate după remedieri independente. Duratele reprezintă măsurători pentru fiecare proces de notebook, nu timpul total de execuție.

| Notebook | Rezultat de referință | Secunde |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | a eșuat | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | blocat - R indisponibil | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | a trecut | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | a trecut | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | blocat - R indisponibil | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | a trecut | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | a trecut | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | blocat - R indisponibil | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | a trecut | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | a trecut | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | blocat - R indisponibil | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | a trecut | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | a eșuat | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | a trecut | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | a trecut | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blocat - R indisponibil | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | a trecut | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | a trecut | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blocat - R indisponibil | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | a eșuat | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | a trecut | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blocat - R indisponibil | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | a trecut | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | a trecut | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | a trecut | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | a trecut | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blocat - R indisponibil | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | a eșuat | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | a trecut | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | blocat - R indisponibil | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | a eșuat | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | a eșuat | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | a eșuat | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | a eșuat | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | a eșuat | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | a eșuat | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | a eșuat | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | a eșuat | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | a eșuat | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | a eșuat | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | a trecut | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | a eșuat | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | a trecut | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | a eșuat | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | a eșuat | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | a eșuat | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | a eșuat | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | a eșuat | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | a eșuat | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | a eșuat | 41.7 |
| `PyTorch_Fundamentals.ipynb` | a trecut | 18.6 |

Cele nouă surse Rmd au fost, de asemenea, inventariate, dar nu au fost randate. Erorile brute, avertismentele și copiile executate rămân private. Unele notebookuri originale suprimă avertismentele intern, astfel că înregistrarea avertismentelor nu este exhaustivă. Notificările Windows/privind bucla de evenimente Jupyter și avertismentele nefatale ale modelelor nu au fost etichetate în mod eronat drept remedieri reușite ale avertismentelor de depreciere.

### C. Ținte externe care returnează 404/410 la momentul de referință

Starea HTTP este un instantaneu, nu o dovadă a retragerii permanente. URL-urile sunt afișate ca text de cod, astfel încât această anexă de dovezi să nu prezinte destinații despre care se știe că nu funcționează drept linkuri de învățare recomandate. Unsprezece ținte retrase pentru quizurile R au fost înlocuite în #1099; țintele de referință rămase încă necesită selecție editorială și/revalidare.

| Stare | Țintă originală |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Patru referințe interne lipsă erau cele două căi către imagini din notebookul R de regresie (`../images/slope.png`, `../images/calculation.png`) și lipsa `https://` de pe URL-ul janitor din notebookul R și din Rmd. #1048 acoperă aceste căi și alte căi conexe din lecțiile anterioare; nu a fost considerat deja integrat.

### D. Familii de comenzi reproductibile și limitări

Scripturile de sesiune păstrate înregistrează argumentele exacte și pregătirea copiilor de unică folosință. Cele de mai jos sunt familii de comenzi, nu o afirmație că fiecare apelare opțională a trecut.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Comenzile pentru testul de mai sus au trecut pe noul graf; testul activelor din producție a trecut de două ori. Buildul documentat `/ml-test/` cu base-path și ruta din browser au trecut, de asemenea. Vechiul proxy harness înghețat pentru PR-1089 nu este un test generic pentru Vite și nu a fost prezentat ca trecând pe noua aplicație.

Clasificarea candidaților/Execuțiile de consolidare au folosit copii de unică folosință. Comenzile de instalare au fost excluse pentru a evita modificarea mediului de validare partajat; celulele mixte de instalare/și import și-au păstrat importurile. Buclele de antrenare nu au fost scurtate. Eșecul inițial al Gym cauzat de omiterea importului și expirarea timpului Q-learning cu buget redus au fost probleme corectate ale bugetului harnessului/; rezultatele finale ale rulărilor complete sunt înregistrate separat, nu șterse.

Soluția de analiză a sentimentelor a trecut ulterior toate cele șase celule după pregătirea locală a cărții 1342 din Project Gutenberg, aflată în domeniul public, și instalarea componentei NLTK `punkt_tab` resursă. Această configurație locală nu a fost comisă și este distinctă de o solicitare reușită către un serviciu extern de traducere, care a fost limitată de rata de solicitări.

Auditul npm de la rădăcină a eșuat; randarea în R/rulările kernelului, compilarea containerului, soluțiile complete pentru recenziile hoteliere și o singură rerulare unificată, după remedieri, a întregului conținut rămân incomplete. Aceste lacune împiedică o afirmație generală că totul este în regulă sau că toate problemele de securitate au fost rezolvate.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->