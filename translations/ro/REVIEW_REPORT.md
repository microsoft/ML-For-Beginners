# Evaluarea stării depozitului

Data evaluării: **9 decembrie 2026**. Linia de bază originală: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Remedierile ulterioare și validările candidaților au folosit ramurile identificate individual, descrise mai jos; aceasta **nu este** o certificare unică, curată, după remediere, a fiecărui tutorial.

Evaluarea a urmat `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, și `TROUBLESHOOTING.md`. Checkout-ul parțial a exclus elementele generate `translations/` și `translated_images/`. Remedierile vizează doar sursele în limba engleză; traducerile generate ale curriculumului trebuie resincronizate prin Co-op Translator. Autorii, mulțumirile, licențele și substituenții exercițiilor pentru cursanți existenți au fost păstrați.

## 1. Rezumat executiv

**Starea generală: 5/10, provizoriu.** Aceasta este o apreciere a responsabilului de întreținere, nu un scor statistic al calității. Execuția, acuratețea tehnică, linkurile, validarea securității și automatizarea întreținerii primesc fiecare între 1/și 2: au fost verificate îmbunătățiri semnificative, dar niciunul dintre aceste domenii nu este complet validat. Scorul nu trebuie interpretat ca aprobare pentru lansare.

Registrul inițial al execuțiilor conține **51 de notebookuri: 20 au trecut, 22 au eșuat, iar 9 au fost blocate deoarece R nu era disponibil**. Dintre cele 42 de notebookuri Python, 20 s-au executat inițial până la capăt; exercițiile goale sunt incluse în aceste numărători brute. Relansările specifice au verificat ulterior soluțiile reparate, structura restaurată a materialelor inițiale, predicțiile Flask reale, inferența ONNX, aplicația de test și navigarea Docsify. Un material inițial gol care trece este doar o verificare de bază a analizării/și execuției, nu înseamnă că lecția a fost parcursă integral.

Au fost deschise nouă PR-uri axate pe remedieri. Ulterior, GitHub a raportat că toate nouă au fost îmbinate; aceste îmbinări au avut loc în afara comenzilor de îmbinare din această sesiune. Toate cele 25 de PR-uri deschise anterior au primit recenzii cu protecție pentru ramura principală; două recenzii de execuție au fost actualizate după finalizarea execuțiilor îndelungate. Cele șapte probleme inițiale rămân deschise, cu dispoziții și comentarii redactate mai jos.

### Primele 10 riscuri și decizii restante

1. **Scurgerea datelor de evaluare:** datele de clasificare sunt reeșantionate înainte de împărțirea în seturi de antrenare/și testare în sursa originală. #1069 este corecția esențială; validarea Python combinată cu #1070 a trecut, dar necesită în continuare revizuirea responsabilului de întreținere.
2. **Calificare incompletă între limbaje:** nouă notebookuri R și nouă surse Rmd nu au fost executate/sau randate. Compatibilitatea pachetelor R și HTML-ul generat de R nu pot fi certificate pe baza execuțiilor Python.
3. **API-uri vechi pentru învățarea prin întărire:** #Soluția Gymnasium din 1087 se execută, dar migrarea rămâne într-un PR funcțional existent, care necesită revizuire. O execuție stocastică a avut o recompensă medie de 190.17; aceasta nu a demonstrat că CartPole-v1 a fost rezolvat.
4. **Restanțe de securitate nerezolvate:** linia de bază conținea 26 de alerte Dependabot și 60 de alerte de scanare a codului. Auditurile locale curate ale unor medii selectate nu închid aceste alerte și nu dovedesc siguranța întregului depozit.
5. **HTML R generat:** 57 de alerte de scanare a codului privesc HTML R generat/și conținutul vendor. Regenerați folosind un lanț de instrumente R acceptat și rescanați; nu editați manual bibliotecile/minificate incluse.
6. **Condiții preliminare pentru date externe:** soluțiile pentru recenziile hoteliere necesită setul de date Kaggle obținut separat și fișierele derivate. Nu s-a ocolit nicio cerință de autentificare, licențiere sau descărcare a setului de date.
7. **Semantica ARIMA:** Compatibilitatea tensorului orar/a fost reparată, dar orizontul din README/și corecțiile axelor din #1072 rămân o decizie separată de revizuire. Nu îmbinați tabelul cu ținta suplimentară din #1065.
8. **Restanțe privind linkurile:** 29 de destinații externe unice au returnat inițial 404/410, iar 32 nu au putut fi verificate. Au fost înlocuite unsprezece puncte finale retrase ale testelor R, însă verificarea completă a linkurilor nu a fost reluată pe o singură revizie combinată finală.
9. **Porți automatizate incomplete:** fluxurile de compilare actuale nu califică fiecare soluție Python/R, condiție preliminară a setului de date și link pentru fiecare PR. Îmbinarea automată în depozit este dezactivată; nu a fost ocolită.
10. **Proveniența lansărilor folosește încă artefacte-șablon:** conexiunea de ieșire SLSA a fost reparată, dar fluxul de lucru creează în continuare artefacte substituente. Un responsabil de întreținere trebuie să selecteze subiecte reale pentru lansare sau să elimine șablonul nefolosit.

### Mediu și acoperire

| Domeniu | Rezultat măsurat |
|---|---|
| Python | Mediu Python 3.11.14 izolat; execuția sursei în copii temporare |
| Stiva de bază testată | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Alte medii de execuție testate | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / container | `Rscript` indisponibil; motorul Linux Docker indisponibil. Nu se afirmă că s-a compilat cu R 4.x sau devcontainer |
| Integritatea testelor | 52 de ID-uri de teste în engleză, 156 de întrebări, exact o cheie de răspuns pentru fiecare întrebare |
| Inventarul linkurilor | 1.409 apariții de linkuri extrase; 570 de URL-uri externe unice: 509 funcționale, 29 cu HTTP 404/410, 32 blocate/neverificate; patru destinații interne cu adevărat lipsă |
| Docsify | Versiunea 4.13.1 a fost randată; bara laterală rădăcină avea 19 linkuri; navigarea lecției regression-tools a fost randată cu 15 linkuri în bara laterală și ID-ul testului 9/10 |
| Revizuirea conținutului | Revizuire tehnică specifică a eșecurilor, API-urilor, ordinii evaluării, semanticii prognozelor și testelor; nu este o verificare independentă exhaustivă a fiecărei afirmații în proză, diagrame sau atribuiri autorilor |

Dependențe/inventarul importurilor include ajutoarele și celulele notebookurilor Python, manifestul de cerințe Python, ambele manifeste npm/fișierele lock și declarațiile bibliotecilor R. Numărătorile și API-urile depreciate de mai jos sunt mai fiabile decât presupunerea că fiecare dependență declarată este fixată sau testată independent.

## 2. Rezultate pe fiecare lecție

Tabelul face distincția între o soluție executată și un material inițial care conține exerciții. **R blocat** înseamnă că nici notebookul R, nici fișierul Rmd corespunzător nu au fost calificate. **N/A** înseamnă că nu există un notebook corespunzător în acea lecție, nu că textul acesteia a fost certificat independent.

Coloana cu linkuri defecte numără destinațiile externe unice care au returnat 404/410 în instantaneul original din arborele lecției respective. Zero nu exclude solicitări blocate, conținut soft-404, linkuri generice către pagina principală a testelor sau destinații interne lipsă. Toate cele 26 de perechi test-README ale lecțiilor evaluate în engleză au fost reparate și verificate în raport cu titlurile active din #1097.

| Lecție | Execuții (Py/R) | Probleme de acuratețe / limitări | API-uri învechite | Linkuri defecte, linia de bază | Acțiune |
|---|---|---|---|---:|---|
| 1. Introducere în ML | N/A / N/A | Trei concepte din test necesitau o formulare mai precisă; nu se afirmă că tot ML-ul simulează un creier | Niciuna stabilită în revizuirea specifică a textului | 0 | #1104 modifică patru șiruri de text din testul în engleză |
| 2. Istoria ML | N/A / N/A | Nu a fost stabilit niciun defect tehnic specific; afirmațiile istorice nu au fost reverificate exhaustiv pe baza surselor | N/A | 0 | Linkurile testului au fost reparate; păstrați verificarea ulterioară a conținutului |
| 3. Echitate | N/A / N/A | Înlocuirile resurselor IA responsabilă au rezolvat independent problema | Destinații ale resurselor retrase | 0 | #1046 revizuit; îmbinarea automată respinsă de politica depozitului |
| 4. Tehnici de ML | N/A / N/A | Nu a fost stabilit niciun defect specific; nu reprezintă o certificare completă a acurateței | N/A | 0 | Linkurile testului au fost reparate |
| 5. Instrumente de regresie | Soluția a trecut; verificarea de bază a materialului inițial restaurat a trecut / R blocat | Materialul inițial gol trebuie să rămână un exercițiu, nu o soluție copiată | Niciunul care să blocheze soluția Python | 1 | #1096 a fost îmbinat; validarea R este încă necesară |
| 6. Date de regresie | Material inițial Python/soluția a trecut / R blocat | Nu a fost stabilit niciun defect nou de execuție | Nu a fost găsit niciun API Python blocant | 0 | Păstrați distincția dintre rezultatul soluției și exercițiul pentru începători |
| 7. Regresie / polinomială | Python a trecut / R blocat | Înlocuirea propusă în #1057 indică o secțiune despre transformarea logaritmică | Link către resursă, nu API de model | 3 | Sugestie de ancoră pentru polinom, publicată în linie; #1048 acoperă mai multe linkuri R/imagini |
| 8. Regresie logistică | Python a trecut / R blocat | Nu a fost stabilit niciun defect nou de execuție | Destinația eliminată din documentația pandas necesită o înlocuire potrivită | 1 | Păstrați semantica modelului; finalizați validarea R/și a linkurilor |
| 9. Aplicație web UFO | Soluția a trecut; verificarea de bază a materialului inițial a trecut / N/A | Predicția reală/testele ordinii caracteristicilor au trecut după remedierea/validării și configurării; fără afirmații despre acuratețe | Rămân avertismente în notebookul de antrenare nemodificat | 0 | #1096 și #1100 au fost îmbinate |
| 10. Introducere în clasificare | Soluția a trecut; a fost relansată și cu remedierile candidate / R blocat | SMOTE trebuie aplicat după împărțirea datelor originale; vechiul CSV echilibrat trebuie regenerat | Corecție a ordinii evaluării, nu doar de sintaxă | 2 | #1069 a fost revizuit; patru execuții combinate ale soluției Python au trecut |
| 11. Primii clasificatori | Linia de bază a eșuat; soluția candidată a trecut / R blocat | Păstrați intenția explicită OvR eliminând în același timp argumentul depreciat | Eliminat `multi_class` | 3 | #1070 + #Execuția combinată cu 1069 a trecut; nu este o CI independentă pentru capul PR-ului |
| 12. Mai mulți clasificatori | Soluția a trecut; relansarea candidatului a trecut / R blocat | Moștenește problema ordinii evaluării/datelor de clasificare | Nu a fost stabilit niciun API blocant separat | 2 | #1069; R și linkurile sursă necesită în continuare validare |
| 13. Clasificare aplicată | Soluția a trecut; inferența ONNX nativă și în browser a trecut / N/A | Aceeași problemă de scurgere a datelor; verificarea de bază a inferenței nu validează acuratețea | Și mediul de execuție CDN al browserului existent a încărcat modelul | 0 | #1069 a fost revizuit; vectorul pentru sosul de soia a produs rezultate `japanese` în ambele medii de execuție |
| 14. Vizualizarea grupării | Linia de bază a eșuat; soluția completă reparată a trecut / R blocat | Limitați corelația la caracteristici numerice | `corr` tipuri mixte; seaborn `FacetGrid(size=...)` | 3 | #1098 a fost îmbinat; invariantele/graficului numeric au trecut |
| 15. K-means | Linia de bază a eșuat; soluția completă reparată a trecut / R blocat | Notebookul tester clasifică incorect o țintă continuă; nu a fost reproiectat intenționat | seaborn pozițional `lineplot`; celula de proză marcată drept Python | 2 | #1098 a fost îmbinat; verificările cotului/și ale grupurilor au trecut; testerul necesită o decizie de modelare |
| 16. Introducere în NLP | N/A / N/A | Resursele NLTK trebuie instalate împreună cu pachetele Python | Corpus/condiții preliminare ale resurselor | 0 | Nu considerați instalarea pachetelor drept instalarea corpusului |
| 17. Sarcini NLP | N/A / N/A | Nu se face nicio afirmație specifică despre execuție pentru exemplele exclusiv textuale | Corpus extern retras/destinația resursei | 1 | Selectați o resursă înlocuitoare |
| 18. Traducere / a sentimentului | Liniei de bază îi lipsea textul local; toate cele șase celule ale soluției au trecut ulterior, după instalarea condițiilor preliminare / N/A | Carte din domeniul public + `punkt_tab` necesar; serviciul de traducere înlocuitor a returnat limitări de rată | Eliminat `TextBlob.translate()` din proză | 0 | #1071/#1062 a fost revizuit; aprobarea dependenței rămâne nerezolvată în privat |
| 19. Recenzii hoteliere 1 | Verificarea de bază a trecut; soluția blocată de o condiție preliminară / N/A | Este necesar setul de date Kaggle; soluția completă nu a fost calificată | Nicio concluzie despre API în afara blocajului de date | 0 | #1096 a fost îmbinat; obțineți un set de date permis și reluați execuția |
| 20. Recenzii hoteliere 2 | Verificarea de bază a trecut; trei soluții blocate de condiții preliminare / N/A | Sursă/sunt necesare date filtrate despre hoteluri; acuratețea rezultatului nu a fost verificată | Nicio concluzie despre API în afara blocajului de date | 0 | #1096 a fost îmbinat; executați toate etapele după pregătirea permisă a datelor |
| 21. Introducere în serii temporale | Linia de bază a eșuat; soluția completă reparată a trecut în 46.25s / N/A | S-a verificat păstrarea exactă a celor 26.304 de rânduri de intrare | Frecvență orară cu majusculă | 0 | #1101 a fost îmbinat; au fost incluse toate copiile funcțiilor auxiliare |
| 22. ARIMA | Linia de bază a eșuat; soluția completă de compatibilitate a trecut în 581.67s / N/A | Orizontul/din proză/problema axelor rămâne separată; MAPE raportat depinde de execuție | `H` frecvență, eliminată `as_matrix` | 0 | #1101 a fost îmbinat; #1072 a fost revizuit, #1065 solicită modificări |
| 23. SVR | Linia de bază a eșuat; soluția a trecut în 45.81s / N/A | Notebookul funcțional se oprește intenționat la `x_train, y_train = None`; nu este un defect al unei soluții complete | Eliminat `as_matrix`, valori implicite orare | 0 | #1101 a fost îmbinat; avertismentul privind numele caracteristicilor rămâne |
| 24. Învățare Q | Linia de bază a eșuat; ambele soluții candidate au trecut / N/A | Principală: 78.5s, temă: 156.9s; timpii și rezultatele stocastice nu sunt garanții deterministe | Eliminat `np.float`; indentarea README | 0 | #1088 a fost revizuit pe baza dovezilor finale ale execuției complete |
| 25. Gym | Linia de bază a eșuat; soluția completă candidată a trecut în 1,207.9s / N/A | 100,000 de episoade de antrenare; recompensa medie la evaluare 190.17/100 de episoade, nu o afirmație că sarcina a fost rezolvată | Gym la Gymnasium; API-urile reset/step/render | 1 | #1087 a fost revizuit; consolidați #1082; interfața desktop nu a fost verificată |
| 26. Aplicații din lumea reală | N/A / N/A | Nu a fost stabilit niciun defect tehnic specific | Implementare retrasă/resurse de segmentare | 2 | Linkurile testului au fost reparate; selecția resurselor rămâne de făcut |
| Post-scriptum suplimentar de depanare | N/A / N/A | Nu există o pereche de teste definite în engleză; nu inventați și nu reutilizați ID-uri de evaluare fără legătură | N/A | 0 | Responsabilul curriculumului trebuie să decidă dacă lecția evaluată este o lecție propriu-zisă sau un post-scriptum neevaluat |
| Supliment: noțiuni fundamentale PyTorch | Notebookul complet a trecut în 18,6 s / N/A | Execuția nu reprezintă o certificare pedagogică completă a/conținutului | Nicio API blocantă în PyTorch testat | Consultați inventarul rădăcină | Păstrați separat de cele 26 de evaluări clasice de învățare automată |

Toate cele 27 de fișiere README de post-scriptum ale lecțiilor/conțineau marcaje pentru teme,/provocări/de revizuire sau verificări ale cunoștințelor. Această verificare structurală nu dovedește calitatea sau exhaustivitatea fiecărui exercițiu. Navigarea rădăcină enumeră 25 de lecții numerotate și două post-scriptumuri, în timp ce depozitul descrie 26 de lecții evaluate; clarificați prezentarea fără a modifica mențiunile autorilor sau a inventa evaluări.

### Verificări ale aplicației

Reparația Flask are zece teste specifice care folosesc un model antrenat din notebookul real al soluției, într-un arbore temporar de date. Acestea acoperă caracteristici valide,/reordonate,/zecimale, cardinalitate exactă, valori lipsă,/suplimentare,/duplicate,/nenumerice,/nefinite/și în afara intervalului, limite incluzive, localizarea modelului dintr-un director de lucru extern, indicații pentru model lipsă și pornirea directă fără modul de depanare. Fișierul pickle vechi, urmărit de Git, nu a fost înlocuit și nici prezentat drept model portabil.

Modelul ONNX de clasificare aplicată s-a încărcat în ONNX Runtime 1.32.0 și a returnat `thai` pentru o verificare rapidă cu un vector zero float32 de forma `(1, 380)`. Aplicația reală din browser a încărcat și runtime-ul CDN al acesteia/modelul: selectarea sosului de soia a produs `japanese`, în concordanță cu inferența nativă, cu caracteristica 327 activată. Selecția goală a afișat mesajul de validare așteptat, fără erori de inferență capturate. Acestea sunt verificări rapide ale încărcării,/intrării,/ieșirii și interfeței, nu validări ale acurateței sau ale tuturor combinațiilor de intrări.

## 3. Triajul problemelor

Toate cele șapte probleme deschise au fost preluate folosind `gh issue list --state open --limit 500` și câmpuri structurate. Toate cele șapte sunt valide în raport cu versiunea de bază originală relevantă; niciuna nu a fost închisă tacit ca fiind învechită și nici declarată remediată doar pentru că există un PR candidat.

Comentariile următoare sunt ciorne, nu comentarii publicate la probleme. Etichetele sunt recomandări, nu afirmații că etichetele au fost aplicate. Informațiile despre vulnerabilități nu își au locul în aceste comentarii publice la probleme.

| # | Titlu | Categorie | Reproducere / stare | Acțiune recomandată |
|---|---|---|---|---|
| #1084 | Linkul către setul de date al temei nu funcționează (Licență poetică / Emily Dickinson) | Link nefuncțional / cerință preliminară privind datele | Valid; punctul final de înlocuire PoetryDB a returnat 446 de înregistrări de poezii, iar verificarea rapidă locală a sentimentelor a trecut | Link #1085; revizuire de către responsabil, apoi închidere după îmbinare/confirmat |
| #1081 | 8-Reinforcement/2-Gym Out of Date | Eroare / dependență | Eroare API veche, validă; #candidatul 1087 se execută complet | Consolidați #1087/#1082; nu îmbinați automat migrarea |
| #1063 | 7-TimeSeries/2-Erori ARIMA | Conținut / corectitudinea prognozei | Orizont valid/problemă de diagramă, independentă de compatibilitatea pandas reparată | Revizuiți #1072; preferați în loc de #1065; păstrați deschisă până la verificarea remedierii semantice |
| #1061 | funcția translate nu a fost găsită în textblob | Eroare / API eliminată | Valid cu versiunea curentă TextBlob; înlocuitorul propus a fost limitat de rata de solicitări | Consolidați #1071/#1062; decizia privind dependența rămâne privată |
| #1059 | multi_class folosit în tutorial, depreciat în sklearn 1.5 | Eroare / API eliminată | Soluția curentă a eșuat; candidatul explicit OvR a trecut | Revizuiți #1070 cu #1069; preferați în loc de #1060 |
| #1056 | Linkul exemplului de regresie polinomială nu mai este actual | Link nefuncțional | Valid; pagina nouă propusă rezolvă problema, dar subsecțiunea nu este corectă | Aplicați sugestia în linie la #1057; sarcină de documentare restrânsă, potrivită pentru începători, cu un PR activ deja existent |
| #1055 | SMOTE înainte de train_test_split contaminează evaluarea | Conținut / corectitudinea evaluării | Valid; eșantioanele sintetice nu trebuie să intre în distribuția de test | Revizuiți #1069, regenerați datele și revizuiți valorile metricilor; modificarea de modelare nu este potrivită pentru o problemă bună pentru începători |

**Ciornă pentru #1084:** „Mulțumim că ați raportat acest lucru. Linkul către corpusul temei trebuie înlocuit. Am verificat punctul final PoetryDB propus în #1085: JSON-ul expune titlurile și versurile poeziilor, iar exemplul de analiză a sentimentelor TextBlob din fișierul salvat/funcționează. Vă rugăm să revizuiți această înlocuire restrânsă; problema ar trebui să rămână deschisă până când actualizarea temei este îmbinată și confirmată.”

**Ciornă pentru #1081:** „Confirmat în raport cu dependențele actuale. Soluția completă #1087 rulează acum cu Gymnasium, inclusiv cele 100.000 de episoade de antrenare și ieșirea GIF într-un mediu fără interfață grafică. Acest lucru validează execuția, nu scorul unei sarcini rezolvate sau redarea pe desktop. Vă rugăm să consolidați modificările suprapuse din #1082 și să închideți această problemă numai după revizuirea și îmbinarea migrării.”

**Ciornă pentru #1063:** „Confirmat. Reparațiile de compatibilitate din #1101 nu rezolvă, de la sine, semantica țintei prognozei și a reprezentării grafice din README. #1072 abordează aceste aspecte; #1065 adaugă, în schimb, o țintă suplimentară pentru un orizont de trei pași. Vă rugăm să verificați orizonturile 1 și 3 și să păstrați README-ul și soluția consecvente înainte de a închide această problemă.”

**Ciornă pentru #1061:** „Confirmat: versiunea actuală TextBlob nu mai expune translate(). #1071 oferă o dependență separată pentru traducere, în timp ce #1062 face ca vechiul apel să nu poată fi executat. Solicitarea către serviciul extern de înlocuire a fost limitată la rata de solicitări în timpul revizuirii, așa că nu este prezentată drept complet calificată. Vă rugăm să stabiliți o abordare acceptată pentru serviciul opțional înainte de a închide această problemă.”

**Ciornă pentru #1059:** „Confirmat în mediul scikit-learn actual. Cu #1070 și corecția separată a ordinii evaluării din #1069 aplicate împreună, toate cele patru soluții Python pentru clasificare se execută. Aceasta este o dovadă bazată pe rularea patch-urilor combinate, nu pe CI independent pentru capul fiecărui PR. Vă rugăm să revizuiți modificarea explicită OneVsRestClassifier în loc să păstrați apelul principal învechit.”

**Ciornă pentru #1056:** „Confirmat. Pagina de înlocuire propusă în #1057 există, dar fragmentul acesteia duce la transformarea logaritmică, nu la exemple de regresie polinomială. O sugestie în linie indică acum secțiunea funcțională cu exemple de regresie polinomială. Vă rugăm să aplicați această corectare restrânsă și să resincronizați traducerile generate din engleză.”

**Ciornă pentru #1055:** „Confirmat. Împărțirea după supraeșantionare compromite distribuția de evaluare. #1069 mută supraeșantionarea în datele de antrenare; toate cele patru notebookuri cu soluții Python se execută împreună cu acesta și cu #1070. Vă rugăm să regenerați fișierul CSV original curățat, neechilibrat, în loc să reutilizați un artefact echilibrat anterior, și să revizuiți metricile rezultate pentru datele de testare păstrate înainte de a închide această problemă.”

## 4. Revizuirea cererilor de integrare

Inventarul original folosea `gh pr list --state open --limit 200`. Toate cele 25 de PR-uri existente au fost revizuite în privința scopului, reviziei capului, verificărilor, CLA, conflictelor, stării de îmbinare, traducerilor generate și vechimii. Recenziile au fost publicate numai după confirmarea faptului că PR-ul era încă deschis la capul inspectat; ancora greșită pentru regresia polinomială a primit o sugestie GitHub reală în linie./Coloana CI de mai jos conține verificările raportate de GitHub în instantaneul capturat. O verificare CLA sau CodeQL reușită nu înseamnă că notebookul s-a executat. Metadatele originale de îmbinare indicau că PR-ul putea fi îmbinat, dar era blocat în așteptarea revizuirii;

ulterior, răspunsurile de listă au indicat uneori/, ceea ce nu dovedește că un conflict sau o condiție de revizuire a dispărut. `UNKNOWN`Vechimea și inactivitatea sunt diferențe în zile calendaristice UTC până la 9 decembrie 2026, calculate folosind orele de creare și actualizare capturate înainte de publicarea acestor recenzii. Nu sunt măsurători ale orelor scurse și nici un motiv pentru a închide automat o remediere validă.

Vechimea și inactivitatea sunt diferențe în zile calendaristice UTC până la 9 decembrie 2026, folosind orele de creare și actualizare capturate înainte de publicarea acestor recenzii. Nu sunt măsurători ale orelor scurse și nici un motiv pentru a închide automat o remediere validă./de actualizare

<!-- PR_TABLE -->

| # | Titlu | Vechime / zile de inactivitate | Instantaneu CI | Risc | Decizie / recenzie efectivă |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Remediază np.float eliminat și eroarea de indentare din 1-QLearning | 8 / 8 | licență/cla: SUCCESS | Modificare funcțională a lecției | Candidatul complet a trecut; revizuire umană; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrează lecția 2-Gym de la Gym vechi la Gymnasium | 8 / 8 | licență/cla: SUCCESS | Migrare funcțională; învățare nedeterministă | Candidatul complet a trecut; consolidați #1082; revizuire umană; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Remediază încărcarea datelor orare în pandas 3 | 8 / 8 | licență/cla: SUCCESS | Acoperire parțială a compatibilității | Recomandăm închiderea; înlocuit de cel îmbinat #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Restabilește un corpus de poezii descărcabil pentru tema de analiză a sentimentelor NLP | 13 / 13 | licență/cla: SUCCESS | Modificare restrânsă a documentației privind resursele de date | Punct final/sentimentul local a fost verificat; decizie a responsabilului; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Actualizare a codului din README pentru clustering | 19 / 19 | licență/cla: SUCCESS | Domeniu mixt al fluxului de lucru; notebook nevalid | Au fost solicitate modificări; separați/eliminați modificările înlocuite; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrează exemplele Gym la Gymnasium | 31 / 18 | licență/cla: QUEUED | Migrare funcțională suprapusă | Consolidați cu #1087; cap distinct neexecutat; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | întreținere(i18n): sincronizează traducerile cu cele mai recente modificări ale sursei | 33 / 32 | Analizează (acțiuni): SUCCESS; Analizează (javascript-typescript): SUCCESS; Analizează (python): SUCCESS; licență/cla: QUEUED; CodeQL: SUCCESS | Traduceri generate; în afara domeniului de editare | Revizuire de către responsabilul traducerilor; fără îmbinare automată; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Corectează țintele prognozei ARIMA și axele reprezentării grafice | 33 / 0 | Analizează (acțiuni): SUCCESS; Analizează (javascript-typescript): SUCCESS; Analizează (python): SUCCESS; CodeQL: SUCCESS; licență/cla: SUCCESS | Corectitudinea prognozei | Validarea orizontului sugerat/și a reprezentării grafice; revizuire umană; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Înlocuiește API-ul de traducere eliminat din TextBlob | 33 / 0 | Analizează (acțiuni): SUCCESS; Analizează (javascript-typescript): SUCCESS; Analizează (python): SUCCESS; CodeQL: SUCCESS; licență/cla: SUCCESS | Serviciu nou/dependență; limitare de rată la execuție | Modificări sugerate; decizia privată privind dependența este în așteptare; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Înlocuiește parametrul depreciat LogisticRegression multi_class parametru | 33 / 0 | Analizează (acțiuni): SUCCESS; Analizează (javascript-typescript): SUCCESS; Analizează (python): SUCCESS; CodeQL: SUCCESS; licență/cla: SUCCESS | API eliminată; păstrați semantica OvR | Rulările combinate Python au trecut; revizuire umană; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Aplică SMOTE numai după împărțirea datelor de antrenare și testare | 33 / 0 | Analizează (acțiuni): SUCCESS; Analizează (javascript-typescript): SUCCESS; Analizează (python): SUCCESS; CodeQL: SUCCESS; licență/cla: SUCCESS | Scurgere de date în evaluare / valori metrici | Rulările combinate Python au trecut; revizuire/umană; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Corectează tabelul de ieșire și reprezentarea grafică din lecția ARIMA | 33 / 33 | licență/cla: SUCCESS | A patra țintă este incorectă | Au fost solicitate modificări; preferați #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Remediază exemplul TextBlob translate din 3-Translation-Sentiment | 35 / 33 | licență/cla: SUCCESS | Exercițiul rămâne imposibil de executat | Consolidați abordarea acceptată cu #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Remediere: multi_class eroare de parametru depreciat | 38 / 32 | licență/cla: SUCCESS | Apelul principal învechit este păstrat | Au fost solicitate modificări; preferați #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Remediază linkul nefuncțional către exemplele de regresie polinomială (#1056) | 41 / 33 | licență/cla: SUCCESS | Destinație către subsecțiunea greșită | Au fost solicitate modificări; înlocuire în linie publicată; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licență/cla: QUEUED | Proiect rădăcină fără legătură și neintegrat | Recomandăm închiderea sau o propunere separată, cu domeniu bine definit; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Remediază notebookul gol prin restabilirea unei structuri JSON valide (#1010) | 62 / 33 | licență/cla: QUEUED | Soluția completă înlocuiește exercițiul pentru cursant | Recomandăm închiderea; înlocuit de #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Remediază căile imaginilor și linkurile nefuncționale din notebookurile cu soluții R | 63 / 33 | licență/cla: SUCCESS | Linkuri de documentare în sursele R | Rebazare sugerată; redarea R nu este disponibilă; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Direcționează linkul STAT 501 Polynomial Regression Examples către pagina actuală | 72 / 33 | licență/cla: SUCCESS | Traduceri generate; subsecțiune greșită | Au fost solicitate modificări; consolidați corectarea în engleză; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Înlocuiește linkul retras Microsoft Responsible AI | 72 / 26 | licență/cla: SUCCESS | Modificare minoră a linkului către resursă | Îmbinarea automată protejată a fost respinsă; decizie a responsabilului; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | remediază utilizarea depreciată a pandas as_matrix utilizare | 88 / 33 | licență/cla: SUCCESS | Parțială/modificare duplicată a funcției ajutătoare | Recomandăm închiderea; înlocuit de #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Adăugați în README ghidul rapid GitHub Codespaces și foaia de parcurs pentru traseele curriculare | 88 / 33 | licență/CLA: REUȘIT | adăugare substanțială a configurării/foii de parcurs | Se recomandă separarea/clarificarea cerințelor; revizuirea de către responsabil; [COMENTARIU](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | corectează(documentație): actualizează formatarea textului în notebookul 2-Regression tools | 90 / 33 | licență/CLA: ÎN AȘTEPTARE | Exemplul complet înlocuiește materialul de pornire | Se recomandă închiderea; înlocuit de #1096; [COMENTARIU](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Înlocuiește as_matrix() cu to_numpy() pentru tablouri | 121 / 33 | licență/CLA: REUȘIT | Modificare duplicată a funcției helper centralizate | Se recomandă închiderea; înlocuit de #1101; [COMENTARIU](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Înlocuiește as_matrix() cu to_numpy() pentru compatibilitate | 121 / 33 | licență/CLA: REUȘIT | Doar o funcție helper locală | Se recomandă închiderea; înlocuit de #1101; [COMENTARIU](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Acțiuni de îmbinare

Singura încercare de îmbinare a fost protejată `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, după verificarea domeniului său restrâns și a destinațiilor de înlocuire. GitHub a respins-o deoarece îmbinarea automată nu este activată pentru acest depozit. Nu a urmat nicio îmbinare imediată, utilizare a unei API alternative de îmbinare, împingere forțată sau ocolire a protecțiilor.

În această sesiune nu au fost îmbinate automat migrări de versiune majoră, modificări ale fluxurilor de lucru, PR-uri generate de traduceri sau modificări substanțiale de modelare. Ulterior, GitHub a raportat îmbinarea unor PR-uri de remediere nou deschise; stările lor actuale sunt enumerate mai jos, fără a atribui acele acțiuni externe de îmbinare acestei evaluări.

## 5. Constatări și limitări privind securitatea

Înregistrările sensibile ale scanerului și cercetarea privind aplicabilitatea au fost păstrate în artefacte private ale sesiunii. Nu au fost publicate detalii despre vulnerabilități în probleme publice. Proiectul privat de triere orientat spre MSRC **nu este** un aviz trimis și nu afirmă că rezultatele scanerului au fost validate drept vulnerabilități exploatabile.

La momentul de referință existau **26 de alerte Dependabot deschise** (3 critice, 8 ridicate, 13 medii, 2 scăzute), **60 de alerte de scanare a codului deschise** (43 ridicate, 17 medii), iar răspunsul API capturat nu conținea înregistrări de alerte pentru scanarea secretelor. Numărătorile diferiților scaneri se suprapun și nu trebuie însumate pentru a obține un număr de vulnerabilități distincte exploatabile. Un răspuns gol la scanarea secretelor nu dovedește că nu există secrete în istoric.

| Severitate | Domeniu | Constatare / starea dovezilor | Remediere sau acțiune următoare | PR |
|---|---|---|---|---|
| CRITICĂ / RIDICATĂ / MEDIE / SCĂZUTĂ, atribuită de scaner | Alerte privind dependențele | 26 de alerte de referință; nu s-a stabilit care sunt afectate în întregul depozit și nici închiderea lor | Rescanați grafurile îmbinate; efectuați în privat trierea alertelor rămase, specifice manifestelor | #1102 înlocuiește graful testului, nu toate dependențele depozitului |
| RIDICATĂ / MEDIE, atribuită de scaner | Scanarea codului | 60 de alerte de referință; 57 privesc HTML R generat/conținutul furnizorului | Regenerați cu un lanț de instrumente R compatibil și rescanați; evaluați în privat înregistrările rămase din codul de primă parte | Fără respingere globală sau modificare manuală a bibliotecilor minificate |
| Constatare din auditul dependențelor, nu o afirmație privind exploatarea | Graful npm al testului | Audit inițial: 41 de constatări; noul graf blocat: zero raportate | Instalarea curată, compilarea, lintul, testele specifice și verificarea completă în browser au trecut | #1102 |
| Întărire de securitate SCĂZUTĂ | Domeniile de autorizare ale tokenurilor fluxului de lucru existente | Blocarea/compilării SLSA nu avea domenii minime explicite | Sarcina de blocare a problemelor limitată la scrierea problemelor; permisiunea implicită de compilare făcută doar pentru citire; domeniile existente pentru proveniență păstrate | #1103 |
| Corectitudine SCĂZUTĂ / integritate | Rezultatul fluxului de lucru pentru proveniență | Pasul hash emitea o cheie diferită de cea folosită de consumatorul rezultatului sarcinii | Conectați cheia `digests` emisă și verificați hashurile fișierelor reale | #1103; subiectele reale ale versiunii necesită în continuare o decizie |
| Întărire de securitate; nu s-a stabilit nicio exploatare la distanță | Tutorial Flask local | Intrările/configurarea/comportamentul de depanare era fragil; s-a observat doar încărcarea de încredere a modelului local | Caracteristici finite/denumite și cu interval verificat, erori explicite, cale deterministă pentru model și pornire fără depanare | #1100 |
| Aplicabilitate neconfirmată | Dependență opțională, folosită doar pentru validare | Intervalul deschis al unui aviz istoric a produs un semnal suplimentar; nu s-a stabilit că versiunile ulterioare sunt malițioase | Adăugarea a fost eliminată fără a suprima avizul; auditul mediului restaurat raportează zero; urmărirea privată a fost păstrată | Această evaluare nu a adăugat nicio dependență nouă în urma experimentului |
| Neverificat | Instrumentele PDF din rădăcina depozitului | Auditul npm din rădăcină a eșuat cu „must provide string spec” atât prin încercările cu registrul configurat, cât și prin cele directe | Reparați/reproduceți auditul/graful instrumentelor separat; nu este un rezultat curat | Urmărire de către responsabil |

Toate cele cinci fluxuri de lucru actuale inspectate foloseau deja referințe de acțiuni bazate pe SHA-ul commitului. Nu s-a stabilit nicio `pull_request_target` utilizare sau interpolare directă în comenzile shell a expresiilor de evenimente neîncredere. Aceasta nu reprezintă o garanție cuprinzătoare pentru modificările viitoare ale fluxurilor de lucru sau pentru componentele interne ale acțiunilor terțe.

Rapoartele finale din mediul izolat `pip-audit` indică zero vulnerabilități cunoscute **după eliminarea dependenței opționale folosite doar pentru validare**. Acest lucru nu dovedește că execuțiile anterioare au fost sigure, nu stabilește proveniența artefactelor, nu auditează toate instalările posibile ale cursanților și nu înlocuiește trierea alertelor GitHub. Recreați medii de validare temporare înainte de alte lucrări cu dependențe neîncredere.

### Formatul rezumatului evaluării de securitate

Observația confirmată de întărire de securitate de mai jos are severitate scăzută; nu este o vulnerabilitate exploatabilă demonstrată recent. Înregistrările exclusiv din scanere sunt separate de această observație la nivelul codului sursă.

| # | Severitate | Fișier | Linii | Vulnerabilitate | Grad de încredere |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ SCĂZUTĂ | `.github/workflows/lock.yml` | 10-11, domeniu fix | Lipseau domenii minime explicite pentru token; corectat | 10/10 pentru observația privind configurarea |

Responsabilul a selectat „Remediază toate problemele” în timpul evaluării. Remedierile cu domeniu restrâns de mai sus au fost implementate; aplicabilitatea nerezolvată a scanerului, regenerarea R și calificarea mediului rămân explicit deschise, în loc să fie prezentate drept vulnerabilități remediate.

## 6. PR-uri de remediere deschise

Fiecare remediere folosește o ramură separată/și păstrează șablonul complet al depozitului pentru PR-urile de traducere, cu secțiunea Context. Codul sursă în engleză al testului de/sub `quiz-app/src/assets/translations/en.json` nu este o traducere generată în rădăcina depozitului. Fișierele sursă ale testelor în alte limbi nu au fost modificate.

Stările de mai jos sunt instantanee actuale, nu promisiuni privind starea viitoare. Dovezile complete și limitările rămase sunt în corpul fiecărui PR; raportul trebuie actualizat, nu tratând tacit toate modificările ulterioare ale depozitului ca parte a acestei evaluări.

<!-- FIX_PR_TABLE -->

| PR | Temă | Stare actuală | Validare |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Restabilirea celor patru notebookuri goale valide de pornire | ÎMBINAT | Patru verificări rapide nbformat/și/nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Legarea celor 26 de perechi de teste din README în engleză | ÎMBINAT | 52 de titluri active/ID-uri; listă permisă exactă, limitată la conținut |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Compatibilitatea pandas pentru clustering/cu seaborn | ÎMBINAT | Două soluții complete plus grafic/invariantele clusterelor |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Repararea legăturilor vechi ale testelor din sursele R în engleză | ÎMBINAT | 14 fișiere / 22 de înlocuiri; 11 titluri active la punctele finale |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Intrările pentru predicții Flask și configurarea locală | ÎMBINAT | 10 teste de regresie cu modelul real |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Compatibilitatea încărcătorului/funcției helper pentru serii temporale | ÎMBINAT | Cinci funcții helper, trei teste specifice, trei soluții complete |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Alinierea versiunii/de execuție Vue a testului/cu compilarea | ÎMBINAT | Instalare curată, audit, teste/lint/compilare și verificare completă a DOM-ului |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Domeniile fluxurilor de lucru și rezultatul provenienței | ÎMBINAT | Conducta Bash reală de calculare a hashurilor și invariantele YAML/de fixare a versiunilor |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Acuratețea testului introductiv în engleză | ÎMBINAT | Doar patru șiruri; integritatea testului/lint/compilare |

Verificări-cheie ale rezultatelor:

- Cele patru fișiere goale au devenit notebookuri valide, goale, în formatul 4. Toate patru au trecut verificările rapide nbformat și nbconvert; nu au fost copiate în exerciții soluții complete sau seturi de date externe.
- Toate cele 52 de puncte finale ale testelor din README în engleză, evaluate **au returnat HTTP 200 și titlul H1 așteptat al testului**, nu doar o pagină de rezervă SPA. Urmărirea în sursele R a remediat 22 de substituții în 14 fișiere și a verificat toate cele 11 titluri distincte ale punctelor finale; nu s-a afirmat că R a fost executat.
- Ambele soluții de clustering au fost executate după remedieri pentru corelațiile numerice, seaborn modern și tipurile celulelor. Au fost verificate zece valori ale metodei cotului nedescrescătoare și atribuirea completă în trei clustere.
- Toate cele cinci funcții helper de încărcare a seriilor temporale/au păstrat valorile orare exacte și invariantele tensorilor, inclusiv pentru mai multe orizonturi. Cele trei soluții complete au trecut; limitele existente ale filtrării avertismentelor privind numele caracteristicilor și/covarianța/sunt consemnate în #1101.
- Verificarea finală a DOM-ului în producție a parcurs toate cele 52 de teste în engleză, 156 de clicuri pe răspunsuri corecte, 52 de verificări ale feedbackului pentru răspunsuri greșite, câte un test în fiecare dintre cele șapte limbi, resetarea rutelor, inițializarea directă a limbii franceze, revenirea la cheile moștenite ale limbii și afișarea rutelor necunoscute. Implementarea într-un subdirector a afișat și conținutul francez cu baza corectă a routerului pentru/resurse.
- Corectarea ulterioară a acurateței testului, limitată la patru șiruri, a trecut testele de integritate, lintul și compilarea. Nu trebuie prezentată în mod eronat verificarea anterioară în browser a celor 52 de teste ca și cum ar fi avut loc după acele modificări ulterioare de formulare.

## 7. Decizii și urmărire de către responsabili umani

Această evaluare nu a închis tacit probleme, nu a șters ramurile altor colaboratori, nu a modificat autorii/sau licențierea și nu a editat manual traducerile generate. Elementele rămase reflectă limite reale ale validării/și ale responsabilității, nu afirmații că o condiție prealabilă absentă este neapărat un defect de cod.

Următoarea calificare ar trebui să folosească o singură revizie combinată, după îmbinarea remedierilor evaluate. Nu calculați un nou total complet validat adunând execuții din ramuri, medii, seturi de date și politici de execuție diferite.

| Decizie / de lucru | Rezultatul necesar |
|---|---|
| Modelarea clasificării | Revizuire #1069/#1070 împreună, regenerarea CSV-ului sursă dezechilibrat, reexecutarea Python și R și evaluarea metricilor pe date rezervate |
| Semantica ARIMA | Revizuire #1072 după #1101; testarea orizonturilor 1/și 3, precum și a graficelor; închiderea alternativei incorecte cu ținte suplimentare numai după acord |
| Migrarea învățării prin întărire | Consolidare #1087/#1082, inspectarea afișării pe desktop, documentarea performanței nedeterministe a învățării; evaluarea separată a #1088 |
| Exercițiu de traducere | Alegerea unui serviciu opțional acceptat/după revizuirea privată a dependenței și gestionarea limitelor de rată; consolidare #1071/#1062 |
| Lanț de instrumente R | Furnizarea R 4.x, a pachetelor CRAN și a unui nucleu Jupyter pentru R; executarea celor nouă notebookuri R și redarea tuturor celor nouă surse Rmd |
| HTML R generat | Regenerare și rescaneare; păstrarea în privat a dovezilor privind aplicabilitatea scanerului |
| Seturi de date hoteliere | Obținerea datelor conform condițiilor lor, generarea fișierelor filtrate necesare, apoi executarea tuturor etapelor de analiză a recenziilor hoteliere |
| Legături către resurse/interne lipsă | Revizuire #1048, aplicarea #corecției inline din 1057 și selectarea resurselor externe rămase, enumerate în anexă |
| Structura evaluării | Deciderea dacă depanarea este evaluată; reconcilierea celor 25 de lecții numerotate plus post-scriptumurile cu prezentarea celor 26 de evaluări; sincronizarea deliberată a sursei testului localizat |
| Versiune/Instrumente PDF | Înlocuirea subiectelor substitutive SLSA cu artefacte reale sau eliminarea șablonului nefolosit; reproducerea/auditului compilării PDF din rădăcină înainte de a afirma că este acceptată |
| Politica de îmbinare | Păstrarea interdicției actuale sau activarea explicită a îmbinării automate prin politica obișnuită a depozitului; fără ocolirea acesteia |
| Completitudinea conținutului | Finalizarea graficelor independente/prozei/autorului/evaluarea disponibilității Python-R; scanările markerelor structurale și execuția nu certifică fiecare explicație |

### CI sugerat, neimplementat și neîmbinat

Propunerea unui PR separat/pentru fluxul de calificare săptămânală pe `pull_request` și a unei planificări săptămânale, cu permisiuni doar pentru citire în mod implicit, acțiuni fixate prin SHA și concurență limitată/și limite de timp, precum și dovezi de eșec încărcate. Acesta ar trebui să execute instalarea curată a testului/testele/lintul/compilarea și verificările artefactelor generate, verificările legăturilor, soluțiile Python complete prin nbconvert și notebookurile R/Rmd într-o sarcină configurată cu R 4.x.

Clasificați separat substituenții din materialele de pornire față de soluțiile complete. Specificați explicit cerințele privind seturile de date externe și folosiți date de test memorate în cache, în condițiile permise, sau sarcini dedicate cu acces la date; nu obțineți niciodată un rezultat fals de succes prin omiterea celulelor de cod eșuate, suprimarea globală a avertismentelor sau folosirea tacită a unui set de date diferit. Nu expuneți acreditările și seturile de date cu acces restricționat la execuția PR-urilor din forkuri. Acest flux de lucru general este doar o propunere; #1103 modifică două fluxuri de lucru existente, nu această nouă poartă propusă.

## Anexă cu dovezi și dependențe

Dovezile lizibile automat sunt păstrate în artefacte private ale sesiunii: inventarul de referință, toate cele 51 de rezultate ale notebookurilor/duratele/jurnalele, rezultatele extrase ale legăturilor, rezultatele finale din browser, execuțiile PR-urilor candidate, verificările hashurilor fluxurilor de lucru, versiunile dependențelor/rezultatele depășite și ID-urile evaluărilor publicate. JSON-ul brut al alertelor de securitate, notele private ale avizelor și datele descărcate din corpus nu sunt **incluse** în acest raport.

Secțiunile generate de mai jos expun doar dovezi de execuție/privind dependențele/și legături care nu sunt sensibile. O verificare blocată sau eșuată este păstrată intenționat, în loc să fie înlocuită cu un rezumat care sugerează succesul.

<!-- GENERATED_EVIDENCE -->

### A. Inventarul dependențelor și deciziile privind versiunile

Importurile Python de mai jos sunt asociate distribuțiilor, unde este cazul. Modulele din biblioteca standard și cele locale depozitului sunt separate; un inventar lexical al importurilor nu poate identifica toate dependențele încărcate dinamic. Versiunile instalate descriu mediul izolat de evaluare, nu un fișier universal de blocare a versiunilor, comis în depozit.

Inventarul [de dependențe](../../REVIEW_DEPENDENCIES.json) lizibil automat include importurile pentru fiecare sursă,/asocierile pachetelor R, fiecare intrare din ambele fișiere de blocare npm (fără acreditări pentru registru/URL-urile), manifestele directe, fișierele requirements și mediul de validare izolat. Valorile SHA-256 ale fișierelor de blocare leagă inventarul de fișierele inspectate.

| Importuri din rădăcină | Distribuție / versiunea instalată | Fișiere sursă |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Biblioteca standard Python | 1 |
| `collections` | Biblioteca standard Python | 5 |
| `common` | modul local al depozitului | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Biblioteca standard Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Biblioteca standard Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Biblioteca standard Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Biblioteca standard Python | 2 |
| `random` | Biblioteca standard Python | 8 |
| `rlboard` | modul local al depozitului | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Biblioteca standard Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Biblioteca standard Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Biblioteca standard Python | 4 |
| `zipfile` | Biblioteca standard Python | 4 |

Singurul fișier de cerințe Python urmărit identificat în domeniul analizat este `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, toate fără versiuni fixate. Alte lecții se bazează pe instrucțiuni/de import, nu pe un fișier de blocare comun complet.

**Inventarul direct al pachetelor R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Versiunile/și starea de actualizare nu au fost verificate fără R; pachetele tranzitive instalate de aceste meta-pachete nu sunt fixate individual aici.

| manifest npm | Dependență directă | Interval declarat |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Au fost inventariate atât fișierul de blocare rădăcină, cât și cel pentru chestionar. Manifestul PDF din rădăcină declară docsify-to-pdf 0.0.5; registrul a raportat, de asemenea, 0.0.5 drept cea mai recentă versiune, ceea ce nu dovedește că graful său de dependențe tranzitive sau execuția PDF sunt sigure. Problema nerezolvată a auditului persistă.

| Dependența chestionarului raportată de npm outdated | Actuală | Dorită | Cea mai recentă din registru |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/compiler 3.6 RC și Vue I18n 12 alpha nu au fost adoptate. Router 5 și ESLint 10 sunt alte versiuni majore candidate, care nu au fost actualizate în mod tacit și nici prezentate ca fiind testate în cadrul validării Router 4 / și ESLint 9. Toate intervalele declarate existente au fost respectate. Singurul pachet Python instalat raportat ca neactualizat a fost mpmath 1.3.0 față de 1.4.1; SymPy instalat necesită `mpmath>=1.1.0,<1.4`, așadar o actualizare fără verificare ar încălca această constrângere.

**interfețe depreciate/interfețe eliminate reproduse:** sklearn `multi_class`orar din pandas `H` și `as_matrix`din NumPy `np.float`cu tipuri mixte `corr`din seaborn `FacetGrid(size=...)` și poziționale `lineplot`din TextBlob `translate`contracte pentru resetarea Gym vechi/pas/redare. Nu exista nicio `mean_squared_error(squared=...)` apelare în sursele inspectate pentru serii temporale în limba engleză, prin urmare nu s-a făcut nicio înlocuire speculativă.

**Dependențe/CDN în browser:** Docsify 4.13.1 a fost observat în timpul execuției. Codul HTML pentru bucătărie face referire la ONNX Runtime Web 1.9.0. Aplicația propriu-zisă din browser a încărcat acest runtime/și modelul, a respins selecția goală și a returnat japanese pentru sosul de soia, în concordanță cu inferența ONNX nativă. Aceste verificări sumare nu demonstrează compatibilitatea tuturor combinațiilor, acuratețea, integritatea CDN-ului sau suportul pentru versiunile viitoare ale browserelor.

### B. Registrul execuțiilor originale ale notebookurilor

Acestea sunt rezultatele inițiale originale, nu totaluri actualizate după remedieri independente. Duratele sunt măsurători pentru procesele individuale ale notebookurilor, nu timpi de execuție totală cumulativi.

| Notebook | Rezultat inițial | Secunde |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | eșuat | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | blocat-R-indisponibil | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | reușit | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | reușit | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | blocat-R-indisponibil | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | reușit | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | reușit | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | blocat-R-indisponibil | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | reușit | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | reușit | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | blocat-R-indisponibil | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | reușit | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | eșuat | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | reușit | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | reușit | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blocat-R-indisponibil | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | reușit | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | reușit | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blocat-R-indisponibil | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | eșuat | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | reușit | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blocat-R-indisponibil | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | reușit | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | reușit | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | reușit | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | reușit | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blocat-R-indisponibil | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | eșuat | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | reușit | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | blocat-R-indisponibil | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | eșuat | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | eșuat | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | eșuat | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | eșuat | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | eșuat | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | eșuat | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | eșuat | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | eșuat | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | eșuat | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | eșuat | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | reușit | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | eșuat | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | reușit | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | eșuat | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | eșuat | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | eșuat | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | eșuat | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | eșuat | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | eșuat | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | eșuat | 41.7 |
| `PyTorch_Fundamentals.ipynb` | reușit | 18.6 |

Au fost inventariate și cele nouă surse Rmd, dar nu au fost randate. Erorile brute, avertismentele și copiile executate rămân private. Unele notebookuri originale suprimă avertismentele intern, așadar capturarea avertismentelor nu este exhaustivă. Mesajele/Jupyter despre bucla de evenimente Windows și avertismentele nefatale ale modelelor nu au fost reclasificate drept remediere reușită a problemelor de depreciere.

### C. Ținte externe care returnează 404/410 la momentul inițial

Starea HTTP este un instantaneu, nu o dovadă a retragerii permanente. URL-urile sunt prezentate ca text de cod, astfel încât această anexă de dovezi să nu prezinte destinații cunoscute ca nefuncționale drept linkuri recomandate pentru învățare. Unsprezece ținte retrase ale chestionarelor R au fost înlocuite în #1099; țintele inițiale rămase necesită încă o revizuire atentă și/o reverificare.

| Stare | Ținta inițială |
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

Patru referințe interne lipsă erau cele două căi către imaginile notebookului R de regresie (`../images/slope.png`, `../images/calculation.png`) și lipsa `https://` de pe URL-ul janitor din notebookul R și din Rmd. #1048 acoperă aceste căi și căile conexe ale lecțiilor anterioare; nu a fost considerat deja îmbinat.

### D. Familii de comenzi reproductibile și limite

Scripturile de sesiune păstrate consemnează argumentele exacte și pregătirea copiilor de unică folosință. Cele ce urmează sunt familii de comenzi, nu o afirmație că fiecare invocare opțională a trecut.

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

Comenzile pentru chestionare de mai sus au trecut pe noul graf; testul activelor din producție a trecut de două ori. Documentata `/ml-test/` compilare cu o cale de bază și ruta din browser au trecut, de asemenea. Vechiul cadru de testare proxy înghețat PR-1089 nu este un test generic pentru Vite și nu a fost prezentat ca fiind trecut de noua aplicație.

Clasificarea candidaților/execuțiile de învățare prin întărire au folosit copii de unică folosință. Comenzile de instalare au fost excluse pentru a evita modificarea mediului de validare partajat; celulele mixte de instalare/și import și-au păstrat importurile. Buclele de antrenare nu au fost scurtate. Eșecul inițial Gym cauzat de importurile omise și expirarea timpului Q-learning cu buget scurt au fost probleme corectate ale bugetului cadrului de testare/; rezultatele rulărilor complete finale sunt consemnate separat, nu șterse.

Soluția pentru analiza sentimentelor a trecut ulterior toate cele șase celule, după pregătirea locală a cărții din domeniul public Project Gutenberg cu ID-ul 1342 și instalarea resursei NLTK. `punkt_tab` Această mostră locală nu a fost inclusă în commit și este distinctă de o solicitare reușită către serviciul extern de traducere, care a fost limitată ca rată.

Auditul npm de la rădăcina proiectului a eșuat; randarea R/rulările kernelului, compilarea containerului, soluțiile complete pentru recenziile hoteliere și o singură rerulare unificată a întregului conținut după remediere rămân incomplete. Aceste lacune împiedică o afirmație generală că totul este în regulă sau că toate problemele de securitate au fost rezolvate.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->