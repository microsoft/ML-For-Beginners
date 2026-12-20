# Introducere în învățarea automată

## [Chestionar înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![ML pentru începători - Introducere în învățarea automată pentru începători](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Fă clic pe imaginea de mai sus pentru un videoclip scurt care parcurge această lecție.

Bine ai venit la acest curs de învățare automată clasică pentru începători! Fie că ești complet începător în acest domeniu, fie că ai experiență în ML și vrei să-ți reîmprospătezi cunoștințele, ne bucurăm că ni te-ai alăturat! Dorim să creăm un punct de pornire primitor pentru studiul ML și ne-ar face plăcere să evaluăm, să răspundem la și să integrăm [feedbackul](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Introducere în ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Fă clic pe imaginea de mai sus pentru un videoclip: John Guttag de la MIT prezintă învățarea automată

---
## Cum să începi cu învățarea automată

Înainte de a începe acest curriculum, trebuie să-ți configurezi computerul și să-l pregătești pentru a rula notebookuri local.

- **Configurează-ți computerul cu ajutorul acestor videoclipuri**. Folosește următoarele linkuri pentru a afla [cum să instalezi Python](https://youtu.be/CXZYvNRIAKM) pe sistemul tău și să [configurezi un editor de text](https://youtu.be/EU8eayHWoZg) pentru dezvoltare.
- **Învață Python**. De asemenea, se recomandă să ai cunoștințe de bază despre [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), un limbaj de programare util pentru specialiștii în știința datelor, pe care îl folosim în acest curs.
- **Învață Node.js și JavaScript**. În acest curs folosim de câteva ori și JavaScript pentru a crea aplicații web, așa că va trebui să ai instalate [node](https://nodejs.org) și [npm](https://www.npmjs.com/) , precum și [Visual Studio Code](https://code.visualstudio.com/) disponibile pentru dezvoltarea în Python și JavaScript.
- **Creează un cont GitHub**. Din moment ce ne-ai găsit aici pe [GitHub](https://github.com), este posibil să ai deja un cont, dar, dacă nu, creează unul și apoi creează un fork al acestui curriculum pentru a-l folosi pe cont propriu. (Poți, de asemenea, să ne acorzi o stea 😊)
- **Explorează Scikit-learn**. Familiarizează-te cu [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), un set de biblioteci ML la care facem referire în aceste lecții.

---
## Ce este învățarea automată?

Termenul „învățare automată” este unul dintre cei mai populari și mai frecvent utilizați termeni din zilele noastre. Dacă ai o oarecare familiaritate cu tehnologia, indiferent de domeniul în care lucrezi, există o probabilitate considerabilă să fi auzit acest termen cel puțin o dată. Totuși, mecanismele învățării automate rămân un mister pentru majoritatea oamenilor. Pentru un începător în învățarea automată, subiectul poate părea uneori copleșitor. Prin urmare, este important să înțelegem ce este de fapt învățarea automată și să o studiem pas cu pas, prin exemple practice.

---
## Curba entuziasmului

![curba entuziasmului față de ML](../../../../translated_images/ro/hype.07183d711a17aafe.webp)

> Google Trends arată recenta „curbă a entuziasmului” pentru termenul „învățare automată”

---
## Un univers misterios

Trăim într-un univers plin de mistere fascinante. Mari oameni de știință precum Stephen Hawking, Albert Einstein și mulți alții și-au dedicat viețile căutării unor informații relevante, care să dezvăluie misterele lumii din jurul nostru. Aceasta este natura umană a învățării: un copil învață lucruri noi și descoperă structura lumii sale an de an, pe măsură ce crește și ajunge la maturitate.

---
## Creierul copilului

Creierul și simțurile copilului percep realitățile din mediul înconjurător și învață treptat tiparele ascunse ale vieții, care îl ajută să elaboreze reguli logice pentru a identifica tiparele învățate. Procesul de învățare al creierului uman face din oameni cele mai sofisticate ființe vii de pe această planetă. Învățarea continuă prin descoperirea tiparelor ascunse și apoi inovarea pe baza lor ne permite să devenim din ce în ce mai buni de-a lungul vieții. Această capacitate de învățare și abilitate de evoluție sunt legate de un concept numit [plasticitatea creierului](https://www.simplypsychology.org/brain-plasticity.html). La o primă vedere, putem găsi unele asemănări motivaționale între procesul de învățare al creierului uman și conceptele învățării automate.

---
## Creierul uman

Creierul [uman](https://www.livescience.com/29365-human-brain.html) percepe lucrurile din lumea reală, procesează informațiile percepute, ia decizii raționale și efectuează anumite acțiuni în funcție de împrejurări. Numim acest lucru comportament inteligent. Când programăm într-o mașină o copie a procesului de comportament inteligent, aceasta se numește inteligență artificială (AI).

---
## Câțiva termeni

Deși termenii pot fi confundați, învățarea automată (ML) este un subset important al inteligenței artificiale. **ML se ocupă de utilizarea unor algoritmi specializați pentru a descoperi informații relevante și tipare ascunse în datele percepute, în vederea confirmării procesului de luare a deciziilor raționale**.

---
## AI, ML, învățare profundă

![AI, ML, învățare profundă, știința datelor](../../../../translated_images/ro/ai-ml-ds.537ea441b124ebf6.webp)

> O diagramă care arată relațiile dintre AI, ML, învățarea profundă și știința datelor. Infografic realizat de [Jen Looper](https://twitter.com/jenlooper) inspirat de [această grafică](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Concepte abordate

În acest curriculum, vom aborda doar conceptele fundamentale ale învățării automate pe care trebuie să le cunoască un începător. Vom studia ceea ce numim „învățare automată clasică”, folosind în principal Scikit-learn, o bibliotecă excelentă pe care mulți studenți o folosesc pentru a învăța bazele. Pentru a înțelege conceptele mai ample ale inteligenței artificiale sau ale învățării profunde, este indispensabilă o cunoaștere solidă a principiilor fundamentale ale învățării automate, așa că dorim să vi le oferim aici.

---
## În acest curs vei învăța:

- conceptele fundamentale ale învățării automate
- istoria ML
- ML și echitatea
- tehnici ML de regresie
- tehnici ML de clasificare
- tehnici ML de grupare
- tehnici ML de procesare a limbajului natural
- tehnici ML de prognoză a seriilor temporale
- învățarea prin consolidare
- aplicații ML din lumea reală

---
## Ce nu vom aborda

- învățarea profundă
- rețele neuronale
- AI

Pentru a oferi o experiență de învățare mai bună, vom evita complexitățile rețelelor neuronale, ale „învățării profunde” — construirea de modele cu multe straturi folosind rețele neuronale — și ale AI, pe care le vom aborda într-un alt curriculum. De asemenea, vom oferi în curând un curriculum de știința datelor, axat pe acest aspect al domeniului mai larg.

---
## De ce să studiezi învățarea automată?

Din perspectiva sistemelor, învățarea automată este definită ca fiind crearea unor sisteme automatizate capabile să învețe tipare ascunse din date, pentru a ajuta la luarea unor decizii inteligente.

Această motivație este inspirată, în sens larg, de modul în care creierul uman învață anumite lucruri pe baza datelor pe care le percepe din lumea exterioară.

✅ Gândește-te un minut de ce ar vrea o companie să folosească strategii de învățare automată în loc să creeze un motor bazat pe reguli codificate explicit.

---
## De ce contează calitatea datelor

Datele de înaltă calitate îmbunătățesc performanța modelului. Datele de slabă calitate sau zgomotoase pot duce la predicții inexacte, chiar și atunci când se folosesc algoritmi avansați de învățare automată.

---
## Aplicații ale învățării automate

Aplicațiile învățării automate sunt acum aproape pretutindeni și la fel de omniprezente ca datele care circulă în societățile noastre, generate de telefoanele inteligente, dispozitivele conectate și alte sisteme. Având în vedere potențialul enorm al algoritmilor de ultimă generație pentru învățarea automată, cercetătorii le-au explorat capacitatea de a rezolva probleme reale multidimensionale și multidisciplinare, obținând rezultate remarcabile.

---
## Exemple de aplicare a ML

**Poți folosi învățarea automată în multe feluri**:

- Pentru a prezice probabilitatea unei boli pe baza istoricului medical sau a rapoartelor medicale ale unui pacient.
- Pentru a folosi datele meteorologice în vederea predicției fenomenelor meteo.
- Pentru a înțelege sentimentul exprimat într-un text.
- Pentru a detecta știrile false și a opri răspândirea propagandei.

Domenii precum finanțele, economia, științele Pământului, explorarea spațiului, ingineria biomedicală, științele cognitive și chiar științele umaniste au adoptat învățarea automată pentru a rezolva problemele dificile din domeniile lor, care implică prelucrarea unui volum mare de date.

---
## Concluzie

Învățarea automată automatizează procesul de descoperire a tiparelor, găsind informații relevante în date din lumea reală sau generate. S-a dovedit extrem de valoroasă în aplicații de afaceri, sănătate și finanțe, printre altele.

În viitorul apropiat, înțelegerea noțiunilor de bază ale învățării automate va deveni indispensabilă pentru oamenii din orice domeniu, datorită adoptării sale pe scară largă.

---
# 🚀 Provocare

Schițează, pe hârtie sau folosind o aplicație online precum [Excalidraw](https://excalidraw.com/), ceea ce ai înțeles despre diferențele dintre AI, ML, învățarea profundă și știința datelor. Adaugă câteva exemple de probleme pe care fiecare dintre aceste tehnici le poate rezolva cu succes.

# [Chestionar după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Recapitulare și studiu individual

Pentru a afla mai multe despre cum poți lucra cu algoritmi ML în cloud, urmează această [Cale de învățare](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Urmează o [Cale de învățare](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) despre noțiunile de bază ale ML.

---
# Temă

[Începe să lucrezi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->