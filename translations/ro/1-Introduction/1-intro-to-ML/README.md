# Introducere în învățarea automată

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![ML pentru începători - Introducere în învățarea automată pentru începători](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Apasă pe imaginea de mai sus pentru a urmări un videoclip scurt care prezintă această lecție.

Bine ai venit la acest curs de învățare automată clasică pentru începători! Fie că ești complet nou în acest domeniu, fie că ai experiență în ML și vrei să-ți reîmprospătezi cunoștințele într-un anumit subiect, ne bucurăm că ni te alături! Vrem să creăm un punct de pornire prietenos pentru studiul ML și ne-ar plăcea să evaluăm, să răspundem la și să integrăm [feedbackul tău](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Introducere în ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Apasă pe imaginea de mai sus pentru a urmări un videoclip în care John Guttag de la MIT prezintă învățarea automată

---
## Cum să începi să înveți învățarea automată

Înainte de a începe acest curriculum, trebuie să-ți configurezi computerul pentru a putea rula notebookuri local.

- **Configurează-ți computerul cu ajutorul acestor videoclipuri**. Folosește următoarele linkuri pentru a afla [cum să instalezi Python](https://youtu.be/CXZYvNRIAKM) pe sistemul tău și [cum să configurezi un editor de text](https://youtu.be/EU8eayHWoZg) pentru dezvoltare.
- **Învață Python**. De asemenea, se recomandă să ai cunoștințe de bază despre [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), un limbaj de programare util pentru specialiștii în știința datelor, pe care îl folosim în acest curs.
- **Învață Node.js și JavaScript**. În acest curs folosim de câteva ori și JavaScript pentru a crea aplicații web, așadar va trebui să ai instalate [node](https://nodejs.org) și [npm](https://www.npmjs.com/) , precum și [Visual Studio Code](https://code.visualstudio.com/) disponibil pentru dezvoltare atât în Python, cât și în JavaScript.
- **Creează-ți un cont GitHub**. Deoarece ne-ai găsit aici, pe [GitHub](https://github.com), este posibil să ai deja un cont; dacă nu, creează-ți unul, apoi creează un fork al acestui curriculum pentru a-l folosi pe cont propriu. (Poți să ne și oferi o stea 😊)
- **Explorează Scikit-learn**. Familiarizează-te cu [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), un set de biblioteci ML la care facem referire în aceste lecții.

---
## Ce este învățarea automată?

Termenul „învățare automată” este unul dintre cei mai populari și mai frecvent utilizați termeni în prezent. Dacă ai cât de cât cunoștințe despre tehnologie, indiferent de domeniul în care lucrezi, există șanse destul de mari să fi auzit acest termen măcar o dată. Cu toate acestea, mecanismele învățării automate rămân un mister pentru majoritatea oamenilor. Pentru un începător, subiectul poate părea uneori copleșitor. De aceea, este important să înțelegem ce este, de fapt, învățarea automată și să o explorăm pas cu pas, prin exemple practice.

---
## Curba entuziasmului

![curba entuziasmului pentru ML](../../../../translated_images/ro/hype.07183d711a17aafe.webp)

> Google Trends arată recenta „curbă a entuziasmului” pentru termenul „învățare automată”

---
## Un univers misterios

Trăim într-un univers plin de mistere fascinante. Mari oameni de știință, precum Stephen Hawking, Albert Einstein și mulți alții, și-au dedicat viața căutării unor informații relevante care să dezvăluie misterele lumii din jurul nostru. Aceasta este natura umană a învățării: un copil învață lucruri noi și descoperă structura lumii sale an de an, pe măsură ce crește și ajunge la maturitate.

---
## Creierul copilului

Creierul și simțurile unui copil percep realitatea mediului înconjurător și învață treptat tiparele ascunse ale vieții, care îl ajută să formuleze reguli logice pentru a recunoaște tiparele învățate. Procesul de învățare al creierului uman face din oameni cele mai complexe ființe vii de pe această planetă. Învățarea continuă prin descoperirea tiparelor ascunse și inovarea pe baza lor ne permite să devenim tot mai buni de-a lungul vieții. Această capacitate de învățare și abilitate de evoluție ține de un concept numit [plasticitatea creierului](https://www.simplypsychology.org/brain-plasticity.html). La nivel superficial, putem observa câteva asemănări motivaționale între procesul de învățare al creierului uman și conceptele învățării automate.

---
## Creierul uman

Creierul [uman](https://www.livescience.com/29365-human-brain.html) percepe lucrurile din lumea reală, procesează informațiile percepute, ia decizii raționale și efectuează anumite acțiuni în funcție de circumstanțe. Numim acest lucru comportament inteligent. Când programăm într-o mașină o imitație a procesului de comportament inteligent, aceasta se numește inteligență artificială (IA).

---
## Câțiva termeni

Deși termenii pot fi confundați, învățarea automată (ML) este o subcategorie importantă a inteligenței artificiale. **ML presupune folosirea unor algoritmi specializați pentru a descoperi informații relevante și tipare ascunse în datele percepute, în sprijinul procesului rațional de luare a deciziilor**.

---
## IA, ML, învățare profundă

![IA, ML, învățare profundă, știința datelor](../../../../translated_images/ro/ai-ml-ds.537ea441b124ebf6.webp)

> O diagramă care ilustrează relațiile dintre IA, ML, învățarea profundă și știința datelor. Infografic realizat de [Jen Looper](https://twitter.com/jenlooper) inspirat de [această imagine](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Concepte pe care le vom aborda

În acest curriculum, vom aborda doar conceptele fundamentale ale învățării automate pe care trebuie să le cunoască un începător. Vom prezenta ceea ce numim „învățare automată clasică”, folosind în principal Scikit-learn, o bibliotecă excelentă pe care mulți studenți o folosesc pentru a învăța noțiunile de bază. Pentru a înțelege conceptele mai ample ale inteligenței artificiale sau ale învățării profunde, sunt indispensabile cunoștințe fundamentale solide despre învățarea automată, așa că vrem să le oferim aici.

---
## În acest curs vei învăța despre:

- conceptele fundamentale ale învățării automate
- istoria ML
- ML și echitate
- tehnici de regresie în ML
- tehnici de clasificare în ML
- tehnici de grupare în ML
- tehnici de procesare a limbajului natural în ML
- tehnici de prognoză a seriilor temporale în ML
- învățarea prin recompense
- aplicații ML din lumea reală

---
## Ce nu vom aborda

- învățarea profundă
- rețele neuronale
- IA

Pentru a oferi o experiență de învățare mai bună, vom evita complexitățile rețelelor neuronale, ale „învățării profunde” — construirea de modele cu multe straturi folosind rețele neuronale — și ale IA, pe care o vom aborda într-un alt curriculum. De asemenea, vom publica în curând un curriculum despre știința datelor, care se va concentra pe acest aspect al domeniului mai larg.

---
## De ce să studiezi învățarea automată?

Din perspectiva sistemelor, învățarea automată este definită ca fiind crearea unor sisteme automatizate care pot învăța tipare ascunse din date, pentru a contribui la luarea unor decizii inteligente.

Această motivație este inspirată, în linii mari, de modul în care creierul uman învață anumite lucruri pe baza datelor pe care le percepe din lumea exterioară.

✅ Gândește-te un minut la motivele pentru care o companie ar vrea să folosească strategii de învățare automată în loc să creeze un motor bazat pe reguli codificate manual.

---
## De ce contează calitatea datelor

Datele de înaltă calitate îmbunătățesc performanța modelelor. Datele de slabă calitate sau cu mult zgomot pot duce la predicții inexacte, chiar și atunci când se folosesc algoritmi avansați de învățare automată.

---
## Aplicații ale învățării automate

În prezent, aplicațiile învățării automate sunt aproape peste tot și la fel de omniprezente ca datele care circulă în societățile noastre, generate de telefoanele inteligente, dispozitivele conectate și alte sisteme. Având în vedere potențialul imens al algoritmilor de învățare automată de ultimă generație, cercetătorii le-au explorat capacitatea de a rezolva probleme reale, multidimensionale și multidisciplinare, obținând rezultate foarte bune.

---
## Exemple de utilizare a ML

**Poți folosi învățarea automată în multe feluri**:

- Pentru a prezice probabilitatea unei boli pe baza istoricului medical sau a rapoartelor unui pacient.
- Pentru a folosi datele meteorologice în vederea anticipării fenomenelor meteo.
- Pentru a înțelege tonul unui text.
- Pentru a detecta știrile false și a opri răspândirea propagandei.

Domenii precum finanțele, economia, științele Pământului, explorarea spațiului, ingineria biomedicală, științele cognitive și chiar științele umaniste au adoptat învățarea automată pentru a rezolva problemele dificile, intensive în prelucrarea datelor, specifice domeniilor lor.

---
## Concluzie

Învățarea automată automatizează procesul de descoperire a tiparelor, identificând informații relevante în date reale sau generate. Și-a dovedit utilitatea în aplicații din domeniul afacerilor, sănătății și finanțelor, printre altele.

În viitorul apropiat, înțelegerea noțiunilor de bază ale învățării automate va fi indispensabilă pentru oamenii din orice domeniu, datorită adoptării sale pe scară largă.

---
# 🚀 Provocare

Schițează, pe hârtie sau folosind o aplicație online precum [Excalidraw](https://excalidraw.com/), ce înțelegi prin diferențele dintre IA, ML, învățarea profundă și știința datelor. Adaugă câteva exemple de probleme pe care fiecare dintre aceste tehnici le poate rezolva eficient.

# [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Recapitulare și studiu individual

Pentru a afla mai multe despre cum poți lucra cu algoritmi ML în cloud, urmează acest [Traseu de învățare](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Urmează un [Traseu de învățare](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) despre noțiunile de bază ale ML.

---
# Temă

[Începe să lucrezi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->