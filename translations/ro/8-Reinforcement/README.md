# Introducere în învățarea prin întărire

Învățarea prin întărire, RL, este considerată unul dintre paradigmele de bază ale învățării automate, alături de învățarea supervizată și învățarea nesupervizată. RL se ocupă de decizii: de a lua deciziile potrivite sau, cel puțin, de a învăța din ele.

Imaginează-ți că ai un mediu simulat, precum piața bursieră. Ce se întâmplă dacă impui o anumită reglementare? Are aceasta un efect pozitiv sau negativ? Dacă se întâmplă ceva negativ, trebuie să tratezi acest _feedback negativ_, , să înveți din el și să schimbi direcția. Dacă rezultatul este pozitiv, trebuie să valorifici această _întărire pozitivă_.

![Petru și lupul](../../../translated_images/ro/peter.779730f9ba3a8a8d.webp)

> Petru și prietenii săi trebuie să scape de lupul flămând! Imagine de [Jen Looper](https://twitter.com/jenlooper)

## Subiect regional: Petru și lupul (Rusia)

[Petru și lupul](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) este un basm muzical scris de compozitorul rus [Serghei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Este povestea tânărului pionier Petru, care iese curajos din casa sa în poiana din pădure pentru a-l alunga pe lup. În această secțiune, vom antrena algoritmi de învățare automată care îl vor ajuta pe Petru să:

- **Exploreze** zona înconjurătoare și să construiască o hartă optimă pentru navigare
- **Învețe** cum să folosească un skateboard și să-și păstreze echilibrul pe el, pentru a se deplasa mai repede.

[![Petru și lupul](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Dă clic pe imaginea de mai sus pentru a asculta Petru și lupul de Prokofiev

## Învățarea prin întărire

În secțiunile anterioare, ai văzut două exemple de probleme de învățare automată:

- **Supervizată**, în care avem seturi de date care sugerează soluții de exemplu pentru problema pe care dorim să o rezolvăm. [Clasificarea](../4-Classification/README.md) și [regresia](../2-Regression/README.md) sunt sarcini de învățare supervizată.
- **Nesupervizată**, în care nu avem date de antrenare etichetate. Principalul exemplu de învățare nesupervizată este [gruparea](../5-Clustering/README.md).

În această secțiune, vă vom prezenta un nou tip de problemă de învățare care nu necesită date de antrenare etichetate. Există mai multe tipuri de astfel de probleme:

- **[Învățare semi-supervizată](https://wikipedia.org/wiki/Semi-supervised_learning)**, în care avem multe date neetichetate care pot fi folosite pentru a preantrena modelul.
- **[Învățare prin întărire](https://wikipedia.org/wiki/Reinforcement_learning)**, în care un agent învață cum să se comporte efectuând experimente într-un mediu simulat.

### Exemplu – joc pe calculator

Să presupunem că vrei să înveți un calculator să joace un joc, precum șahul sau [Super Mario](https://wikipedia.org/wiki/Super_Mario). Pentru ca un calculator să joace un joc, trebuie să prezică ce mutare să facă în fiecare stare a jocului. Deși poate părea o problemă de clasificare, nu este, deoarece nu avem un set de date cu stări și acțiunile corespunzătoare. Deși este posibil să avem unele date, precum partide de șah existente sau înregistrări ale unor jucători care joacă Super Mario, este puțin probabil ca aceste date să acopere un număr suficient de mare de stări posibile.

În loc să căutăm date existente despre jocuri, **învățarea prin întărire** ((RL)) se bazează pe ideea de a *pune calculatorul să joace* de multe ori și de a observa rezultatul. Prin urmare, pentru a aplica învățarea prin întărire, avem nevoie de două lucruri:

- **Un mediu** și **un simulator** care ne permit să jucăm un joc de multe ori. Acest simulator ar defini toate regulile jocului, precum și stările și acțiunile posibile.

- **O funcție de recompensă**, care ne-ar indica cât de bine ne-am descurcat la fiecare mutare sau în fiecare joc.

Principala diferență dintre celelalte tipuri de învățare automată și RL este că, în RL, de obicei nu știm dacă am câștigat sau am pierdut până când terminăm jocul. Prin urmare, nu putem spune dacă o anumită mutare este bună sau nu de una singură – primim o recompensă doar la sfârșitul jocului. Scopul nostru este să proiectăm algoritmi care să ne permită să antrenăm un model în condiții incerte. Vom afla despre un algoritm RL numit **Q-learning**.

## Lecții

1. [Introducere în învățarea prin întărire și Q-Learning](1-QLearning/README.md)
2. [Utilizarea unui mediu de simulare Gymnasium](2-Gym/README.md)

## Credite

„Introducere în învățarea prin întărire” a fost scrisă cu ♥️ de [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->