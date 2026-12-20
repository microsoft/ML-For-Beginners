# O lume mai realistă

În situația noastră, Peter putea să se deplaseze aproape fără să obosească sau să-i fie foame. Într-o lume mai realistă, trebuie să se așeze și să se odihnească din când în când și, de asemenea, să se hrănească. Să facem lumea noastră mai realistă, implementând următoarele reguli:

1. Deplasându-se dintr-un loc în altul, Peter pierde **energie** și acumulează puțină **oboseală**.
2. Peter poate câștiga energie mâncând mere.
3. Peter poate scăpa de oboseală odihnindu-se sub copac sau pe iarbă (adică deplasându-se pe o celulă a tablei cu un copac sau iarbă - un câmp verde)
4. Peter trebuie să găsească și să omoare lupul
5. Pentru a omorî lupul, Peter trebuie să aibă anumite niveluri de energie și oboseală, altfel pierde lupta.
## Instrucțiuni

Folosiți notebook-ul original [notebook.ipynb](notebook.ipynb) notebook ca punct de plecare pentru soluția voastră.

Modificați funcția de recompensă de mai sus conform regulilor jocului, rulați algoritmul de învățare prin întărire pentru a învăța cea mai bună strategie de câștigare a jocului și comparați rezultatele mersului aleatoriu cu cele obținute de algoritmul vostru în ceea ce privește numărul de jocuri câștigate și pierdute.

> **Notă**: În noua voastră lume, starea este mai complexă și, pe lângă poziția persoanei, include și nivelurile de oboseală și energie. Puteți alege să reprezentați starea ca un tuplu (Board,energy,fatigue), sau să definiți o clasă pentru stare (poate doriți și să o derivați din `Board`), sau chiar să modificați originalul `Board` clasa din [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

În soluția voastră, păstrați codul responsabil pentru strategia de mers aleatoriu și comparați la final rezultatele algoritmului vostru cu cele ale mersului aleatoriu.

> **Notă**: Poate fi necesar să ajustați hiperparametrii pentru ca algoritmul să funcționeze, în special numărul de epoci. Deoarece câștigarea jocului (lupta cu lupul) este un eveniment rar, vă puteți aștepta la un timp de antrenare mult mai lung.
## Grilă de evaluare

| Criterii | Exemplar                                                                                                                                                                                             | Satisfăcător                                                                                                                                                                                | Necesită îmbunătățiri                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Este prezentat un notebook care definește regulile noii lumi, algoritmul Q-Learning și oferă câteva explicații textuale. Q-Learning reușește să îmbunătățească semnificativ rezultatele în comparație cu mersul aleatoriu. | Notebook-ul este prezentat, Q-Learning este implementat și îmbunătățește rezultatele în comparație cu mersul aleatoriu, dar nu în mod semnificativ; sau notebook-ul este documentat insuficient, iar codul nu este bine structurat | Se încearcă redefinirea regulilor lumii, dar algoritmul Q-Learning nu funcționează sau funcția de recompensă nu este definită complet |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->