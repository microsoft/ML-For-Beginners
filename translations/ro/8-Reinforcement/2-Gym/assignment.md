# Antrenează Mountain Car

[Gymnasium](https://gymnasium.farama.org/) a fost proiectat astfel încât toate mediile să ofere același API — adică aceleași metode `reset`, `step` și `render`, precum și aceleași abstracții pentru **spațiul de acțiune** și **spațiul de observație**. Mai exact, `reset()` returnează `(observation, info)`, `step(action)` returnează `(observation, reward, terminated, truncated, info)`, iar randarea este configurată prin `render_mode` la apelarea `gym.make(...)`. Astfel, ar trebui să fie posibilă adaptarea acelorași algoritmi de învățare prin recompensă la medii diferite, cu modificări minime ale codului.

## Un mediu Mountain Car

[Mediul Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) conține o mașină blocată într-o vale:

<img src="../../../../translated_images/ro/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Scopul este să ieșiți din vale și să capturați steagul, alegând la fiecare pas una dintre următoarele acțiuni:

| Valoare | Semnificație |
|---|---|
| 0 | Accelerează spre stânga |
| 1 | Nu accelera |
| 2 | Accelerează spre dreapta |

Totuși, principala dificultate a acestei probleme este că motorul mașinii nu este suficient de puternic pentru a urca muntele dintr-o singură încercare. Prin urmare, singura modalitate de a reuși este să conduceți înainte și înapoi pentru a acumula impuls.

Spațiul de observații constă doar din două valori:

| Nr. | Observație  | Min. | Max. |
|-----|--------------|-----|-----|
|  0  | Poziția mașinii | -1.2| 0.6 |
|  1  | Viteza mașinii | -0.07 | 0.07 |

Sistemul de recompense pentru Mountain Car este destul de complicat:

 * Agentul primește o recompensă de `-1` la fiecare pas de timp până la încheierea episodului, ceea ce îl încurajează să ajungă la steag în cât mai puțini pași posibil (pragul de recompensă înregistrat este `-110`).

Episodul se încheie când mașina ajunge la steag, în poziția `>= 0.5` (`terminated=True`), sau când se atinge limita de timp de 200 de pași (`truncated=True`).
## Instrucțiuni

Adaptați algoritmul nostru de învățare prin recompensă pentru a rezolva problema Mountain Car. Începeți cu codul existent din [notebook.ipynb](notebook.ipynb) , înlocuiți mediul, modificați funcțiile de discretizare a stărilor și încercați să antrenați algoritmul existent cu modificări minime ale codului. Optimizați rezultatul ajustând hiperparametrii.

> **Notă**: Este posibil să fie necesară ajustarea hiperparametrilor pentru ca algoritmul să convergă. 
## Grilă de evaluare

| Criterii | Excelent | Satisfăcător | Necesită îmbunătățiri |
| -------- | --------- | -------- | ----------------- |
|          | Algoritmul Q-Learning este adaptat cu succes din exemplul CartPole, cu modificări minime ale codului, și poate rezolva problema capturării steagului în mai puțin de 200 de pași. | A fost adoptat un nou algoritm Q-Learning de pe internet, dar acesta este bine documentat; sau a fost adaptat un algoritm existent, dar nu obține rezultatele dorite | Studentul nu a reușit să adapteze cu succes niciun algoritm, dar a făcut progrese substanțiale în direcția soluției (a implementat discretizarea stărilor, structura de date Q-Table etc.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->