# Vježbajte Mountain Car

[Gymnasium](https://gymnasium.farama.org/) osmišljena je tako da sva okruženja pružaju isti API, odnosno iste metode `reset`, `step` i `render`, kao i iste apstrakcije za **prostor akcija** i **prostor opažanja**. Konkretno, `reset()` vraća `(observation, info)`, `step(action)` vraća `(observation, reward, terminated, truncated, info)`, a iscrtavanje se konfigurira putem `render_mode` pri pozivu `gym.make(...)`. Stoga bi iste algoritme učenja potkrepljivanjem trebalo biti moguće prilagoditi različitim okruženjima uz minimalne izmjene koda.

## Okruženje Mountain Car

[okruženje Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) sadrži automobil zaglavljen u dolini:

<img src="../../../../translated_images/hr/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Cilj je izaći iz doline i uhvatiti zastavicu tako da se u svakom koraku izvede jedna od sljedećih radnji:

| Vrijednost | Značenje |
|---|---|
| 0 | Ubrzaj ulijevo |
| 1 | Nemoj ubrzavati |
| 2 | Ubrzaj udesno |

Međutim, glavni je trik ovog problema u tome što motor automobila nije dovoljno snažan da se uspinje uz planinu u jednom pokušaju. Stoga je jedini način za uspjeh voziti naprijed-natrag kako bi se stvorio zamah.

Prostor opažanja sastoji se od samo dviju vrijednosti:

| Br. | Opažanje  | Min. | Maks. |
|-----|--------------|-----|-----|
|  0  | Položaj automobila | -1.2| 0.6 |
|  1  | Brzina automobila | -0.07 | 0.07 |

Sustav nagrađivanja za Mountain Car prilično je zamršen:

 * Agent dobiva nagradu od `-1` u svakom vremenskom koraku do završetka epizode, čime se potiče da dođe do zastavice u što manjem broju koraka (registrirani prag nagrade iznosi `-110`).

Epizoda završava kada automobil dosegne zastavicu na položaju `>= 0.5` (`terminated=True`), ili kada se dosegne vremensko ograničenje od 200 koraka (`truncated=True`).
## Upute

Prilagodite naš algoritam učenja potkrepljivanjem kako biste riješili problem Mountain Car. Započnite s postojećim [notebook.ipynb](notebook.ipynb) kodom, zamijenite okruženje, promijenite funkcije diskretizacije stanja i pokušajte osposobiti postojeći algoritam uz minimalne izmjene koda. Optimizirajte rezultat prilagođavanjem hiperparametara.

> **Napomena**: Vjerojatno će biti potrebno prilagoditi hiperparametre kako bi algoritam konvergirao. 
## Kriteriji ocjenjivanja

| Kriterij | Izvrsno | Zadovoljavajuće | Potrebno poboljšati |
| -------- | --------- | -------- | ----------------- |
|          | Algoritam Q-učenja uspješno je prilagođen iz primjera CartPole uz minimalne izmjene koda te može riješiti problem hvatanja zastavice u manje od 200 koraka. | Usvojen je novi algoritam Q-učenja pronađen na internetu, ali je dobro dokumentiran; ili je prilagođen postojeći algoritam, ali ne postiže željene rezultate | Student nije uspio uspješno prilagoditi nijedan algoritam, ali je napravio znatne korake prema rješenju (implementirana diskretizacija stanja, struktura podataka Q-tablice itd.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->