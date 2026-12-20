# Realističniji svijet

U našoj situaciji Petar se mogao kretati gotovo bez umora i gladi. U realističnijem svijetu moramo povremeno sjesti i odmoriti se, a također i nahraniti se. Učinimo naš svijet realističnijim primjenom sljedećih pravila:

1. Krećući se s jednog mjesta na drugo, Petar gubi **energiju** i povećava mu se **umor**.
2. Petar može dobiti više energije jedući jabuke.
3. Petar se može riješiti umora odmarajući se pod drvetom ili na travi (tj. kretanjem na polje ploče s drvetom ili travom – zeleno polje)
4. Petar mora pronaći i ubiti vuka
5. Da bi ubio vuka, Petar mora imati određene razine energije i umora, inače gubi bitku.
## Upute

Za početak upotrijebite izvornu [notebook.ipynb](notebook.ipynb) bilježnicu.

Izmijenite gornju funkciju nagrade u skladu s pravilima igre, pokrenite algoritam učenja potkrepljenjem kako biste naučili najbolju strategiju za pobjedu u igri te usporedite rezultate slučajnog hoda s rezultatima svog algoritma prema broju dobivenih i izgubljenih igara.

> **Napomena**: U vašem novom svijetu stanje je složenije i, osim položaja čovjeka, obuhvaća i razine umora i energije. Stanje možete predstaviti kao n-torku (Board,energy,fatigue), ili definirati klasu za stanje (možda ćete je također htjeti izvesti iz `Board`), ili čak izmijeniti izvornu `Board` klasu u datoteci [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

U svom rješenju zadržite kod odgovoran za strategiju slučajnog hoda i na kraju usporedite rezultate svog algoritma s rezultatima slučajnog hoda.

> **Napomena**: Možda ćete morati prilagoditi hiperparametre da bi algoritam funkcionirao, osobito broj epoha. Budući da je uspjeh u igri (borba s vukom) rijedak događaj, možete očekivati znatno dulje vrijeme treniranja.
## Kriteriji ocjenjivanja

| Kriteriji | Izvrsno                                                                                                                                                                                             | Zadovoljavajuće                                                                                                                                                                                | Potrebno poboljšati                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Prikazana je bilježnica s definicijom novih pravila svijeta, algoritmom Q-Learning i tekstualnim objašnjenjima. Q-Learning značajno poboljšava rezultate u usporedbi sa slučajnim hodom. | Bilježnica je prikazana, Q-Learning je implementiran i poboljšava rezultate u usporedbi sa slučajnim hodom, ali ne značajno; ili je bilježnica slabo dokumentirana, a kod nije dobro strukturiran | Pokušana je redefinicija pravila svijeta, ali algoritam Q-Learning ne radi ili funkcija nagrade nije potpuno definirana |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->