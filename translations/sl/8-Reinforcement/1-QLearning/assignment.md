# Bolj realističen svet

V našem primeru se je Peter lahko premikal skoraj brez utrujenosti ali lakote. V bolj realističnem svetu se moramo občasno usesti in spočiti, pa tudi nahraniti. Naredimo naš svet bolj realističen tako, da uvedemo naslednja pravila:

1. Ko se Peter premakne z enega mesta na drugo, izgubi **energijo** in pridobi nekaj **utrujenosti**.
2. Peter lahko pridobi več energije, če jé jabolka.
3. Peter se lahko znebi utrujenosti tako, da počiva pod drevesom ali na travi (tj. tako, da se premakne na polje z drevesom ali travo – zeleno polje)
4. Peter mora najti in ubiti volka
5. Da bi ubil volka, mora Peter imeti določeno raven energije in utrujenosti, sicer bo bitko izgubil.
## Navodila

Za izhodišče svoje rešitve uporabite izvirno datoteko [notebook.ipynb](notebook.ipynb) kot izhodišče za svojo rešitev.

Zgornjo funkcijo nagrajevanja prilagodite pravilom igre, zaženite algoritem učenja z okrepitvijo, da se nauči najboljše strategije za zmago v igri, in primerjajte rezultate naključnega sprehoda z rezultati svojega algoritma glede na število dobljenih in izgubljenih iger.

> **Opomba**: V vašem novem svetu je stanje bolj zapleteno in poleg položaja človeka vključuje tudi ravni utrujenosti in energije. Stanje lahko predstavite kot terko (Board,energy,fatigue), ali pa določite razred za stanje (lahko ga tudi izpeljete iz `Board`)ali celo spremenite izvirni `Board` razred v [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

V svoji rešitvi ohranite kodo, ki skrbi za strategijo naključnega sprehoda, in na koncu primerjajte rezultate svojega algoritma z naključnim sprehodom.

> **Opomba**: Morda boste morali prilagoditi hiperparametre, da bo delovalo, zlasti število epoh. Ker je uspeh v igri (boja z volkom) redek dogodek, lahko pričakujete precej daljši čas učenja.
## Merila ocenjevanja

| Merila | Odlično                                                                                                                                                                                             | Zadostno                                                                                                                                                                                | Potrebne so izboljšave                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Predložena je beležnica z opredelitvijo novih pravil sveta, algoritmom Q-Learning in nekaj besedilnimi pojasnili. Q-Learning znatno izboljša rezultate v primerjavi z naključnim sprehodom. | Predložena je beležnica, algoritem Q-Learning je implementiran in izboljša rezultate v primerjavi z naključnim sprehodom, vendar ne znatno; ali pa je beležnica slabo dokumentirana in koda ni dobro strukturirana. | Narejen je bil poskus ponovne opredelitve pravil sveta, vendar algoritem Q-Learning ne deluje ali pa funkcija nagrajevanja ni v celoti opredeljena. |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->