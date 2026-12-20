# Učenje Mountain Car

[Gymnasium](https://gymnasium.farama.org/) je zasnovan tako, da vsa okolja zagotavljajo isti API – tj. iste metode `reset`, `step` in `render`, ter enake abstrakcije za **prostor dejanj** in **prostor opazovanj**. Natančneje, `reset()` vrne `(observation, info)`, `step(action)` vrne `(observation, reward, terminated, truncated, info)`, upodabljanje pa se konfigurira z `render_mode` ob klicu `gym.make(...)`. Zato bi moralo biti mogoče iste algoritme za učenje s spodbujevanjem prilagoditi različnim okoljem z minimalnimi spremembami kode.

## Okolje Mountain Car

[okolje Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) vsebuje avto, ujet v dolini:

<img src="../../../../translated_images/sl/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Cilj je priti iz doline in zajeti zastavico, tako da pri vsakem koraku izvedemo eno od naslednjih dejanj:

| Vrednost | Pomen |
|---|---|
| 0 | Pospeševanje v levo |
| 1 | Brez pospeševanja |
| 2 | Pospeševanje v desno |

Glavna težava te naloge pa je, da motor avtomobila ni dovolj močan, da bi se v enem samem poskusu povzpel na hrib. Zato je edini način za uspeh, da se vozimo naprej in nazaj ter tako pridobimo zagon.

Opazovalni prostor sestavljata le dve vrednosti:

| Št. | Opazovanje  | Min. | Maks. |
|-----|--------------|-----|-----|
|  0  | Položaj avtomobila | -1.2| 0.6 |
|  1  | Hitrost avtomobila | -0.07 | 0.07 |

Sistem nagrajevanja za Mountain Car je precej zapleten:

 * Agent prejme nagrado v višini `-1` pri vsakem časovnem koraku, dokler se epizoda ne konča, kar ga spodbuja, da zastavico doseže v čim manj korakih (zabeleženi prag nagrade je `-110`).

Epizoda se konča, ko avto doseže zastavico na položaju `>= 0.5` (`terminated=True`), ali ko je dosežena časovna omejitev 200 korakov (`truncated=True`).
## Navodila

Prilagodite naš algoritem za učenje s spodbujevanjem, da reši problem Mountain Car. Začnite z obstoječo datoteko [notebook.ipynb](notebook.ipynb) in zamenjajte okolje, spremenite funkcije za diskretizacijo stanja ter poskusite usposobiti obstoječi algoritem z minimalnimi spremembami kode. Rezultat optimizirajte s prilagajanjem hiperparametrov.

> **Opomba**: Za konvergenco algoritma bo verjetno treba prilagoditi hiperparametre. 
## Ocenjevalna merila

| Merila | Odlično | Zadovoljivo | Potrebne so izboljšave |
| -------- | --------- | -------- | ----------------- |
|          | Algoritem Q-učenja je uspešno prilagojen iz primera CartPole z minimalnimi spremembami kode in lahko reši problem zajetja zastavice v manj kot 200 korakih. | Nov algoritem Q-učenja je bil prevzet z interneta, vendar je dobro dokumentiran; ali pa je bil prilagojen obstoječi algoritem, ki pa ne dosega želenih rezultatov. | Študentu ni uspelo uspešno prilagoditi nobenega algoritma, vendar je naredil znatne korake k rešitvi (izvedena diskretizacija stanja, podatkovna struktura Q-tabele itd.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->