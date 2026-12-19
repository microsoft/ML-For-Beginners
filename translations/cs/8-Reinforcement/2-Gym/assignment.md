# Trénink Mountain Car

[Gymnasium](https://gymnasium.farama.org/) je navržena tak, aby všechna prostředí poskytovala stejné API – tj. stejné metody `reset`, `step` a `render`, a stejné abstrakce **prostor akcí** a **prostor pozorování**. Konkrétně, `reset()` vrací `(observation, info)`, `step(action)` vrací `(observation, reward, terminated, truncated, info)`, a vykreslování se nastavuje pomocí `render_mode` při volání `gym.make(...)`. Proto by mělo být možné přizpůsobit stejné algoritmy posilovaného učení různým prostředím s minimálními úpravami kódu.

## Prostředí Mountain Car

[Prostředí Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) obsahuje auto uvízlé v údolí:

<img src="../../../../translated_images/cs/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Cílem je vyjet z údolí a získat vlajku tak, že v každém kroku provedete jednu z následujících akcí:

| Hodnota | Význam |
|---|---|
| 0 | Zrychlit doleva |
| 1 | Nezrychlovat |
| 2 | Zrychlit doprava |

Hlavním úskalím tohoto problému je však to, že motor auta není dostatečně silný, aby vyjel na horu na jeden zátah. Jediným způsobem, jak uspět, je proto jezdit tam a zpět a nabrat tak rychlost.

Prostor pozorování se skládá pouze ze dvou hodnot:

| Č. | Pozorování  | Minimum | Maximum |
|-----|--------------|-----|-----|
|  0  | Pozice auta | -1.2| 0.6 |
|  1  | Rychlost auta | -0.07 | 0.07 |

Systém odměn pro Mountain Car je poměrně záludný:

 * Agent obdrží odměnu ve výši `-1` v každém časovém kroku až do konce epizody, což ho motivuje dosáhnout vlajky v co nejmenším počtu kroků (registrovaný práh odměny je `-110`).

Epizoda končí, když auto dosáhne vlajky na pozici `>= 0.5` (`terminated=True`), nebo když je dosaženo časového limitu 200 kroků (`truncated=True`).
## Pokyny

Přizpůsobte náš algoritmus posilovaného učení tak, aby vyřešil problém Mountain Car. Začněte se stávajícím [notebook.ipynb](notebook.ipynb) kódem, nahraďte prostředí, upravte funkce diskretizace stavů a zkuste stávající algoritmus natrénovat s minimálními úpravami kódu. Výsledek optimalizujte úpravou hyperparametrů.

> **Poznámka**: K dosažení konvergence algoritmu bude pravděpodobně nutné upravit hyperparametry. 
## Hodnoticí kritéria

| Kritéria | Vynikající | Dostatečné | Je třeba zlepšit |
| -------- | --------- | -------- | ----------------- |
|          | Algoritmus Q-Learning je úspěšně přizpůsoben z příkladu CartPole s minimálními úpravami kódu a dokáže vyřešit problém získání vlajky za méně než 200 kroků. | Byl převzat nový algoritmus Q-Learning z internetu, ale je dobře zdokumentovaný; nebo byl přizpůsoben stávající algoritmus, který však nedosahuje požadovaných výsledků | Student nebyl schopen úspěšně převzít žádný algoritmus, ale podnikl značné kroky k řešení problému (implementována diskretizace stavů, datová struktura Q-tabulky atd.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->