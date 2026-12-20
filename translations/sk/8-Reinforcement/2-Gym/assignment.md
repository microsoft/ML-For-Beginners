# Natrénujte Mountain Car

[Gymnasium](https://gymnasium.farama.org/) je navrhnuté tak, že všetky prostredia poskytujú rovnaké API, t. j. rovnaké metódy `reset`, `step` a `render`, ako aj rovnaké abstrakcie **priestoru akcií** a **priestoru pozorovaní**. Konkrétne, `reset()` vracia `(observation, info)`, `step(action)` vracia `(observation, reward, terminated, truncated, info)`, a vykresľovanie sa nastavuje pomocou `render_mode` pri volaní `gym.make(...)`. Preto by malo byť možné prispôsobiť rovnaké algoritmy posilňovaného učenia rôznym prostrediam s minimálnymi zmenami kódu.

## Prostredie Mountain Car

[Prostredie Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) obsahuje auto uviaznuté v údolí:

<img src="../../../../translated_images/sk/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Cieľom je dostať sa z údolia a získať vlajku tak, že v každom kroku vykonáte jednu z nasledujúcich akcií:

| Hodnota | Význam |
|---|---|
| 0 | Zrýchľovať doľava |
| 1 | Nezrýchľovať |
| 2 | Zrýchľovať doprava |

Hlavný háčik tohto problému však spočíva v tom, že motor auta nie je dostatočne výkonný na to, aby auto vyšlo na kopec na jeden raz. Jediný spôsob, ako uspieť, je preto jazdiť tam a späť a nabrať hybnosť.

Priestor pozorovaní pozostáva iba z dvoch hodnôt:

| Č. v poradí | Pozorovanie  | Minimum | Maximum |
|-----|--------------|-----|-----|
|  0  | Poloha auta | -1.2| 0.6 |
|  1  | Rýchlosť auta | -0.07 | 0.07 |

Systém odmien v prostredí Mountain Car je pomerne zložitý:

 * Agent dostáva odmenu vo výške `-1` v každom časovom kroku až do konca epizódy, čo ho motivuje dosiahnuť vlajku v čo najmenšom počte krokov (registrovaný prah odmeny je `-110`).

Epizóda sa končí, keď auto dosiahne vlajku na pozícii `>= 0.5` (`terminated=True`), alebo keď sa dosiahne časový limit 200 krokov (`truncated=True`).
## Pokyny

Prispôsobte náš algoritmus posilňovaného učenia na vyriešenie problému Mountain Car. Začnite s existujúcim [notebook.ipynb](notebook.ipynb) kódom, nahraďte prostredie, upravte funkcie diskretizácie stavov a pokúste sa natrénovať existujúci algoritmus s minimálnymi úpravami kódu. Výsledok optimalizujte úpravou hyperparametrov.

> **Poznámka**: Na dosiahnutie konvergencie algoritmu bude pravdepodobne potrebné upraviť hyperparametre. 
## Hodnotiace kritériá

| Kritériá | Vynikajúce | Dostatočné | Vyžaduje zlepšenie |
| -------- | --------- | -------- | ----------------- |
|          | Algoritmus Q-Learning bol úspešne prispôsobený z príkladu CartPole s minimálnymi úpravami kódu a dokáže vyriešiť problém získania vlajky za menej ako 200 krokov. | Bol prevzatý nový algoritmus Q-Learning z internetu, ale je dobre zdokumentovaný; alebo bol prispôsobený existujúci algoritmus, ktorý však nedosahuje požadované výsledky | Študent nedokázal úspešne prispôsobiť žiadny algoritmus, ale podnikol významné kroky k riešeniu (implementoval diskretizáciu stavov, dátovú štruktúru Q-Table atď.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->