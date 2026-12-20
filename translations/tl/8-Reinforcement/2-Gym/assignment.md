# Sanayin ang Mountain Car

[Gymnasium](https://gymnasium.farama.org/) dinisenyo sa paraang nagbibigay ang lahat ng environment ng iisang API — ibig sabihin, iisang mga method `reset`, `step` at `render`, at iisang mga abstraksiyon ng **espasyo ng aksyon** at **espasyo ng obserbasyon**. Sa partikular, `reset()` nagbabalik `(observation, info)`, `step(action)` nagbabalik `(observation, reward, terminated, truncated, info)`, at kino-configure ang pag-render sa pamamagitan ng `render_mode` kapag tumatawag sa `gym.make(...)`. Kaya dapat maiangkop ang parehong mga algorithm sa reinforcement learning sa iba't ibang environment nang may kaunting pagbabago lamang sa code.

## Isang Mountain Car Environment

[Mountain Car environment](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) ay may kotseng naipit sa isang lambak:

<img src="../../../../translated_images/tl/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Ang layunin ay makaahon sa lambak at makuha ang bandila sa pamamagitan ng pagsasagawa ng isa sa mga sumusunod na aksyon sa bawat hakbang:

| Halaga | Kahulugan |
|---|---|
| 0 | Bumilis pakaliwa |
| 1 | Huwag bumilis |
| 2 | Bumilis pakanan |

Gayunman, ang pangunahing hamon sa problemang ito ay hindi sapat ang lakas ng makina ng kotse upang makaakyat sa bundok sa isang pasada. Samakatuwid, ang tanging paraan upang magtagumpay ay magmaneho nang pabalik-balik upang makabuo ng momentum.

Dalawang halaga lamang ang bumubuo sa espasyo ng obserbasyon:

| Bilang | Obserbasyon  | Pinakamababa | Pinakamataas |
|-----|--------------|-----|-----|
|  0  | Posisyon ng Kotse | -1.2| 0.6 |
|  1  | Bilis ng Kotse | -0.07 | 0.07 |

Medyo nakakalito ang sistema ng gantimpala para sa mountain car:

 * Tumatanggap ang agent ng gantimpalang `-1` sa bawat timestep hanggang matapos ang episode, na nag-uudyok dito na maabot ang bandila sa pinakamakaunting hakbang na posible (ang nakarehistrong threshold ng gantimpala ay `-110`).

Matatapos ang episode kapag naabot ng kotse ang bandila sa posisyong `>= 0.5` (`terminated=True`), o kapag naabot na ang limitasyong 200 hakbang (`truncated=True`).
## Mga Tagubilin

Iangkop ang ating algorithm sa reinforcement learning upang malutas ang problema ng mountain car. Magsimula sa umiiral na [notebook.ipynb](notebook.ipynb) code, palitan ang environment, baguhin ang mga function para sa diskretisasyon ng estado, at subukang sanayin ang umiiral na algorithm nang may kaunting pagbabago lamang sa code. I-optimize ang resulta sa pamamagitan ng pagsasaayos ng mga hyperparameter.

> **Paalala**: Malamang na kailangang isaayos ang mga hyperparameter upang mag-converge ang algorithm. 
## Rubrik

| Pamantayan | Napakahusay | Sapat | Nangangailangan ng Pagpapahusay |
| -------- | --------- | -------- | ----------------- |
|          | Matagumpay na iniangkop ang Q-Learning algorithm mula sa halimbawa ng CartPole, na may kaunting pagbabago lamang sa code, at nalutas nito ang problemang makuha ang bandila sa loob ng 200 hakbang. | Gumamit ng bagong Q-Learning algorithm mula sa Internet, ngunit maayos itong dokumentado; o iniangkop ang umiiral na algorithm ngunit hindi nito naabot ang ninanais na resulta | Hindi matagumpay na nakaangkop ang mag-aaral ng anumang algorithm, ngunit nakagawa siya ng malaking pag-usad tungo sa solusyon (ipinatupad ang diskretisasyon ng estado, istruktura ng data ng Q-Table, atbp.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->