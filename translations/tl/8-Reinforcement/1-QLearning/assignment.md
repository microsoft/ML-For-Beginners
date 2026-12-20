# Isang Mas Makatotohanang Mundo

Sa sitwasyon natin, nakakagalaw si Peter nang halos hindi napapagod o nagugutom. Sa isang mas makatotohanang mundo, kailangan nating umupo at magpahinga paminsan-minsan, at kailangan din nating kumain. Gawing mas makatotohanan ang ating mundo sa pamamagitan ng pagpapatupad ng mga sumusunod na tuntunin:

1. Sa paglipat mula sa isang lugar patungo sa iba, nababawasan ang **enerhiya** at nadaragdagan ang **pagkapagod**.
2. Maaaring magdagdag ng enerhiya si Peter sa pamamagitan ng pagkain ng mga mansanas.
3. Maaaring mawala ang pagkapagod ni Peter kapag nagpahinga siya sa ilalim ng puno o sa damuhan (ibig sabihin, lumipat sa isang lokasyon sa pisara na may puno o damo—isang berdeng lugar)
4. Kailangang hanapin at patayin ni Peter ang lobo
5. Para mapatay ang lobo, kailangang may sapat na antas ng enerhiya at pagkapagod si Peter; kung hindi, matatalo siya sa labanan.
## Mga Tagubilin

Gamitin ang orihinal na [notebook.ipynb](notebook.ipynb) notebook bilang panimulang punto para sa iyong solusyon.

Baguhin ang reward function sa itaas ayon sa mga tuntunin ng laro, patakbuhin ang reinforcement learning algorithm upang matutuhan ang pinakamahusay na estratehiya para manalo sa laro, at ihambing ang mga resulta ng random walk sa iyong algorithm batay sa bilang ng mga larong naipanalo at natalo.

> **Paalala**: Sa iyong bagong mundo, mas kumplikado ang estado at, bukod sa posisyon ng tao, kasama rin dito ang mga antas ng pagkapagod at enerhiya. Maaari mong katawanin ang estado bilang isang tuple na (Board,energy,fatigue), o tumukoy ng isang klase para sa estado (maaari mo rin itong ipakuha sa `Board`), o baguhin pa nga ang orihinal na `Board` klase sa loob ng [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Sa iyong solusyon, panatilihin ang code na responsable para sa estratehiya ng random walk, at ihambing ang mga resulta ng iyong algorithm sa random walk sa dulo.

> **Paalala**: Maaaring kailanganin mong isaayos ang mga hyperparameter para gumana ito, lalo na ang bilang ng mga epoch. Dahil bihirang mangyari ang tagumpay sa laro na (pakikipaglaban sa lobo) , asahan ang mas mahabang oras ng pagsasanay.
## Pamantayan sa Pagmamarka

| Pamantayan | Napakahusay                                                                                                                                                                                             | Katanggap-tanggap                                                                                                                                                                                | Nangangailangan ng Pagpapahusay                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | May iniharap na notebook na naglalarawan sa mga bagong tuntunin ng mundo, sa Q-Learning algorithm, at may ilang paliwanag na teksto. Malaki ang naitutulong ng Q-Learning sa pagpapahusay ng mga resulta kumpara sa random walk. | May iniharap na notebook at naipatupad ang Q-Learning, at napapahusay nito ang mga resulta kumpara sa random walk, ngunit hindi nang malaki; o kaya ay kulang sa dokumentasyon ang notebook at hindi maayos ang pagkakaayos ng code | May pagtatangkang muling tukuyin ang mga tuntunin ng mundo, ngunit hindi gumagana ang Q-Learning algorithm o hindi lubos na natukoy ang reward function |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->