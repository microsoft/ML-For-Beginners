# Funza Mountain Car

[Gymnasium](https://gymnasium.farama.org/) imeundwa kwa namna ambayo mazingira yote hutoa API ileile—yaani, mbinu zilezile `reset`, `step` na `render`, na dhana zilezile za **nafasi ya vitendo** na **nafasi ya uchunguzi**. Hasa, `reset()` hurejesha `(observation, info)`, `step(action)` hurejesha `(observation, reward, terminated, truncated, info)`, na uwasilishaji husanidiwa kupitia `render_mode` unapopiga simu `gym.make(...)`. Kwa hivyo, inapaswa kuwa rahisi kurekebisha algoriti zilezile za ujifunzaji wa uimarishaji ili zitumike katika mazingira tofauti kwa mabadiliko machache ya msimbo.

## Mazingira ya Mountain Car

[mazingira ya Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) yana gari lililonasa bondeni:

<img src="../../../../translated_images/sw/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Lengo ni kutoka bondeni na kunyakua bendera, kwa kuchagua mojawapo ya vitendo vifuatavyo katika kila hatua:

| Thamani | Maana |
|---|---|
| 0 | Liharakishe kwenda kushoto |
| 1 | Usiliharakishe |
| 2 | Liharakishe kwenda kulia |

Hata hivyo, changamoto kuu ya tatizo hili ni kwamba injini ya gari haina nguvu ya kutosha kupanda mlima kwa safari moja. Kwa hiyo, njia pekee ya kufanikiwa ni kulisogeza gari mbele na nyuma ili kuongeza kasi.

Nafasi ya uchunguzi ina thamani mbili tu:

| Nambari | Uchunguzi  | Kiwango cha chini | Kiwango cha juu |
|-----|--------------|-----|-----|
|  0  | Mahali lilipo gari | -1.2| 0.6 |
|  1  | Kasi ya gari | -0.07 | 0.07 |

Mfumo wa zawadi wa Mountain Car una changamoto kiasi:

 * Wakala hupokea zawadi ya `-1` katika kila hatua ya muda hadi kipindi kiishe, jambo linalomtia moyo kufikia bendera kwa hatua chache iwezekanavyo (kizingiti cha zawadi kilichosajiliwa ni `-110`).

Kipindi huishia gari linapofikia bendera katika nafasi ya `>= 0.5` (`terminated=True`), au kikomo cha muda cha hatua 200 kinapofikiwa (`truncated=True`).
## Maelekezo

Rekebisha algoriti yetu ya ujifunzaji wa uimarishaji ili kutatua tatizo la Mountain Car. Anza na msimbo uliopo wa [notebook.ipynb](notebook.ipynb) , badilisha mazingira, badilisha vipengele vya kutenganisha hali, na ujaribu kufanya algoriti iliyopo ijifunze kwa marekebisho machache ya msimbo iwezekanavyo. Boresha matokeo kwa kurekebisha vigezo vya hiper.

> **Dokezo**: Huenda ikahitajika kurekebisha vigezo vya hiper ili algoriti iweze kufikia muunganiko. 
## Vigezo vya tathmini

| Vigezo | Bora kabisa | Inakubalika | Inahitaji kuboreshwa |
| -------- | --------- | -------- | ----------------- |
|          | Algoriti ya Q-Learning imebadilishwa kwa mafanikio kutoka kwenye mfano wa CartPole, kwa marekebisho machache ya msimbo, na inaweza kutatua tatizo la kunyakua bendera kwa chini ya hatua 200. | Algoriti mpya ya Q-Learning imechukuliwa kutoka Intaneti na imeandikwa nyaraka vizuri; au algoriti iliyopo imerekebishwa, lakini haifiki matokeo yanayotarajiwa | Mwanafunzi hakuweza kutumia algoriti yoyote kwa mafanikio, lakini amepiga hatua kubwa kuelekea suluhisho ((ametekeleza utenganishaji wa hali, muundo wa data wa Q-Table, n.k.)) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->