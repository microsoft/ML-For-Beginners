# Panimula sa reinforcement learning

Ang reinforcement learning (RL) ay itinuturing na isa sa mga pangunahing paradigma ng machine learning, kasama ng supervised learning at unsupervised learning. Tungkol ang RL sa mga pagpapasya: paggawa ng mga tamang pasya o, kahit paano, pagkatuto mula sa mga ito.

Isipin na mayroon kang kunwaang kapaligiran gaya ng stock market. Ano ang mangyayari kung magpatupad ka ng isang partikular na regulasyon? Magkakaroon ba ito ng positibo o negatibong epekto? Kung may mangyaring negatibo, kailangan mong ituring ito bilang _negatibong pampalakas_, matuto mula rito, at magbago ng direksiyon. Kung positibo ang kinalabasan, kailangan mong palawakin pa ang _positibong pampalakas_.

![sina Peter at ang lobo](../../../translated_images/tl/peter.779730f9ba3a8a8d.webp)

> Kailangang makatakas ni Peter at ng kanyang mga kaibigan mula sa gutom na lobo! Larawan ni [Jen Looper](https://twitter.com/jenlooper)

## Paksang panrehiyon: Peter and the Wolf (Russia)

[Peter and the Wolf](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) ay isang musikal na kuwentong-bayan na isinulat ng kompositor na Ruso na si [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Kuwento ito tungkol sa batang pioneer na si Peter, na buong tapang na lumabas ng bahay patungo sa isang bukas na bahagi ng kagubatan upang habulin ang lobo. Sa seksiyong ito, sasanayin natin ang mga algorithm ng machine learning na tutulong kay Peter na:

- **Galugarin** ang kalapit na lugar at bumuo ng pinakamainam na mapa ng nabigasyon
- **Matutuhan** kung paano gumamit ng skateboard at magbalanse rito upang mas mabilis na makagalaw.

[![Peter and the Wolf](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 I-click ang larawan sa itaas para pakinggan ang Peter and the Wolf ni Prokofiev

## Reinforcement learning

Sa mga naunang seksiyon, nakakita ka ng dalawang halimbawa ng mga suliranin sa machine learning:

- **Supervised**, kung saan mayroon tayong mga dataset na nagmumungkahi ng mga halimbawang solusyon sa suliraning nais nating lutasin. [Classification](../4-Classification/README.md) at [regression](../2-Regression/README.md) ay mga gawain sa supervised learning.
- **Unsupervised**, kung saan wala tayong naka-label na datos para sa pagsasanay. Ang pangunahing halimbawa ng unsupervised learning ay [Clustering](../5-Clustering/README.md).

Sa seksiyong ito, ipakikilala namin sa iyo ang isang bagong uri ng suliranin sa pagkatuto na hindi nangangailangan ng naka-label na datos para sa pagsasanay. May ilang uri ng ganitong mga suliranin:

- **[Semi-supervised learning](https://wikipedia.org/wiki/Semi-supervised_learning)**, kung saan marami tayong datos na walang label na magagamit para paunang sanayin ang modelo.
- **[Reinforcement learning](https://wikipedia.org/wiki/Reinforcement_learning)**, kung saan natututuhan ng isang ahente kung paano kumilos sa pamamagitan ng pagsasagawa ng mga eksperimento sa isang kunwaang kapaligiran.

### Halimbawa - larong pangkompyuter

Ipagpalagay na gusto mong turuan ang isang kompyuter na maglaro, gaya ng chess o [Super Mario](https://wikipedia.org/wiki/Super_Mario). Para makapaglaro ang kompyuter, kailangan nitong hulaan kung anong galaw ang gagawin sa bawat estado ng laro. Maaaring magmukha itong suliranin sa classification, pero hindi ito ganoon—dahil wala tayong dataset ng mga estado at kaukulang aksiyon. Bagaman maaaring mayroon tayong ilang datos gaya ng mga dati nang laban sa chess o mga rekording ng mga manlalarong naglalaro ng Super Mario, malamang na hindi sapat ang mga datos na iyon para masaklaw ang sapat na dami ng posibleng estado.

Sa halip na maghanap ng umiiral nang datos ng laro, **ang Reinforcement Learning** ((RL)) ay nakabatay sa ideya ng *pagpapalaro sa kompyuter* nang maraming beses at pagmamasid sa resulta. Kaya para mailapat ang Reinforcement Learning, kailangan natin ng dalawang bagay:

- **Isang kapaligiran** at **isang simulator** na magpapahintulot sa atin na maglaro nang maraming beses. Itatakda ng simulator na ito ang lahat ng tuntunin ng laro, pati na rin ang mga posibleng estado at aksiyon.

- **Isang reward function**, na magsasabi sa atin kung gaano kahusay ang ginawa natin sa bawat galaw o laro.

Ang pangunahing pagkakaiba ng RL sa iba pang uri ng machine learning ay karaniwan ay hindi natin alam kung mananalo o matatalo tayo hangga't hindi natatapos ang laro. Kaya hindi natin masasabi kung mabuti o hindi ang isang galaw lamang—sa dulo lang ng laro tayo nakatatanggap ng gantimpala. Layunin nating magdisenyo ng mga algorithm na magpapahintulot sa atin na magsanay ng modelo sa mga kondisyong hindi tiyak. Aalamin natin ang tungkol sa isang RL algorithm na tinatawag na **Q-learning**.

## Mga aralin

1. [Panimula sa reinforcement learning at Q-Learning](1-QLearning/README.md)
2. [Paggamit ng kapaligiran ng simulation ng Gymnasium](2-Gym/README.md)

## Mga kredito

Ang “Introduction to Reinforcement Learning” ay isinulat nang may ♥️ ni [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->