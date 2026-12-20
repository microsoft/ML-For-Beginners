# Introdução ao aprendizado por reforço

O aprendizado por reforço, ou RL, é considerado um dos paradigmas básicos do aprendizado de máquina, ao lado do aprendizado supervisionado e do aprendizado não supervisionado. RL trata de decisões: tomar as decisões certas ou, pelo menos, aprender com elas.

Imagine que você tem um ambiente simulado, como o mercado de ações. O que acontece se você impuser uma determinada regulamentação? Ela terá um efeito positivo ou negativo? Se algo negativo acontecer, você precisa encarar isso como _reforço negativo_, aprender com isso e mudar de rumo. Se o resultado for positivo, você precisa aproveitar esse _reforço positivo_.

![Pedro e o lobo](../../../translated_images/pt-BR/peter.779730f9ba3a8a8d.webp)

> Pedro e seus amigos precisam escapar do lobo faminto! Imagem de [Jen Looper](https://twitter.com/jenlooper)

## Tópico regional: Pedro e o Lobo (Rússia)

[Pedro e o Lobo](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) é um conto musical escrito pelo compositor russo [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). É uma história sobre o jovem pioneiro Pedro, que sai corajosamente de casa e vai até uma clareira na floresta para perseguir o lobo. Nesta seção, vamos treinar algoritmos de aprendizado de máquina que ajudarão Pedro a:

- **Explorar** a área ao redor e criar um mapa de navegação ideal
- **Aprender** a usar um skate e se equilibrar nele para se locomover mais rápido.

[![Pedro e o Lobo](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Clique na imagem acima para ouvir Pedro e o Lobo, de Prokofiev

## Aprendizado por reforço

Nas seções anteriores, você viu dois exemplos de problemas de aprendizado de máquina:

- **Supervisionado**, quando temos conjuntos de dados que sugerem soluções de exemplo para o problema que queremos resolver. [Classificação](../4-Classification/README.md) e [regressão](../2-Regression/README.md) são tarefas de aprendizado supervisionado.
- **Não supervisionado**, em que não temos dados de treinamento rotulados. O principal exemplo de aprendizado não supervisionado é [Agrupamento](../5-Clustering/README.md).

Nesta seção, vamos apresentar um novo tipo de problema de aprendizado que não requer dados de treinamento rotulados. Existem vários tipos de problemas assim:

- **[Aprendizado semissupervisionado](https://wikipedia.org/wiki/Semi-supervised_learning)**, quando temos muitos dados não rotulados que podem ser usados para pré-treinar o modelo.
- **[Aprendizado por reforço](https://wikipedia.org/wiki/Reinforcement_learning)**, em que um agente aprende a se comportar realizando experimentos em algum ambiente simulado.

### Exemplo — jogo de computador

Suponha que você queira ensinar um computador a jogar um jogo, como xadrez ou [Super Mario](https://wikipedia.org/wiki/Super_Mario). Para que o computador jogue, precisamos que ele preveja qual jogada fazer em cada estado do jogo. Embora isso possa parecer um problema de classificação, não é — porque não temos um conjunto de dados com estados e ações correspondentes. Embora possamos ter alguns dados, como partidas de xadrez existentes ou gravações de jogadores jogando Super Mario, é provável que esses dados não cubram suficientemente um número grande o bastante de estados possíveis.

Em vez de procurar dados de jogos existentes, **o aprendizado por reforço** ((RL)) se baseia na ideia de *fazer o computador jogar* muitas vezes e observar o resultado. Portanto, para aplicar o aprendizado por reforço, precisamos de duas coisas:

- **Um ambiente** e **um simulador** que nos permitam jogar muitas vezes. Esse simulador definiria todas as regras do jogo, bem como os estados e as ações possíveis.

- **Uma função de recompensa**, que nos diga o quanto nos saímos bem durante cada jogada ou partida.

A principal diferença entre outros tipos de aprendizado de máquina e RL é que, em RL, normalmente não sabemos se vencemos ou perdemos até terminar o jogo. Assim, não podemos dizer se uma jogada isolada é boa ou não — só recebemos uma recompensa no fim do jogo. Nosso objetivo é criar algoritmos que nos permitam treinar um modelo sob condições incertas. Vamos aprender sobre um algoritmo de RL chamado **Q-learning**.

## Lições

1. [Introdução ao aprendizado por reforço e Q-Learning](1-QLearning/README.md)
2. [Usando um ambiente de simulação Gymnasium](2-Gym/README.md)

## Créditos

“Introdução ao aprendizado por reforço” foi escrito com ♥️ por [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->