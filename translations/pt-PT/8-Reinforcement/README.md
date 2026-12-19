# Introdução à aprendizagem por reforço

A aprendizagem por reforço, ou RL, é considerada um dos paradigmas fundamentais da aprendizagem automática, a par da aprendizagem supervisionada e da aprendizagem não supervisionada. A RL consiste em tomar decisões: tomar as decisões certas ou, pelo menos, aprender com elas.

Imagine que tem um ambiente simulado, como o mercado de ações. O que acontece se aplicar uma determinada regulamentação? Tem um efeito positivo ou negativo? Se acontecer algo negativo, precisa de receber este _reforço negativo_, aprender com isso e mudar de rumo. Se o resultado for positivo, precisa de desenvolver esse _reforço positivo_.

![Pedro e o Lobo](../../../translated_images/pt-PT/peter.779730f9ba3a8a8d.webp)

> Pedro e os amigos precisam de escapar ao lobo esfomeado! Imagem de [Jen Looper](https://twitter.com/jenlooper)

## Tema regional: Pedro e o Lobo (Rússia)

[Pedro e o Lobo](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) é um conto musical escrito por um compositor russo [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). É a história de Pedro, um jovem pioneiro que sai corajosamente de casa em direção a uma clareira na floresta para perseguir o lobo. Nesta secção, vamos treinar algoritmos de aprendizagem automática que ajudarão Pedro a:

- **Explorar** a área circundante e criar um mapa de navegação ideal
- **Aprender** a usar um skate e a manter o equilíbrio nele, para se deslocar mais depressa.

[![Pedro e o Lobo](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Clique na imagem acima para ouvir Pedro e o Lobo, de Prokofiev

## Aprendizagem por reforço

Nas secções anteriores, viu dois exemplos de problemas de aprendizagem automática:

- **Supervisionada**, em que temos conjuntos de dados que sugerem soluções de exemplo para o problema que queremos resolver. [Classificação](../4-Classification/README.md) e [regressão](../2-Regression/README.md) são tarefas de aprendizagem supervisionada.
- **Não supervisionada**, em que não temos dados de treino rotulados. O principal exemplo de aprendizagem não supervisionada é o [Agrupamento](../5-Clustering/README.md).

Nesta secção, vamos apresentar-lhe um novo tipo de problema de aprendizagem que não requer dados de treino rotulados. Existem vários tipos destes problemas:

- **[Aprendizagem semissupervisionada](https://wikipedia.org/wiki/Semi-supervised_learning)**, em que temos muitos dados não rotulados que podem ser usados para pré-treinar o modelo.
- **[Aprendizagem por reforço](https://wikipedia.org/wiki/Reinforcement_learning)**, em que um agente aprende a comportar-se através da realização de experiências num ambiente simulado.

### Exemplo: jogo de computador

Suponha que quer ensinar um computador a jogar um jogo, como xadrez ou [Super Mario](https://wikipedia.org/wiki/Super_Mario). Para o computador jogar um jogo, precisamos que preveja que jogada deve fazer em cada estado do jogo. Embora isto possa parecer um problema de classificação, não é, porque não temos um conjunto de dados com estados e as ações correspondentes. Embora possamos ter alguns dados, como partidas de xadrez existentes ou gravações de jogadores a jogar Super Mario, é provável que esses dados não cubram um número suficientemente grande de estados possíveis.

Em vez de procurar dados de jogos existentes, **a aprendizagem por reforço** (RL) baseia-se na ideia de *pôr o computador a jogar* muitas vezes e observar o resultado. Assim, para aplicar a aprendizagem por reforço, precisamos de duas coisas:

- **Um ambiente** e **um simulador** que nos permitam jogar muitas vezes. Este simulador definiria todas as regras do jogo, bem como os estados e as ações possíveis.

- **Uma função de recompensa**, que nos indicaria o nosso desempenho em cada jogada ou jogo.

A principal diferença entre os outros tipos de aprendizagem automática e a RL é que, na RL, normalmente não sabemos se ganhámos ou perdemos até o jogo terminar. Assim, não podemos dizer se uma determinada jogada, por si só, é boa ou não; só recebemos uma recompensa no final do jogo. O nosso objetivo é conceber algoritmos que nos permitam treinar um modelo em condições incertas. Vamos aprender sobre um algoritmo de RL chamado **Q-learning**.

## Lições

1. [Introdução à aprendizagem por reforço e ao Q-Learning](1-QLearning/README.md)
2. [Utilizar um ambiente de simulação Gymnasium](2-Gym/README.md)

## Créditos

«Introduction to Reinforcement Learning» foi escrito com ♥️ por [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->