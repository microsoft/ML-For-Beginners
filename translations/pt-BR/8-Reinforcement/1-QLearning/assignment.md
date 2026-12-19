# Um mundo mais realista

Na nossa situação, Peter conseguia se movimentar quase sem ficar cansado ou com fome. Em um mundo mais realista, precisamos sentar e descansar de tempos em tempos, além de nos alimentar. Vamos tornar nosso mundo mais realista implementando as seguintes regras:

1. Ao se mover de um lugar para outro, Peter perde **energia** e ganha um pouco de **fadiga**.
2. Peter pode recuperar energia comendo maçãs.
3. Peter pode se livrar da fadiga descansando sob a árvore ou na grama (isto é, caminhando até uma casa do tabuleiro com uma árvore ou grama — campo verde)
4. Peter precisa encontrar e matar o lobo
5. Para matar o lobo, Peter precisa ter certos níveis de energia e fadiga; caso contrário, perde a batalha.
## Instruções

Use o [notebook.ipynb](notebook.ipynb) original como ponto de partida para sua solução.

Modifique a função de recompensa acima de acordo com as regras do jogo, execute o algoritmo de aprendizado por reforço para aprender a melhor estratégia para vencer o jogo e compare os resultados da caminhada aleatória com os do seu algoritmo em termos do número de jogos ganhos e perdidos.

> **Observação**: Em seu novo mundo, o estado é mais complexo e, além da posição do humano, também inclui os níveis de fadiga e energia. Você pode optar por representar o estado como uma tupla (Board,energy,fatigue), ou definir uma classe para o estado (você também pode derivá-la de `Board`), ou até mesmo modificar a classe original `Board` dentro de [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Em sua solução, mantenha o código responsável pela estratégia de caminhada aleatória e compare, no final, os resultados do seu algoritmo com os da caminhada aleatória.

> **Observação**: Talvez seja necessário ajustar os hiperparâmetros para fazê-lo funcionar, especialmente o número de épocas. Como vencer o jogo (lutar contra o lobo) é um evento raro, você pode esperar um tempo de treinamento muito maior.
## Rubrica

| Critérios | Exemplar                                                                                                                                                                                             | Adequado                                                                                                                                                                                | Precisa melhorar                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Um notebook é apresentado com a definição das novas regras do mundo, o algoritmo Q-Learning e algumas explicações textuais. O Q-Learning consegue melhorar significativamente os resultados em comparação com a caminhada aleatória. | Notebook apresentado, Q-Learning implementado e com melhoria dos resultados em comparação com a caminhada aleatória, mas não significativa; ou notebook com documentação deficiente e código mal estruturado | É feita alguma tentativa de redefinir as regras do mundo, mas o algoritmo Q-Learning não funciona ou a função de recompensa não está totalmente definida |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->