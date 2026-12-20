# Um mundo mais realista

Na nossa situação, Peter conseguia deslocar-se quase sem se cansar ou sentir fome. Num mundo mais realista, temos de nos sentar e descansar de vez em quando, e também de nos alimentar. Vamos tornar o nosso mundo mais realista, implementando as seguintes regras:

1. Ao deslocar-se de um local para outro, Peter perde **energia** e ganha alguma **fadiga**.
2. Peter pode ganhar mais energia comendo maçãs.
3. Peter pode livrar-se da fadiga descansando debaixo da árvore ou na relva (ou seja, deslocando-se para uma casa do tabuleiro com uma árvore ou relva — uma célula verde)
4. Peter tem de encontrar e matar o lobo
5. Para matar o lobo, Peter tem de ter determinados níveis de energia e fadiga; caso contrário, perde a batalha.
## Instruções

Utilize o [notebook.ipynb](notebook.ipynb) original como ponto de partida para a sua solução.

Modifique a função de recompensa acima de acordo com as regras do jogo, execute o algoritmo de aprendizagem por reforço para aprender a melhor estratégia para vencer o jogo e compare os resultados do passeio aleatório com os do seu algoritmo, em termos do número de jogos ganhos e perdidos.

> **Nota**: No seu novo mundo, o estado é mais complexo e, além da posição do humano, também inclui os níveis de fadiga e energia. Pode optar por representar o estado como um tuplo (Board,energy,fatigue), ou definir uma classe para o estado (também poderá querer derivá-la de `Board`), ou até modificar a classe original `Board` no ficheiro [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Na sua solução, mantenha o código responsável pela estratégia de passeio aleatório e, no final, compare os resultados do seu algoritmo com os do passeio aleatório.

> **Nota**: Poderá ter de ajustar os hiperparâmetros para que funcione, especialmente o número de épocas. Como o sucesso do jogo (de combate ao lobo) é um acontecimento raro, pode contar com um tempo de treino muito mais longo.
## Grelha de avaliação

| Critérios | Excelente                                                                                                                                                                                             | Adequado                                                                                                                                                                                | Necessita de melhorias                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | É apresentado um notebook com a definição das novas regras do mundo, o algoritmo Q-Learning e algumas explicações textuais. O Q-Learning consegue melhorar significativamente os resultados em comparação com o passeio aleatório. | É apresentado um notebook, o Q-Learning está implementado e melhora os resultados em comparação com o passeio aleatório, mas não significativamente; ou o notebook está mal documentado e o código não está bem estruturado. | É feita alguma tentativa de redefinir as regras do mundo, mas o algoritmo Q-Learning não funciona, ou a função de recompensa não está totalmente definida. |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->