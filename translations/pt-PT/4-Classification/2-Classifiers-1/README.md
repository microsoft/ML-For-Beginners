# Classificadores de cozinha 1

Nesta lição, vai utilizar o conjunto de dados que guardou na lição anterior, repleto de dados limpos e desequilibrados sobre cozinhas.

Vai utilizar este conjunto de dados com vários classificadores para _prever uma cozinha nacional com base num conjunto de ingredientes_. Ao fazê-lo, ficará a saber mais sobre algumas das formas como os algoritmos podem ser utilizados em tarefas de classificação.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Preparação

Partindo do princípio de que concluiu [Lição 1](../1-Introduction/README.md), certifique-se de que existe um ficheiro _limpo, denominado_cuisines.csv_ na pasta raiz `/data` destas quatro lições.

## Exercício - prever uma cozinha nacional

1. Na pasta _notebook.ipynb_ desta lição, importe esse ficheiro juntamente com a biblioteca Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Os dados têm o seguinte aspeto:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Agora, importe mais algumas bibliotecas:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Divida as coordenadas X e y em dois DataFrames para treino. `cuisine` pode ser o DataFrame dos rótulos:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    O resultado será semelhante a este:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Remova essa `Unnamed: 0` coluna e a `cuisine` coluna, chamando-lhe `drop()`. Guarde os restantes dados como características para treino:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    As suas características têm este aspeto:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Agora está pronto para treinar o seu modelo!

## Escolher o classificador

Agora que os seus dados estão limpos e prontos para o treino, tem de decidir que algoritmo utilizar. 

O Scikit-learn inclui a classificação na aprendizagem supervisionada e, nessa categoria, encontrará muitas formas de classificar. [A variedade](https://scikit-learn.org/stable/supervised_learning.html) pode parecer bastante desconcertante à primeira vista. Todos os métodos seguintes incluem técnicas de classificação:

- Modelos lineares
- Máquinas de vetores de suporte
- Descida do gradiente estocástica
- Vizinhos mais próximos
- Processos gaussianos
- Árvores de decisão
- Métodos de ensemble (Classificador por votação)
- Algoritmos multiclasse e multioutput (classificação multiclasse e multilabel, classificação multioutput multiclasse)

> Também pode utilizar [redes neuronais para classificar dados](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), mas isso está fora do âmbito desta lição.

### Que classificador escolher?

Então, que classificador deve escolher? Muitas vezes, experimentar vários e procurar um bom resultado é uma forma de testar. O Scikit-learn disponibiliza uma [comparação lado a lado](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) num conjunto de dados criado, comparando KNeighbors, SVC de duas formas, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB e QuadraticDiscrinationAnalysis, com os resultados apresentados visualmente: 

![comparação de classificadores](../../../../translated_images/pt-PT/comparison.edfab56193a85e7f.webp)
> Gráficos gerados na documentação do Scikit-learn

> O AutoML resolve este problema de forma simples, realizando estas comparações na nuvem e permitindo-lhe escolher o melhor algoritmo para os seus dados. Experimente [aqui](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Uma abordagem melhor

No entanto, em vez de fazer suposições ao acaso, é melhor seguir as indicações desta [folha de consulta de ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)que pode transferir. Aqui, descobrimos que, para o nosso problema multiclasse, temos algumas opções:

![folha de consulta para problemas multiclasse](../../../../translated_images/pt-PT/cheatsheet.07a475ea444d2223.webp)
> Uma secção da folha de consulta de algoritmos da Microsoft, que apresenta opções de classificação multiclasse

✅ Transfira esta folha de consulta, imprima-a e pendure-a na parede!

### Raciocínio

Vejamos se conseguimos raciocinar sobre as diferentes abordagens, tendo em conta as limitações que temos:

- **As redes neuronais são demasiado pesadas**. Tendo em conta o nosso conjunto de dados limpo, mas reduzido, e o facto de estarmos a executar o treino localmente através de notebooks, as redes neuronais são demasiado pesadas para esta tarefa.
- **Um classificador de duas classes precisa de uma estratégia multiclasse**. Podemos utilizar a estratégia um-contra-o-resto para treinar um classificador binário para cada cozinha, comparando-a com todas as outras.
- **Uma árvore de decisão ou uma regressão logística poderiam funcionar**. Uma árvore de decisão poderia funcionar, ou uma regressão logística para dados multiclasse. 
- **As árvores de decisão multiclasse com boosting resolvem um problema diferente**. A árvore de decisão multiclasse com boosting é mais adequada para tarefas não paramétricas, por exemplo, tarefas concebidas para criar classificações ordenadas, pelo que não é útil para nós.

### Utilizar o Scikit-learn 

Vamos utilizar o Scikit-learn para analisar os nossos dados. No entanto, há muitas formas de utilizar a regressão logística no Scikit-learn. Consulte os [parâmetros a especificar](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Temos de escolher uma estratégia multiclasse e um `solver` quando pedimos ao Scikit-learn para executar a regressão logística. O solucionador determina que algoritmo é utilizado para ajustar o modelo. O parâmetro `multi_class` foi descontinuado no Scikit-learn 1.5 e entretanto removido, pelo que utilizamos `OneVsRestClassifier` para selecionar explicitamente a estratégia um-contra-o-resto.

De acordo com a documentação, no caso multiclasse, o algoritmo de treino:

- **Utiliza o esquema um-contra-o-resto (OvR) quando** o `LogisticRegression` é envolvido em [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Isto treina um classificador binário por classe e permite-nos utilizar o `liblinear` solucionador, que só suporta classificação binária.
- **Utiliza a função de perda de entropia cruzada multinomial** quando `LogisticRegression` é utilizado diretamente com um solucionador que suporta classificação multiclasse, como `lbfgs`, `sag`, `saga`, ou `newton-cg`.

> 🎓 O «esquema» pode ser «ovr» (um-contra-o-resto) ou «multinomial». Como a regressão logística foi concebida essencialmente para suportar a classificação binária, estes esquemas permitem-lhe lidar melhor com tarefas de classificação multiclasse. [fonte](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 O «solucionador» é definido como «o algoritmo a utilizar no problema de otimização». [fonte](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

O Scikit-learn disponibiliza esta tabela para explicar como os solucionadores lidam com diferentes desafios apresentados por diferentes tipos de estruturas de dados:

![solucionadores](../../../../translated_images/pt-PT/solvers.5fc648618529e627.webp)

## Exercício - dividir os dados

Podemos começar pela regressão logística na nossa primeira experiência de treino, uma vez que aprendeu recentemente sobre este método numa lição anterior.
Divida os seus dados em conjuntos de treino e de teste chamando `train_test_split()`, preservando as proporções das classes com `stratify`. Em seguida, aplique SMOTE apenas aos dados de treino:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Nunca volte a amostrar o conjunto de teste: este deve conter apenas receitas originais, com a distribuição natural das classes. Aplicar SMOTE antes da divisão provoca uma fuga de informação entre os conjuntos de treino e de teste e pode inflacionar as pontuações da avaliação.

## Exercício - aplicar a regressão logística

Como está a utilizar o caso multiclasse, tem de escolher que _esquema_ utilizar e que _solucionador_ definir. Envolva LogisticRegression em OneVsRestClassifier e utilize o **liblinear** solucionador para treinar.

1. Crie uma regressão logística um-contra-o-resto com o solucionador definido como `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Experimente um solucionador diferente, como `lbfgs`, que é frequentemente definido como predefinição

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Pode ver este modelo em ação testando uma linha de dados (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    O resultado é apresentado:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Experimente um número de linha diferente e verifique os resultados

1. Analisando em maior profundidade, pode verificar a exatidão desta previsão:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    O resultado é apresentado — a melhor previsão é a cozinha coreana, com uma boa probabilidade:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Obtenha mais detalhes imprimindo um relatório de classificação, tal como fez nas lições sobre regressão:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | precisão | revocação | pontuação F1 | suporte |
    | ------------ | --------- | ------ | -------- | ------- |
    | chinesa      | 0.72      | 0.71   | 0.72     | 133     |
    | indiana       | 0.92      | 0.95   | 0.94     | 179     |
    | japonesa     | 0.62      | 0.68   | 0.65     | 96      |
    | coreana       | 0.85      | 0.77   | 0.81     | 240     |
    | tailandesa         | 0.70      | 0.77   | 0.73     | 87      |
    | exatidão     |           |        | 0.79     | 735     |
    | média macro    | 0.76      | 0.78   | 0.77     | 735     |
    | média ponderada | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Desafio

Nesta lição, usou os seus dados limpos para criar um modelo de aprendizagem automática capaz de prever uma cozinha nacional com base numa série de ingredientes. Dedique algum tempo a consultar as muitas opções que o Scikit-learn disponibiliza para classificar dados. Explore mais a fundo o conceito de «solver» para compreender o que acontece nos bastidores.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Revisão e estudo autónomo

Explore um pouco mais a matemática por detrás da regressão logística em [esta lição](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Tarefa 

[Estude os solvers](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->