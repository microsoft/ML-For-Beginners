# Classificadores de culinária 1

Nesta lição, você usará o conjunto de dados que salvou na lição anterior, repleto de dados limpos e desbalanceados sobre culinárias.

Você usará esse conjunto de dados com vários classificadores para _prever uma culinária nacional com base em um grupo de ingredientes_. Ao fazer isso, você aprenderá mais sobre algumas das maneiras como os algoritmos podem ser usados em tarefas de classificação.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Preparação

Supondo que você tenha concluído [Lição 1](../1-Introduction/README.md), certifique-se de que um arquivo _cleaned_cuisines.csv_ exista na pasta raiz `/data` destas quatro lições.

## Exercício - prever uma culinária nacional

1. Trabalhando na pasta _notebook.ipynb_ desta lição, importe esse arquivo junto com a biblioteca Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Os dados têm esta aparência:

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

1. Divida as coordenadas X e y em dois dataframes para treinamento. `cuisine` pode ser o dataframe de rótulos:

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

1. Remova essa `Unnamed: 0` coluna e a `cuisine` coluna, chamando-a de `drop()`. Salve o restante dos dados como atributos para treinamento:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Seus atributos terão esta aparência:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Agora você está pronto para treinar seu modelo!

## Escolhendo seu classificador

Agora que seus dados estão limpos e prontos para o treinamento, você precisa decidir qual algoritmo usar para essa tarefa. 

O Scikit-learn agrupa a classificação em Aprendizado Supervisionado e, nessa categoria, você encontrará muitas maneiras de classificar. [A variedade](https://scikit-learn.org/stable/supervised_learning.html) pode parecer bastante desconcertante à primeira vista. Todos os métodos a seguir incluem técnicas de classificação:

- Modelos lineares
- Máquinas de vetores de suporte
- Descida do gradiente estocástica
- Vizinhos mais próximos
- Processos gaussianos
- Árvores de decisão
- Métodos de conjunto (Classificador por votação)
- Algoritmos multiclasse e de múltiplas saídas (classificação multiclasse e multilabel, classificação multiclasse com múltiplas saídas)

> Você também pode usar [redes neurais para classificar dados](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), mas isso está fora do escopo desta lição.

### Qual classificador escolher?

Então, qual classificador você deve escolher? Muitas vezes, testar vários e procurar um bom resultado é uma boa maneira de avaliar. O Scikit-learn oferece uma [comparação lado a lado](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) em um conjunto de dados criado, comparando KNeighbors, SVC de duas maneiras, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB e QuadraticDiscrinationAnalysis, com os resultados apresentados visualmente: 

![comparação de classificadores](../../../../translated_images/pt-BR/comparison.edfab56193a85e7f.webp)
> Gráficos gerados na documentação do Scikit-learn

> O AutoML resolve esse problema de forma prática ao executar essas comparações na nuvem, permitindo que você escolha o melhor algoritmo para seus dados. Experimente [aqui](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Uma abordagem melhor

No entanto, em vez de fazer suposições aleatórias, uma abordagem melhor é seguir as ideias desta [cola de ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott), que pode ser baixada. Aqui, descobrimos que, para nosso problema multiclasse, temos algumas opções:

![folha de referência para problemas multiclasse](../../../../translated_images/pt-BR/cheatsheet.07a475ea444d2223.webp)
> Uma seção da folha de referência de algoritmos da Microsoft, que detalha opções de classificação multiclasse

✅ Baixe esta folha de referência, imprima-a e pendure-a na parede!

### Raciocínio

Vamos ver se conseguimos analisar diferentes abordagens considerando as restrições que temos:

- **Redes neurais são pesadas demais**. Considerando nosso conjunto de dados limpo, mas pequeno, e o fato de estarmos executando o treinamento localmente em notebooks, as redes neurais são pesadas demais para essa tarefa.
- **Um classificador de duas classes precisa de uma estratégia multiclasse**. Podemos usar um contra o restante para treinar um classificador binário para cada culinária, comparando-a com todas as outras.
- **Árvore de decisão ou regressão logística podem funcionar**. Uma árvore de decisão pode funcionar, assim como a regressão logística para dados multiclasse. 
- **Árvores de decisão com boosting multiclasse resolvem um problema diferente**. A árvore de decisão com boosting multiclasse é mais adequada para tarefas não paramétricas, por exemplo, tarefas criadas para gerar classificações ordenadas; portanto, não é útil para nós.

### Usando o Scikit-learn 

Usaremos o Scikit-learn para analisar nossos dados. No entanto, há muitas maneiras de usar a regressão logística no Scikit-learn. Veja os [parâmetros a serem passados](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Precisamos escolher uma estratégia multiclasse e um `solver` quando pedirmos ao Scikit-learn para executar a regressão logística. O solver determina qual algoritmo será usado para ajustar o modelo. O parâmetro `multi_class` foi descontinuado no Scikit-learn 1.5 e removido desde então; por isso, usamos `OneVsRestClassifier` para selecionar explicitamente a estratégia um contra o restante.

De acordo com a documentação, no caso multiclasse, o algoritmo de treinamento:

- **Usa o esquema um contra o restante (OvR) quando** é encapsulado em `LogisticRegression` . Isso treina um classificador binário por classe e nos permite usar o solver [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html), que só oferece suporte à classificação binária. `liblinear` Usa a função de perda de entropia cruzada multinomial
- **quando** é usado diretamente com um solver que oferece suporte à classificação multiclasse, como `LogisticRegression` , ou `lbfgs`, `sag`, `saga`. `newton-cg`.

> 🎓 O 'esquema' aqui pode ser 'ovr' (um contra o restante) ou 'multinomial'. Como a regressão logística foi realmente projetada para oferecer suporte à classificação binária, esses esquemas permitem que ela lide melhor com tarefas de classificação multiclasse. [fonte](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 O 'solver' é definido como "o algoritmo a ser usado no problema de otimização". [fonte](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

O Scikit-learn oferece esta tabela para explicar como os solvers lidam com diferentes desafios apresentados por diferentes tipos de estruturas de dados:

![solvers](../../../../translated_images/pt-BR/solvers.5fc648618529e627.webp)

## Exercício - dividir os dados

Podemos nos concentrar na regressão logística para nosso primeiro teste de treinamento, já que você aprendeu sobre ela recentemente em uma lição anterior.
Divida seus dados em grupos de treinamento e teste chamando `train_test_split()`, preservando as proporções das classes com `stratify`. Em seguida, aplique o SMOTE somente aos dados de treinamento:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Nunca reamostre o conjunto de teste: ele deve conter apenas receitas originais com a distribuição natural das classes. Aplicar SMOTE antes da divisão causa vazamento de informações entre os conjuntos de treinamento e teste e pode inflar as pontuações da avaliação.

## Exercício - aplicar regressão logística

Como você está trabalhando no caso multiclasse, precisa escolher qual _esquema_ usar e qual _solver_ definir. Envolva LogisticRegression em OneVsRestClassifier e use o solver **liblinear** para treinar.

1. Crie uma regressão logística um contra o restante com o solver definido como `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Experimente outro solver, como `lbfgs`, que costuma ser definido como padrão

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Você pode ver este modelo em ação testando uma linha de dados (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    O resultado é exibido:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Experimente outro número de linha e confira os resultados

1. Para se aprofundar, você pode verificar a precisão desta previsão:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    O resultado é exibido — culinária coreana é a melhor opção, com uma boa probabilidade:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Veja mais detalhes imprimindo um relatório de classificação, como você fez nas lições de regressão:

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
    | acurácia     |           |        | 0.79     | 735     |
    | média macro    | 0.76      | 0.78   | 0.77     | 735     |
    | média ponderada | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Desafio

Nesta lição, você usou seus dados limpos para criar um modelo de aprendizado de máquina capaz de prever uma culinária nacional com base em uma série de ingredientes. Reserve um tempo para conhecer as muitas opções que o Scikit-learn oferece para classificar dados. Aprofunde-se no conceito de “solver” para entender o que acontece nos bastidores.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Revisão e estudo individual

Aprofunde-se um pouco mais na matemática por trás da regressão logística nesta [lição](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Tarefa 

[Estude os solvers](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->