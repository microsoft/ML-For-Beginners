# Classificadores de culinárias 2

Nesta segunda aula sobre classificação, você explorará mais maneiras de classificar dados numéricos. Você também aprenderá sobre as implicações de escolher um classificador em vez de outro.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Pré-requisito

Partimos do pressuposto de que você concluiu as aulas anteriores e tem um conjunto de dados limpo na sua `data` pasta chamada _limpo_cuisines.csv_ na raiz desta pasta com 4 aulas.

### Preparação

Carregamos seu arquivo _notebook.ipynb_ com o conjunto de dados limpo e o dividimos em dataframes X e y, prontos para o processo de criação do modelo.

## Um mapa de classificação

Anteriormente, você aprendeu sobre as várias opções disponíveis para classificar dados usando a folha de consulta da Microsoft. O Scikit-learn oferece uma folha de consulta semelhante, mas mais detalhada, que pode ajudar a restringir ainda mais as opções de estimadores (outro termo para classificadores):

![Mapa de ML do Scikit-learn](../../../../translated_images/pt-BR/map.e963a6a51349425a.webp)
> Dica: [acesse este mapa online](https://scikit-learn.org/stable/tutorial/machine_learning_map/) e clique no caminho para ler a documentação.

### O plano

Este mapa é muito útil quando você entende bem seus dados, pois pode 'percorrer' seus caminhos até chegar a uma decisão:

- Temos >50 amostras
- Queremos prever uma categoria
- Temos dados rotulados
- Temos menos de 100 mil amostras
- ✨ Podemos escolher um Linear SVC
- Se isso não funcionar, como temos dados numéricos
    - Podemos tentar um ✨ KNeighbors Classifier 
      - Se isso não funcionar, tente ✨ SVC e ✨ Ensemble Classifiers

Este é um caminho muito útil a seguir.

## Exercício - dividir os dados

Seguindo esse caminho, devemos começar importando algumas bibliotecas para usar.

1. Importe as bibliotecas necessárias:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Divida seus dados de treino e teste:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Mantenha o conjunto de teste sem reamostragem para que ele contenha apenas as receitas originais, com sua distribuição natural de classes. O SMOTE deve ser executado após a divisão, apenas nos dados de treino, para evitar vazamento de informações na avaliação. Os resultados abaixo são exemplos; as pontuações podem variar de acordo com as versões das bibliotecas e a aleatoriedade do classificador.

## Classificador Linear SVC

Agrupamento por vetores de suporte (SVC) é um membro da família de técnicas de ML de máquinas de vetores de suporte (saiba mais sobre elas abaixo). Nesse método, você pode escolher um 'kernel' para decidir como agrupar os rótulos. O parâmetro 'C' refere-se à 'regularização', que controla a influência dos parâmetros. O kernel pode ser um de [vários](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); aqui, definimos como 'linear' para garantir que aproveitaremos o Linear SVC. A probabilidade é 'false' por padrão; aqui, definimos como 'true' para obter estimativas de probabilidade. Definimos o estado aleatório como '0' para embaralhar os dados e obter probabilidades.

### Exercício - aplicar um Linear SVC

Comece criando uma matriz de classificadores. Você adicionará elementos a essa matriz progressivamente enquanto fazemos os testes. 

1. Comece com um Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Treine seu modelo usando o Linear SVC e imprima um relatório:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    O resultado é muito bom:

    ```output
    Accuracy (test) for Linear SVC: 74.0%
                  precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

## Classificador K-Neighbors

K-Neighbors faz parte da família de métodos de ML de "vizinhos", que pode ser usada tanto para aprendizado supervisionado quanto não supervisionado. Nesse método, um número predefinido de pontos é criado, e os dados são agrupados em torno desses pontos para que seja possível prever rótulos generalizados para os dados.

### Exercício - aplicar o classificador K-Neighbors

O classificador anterior foi bom e funcionou bem com os dados, mas talvez possamos obter uma precisão ainda maior. Experimente um classificador K-Neighbors.

1. Adicione uma linha à matriz de classificadores (adicione uma vírgula após o item Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    O resultado é um pouco pior:

    ```output
    Accuracy (test) for KNN classifier: 66.0%
                  precision    recall  f1-score   support
    
         chinese       0.57      0.69      0.63       133
          indian       0.86      0.82      0.84       179
        japanese       0.41      0.73      0.53        96
          korean       0.86      0.53      0.66       240
            thai       0.56      0.56      0.56        87
    
        accuracy                           0.66       735
       macro avg       0.65      0.67      0.64       735
    weighted avg       0.72      0.66      0.67       735
    ```

    ✅ Saiba mais sobre [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Classificador de vetores de suporte

Os classificadores de vetores de suporte fazem parte da família de [máquinas de vetores de suporte](https://wikipedia.org/wiki/Support-vector_machine) de métodos de ML usados para tarefas de classificação e regressão. As SVMs "mapeiam exemplos de treinamento para pontos no espaço" para maximizar a distância entre duas categorias. Os dados subsequentes são mapeados nesse espaço para que sua categoria possa ser prevista.

### Exercício - aplicar um classificador de vetores de suporte

Vamos tentar obter uma precisão um pouco maior com um classificador de vetores de suporte.

1. Adicione uma vírgula após o item K-Neighbors e, em seguida, adicione esta linha:

    ```python
    'SVC': SVC(),
    ```

    O resultado é muito bom!

    ```output
    Accuracy (test) for SVC: 77.4%
                  precision    recall  f1-score   support
    
         chinese       0.68      0.71      0.69       133
          indian       0.91      0.93      0.92       179
        japanese       0.61      0.70      0.65        96
          korean       0.85      0.75      0.80       240
            thai       0.67      0.69      0.68        87
    
        accuracy                           0.77       735
       macro avg       0.74      0.76      0.75       735
    weighted avg       0.78      0.77      0.78       735
    ```

    ✅ Saiba mais sobre [vetores de suporte](https://scikit-learn.org/stable/modules/svm.html#svm)

## Classificadores Ensemble

Vamos seguir o caminho até o fim, embora o teste anterior tenha sido muito bom. Vamos experimentar alguns 'classificadores ensemble', especificamente Random Forest e AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Os resultados nos permitem comparar Random Forest e AdaBoost com as mesmas receitas originais de teste:

```output
Accuracy (test) for RFST: 77.3%
              precision    recall  f1-score   support

     chinese       0.69      0.65      0.67       133
      indian       0.91      0.93      0.92       179
    japanese       0.61      0.68      0.64        96
      korean       0.81      0.79      0.80       240
        thai       0.70      0.70      0.70        87

    accuracy                           0.77       735
   macro avg       0.74      0.75      0.75       735
weighted avg       0.77      0.77      0.77       735

Accuracy (test) for ADA: 70.7%
              precision    recall  f1-score   support

     chinese       0.61      0.42      0.50       133
      indian       0.92      0.88      0.90       179
    japanese       0.52      0.60      0.56        96
      korean       0.73      0.79      0.76       240
        thai       0.59      0.68      0.63        87

    accuracy                           0.71       735
   macro avg       0.67      0.67      0.67       735
weighted avg       0.71      0.71      0.70       735
```

✅ Saiba mais sobre [classificadores ensemble](https://scikit-learn.org/stable/modules/ensemble.html)

Este método de aprendizado de máquina "combina as previsões de vários estimadores base" para melhorar a qualidade do modelo. Em nosso exemplo, usamos Random Trees e AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), um método de média, cria uma 'floresta' de 'árvores de decisão' com aleatoriedade para evitar o sobreajuste. O parâmetro n_estimators n_estimators é definido como o número de árvores.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) ajusta um classificador a um conjunto de dados e, em seguida, ajusta cópias desse classificador ao mesmo conjunto de dados. Ele se concentra nos pesos dos itens classificados incorretamente e ajusta o treinamento do próximo classificador para corrigi-los.

---

## 🚀 Desafio

Cada uma dessas técnicas tem muitos parâmetros que você pode ajustar. Pesquise os parâmetros padrão de cada uma e pense no que ajustar esses parâmetros significaria para a qualidade do modelo.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Revisão e estudo individual

Há muitos jargões nestas aulas, então reserve um minuto para revisar [esta lista](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) de terminologia útil!

## Tarefa 

[Exploração de parâmetros](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->