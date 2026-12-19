# Previsão de séries temporais com Support Vector Regressor

Na lição anterior, aprendeu a utilizar o modelo ARIMA para fazer previsões de séries temporais. Agora, irá conhecer o modelo Support Vector Regressor, um modelo de regressão utilizado para prever dados contínuos.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Introdução

Nesta lição, irá descobrir uma forma específica de criar modelos com [**SVM**: **S**uporte **V**etor **M**áquina](https://en.wikipedia.org/wiki/Support-vector_machine) para regressão, ou **SVR: Support Vector Regressor**. 

### SVR no contexto das séries temporais [^1]

Antes de compreender a importância do SVR na previsão de séries temporais, eis alguns conceitos importantes que precisa de conhecer:

- **Regressão:** Técnica de aprendizagem supervisionada para prever valores contínuos a partir de um conjunto de entradas. A ideia consiste em ajustar uma curva (ou uma reta) no espaço de características que contenha o maior número possível de pontos de dados. [Clique aqui](https://en.wikipedia.org/wiki/Regression_analysis) para obter mais informações.
- **Máquina de vetores de suporte (SVM):** Um tipo de modelo de aprendizagem automática supervisionada utilizado para classificação, regressão e deteção de valores atípicos. O modelo é um hiperplano no espaço de características que, no caso da classificação, funciona como fronteira e, no caso da regressão, como a reta de melhor ajuste. Em SVM, utiliza-se geralmente uma função kernel para transformar o conjunto de dados num espaço com mais dimensões, de modo a que os dados possam ser facilmente separados. [Clique aqui](https://en.wikipedia.org/wiki/Support-vector_machine) para obter mais informações sobre SVM.
- **Support Vector Regressor (SVR):** Um tipo de SVM utilizado para encontrar a reta de melhor ajuste (que, no caso do SVM, é um hiperplano) que contém o maior número possível de pontos de dados.

### Porquê o SVR? [^1]

Na última lição, aprendeu sobre o ARIMA, um método estatístico linear muito eficaz para prever dados de séries temporais. No entanto, em muitos casos, os dados de séries temporais apresentam *não linearidade*, que não pode ser representada por modelos lineares. Nesses casos, a capacidade do SVM para considerar a não linearidade dos dados em tarefas de regressão torna o SVR eficaz na previsão de séries temporais.

## Exercício - criar um modelo SVR

Os primeiros passos da preparação dos dados são iguais aos da lição anterior sobre [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Abra a [_/pasta de trabalho_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) desta lição e procure o ficheiro [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Execute o notebook e importe as bibliotecas necessárias:  [^2]

   ```python
   import sys
   sys.path.append('../../')
   ```

   ```python
   import os
   import warnings
   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd
   import datetime as dt
   import math
   
   from sklearn.svm import SVR
   from sklearn.preprocessing import MinMaxScaler
   from common.utils import load_data, mape
   ```

2. Carregue os dados do `/data/energy.csv` ficheiro para um dataframe do Pandas e observe-os:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Represente graficamente todos os dados de energia disponíveis entre janeiro de 2012 e dezembro de 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![dados completos](../../../../translated_images/pt-PT/full-data.a82ec9957e580e97.webp)

   Agora, vamos criar o nosso modelo SVR.

### Criar conjuntos de treino e de teste

Divida as leituras horárias por ordem temporal antes de criar as janelas de entrada. Treine com as leituras mais antigas e teste com as mais recentes. Baralhar as leituras antes da divisão poderia permitir ao modelo aprender com datas que ainda estariam no futuro no momento em que a previsão fosse feita. [^2]

1. Utilize o período de 1 de novembro a 29 de dezembro de 2014 para o treino. Reserve as últimas 48 horas, 30 e 31 de dezembro, para o teste: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Visualize as diferenças: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![dados de treino e de teste](../../../../translated_images/pt-PT/train-test.ead0cecbfc341921.webp)



### Preparar os dados para o treino

Agora, tem de preparar os dados para o treino através da filtragem e do escalonamento. Filtre o conjunto de dados para incluir apenas os períodos e as colunas necessários e faça o escalonamento para garantir que os dados são projetados no intervalo 0,1.

1. Filtre o conjunto de dados original para incluir apenas os períodos indicados para cada conjunto e apenas a coluna necessária, 'load', além da data: [^2]

   ```python
   train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
   test = energy.copy()[energy.index >= test_start_dt][['load']]
   
   print('Training data shape: ', train.shape)
   print('Test data shape: ', test.shape)
   ```

   ```output
   Training data shape:  (1416, 1)
   Test data shape:  (48, 1)
   ```
   
2. Escale os dados de treino para ficarem no intervalo (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Agora, escale os dados de teste: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Criar dados com passos temporais [^1]

Para o SVR, transforma os dados de entrada para terem o formato `[batch, timesteps]`. Assim, reorganiza os dados existentes `train_data` e `test_data` de modo a acrescentar uma nova dimensão que representa os passos temporais. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Neste exemplo, utilizamos `timesteps = 5`. Assim, as entradas do modelo são os dados dos primeiros 4 passos temporais e a saída são os dados do 5.º passo temporal.

```python
timesteps=5
```

Converter os dados de treino num tensor 2D utilizando uma compreensão de listas aninhada:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Converter os dados de teste num tensor 2D:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Selecionar as entradas e as saídas dos dados de treino e de teste:

```python
x_train, y_train = train_data_timesteps[:,:timesteps-1],train_data_timesteps[:,[timesteps-1]]
x_test, y_test = test_data_timesteps[:,:timesteps-1],test_data_timesteps[:,[timesteps-1]]

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)
```

```output
(1412, 4) (1412, 1)
(44, 4) (44, 1)
```

### Implementar o SVR [^1]

Agora, chegou o momento de implementar o SVR. Para saber mais sobre esta implementação, consulte [esta documentação](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Na nossa implementação, seguimos estes passos:

  1. Definir o modelo chamando `SVR()` e indicando os hiperparâmetros do modelo: kernel, gamma, c e epsilon
  2. Preparar o modelo para os dados de treino chamando a `fit()` função
  3. Fazer previsões chamando a `predict()` função

Agora, criamos um modelo SVR. Aqui, utilizamos o [kernel RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), e definimos os hiperparâmetros gamma, C e epsilon, respetivamente, como 0.5, 10 e 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Ajustar o modelo aos dados de treino [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Fazer previsões com o modelo [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` contém valores ajustados: previsões para as mesmas janelas com que o modelo aprendeu. `y_test_pred` contém 44 previsões distintas para uma hora à frente. Cada uma utiliza as quatro cargas **observadas** anteriores, pelo que não se trata de uma única previsão para 44 horas.

### Avaliar o modelo [^1]

Para a avaliação, primeiro vamos voltar a escalar os dados para a escala original. Em seguida, para verificar o desempenho, vamos representar graficamente as séries temporais originais e previstas e também apresentar o resultado MAPE.

Volte a escalar os valores previstos e originais:

```python
# Scaling the predictions
y_train_pred = scaler.inverse_transform(y_train_pred)
y_test_pred = scaler.inverse_transform(y_test_pred)

print(len(y_train_pred), len(y_test_pred))
```

```python
# Scaling the original values
y_train = scaler.inverse_transform(y_train)
y_test = scaler.inverse_transform(y_test)

print(len(y_train), len(y_test))
```

#### Verificar o desempenho do modelo nos dados de treino e de teste [^1]

Extraímos os carimbos de data/hora do conjunto de dados para os apresentar no eixo x do gráfico. Tenha em atenção que utilizamos os primeiros ```timesteps-1``` valores como entrada para a primeira saída, pelo que os carimbos de data/hora das saídas começam depois desses valores.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Represente graficamente as previsões para os dados de treino:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![previsão dos dados de treino](../../../../translated_images/pt-PT/train-data-predict.3c4ef4e78553104f.webp)

Apresente o MAPE dos dados de treino

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Represente graficamente as previsões para os dados de teste

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![previsão dos dados de teste](../../../../translated_images/pt-PT/test-data-predict.8afc47ee7e52874f.webp)

Apresente o MAPE dos dados de teste

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Será que bastaria prever a carga mais recente? Para cada janela de teste, utilize a quarta carga para prever a quinta. Compare o MAPE desta referência com o MAPE do SVR para as mesmas 44 horas de teste, utilizando as unidades de carga originais.

### Verificar o desempenho do modelo no conjunto de dados completo [^1]

```python
# Extracting load values as numpy array
data = energy.copy().values

# Scaling
data = scaler.transform(data)

# Transforming to 2D tensor as per model input requirement
data_timesteps=np.array([[j for j in data[i:i+timesteps]] for i in range(0,len(data)-timesteps+1)])[:,:,0]
print("Tensor shape: ", data_timesteps.shape)

# Selecting inputs and outputs from data
X, Y = data_timesteps[:,:timesteps-1],data_timesteps[:,[timesteps-1]]
print("X shape: ", X.shape,"\nY shape: ", Y.shape)
```

```output
Tensor shape:  (26300, 5)
X shape:  (26300, 4) 
Y shape:  (26300, 1)
```

```python
# Make model predictions
Y_pred = model.predict(X).reshape(-1,1)

# Inverse scale and reshape
Y_pred = scaler.inverse_transform(Y_pred)
Y = scaler.inverse_transform(Y)
```

```python
plt.figure(figsize=(30,8))
plt.plot(Y, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(Y_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![previsão dos dados completos](../../../../translated_images/pt-PT/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



O gráfico de toda a série ajuda a identificar períodos em que o modelo não deteta alterações na carga. O respetivo MAPE inclui os dados de treino, por isso utilize a pontuação de teste separada para avaliar a qualidade das previsões das horas posteriores.

---

## 🚀Desafio

- Para experimentar definições diferentes, reserve a parte final do período de treino para validação. Ajuste o modelo com a parte inicial e utilize as horas de validação para escolher gamma, C e epsilon. Depois de escolher as definições, mantenha o período de teste para uma avaliação final. [Saiba mais sobre estes hiperparâmetros](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Experimente utilizar diferentes funções kernel no modelo e analise o respetivo desempenho no conjunto de dados. Pode consultar um documento útil [aqui](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Experimente utilizar diferentes valores para `timesteps` o número de passos temporais anteriores que o modelo utiliza para fazer previsões.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Revisão e estudo autónomo

Esta lição apresentou a aplicação do SVR à previsão de séries temporais. Para saber mais sobre o SVR, consulte [esta publicação](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Esta [documentação do scikit-learn](https://scikit-learn.org/stable/modules/svm.html) apresenta uma explicação mais abrangente sobre SVM em geral, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) e também outros detalhes de implementação, como as diferentes [funções kernel](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) que podem ser utilizadas e os respetivos parâmetros.

## Trabalho

[Um novo modelo SVR](assignment.md)



## Créditos


[^1]: O texto, o código e os resultados desta secção foram disponibilizados por [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: O texto, o código e os resultados desta secção foram retirados de [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->