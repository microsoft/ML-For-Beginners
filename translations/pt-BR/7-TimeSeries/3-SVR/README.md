# Previsão de séries temporais com Support Vector Regressor

Na lição anterior, você aprendeu a usar o modelo ARIMA para fazer previsões de séries temporais. Agora, você conhecerá o modelo Support Vector Regressor, usado para prever dados contínuos.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Introdução

Nesta lição, você descobrirá uma maneira específica de criar modelos com [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) para regressão, ou **SVR: Support Vector Regressor**. 

### SVR no contexto de séries temporais [^1]

Antes de entender a importância do SVR na previsão de séries temporais, veja alguns conceitos importantes que você precisa conhecer:

- **Regressão:** Técnica de aprendizado supervisionado para prever valores contínuos a partir de um conjunto de entradas. A ideia é ajustar uma curva (ou linha) no espaço de características que abranja o maior número possível de pontos de dados. [Clique aqui](https://en.wikipedia.org/wiki/Regression_analysis) para saber mais.
- **Support Vector Machine (SVM):** Um tipo de modelo de aprendizado de máquina supervisionado usado para classificação, regressão e detecção de valores discrepantes. O modelo é um hiperplano no espaço de características que, no caso da classificação, atua como limite e, no caso da regressão, como a linha de melhor ajuste. Em SVM, geralmente se usa uma função de kernel para transformar o conjunto de dados em um espaço com mais dimensões, de modo que os dados possam ser separados com facilidade. [Clique aqui](https://en.wikipedia.org/wiki/Support-vector_machine) para saber mais sobre SVMs.
- **Support Vector Regressor (SVR):** Um tipo de SVM que encontra a linha de melhor ajuste (que, no caso do SVM, é um hiperplano) que abrange o maior número possível de pontos de dados.

### Por que usar SVR? [^1]

Na última lição, você aprendeu sobre o ARIMA, um método estatístico linear muito eficaz para prever dados de séries temporais. No entanto, em muitos casos, os dados de séries temporais apresentam *não linearidade*, que não pode ser modelada por modelos lineares. Nesses casos, a capacidade do SVM de considerar a não linearidade dos dados em tarefas de regressão torna o SVR eficaz na previsão de séries temporais.

## Exercício: criar um modelo SVR

As primeiras etapas da preparação dos dados são iguais às da lição anterior sobre [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Abra a [_/pasta de trabalho_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) desta lição e encontre o arquivo [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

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

2. Carregue os dados do `/data/energy.csv` arquivo em um DataFrame do Pandas e dê uma olhada:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Plote todos os dados de energia disponíveis de janeiro de 2012 a dezembro de 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![dados completos](../../../../translated_images/pt-BR/full-data.a82ec9957e580e97.webp)

   Agora, vamos criar nosso modelo SVR.

### Criar conjuntos de treinamento e teste

Divida as leituras horárias por período antes de criar as janelas de entrada. Treine com as leituras mais antigas e teste com as mais recentes. Embaralhar as leituras antes da divisão pode fazer o modelo aprender com datas que ainda estariam no futuro no momento em que a previsão fosse feita. [^2]

1. Use o período de 1º de novembro a 29 de dezembro de 2014 para o treinamento. Reserve as 48 horas finais, de 30 a 31 de dezembro, para o teste: [^2]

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

   ![dados de treinamento e teste](../../../../translated_images/pt-BR/train-test.ead0cecbfc341921.webp)



### Preparar os dados para o treinamento

Agora, você precisa preparar os dados para o treinamento filtrando e escalonando os valores. Filtre o conjunto de dados para incluir apenas os períodos e as colunas necessários e faça o escalonamento para garantir que os dados sejam projetados no intervalo de 0 a 1.

1. Filtre o conjunto de dados original para incluir apenas os períodos mencionados para cada conjunto e somente a coluna necessária, 'load', além da data: [^2]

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
   
2. Escale os dados de treinamento para que fiquem no intervalo (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Agora, escale os dados de teste: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Criar dados com etapas temporais [^1]

Para o SVR, você transforma os dados de entrada para que tenham o formato `[batch, timesteps]`. Assim, você remodela os dados existentes `train_data` e `test_data` de modo que haja uma nova dimensão referente às etapas temporais. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Neste exemplo, usamos `timesteps = 5`. Portanto, as entradas do modelo são os dados das 4 primeiras etapas temporais, e a saída será o dado da 5ª etapa temporal.

```python
timesteps=5
```

Convertendo os dados de treinamento em um tensor 2D usando compreensão de listas aninhadas:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Convertendo os dados de teste em um tensor 2D:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Selecionando entradas e saídas dos dados de treinamento e teste:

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

Agora é hora de implementar o SVR. Para saber mais sobre essa implementação, consulte [esta documentação](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Para nossa implementação, seguimos estas etapas:

  1. Defina o modelo chamando `SVR()` e fornecendo os hiperparâmetros do modelo: kernel, gamma, C e epsilon
  2. Prepare o modelo para os dados de treinamento chamando a `fit()` função
  3. Faça previsões chamando a `predict()` função

Agora, criamos um modelo SVR. Aqui, usamos o [kernel RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)e definimos os hiperparâmetros gamma, C e epsilon como 0,5, 10 e 0,05, respectivamente.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Ajustar o modelo aos dados de treinamento [^1]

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

`y_train_pred` contém valores ajustados: previsões para as mesmas janelas usadas pelo modelo durante o aprendizado. `y_test_pred` contém 44 previsões separadas, cada uma feita com uma hora de antecedência. Cada uma usa as quatro **observadas** cargas anteriores; portanto, não se trata de uma única previsão para 44 horas.

### Avaliar seu modelo [^1]

Para a avaliação, primeiro vamos reverter o escalonamento dos dados para voltar à escala original. Em seguida, para verificar o desempenho, vamos plotar as séries temporais originais e previstas e também exibir o resultado do MAPE.

Reverta o escalonamento das saídas previstas e originais:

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

#### Verificar o desempenho do modelo nos dados de treinamento e teste [^1]

Extraímos os carimbos de data e hora do conjunto de dados para exibi-los no eixo x do gráfico. Observe que usamos os primeiros ```timesteps-1``` valores como entrada para a primeira saída; por isso, os carimbos de data e hora da saída começam depois desse ponto.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Plote as previsões para os dados de treinamento:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![previsão dos dados de treinamento](../../../../translated_images/pt-BR/train-data-predict.3c4ef4e78553104f.webp)

Exiba o MAPE dos dados de treinamento

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Plote as previsões para os dados de teste

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![previsão dos dados de teste](../../../../translated_images/pt-BR/test-data-predict.8afc47ee7e52874f.webp)

Exiba o MAPE dos dados de teste

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Prever simplesmente a carga mais recente teria um resultado igualmente bom? Para cada janela de teste, use a quarta carga para prever a quinta. Compare o MAPE dessa linha de base com o MAPE do SVR nas mesmas 44 horas de teste, usando as unidades originais de carga.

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

![previsão dos dados completos](../../../../translated_images/pt-BR/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



O gráfico da série completa ajuda a identificar períodos em que o modelo não acompanha as mudanças na carga. O MAPE inclui os dados de treinamento; por isso, use a pontuação separada do teste para avaliar a qualidade das previsões para as horas posteriores.

---

## 🚀Desafio

- Para testar configurações diferentes, reserve a parte final do período de treinamento para validação. Ajuste o modelo com a parte inicial e use as horas de validação para escolher gamma, C e epsilon. Depois de escolher as configurações, mantenha o período de teste reservado para uma avaliação final. [Saiba mais sobre esses hiperparâmetros](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Experimente usar diferentes funções de kernel para o modelo e analise o desempenho delas no conjunto de dados. Você pode encontrar um documento útil [aqui](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Experimente usar valores diferentes para `timesteps` fazer o modelo olhar para trás ao realizar previsões.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Revisão e estudo individual

Esta lição apresentou a aplicação do SVR à previsão de séries temporais. Para saber mais sobre SVR, consulte [esta publicação](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Esta [documentação do scikit-learn](https://scikit-learn.org/stable/modules/svm.html) oferece uma explicação mais abrangente sobre SVMs em geral, [SVRs](https://scikit-learn.org/stable/modules/svm.html#regression) e também outros detalhes de implementação, como as diferentes [funções de kernel](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) que podem ser usadas e seus parâmetros.

## Tarefa

[Um novo modelo SVR](assignment.md)



## Créditos


[^1]: O texto, o código e os resultados desta seção foram fornecidos por [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: O texto, o código e os resultados desta seção foram retirados de [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->