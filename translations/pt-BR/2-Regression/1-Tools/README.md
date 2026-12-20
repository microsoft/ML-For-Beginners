# Comece a usar Python e Scikit-learn para modelos de regressão

![Resumo de regressões em um sketchnote](../../../../translated_images/pt-BR/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote por [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Esta lição está disponível em R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Introdução

Nestas quatro lições, você descobrirá como criar modelos de regressão. Em breve, vamos discutir para que eles servem. Mas, antes de começar, verifique se você tem as ferramentas certas para dar início ao processo!

Nesta lição, você aprenderá a:

- Configurar seu computador para tarefas locais de aprendizado de máquina.
- Trabalhar com Jupyter Notebooks.
- Usar Scikit-learn, inclusive instalá-lo.
- Explorar a regressão linear com um exercício prático.

## Instalações e configurações

[![ML para iniciantes - Prepare suas ferramentas para criar modelos de aprendizado de máquina](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Clique na imagem acima para assistir a um vídeo curto sobre como configurar seu computador para ML.

1. **Instalar Python**. Verifique se o [Python](https://www.python.org/downloads/) está instalado no seu computador. Você usará Python em muitas tarefas de ciência de dados e aprendizado de máquina. A maioria dos sistemas já inclui uma instalação do Python. Para ver instruções de configuração, siga o [tutorial de Python para Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Alguns usos de Python, no entanto, exigem uma versão do software, enquanto outros exigem uma versão diferente. Por esse motivo, é útil trabalhar em um [ambiente virtual](https://docs.python.org/3/library/venv.html).

2. **Instalar Visual Studio Code**. Verifique se o Visual Studio Code está instalado no seu computador. Siga estas instruções para [instalar o Visual Studio Code](https://code.visualstudio.com/) na instalação básica. Neste curso, você usará Python no Visual Studio Code, então talvez queira aprender a [usar Python no Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Familiarize-se com Python explorando esta coleção de [módulos de aprendizagem](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Configuração do Python com Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Clique na imagem acima para assistir a um vídeo sobre como usar Python no VS Code.

3. **Instalar Scikit-learn**, seguindo [estas instruções](https://scikit-learn.org/stable/install.html). Como você precisa garantir que está usando Python 3, recomendamos usar um ambiente virtual. Observação: se estiver instalando esta biblioteca em um Mac M1, há instruções especiais na página indicada acima.

1. **Instalar Jupyter Notebook**. Você precisará [instalar o pacote Jupyter](https://pypi.org/project/jupyter/).

## Seu ambiente de desenvolvimento de ML

Você vai usar **notebooks** para desenvolver seu código Python e criar modelos de aprendizado de máquina. Esse tipo de arquivo é uma ferramenta comum para cientistas de dados e pode ser identificado pelo sufixo ou pela extensão `.ipynb`.

Os notebooks são um ambiente interativo que permite ao desenvolvedor programar, adicionar anotações e escrever documentação sobre o código, o que é bastante útil em projetos experimentais ou voltados à pesquisa.

[![ML para iniciantes - Configure Jupyter Notebooks para começar a criar modelos de regressão](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Clique na imagem acima para assistir a um vídeo curto sobre como realizar este exercício.

### Exercício - trabalhe com um notebook

Nesta pasta, você encontrará o arquivo _notebook.ipynb_.

1. Abra _notebook.ipynb_ no Visual Studio Code.

   Um servidor Jupyter será iniciado com Python 3 ou superior. Você encontrará áreas do notebook que podem ser `run`, trechos de código. Você pode executar um bloco de código selecionando o ícone que se parece com um botão de reprodução.

1. Selecione o `md` ícone e adicione um pouco de Markdown com o texto a seguir **# Boas-vindas ao seu notebook**.

   Em seguida, adicione um pouco de código Python.

1. Digite **print('hello notebook')** no bloco de código.
1. Selecione a seta para executar o código.

   Você deverá ver a instrução impressa:

    ```output
    hello notebook
    ```

![VS Code com um notebook aberto](../../../../translated_images/pt-BR/notebook.4a3ee31f396b8832.webp)

Você pode intercalar o código com comentários para documentar o notebook.

✅ Pense por um minuto em como o ambiente de trabalho de um desenvolvedor Web é diferente do ambiente de um cientista de dados.

## Começando a usar Scikit-learn

Agora que Python está configurado no seu ambiente local e você já se familiarizou com Jupyter Notebooks, vamos nos familiarizar também com Scikit-learn (pronuncia-se `sci` como em `science`). Scikit-learn oferece uma [API abrangente](https://scikit-learn.org/stable/modules/classes.html#api-ref) para ajudar você a realizar tarefas de ML.

De acordo com o [site](https://scikit-learn.org/stable/getting_started.html), “Scikit-learn é uma biblioteca de aprendizado de máquina de código aberto que oferece suporte ao aprendizado supervisionado e não supervisionado. Ela também disponibiliza várias ferramentas para ajuste de modelos, pré-processamento de dados, seleção e avaliação de modelos, além de muitos outros utilitários.”

Neste curso, você usará Scikit-learn e outras ferramentas para criar modelos de aprendizado de máquina e realizar o que chamamos de tarefas de “aprendizado de máquina tradicional”. Evitamos deliberadamente redes neurais e aprendizado profundo, pois esses temas são abordados melhor no currículo “IA para iniciantes”, que será lançado em breve.

Scikit-learn facilita a criação de modelos e sua avaliação para uso. Seu foco principal é o uso de dados numéricos, e a biblioteca contém vários conjuntos de dados prontos para serem usados como ferramentas de aprendizagem. Ela também inclui modelos pré-criados para os alunos experimentarem. Vamos explorar o processo de carregar dados pré-empacotados e usar um estimador integrado para criar seu primeiro modelo de ML com Scikit-learn, usando alguns dados básicos.

## Exercício - seu primeiro notebook com Scikit-learn

> Este tutorial foi inspirado no [exemplo de regressão linear](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) no site do Scikit-learn.


[![ML para iniciantes - Seu primeiro projeto de regressão linear em Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Clique na imagem acima para assistir a um vídeo curto sobre como realizar este exercício.

No arquivo _notebook.ipynb_ associado a esta lição, apague todas as células clicando no ícone da “lixeira”.

Nesta seção, você trabalhará com um pequeno conjunto de dados sobre diabetes, integrado ao Scikit-learn para fins de aprendizagem. Imagine que você queira testar um tratamento para pacientes com diabetes. Modelos de aprendizado de máquina podem ajudar a determinar quais pacientes responderiam melhor ao tratamento, com base em combinações de variáveis. Mesmo um modelo de regressão bastante básico, quando visualizado, pode revelar informações sobre variáveis que ajudariam você a organizar seus ensaios clínicos teóricos.

✅ Existem muitos tipos de métodos de regressão, e a escolha depende da resposta que você está buscando. Se quiser prever a altura provável de uma pessoa com determinada idade, você usaria a regressão linear, pois está buscando um **valor numérico**. Se quiser descobrir se um tipo de culinária deve ser considerado vegano ou não, você estará buscando uma **classificação por categoria** e, portanto, usaria a regressão logística. Você aprenderá mais sobre regressão logística posteriormente. Pense um pouco em algumas perguntas que você pode fazer aos dados e em qual desses métodos seria mais adequado.

Vamos começar esta tarefa.

### Importar bibliotecas

Para esta tarefa, vamos importar algumas bibliotecas:

- **matplotlib**. É uma ferramenta útil para [criação de gráficos](https://matplotlib.org/) e vamos usá-la para criar um gráfico de linhas.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) é uma biblioteca útil para manipular dados numéricos em Python.
- **sklearn**. Esta é a biblioteca [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Importe algumas bibliotecas para ajudar nas suas tarefas.

1. Adicione as importações digitando o código a seguir:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Acima, você está importando `matplotlib`, `numpy` e também está importando `datasets`, `linear_model` e `model_selection` de `sklearn`. `model_selection` é usada para dividir os dados em conjuntos de treinamento e teste.

### O conjunto de dados sobre diabetes

O conjunto integrado de dados sobre [diabetes](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) contém 442 amostras de dados sobre diabetes, com 10 variáveis de características, algumas das quais incluem:

- age: idade em anos
- bmi: índice de massa corporal
- bp: pressão arterial média
- s1 tc: células T (um tipo de glóbulo branco)

✅ Este conjunto de dados inclui o conceito de “sexo” como uma variável de característica importante para pesquisas sobre diabetes. Muitos conjuntos de dados médicos incluem esse tipo de classificação binária. Pense um pouco em como categorizações como essa podem excluir certas partes da população dos tratamentos.

Agora, carregue os dados X e y.

> 🎓 Lembre-se: este é um aprendizado supervisionado, e precisamos de um alvo chamado “y”.

Em uma nova célula de código, carregue o conjunto de dados sobre diabetes chamando `load_diabetes()`. A entrada `return_X_y=True` indica que `X` será uma matriz de dados, e `y` será o alvo da regressão.

1. Adicione alguns comandos de impressão para mostrar o formato da matriz de dados e seu primeiro elemento:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    O resultado que você recebe é uma tupla. O que você está fazendo é atribuir os dois primeiros valores da tupla a `X` e `y` respectivamente. Saiba mais [sobre tuplas](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Pense um pouco sobre a relação entre os dados e o alvo da regressão. A regressão linear prevê relações entre a característica X e a variável-alvo y. Você consegue encontrar o [alvo](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) do conjunto de dados sobre diabetes na documentação? O que esse conjunto de dados demonstra, considerando esse alvo?

2. Em seguida, selecione uma parte deste conjunto de dados para plotar, escolhendo a terceira coluna. Você pode fazer isso usando o `:` operador para selecionar todas as linhas e, em seguida, selecionando a terceira coluna usando o índice (2). Você também pode remodelar os dados como uma matriz 2D — conforme necessário para a plotagem — usando `reshape(n_rows, n_columns)`. Se um dos parâmetros for -1, a dimensão correspondente será calculada automaticamente.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ A qualquer momento, imprima os dados para verificar seu formato.

3. Agora que os dados estão prontos para serem plotados, você pode verificar se uma máquina consegue ajudar a determinar uma divisão lógica entre os números deste conjunto de dados. Para isso, é necessário dividir tanto os dados (X) quanto o alvo (y) em conjuntos de teste e treinamento. O Scikit-learn oferece uma maneira simples de fazer isso; você pode dividir seus dados de teste em um ponto determinado.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Agora você está pronto para treinar seu modelo! Carregue o modelo de regressão linear e treine-o com seus conjuntos de treinamento X e y usando `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` é uma função que você encontrará em muitas bibliotecas de ML, como TensorFlow

5. Em seguida, crie uma previsão usando os dados de teste e a função `predict()`. Isso será usado para desenhar a linha entre os grupos de dados

    ```python
    y_pred = model.predict(X_test)
    ```

6. Agora é hora de exibir os dados em um gráfico. Matplotlib é uma ferramenta muito útil para esta tarefa. Crie um gráfico de dispersão com todos os dados de teste X e y e use a previsão para desenhar uma linha no local mais adequado, entre os agrupamentos de dados do modelo.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![um gráfico de dispersão mostrando pontos de dados sobre diabetes](../../../../translated_images/pt-BR/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Pense um pouco no que está acontecendo aqui. Uma linha reta passa por muitos pequenos pontos de dados, mas o que ela está fazendo exatamente? Você consegue perceber como essa linha pode ser usada para prever onde um novo ponto de dados, ainda não observado, deveria se encaixar em relação ao eixo y do gráfico? Tente descrever com suas próprias palavras a utilidade prática deste modelo.

Parabéns! Você criou seu primeiro modelo de regressão linear, fez uma previsão com ele e a exibiu em um gráfico!

---
## 🚀Desafio

Plote uma variável diferente deste conjunto de dados. Dica: edite esta linha: `X = X[:,2]`. Considerando o alvo deste conjunto de dados, o que você consegue descobrir sobre a progressão do diabetes como doença?
## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Revisão e estudo individual

Neste tutorial, você trabalhou com regressão linear simples, em vez de regressão linear univariada ou múltipla. Leia um pouco sobre as diferenças entre esses métodos ou confira [este vídeo](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Leia mais sobre o conceito de regressão e pense em que tipos de perguntas podem ser respondidas por essa técnica. Faça este [tutorial](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) para aprofundar seu entendimento.

## Tarefa

[Um conjunto de dados diferente](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->