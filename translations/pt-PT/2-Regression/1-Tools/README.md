# Começar a trabalhar com Python e Scikit-learn para modelos de regressão

![Resumo das regressões numa sketchnote](../../../../translated_images/pt-PT/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote de [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Esta aula está disponível em R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Introdução

Nestas quatro aulas, vai descobrir como criar modelos de regressão. Em breve, falaremos sobre para que servem. Mas, antes de fazer qualquer coisa, certifique-se de que tem as ferramentas certas para começar!

Nesta aula, vai aprender a:

- Configurar o computador para tarefas locais de aprendizagem automática.
- Trabalhar com Jupyter Notebooks.
- Utilizar Scikit-learn, incluindo a instalação.
- Explorar a regressão linear através de um exercício prático.

## Instalações e configurações

[![ML para principiantes - Prepare as ferramentas para criar modelos de aprendizagem automática](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Clique na imagem acima para ver um breve vídeo que explica como configurar o computador para ML.

1. **Instalar Python**. Certifique-se de que [Python](https://www.python.org/downloads/) está instalado no computador. Vai utilizar Python para muitas tarefas de ciência de dados e aprendizagem automática. A maioria dos sistemas informáticos já inclui uma instalação de Python. Para obter instruções de configuração, siga o [tutorial de Python para Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   No entanto, algumas utilizações de Python requerem uma versão do software, enquanto outras requerem uma versão diferente. Por este motivo, é útil trabalhar num [ambiente virtual](https://docs.python.org/3/library/venv.html).

2. **Instalar Visual Studio Code**. Certifique-se de que tem o Visual Studio Code instalado no computador. Siga estas instruções para [instalar o Visual Studio Code](https://code.visualstudio.com/) com a instalação básica. Neste curso, vai utilizar Python no Visual Studio Code, pelo que poderá querer aprender a [utilizar Python no Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Familiarize-se com Python através desta coleção de [módulos de aprendizagem](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Configurar Python com Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Clique na imagem acima para ver um vídeo sobre a utilização de Python no VS Code.

3. **Instalar Scikit-learn**, seguindo [estas instruções](https://scikit-learn.org/stable/install.html). Como tem de garantir que utiliza Python 3, recomenda-se que use um ambiente virtual. Tenha em atenção que, se estiver a instalar esta biblioteca num Mac M1, existem instruções especiais na página indicada acima.

1. **Instalar Jupyter Notebook**. Vai precisar de [instalar o pacote Jupyter](https://pypi.org/project/jupyter/).

## O seu ambiente de desenvolvimento de ML

Vai utilizar **notebooks** para desenvolver o seu código Python e criar modelos de aprendizagem automática. Este tipo de ficheiro é uma ferramenta comum para cientistas de dados e pode ser identificado pelo sufixo ou extensão `.ipynb`.

Os notebooks são um ambiente interativo que permite ao programador escrever código, adicionar notas e documentar o código, o que é bastante útil em projetos experimentais ou orientados para a investigação.

[![ML para principiantes - Configure Jupyter Notebooks para começar a criar modelos de regressão](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Clique na imagem acima para ver um breve vídeo que explica como realizar este exercício.

### Exercício - trabalhar com um notebook

Nesta pasta, encontrará o ficheiro _notebook.ipynb_.

1. Abra _notebook.ipynb_ no Visual Studio Code.

   Será iniciado um servidor Jupyter com Python 3+. Encontrará áreas do notebook que podem ser `run`, blocos de código. Pode executar um bloco de código selecionando o ícone semelhante a um botão de reprodução.

1. Selecione o `md` ícone e adicione um pouco de Markdown, com o seguinte texto **# Bem-vindo ao seu notebook**.

   Em seguida, adicione algum código Python.

1. Escreva **print('hello notebook')** no bloco de código.
1. Selecione a seta para executar o código.

   Deverá ver a instrução impressa:

    ```output
    hello notebook
    ```

![VS Code com um notebook aberto](../../../../translated_images/pt-PT/notebook.4a3ee31f396b8832.webp)

Pode intercalar o código com comentários para documentar o notebook.

✅ Pense por um minuto na diferença entre o ambiente de trabalho de um programador Web e o de um cientista de dados.

## Começar a utilizar Scikit-learn

Agora que Python está configurado no seu ambiente local e já se sente à vontade com Jupyter Notebooks, vamos familiarizar-nos também com Scikit-learn (pronuncia-se `sci` como em `science`). Scikit-learn disponibiliza uma [API abrangente](https://scikit-learn.org/stable/modules/classes.html#api-ref) para ajudar a realizar tarefas de ML.

De acordo com o [site](https://scikit-learn.org/stable/getting_started.html), «Scikit-learn é uma biblioteca de aprendizagem automática de código aberto que suporta a aprendizagem supervisionada e não supervisionada. Também disponibiliza várias ferramentas para ajuste de modelos, pré-processamento de dados, seleção e avaliação de modelos, bem como muitos outros utilitários.»

Neste curso, vai utilizar Scikit-learn e outras ferramentas para criar modelos de aprendizagem automática e realizar aquilo a que chamamos tarefas de «aprendizagem automática tradicional». Evitámos deliberadamente as redes neuronais e a aprendizagem profunda, uma vez que serão abordadas de forma mais adequada no nosso próximo currículo «IA para principiantes».

Scikit-learn facilita a criação de modelos e a avaliação da sua utilização. Está principalmente centrado na utilização de dados numéricos e inclui vários conjuntos de dados prontos a utilizar como ferramentas de aprendizagem. Também inclui modelos pré-criados para os estudantes experimentarem. Vamos explorar o processo de carregamento de dados pré-empacotados e da utilização de um estimador incorporado para criar o seu primeiro modelo de ML com Scikit-learn, utilizando alguns dados básicos.

## Exercício - o seu primeiro notebook Scikit-learn

> Este tutorial foi inspirado no [exemplo de regressão linear](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) no site do Scikit-learn.


[![ML para principiantes - O seu primeiro projeto de regressão linear em Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Clique na imagem acima para ver um breve vídeo que explica como realizar este exercício.

No ficheiro _notebook.ipynb_ associado a esta aula, elimine todas as células clicando no ícone do «caixote do lixo».

Nesta secção, vai trabalhar com um pequeno conjunto de dados sobre diabetes, incluído no Scikit-learn para fins de aprendizagem. Imagine que queria testar um tratamento para doentes diabéticos. Os modelos de aprendizagem automática poderão ajudar a determinar quais os doentes que responderiam melhor ao tratamento, com base em combinações de variáveis. Mesmo um modelo de regressão muito básico, quando visualizado, poderá revelar informações sobre variáveis que o ajudariam a organizar os seus ensaios clínicos teóricos.

✅ Existem muitos tipos de métodos de regressão, e a escolha depende da resposta que procura. Se quiser prever a altura provável de uma pessoa de determinada idade, utilizaria a regressão linear, uma vez que procura um **valor numérico**. Se quiser descobrir se determinado tipo de cozinha deve ser considerado vegan ou não, procura uma **classificação por categoria** e, por isso, utilizaria a regressão logística. Vai aprender mais sobre regressão logística mais adiante. Pense um pouco nas perguntas que pode fazer aos dados e em qual destes métodos seria mais adequado.

Vamos começar esta tarefa.

### Importar bibliotecas

Para esta tarefa, vamos importar algumas bibliotecas:

- **matplotlib**. É uma ferramenta de [criação de gráficos](https://matplotlib.org/) útil, que vamos utilizar para criar um gráfico de linhas.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) é uma biblioteca útil para lidar com dados numéricos em Python.
- **sklearn**. Esta é a biblioteca [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Importe algumas bibliotecas para o ajudar nas tarefas.

1. Adicione as importações escrevendo o seguinte código:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Acima, está a importar `matplotlib`, `numpy` e está a importar `datasets`, `linear_model` e `model_selection` de `sklearn`. `model_selection` é utilizado para dividir os dados em conjuntos de treino e de teste.

### O conjunto de dados de diabetes

O conjunto de dados integrado de [diabetes](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) inclui 442 amostras de dados relacionados com a diabetes, com 10 variáveis de características, algumas das quais incluem:

- age: idade em anos
- bmi: índice de massa corporal
- bp: tensão arterial média
- s1 tc: células T (um tipo de glóbulos brancos)

✅ Este conjunto de dados inclui o conceito de «sexo» como uma variável de característica importante para a investigação sobre diabetes. Muitos conjuntos de dados médicos incluem este tipo de classificação binária. Pense um pouco na forma como classificações deste tipo podem excluir determinadas partes da população dos tratamentos.

Agora, carregue os dados X e y.

> 🎓 Lembre-se: trata-se de aprendizagem supervisionada e precisamos de um alvo com o nome «y».

Numa nova célula de código, carregue o conjunto de dados de diabetes chamando `load_diabetes()`. A entrada `return_X_y=True` indica que `X` será uma matriz de dados e que `y` será o alvo da regressão.

1. Adicione alguns comandos de impressão para mostrar a forma da matriz de dados e o seu primeiro elemento:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    A resposta obtida é um tuplo. O que está a fazer é atribuir os dois primeiros valores do tuplo a `X` e `y` respetivamente. Saiba mais [sobre tuplos](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Pense um pouco na relação entre os dados e o alvo da regressão. A regressão linear prevê relações entre a característica X e a variável-alvo y. Consegue encontrar o [alvo](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) do conjunto de dados de diabetes na documentação? O que demonstra este conjunto de dados, tendo em conta esse alvo?

2. Em seguida, selecione uma parte deste conjunto de dados para representar graficamente, selecionando a 3.ª coluna do conjunto. Pode fazê-lo utilizando o `:` operador para selecionar todas as linhas e, em seguida, selecionando a 3.ª coluna através do índice (2). Também pode remodelar os dados para os transformar numa matriz 2D — conforme necessário para a representação gráfica — utilizando `reshape(n_rows, n_columns)`. Se um dos parâmetros for -1, a dimensão correspondente é calculada automaticamente.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Imprima os dados a qualquer momento para verificar a sua forma.

3. Agora que tem os dados prontos para serem representados graficamente, pode ver se uma máquina consegue ajudar a determinar uma divisão lógica entre os números deste conjunto de dados. Para isso, tem de dividir os dados (X) e o alvo (y) em conjuntos de teste e de treino. Scikit-learn permite fazê-lo facilmente; pode dividir os dados de teste num determinado ponto.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Agora está pronto para treinar o modelo! Carregue o modelo de regressão linear e treine-o com os conjuntos de treino X e y, utilizando `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` é uma função que encontrará em muitas bibliotecas de ML, como TensorFlow

5. Em seguida, crie uma previsão utilizando os dados de teste e a função `predict()`. Esta será utilizada para desenhar a linha entre os grupos de dados

    ```python
    y_pred = model.predict(X_test)
    ```

6. Agora é altura de apresentar os dados num gráfico. Matplotlib é uma ferramenta muito útil para esta tarefa. Crie um gráfico de dispersão com todos os dados de teste X e y e utilize a previsão para desenhar uma linha no local mais adequado, entre os agrupamentos de dados do modelo.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![um gráfico de dispersão que mostra pontos de dados relacionados com a diabetes](../../../../translated_images/pt-PT/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Pense um pouco no que está a acontecer. Uma linha reta atravessa muitos pequenos pontos de dados, mas o que está exatamente a fazer? Consegue perceber como poderia utilizar esta linha para prever onde um novo ponto de dados, ainda não observado, se enquadraria em relação ao eixo y do gráfico? Tente descrever por palavras a utilização prática deste modelo.

Parabéns! Criou o seu primeiro modelo de regressão linear, fez uma previsão com ele e apresentou-a num gráfico!

---
## 🚀Desafio

Represente graficamente uma variável diferente deste conjunto de dados. Sugestão: edite esta linha: `X = X[:,2]`. Tendo em conta o alvo deste conjunto de dados, o que consegue descobrir sobre a progressão da diabetes enquanto doença?
## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Revisão e estudo autónomo

Neste tutorial, trabalhou com regressão linear simples, em vez de regressão linear univariada ou múltipla. Leia um pouco sobre as diferenças entre estes métodos ou veja [este vídeo](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Leia mais sobre o conceito de regressão e pense nos tipos de perguntas a que esta técnica pode responder. Faça este [tutorial](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) para aprofundar a sua compreensão.

## Tarefa

[Um conjunto de dados diferente](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->