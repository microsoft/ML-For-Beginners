# Agrupamento por K-Means

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Nesta lição, você aprenderá a criar agrupamentos usando o Scikit-learn e o conjunto de dados de música nigeriana que importou anteriormente. Abordaremos os fundamentos do K-Means para agrupamento. Lembre-se de que, como você aprendeu na lição anterior, há muitas maneiras de trabalhar com agrupamentos, e o método usado depende dos seus dados. Vamos experimentar o K-Means, pois é a técnica de agrupamento mais comum. Vamos começar!

Termos que você aprenderá:

- Pontuação de silhueta
- Método do cotovelo
- Inércia
- Variância

## Introdução

[Agrupamento por K-Means](https://wikipedia.org/wiki/K-means_clustering) é um método derivado do campo do processamento de sinais. Ele é usado para dividir e particionar grupos de dados em 'k' agrupamentos usando uma série de observações. Cada observação ajuda a agrupar um determinado ponto de dados ao 'mean' mais próximo, ou seja, ao ponto central de um agrupamento.

Os agrupamentos podem ser visualizados como [diagramas de Voronoi](https://wikipedia.org/wiki/Voronoi_diagram), que incluem um ponto (ou 'semente') e sua região correspondente. 

![diagrama de Voronoi](../../../../translated_images/pt-BR/voronoi.1dc1613fb0439b95.webp)

> infográfico de [Jen Looper](https://twitter.com/jenlooper)

O processo de agrupamento por K-Means [é executado em três etapas](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. O algoritmo seleciona k pontos centrais por amostragem do conjunto de dados. Depois disso, ele repete o seguinte processo:
    1. Ele atribui cada amostra ao centróide mais próximo.
    2. Ele cria novos centróides calculando a média de todas as amostras atribuídas aos centróides anteriores.
    3. Em seguida, calcula a diferença entre os centróides novos e antigos e repete o processo até que os centróides se estabilizem.

Uma desvantagem do uso do K-Means é que você precisa definir 'k', ou seja, o número de centróides. Felizmente, o 'método do cotovelo' ajuda a estimar um bom valor inicial para 'k'. Você vai experimentá-lo daqui a pouco.

## Pré-requisito

Nesta lição, você trabalhará no arquivo [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) que inclui a importação dos dados e a limpeza preliminar que você fez na lição anterior.

## Exercício - preparação

Comece dando outra olhada nos dados das músicas.

1. Crie um boxplot, chamando `boxplot()` para cada coluna:

    ```python
    plt.figure(figsize=(20,20), dpi=200)
    
    plt.subplot(4,3,1)
    sns.boxplot(x = 'popularity', data = df)
    
    plt.subplot(4,3,2)
    sns.boxplot(x = 'acousticness', data = df)
    
    plt.subplot(4,3,3)
    sns.boxplot(x = 'energy', data = df)
    
    plt.subplot(4,3,4)
    sns.boxplot(x = 'instrumentalness', data = df)
    
    plt.subplot(4,3,5)
    sns.boxplot(x = 'liveness', data = df)
    
    plt.subplot(4,3,6)
    sns.boxplot(x = 'loudness', data = df)
    
    plt.subplot(4,3,7)
    sns.boxplot(x = 'speechiness', data = df)
    
    plt.subplot(4,3,8)
    sns.boxplot(x = 'tempo', data = df)
    
    plt.subplot(4,3,9)
    sns.boxplot(x = 'time_signature', data = df)
    
    plt.subplot(4,3,10)
    sns.boxplot(x = 'danceability', data = df)
    
    plt.subplot(4,3,11)
    sns.boxplot(x = 'length', data = df)
    
    plt.subplot(4,3,12)
    sns.boxplot(x = 'release_date', data = df)
    ```

    Estes dados têm um pouco de ruído: ao observar cada coluna em um boxplot, você verá valores discrepantes.

    ![outliers](../../../../translated_images/pt-BR/boxplots.8228c29dabd0f292.webp)

Você poderia percorrer o conjunto de dados e remover esses valores discrepantes, mas isso deixaria os dados bem reduzidos.

1. Por enquanto, escolha quais colunas você usará no exercício de agrupamento. Escolha as que têm intervalos semelhantes e codifique a `artist_top_genre` coluna como dados numéricos:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Agora você precisa escolher quantos agrupamentos deseja. Sabemos que há 3 gêneros musicais que separamos do conjunto de dados, então vamos experimentar 3:

    ```python
    from sklearn.cluster import KMeans
    
    nclusters = 3 
    seed = 0
    
    km = KMeans(n_clusters=nclusters, random_state=seed)
    km.fit(X)
    
    # Predict the cluster for each data point
    
    y_cluster_kmeans = km.predict(X)
    y_cluster_kmeans
    ```

Você verá um array impresso com os agrupamentos previstos (0, 1 ou 2) para cada linha do dataframe.

1. Use esse array para calcular uma 'pontuação de silhueta':

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Pontuação de silhueta

Procure uma pontuação de silhueta mais próxima de 1. Essa pontuação varia de -1 a 1. Se for igual a 1, o agrupamento é denso e está bem separado dos outros agrupamentos. Um valor próximo de 0 representa agrupamentos sobrepostos, com amostras muito próximas do limite de decisão dos agrupamentos vizinhos. [(Fonte)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Nossa pontuação é **.53**, .53**, portanto está bem no meio. Isso indica que nossos dados não são particularmente adequados a esse tipo de agrupamento, mas vamos continuar.

### Exercício - criar um modelo

1. Importe `KMeans` e inicie o processo de agrupamento.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Há algumas partes aqui que merecem uma explicação.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Método do cotovelo

Anteriormente, você concluiu que, como escolheu 3 gêneros musicais, deveria escolher 3 agrupamentos. Mas será que é esse mesmo o caso?

1. Use o 'método do cotovelo' para ter certeza.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Use a variável `wcss` que você criou na etapa anterior para gerar um gráfico que mostre onde fica a 'dobra' do cotovelo, indicando o número ideal de agrupamentos. Talvez ele **seja** 3!

    ![elbow method](../../../../translated_images/pt-BR/elbow.72676169eed744ff.webp)

## Exercício - exibir os agrupamentos

1. Repita o processo, desta vez definindo três agrupamentos, e exiba-os em um gráfico de dispersão:

    ```python
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters = 3)
    kmeans.fit(X)
    labels = kmeans.predict(X)
    plt.scatter(df['popularity'],df['danceability'],c = labels)
    plt.xlabel('popularity')
    plt.ylabel('danceability')
    plt.show()
    ```

1. Verifique a precisão do modelo:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    A precisão deste modelo não é muito boa, e o formato dos agrupamentos dá uma pista do motivo. 

    ![clusters](../../../../translated_images/pt-BR/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/pt-BR/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Variância

Variância é definida como "a média das diferenças quadráticas em relação à média" [(Fonte)](https://www.mathsisfun.com/data/standard-deviation.html). No contexto deste problema de agrupamento, ela se refere ao fato de que os números do nosso conjunto de dados tendem a se afastar um pouco demais da média. 

✅ Este é um ótimo momento para pensar em todas as maneiras de corrigir esse problema. Ajustar um pouco mais os dados? Usar colunas diferentes? Usar outro algoritmo? Dica: experimente [dimensionar seus dados](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) para normalizá-los e testar outras colunas.

> Experimente esta '[calculadora de variância](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' para entender um pouco melhor o conceito.

---

## 🚀Desafio

Dedique algum tempo a este notebook, ajustando os parâmetros. Você consegue melhorar a precisão do modelo limpando ainda mais os dados (removendo valores discrepantes, por exemplo)? Você pode usar pesos para dar mais importância a determinadas amostras de dados. O que mais você pode fazer para criar agrupamentos melhores?

Dica: experimente dimensionar seus dados. Há código comentado no notebook que adiciona o escalonamento padrão para aproximar as colunas dos dados umas das outras em termos de intervalo. Você verá que, embora a pontuação de silhueta diminua, a 'curva' do gráfico do cotovelo fica mais suave. Isso acontece porque deixar os dados sem escalonamento permite que dados com menor variância tenham mais peso. Leia um pouco mais sobre esse problema [aqui](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Revisão e estudo individual

Confira um simulador de K-Means [como este](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Você pode usar essa ferramenta para visualizar pontos de dados de amostra e determinar seus centróides. É possível editar a aleatoriedade dos dados, o número de agrupamentos e o número de centróides. Isso ajuda você a ter uma ideia de como os dados podem ser agrupados?

Confira também [este material sobre K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) da Universidade Stanford.

## Tarefa

[Experimente diferentes métodos de agrupamento](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->