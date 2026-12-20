# Técnicas de aprendizado de máquina

O processo de criação, uso e manutenção de modelos de aprendizado de máquina e dos dados que eles utilizam é muito diferente de muitos outros fluxos de trabalho de desenvolvimento. Nesta lição, vamos desmistificar esse processo e apresentar as principais técnicas que você precisa conhecer. Você vai:

- Entender, em linhas gerais, os processos que fundamentam o aprendizado de máquina.
- Explorar conceitos básicos como “modelos”, “previsões” e “dados de treinamento”.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Aprendizado de máquina para iniciantes: técnicas de aprendizado de máquina](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Clique na imagem acima para assistir a um vídeo curto sobre esta lição.

## Introdução

Em linhas gerais, a prática de criar processos de aprendizado de máquina (ML) é composta por várias etapas:

1. **Definir a pergunta**. A maioria dos processos de ML começa com uma pergunta que não pode ser respondida por um programa condicional simples ou por um mecanismo baseado em regras. Essas perguntas geralmente envolvem previsões com base em um conjunto de dados.
2. **Coletar e preparar os dados**. Para conseguir responder à sua pergunta, você precisa de dados. A qualidade e, às vezes, a quantidade dos seus dados determinarão o quanto você conseguirá responder à pergunta inicial. Visualizar os dados é um aspecto importante desta fase. Ela também inclui dividir os dados em grupos de treinamento e de teste para criar um modelo.
3. **Escolher um método de treinamento**. Dependendo da sua pergunta e da natureza dos seus dados, você precisa escolher como treinar um modelo para que ele represente melhor seus dados e faça previsões precisas com base neles. Essa é a parte do processo de ML que exige conhecimentos específicos e, muitas vezes, bastante experimentação.
4. **Treinar o modelo**. Com seus dados de treinamento, você usará vários algoritmos para treinar um modelo a reconhecer padrões nos dados. O modelo pode aproveitar pesos internos, que podem ser ajustados para dar mais importância a determinadas partes dos dados do que a outras e, assim, criar um modelo melhor.
5. **Avaliar o modelo**. Você usa dados que ainda não foram vistos (seus dados de teste) do conjunto coletado para verificar o desempenho do modelo.
6. **Ajuste de parâmetros**. Com base no desempenho do modelo, você pode refazer o processo usando parâmetros ou variáveis diferentes, que controlam o comportamento dos algoritmos utilizados para treinar o modelo.
7. **Fazer previsões**. Use novas entradas para testar a precisão do seu modelo.

## Que pergunta fazer

Os computadores são especialmente bons em descobrir padrões ocultos nos dados. Essa capacidade é muito útil para pesquisadores que têm perguntas sobre determinado domínio, mas não conseguem respondê-las facilmente criando um mecanismo de regras condicionais. Por exemplo, diante de uma tarefa atuarial, um cientista de dados poderia criar regras manualmente sobre a mortalidade de fumantes em comparação com a de não fumantes.

No entanto, quando muitas outras variáveis entram na equação, um modelo de ML pode ser mais eficiente para prever taxas de mortalidade futuras com base no histórico de saúde. Um exemplo mais animador seria fazer previsões meteorológicas para o mês de abril em determinado local, com base em dados que incluem latitude, longitude, mudanças climáticas, proximidade do oceano, padrões da corrente de jato e muito mais.

✅ Este [conjunto de slides](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) sobre modelos meteorológicos oferece uma perspectiva histórica do uso de ML na análise do clima.  

## Tarefas prévias à criação do modelo

Antes de começar a criar seu modelo, há várias tarefas que você precisa concluir. Para testar sua pergunta e formular uma hipótese com base nas previsões de um modelo, você precisa identificar e configurar vários elementos.

### Dados

Para conseguir responder à sua pergunta com algum grau de certeza, você precisa de uma boa quantidade de dados do tipo certo. Neste momento, você precisa fazer duas coisas:

- **Coletar dados**. Tendo em mente a lição anterior sobre equidade na análise de dados, colete seus dados com cuidado. Esteja ciente das fontes desses dados, de possíveis vieses inerentes e documente sua origem.
- **Preparar os dados**. O processo de preparação dos dados envolve várias etapas. Talvez seja necessário reunir os dados e normalizá-los se vierem de fontes diferentes. Você pode melhorar a qualidade e a quantidade dos dados usando vários métodos, como converter strings em números (como fazemos em [Agrupamento](../../5-Clustering/1-Visualize/README.md)). Você também pode gerar novos dados com base nos originais, (como fazemos em [Classificação](../../4-Classification/1-Introduction/README.md)). Você pode limpar e editar os dados (como faremos antes da lição de [Aplicativo Web](../../3-Web-App/README.md) a). Por fim, talvez também seja necessário randomizá-los e embaralhá-los, dependendo das suas técnicas de treinamento.

✅ Depois de coletar e processar seus dados, pare um momento para verificar se o formato deles permite responder à pergunta pretendida. Talvez os dados não sejam adequados para a tarefa proposta, como descobrimos em nossas lições de [Agrupamento](../../5-Clustering/1-Visualize/README.md) .!

### Recursos e alvo

Um [recurso](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) é uma propriedade mensurável dos seus dados. Em muitos conjuntos de dados, ele aparece como o cabeçalho de uma coluna, por exemplo, “data”, “tamanho” ou “cor”. Sua variável de recurso, geralmente representada como `X` no código, representa a variável de entrada que será usada para treinar um modelo.

Um alvo é aquilo que você está tentando prever. O alvo, geralmente representado como `y` no código, representa a resposta à pergunta que você está tentando fazer aos seus dados: em dezembro, quais **abóboras de cor** serão as mais baratas? Em São Francisco, quais bairros terão os melhores imóveis pelo **preço**? Às vezes, o alvo também é chamado de atributo de rótulo.

### Selecionar sua variável de recurso

🎓 **Seleção e extração de recursos** Como saber qual variável escolher ao criar um modelo? Provavelmente, você passará por um processo de seleção ou extração de recursos para escolher as variáveis certas e obter um modelo com o melhor desempenho. No entanto, não são a mesma coisa: “A extração de recursos cria novos recursos a partir de funções dos recursos originais, enquanto a seleção de recursos retorna um subconjunto dos recursos.” ([fonte](https://wikipedia.org/wiki/Feature_selection))

### Visualizar seus dados

Um aspecto importante do conjunto de ferramentas de um cientista de dados é a capacidade de visualizar dados usando várias bibliotecas excelentes, como Seaborn ou MatPlotLib. Representar seus dados visualmente pode ajudar a descobrir correlações ocultas que você pode aproveitar. Suas visualizações também podem ajudar a identificar vieses ou dados desequilibrados (como descobrimos em [Classificação](../../4-Classification/2-Classifiers-1/README.md)).

### Dividir seu conjunto de dados

Antes do treinamento, você precisa dividir seu conjunto de dados em duas ou mais partes de tamanhos diferentes que ainda representem bem os dados.

- **Treinamento**. Esta parte do conjunto de dados é usada para ajustar e treinar o modelo. Ela constitui a maior parte do conjunto de dados original.
- **Teste**. Um conjunto de teste é um grupo independente de dados, muitas vezes coletado a partir dos dados originais, que você usa para confirmar o desempenho do modelo criado.
- **Validação**. Um conjunto de validação é um grupo menor e independente de exemplos, usado para ajustar os hiperparâmetros ou a arquitetura do modelo e melhorá-lo. Dependendo do tamanho dos seus dados e da pergunta que você está fazendo, talvez não seja necessário criar esse terceiro conjunto (como observamos em [Previsão de séries temporais](../../7-TimeSeries/1-Introduction/README.md)).

## Criar um modelo

Usando seus dados de treinamento, seu objetivo é criar um modelo, ou uma representação estatística dos seus dados, com vários algoritmos para **treiná-lo** . Treinar um modelo o expõe aos dados e permite que ele faça suposições sobre padrões percebidos que descobre, valida e aceita ou rejeita.

### Escolher um método de treinamento

Dependendo da sua pergunta e da natureza dos seus dados, você escolherá um método para treiná-lo. Ao explorar [a documentação do Scikit-learn](https://scikit-learn.org/stable/user_guide.html) — que usamos neste curso —, você poderá conhecer muitas maneiras de treinar um modelo. Dependendo da sua experiência, talvez seja necessário experimentar vários métodos diferentes para criar o melhor modelo. É provável que você passe por um processo em que cientistas de dados avaliam o desempenho de um modelo fornecendo dados que ele ainda não viu, verificando a precisão, os vieses e outros problemas que reduzem a qualidade, e escolhendo o método de treinamento mais adequado para a tarefa em questão.

### Treinar um modelo

Com seus dados de treinamento em mãos, você está pronto para ajustá-los e criar um modelo. Você perceberá que muitas bibliotecas de ML incluem o código “model.fit”. É nesse momento que você fornece sua variável de recurso como uma matriz de valores (geralmente “X”) e uma variável-alvo (geralmente “y”).

### Avaliar o modelo

Quando o processo de treinamento estiver concluído (pode ser necessário executar muitas iterações, ou “épocas”, para treinar um modelo grande), você poderá avaliar a qualidade do modelo usando dados de teste para medir seu desempenho. Esses dados são um subconjunto dos dados originais que o modelo ainda não analisou. Você pode exibir uma tabela com métricas sobre a qualidade do seu modelo.

🎓 **Ajuste do modelo**

No contexto do aprendizado de máquina, o ajuste do modelo se refere à precisão da função subjacente do modelo ao tentar analisar dados com os quais não está familiarizado.

🎓 **Subajuste** e **sobreajuste** são problemas comuns que reduzem a qualidade do modelo, quando ele se ajusta aos dados de forma insuficiente ou excessiva. Isso faz com que o modelo produza previsões alinhadas demais ou de menos aos dados de treinamento. Um modelo com sobreajuste prevê muito bem os dados de treinamento porque aprendeu em excesso os detalhes e o ruído desses dados. Um modelo com subajuste não é preciso, pois não consegue analisar corretamente nem os dados de treinamento nem os dados que ainda não “viu”.

![modelo com sobreajuste](../../../../translated_images/pt-BR/overfitting.1c132d92bfd93cb6.webp)
> Infográfico de [Jen Looper](https://twitter.com/jenlooper)

## Ajuste de parâmetros

Depois que o treinamento inicial for concluído, observe a qualidade do modelo e considere melhorá-lo ajustando seus “hiperparâmetros”. Saiba mais sobre esse processo [na documentação](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Previsão

Este é o momento em que você pode usar dados completamente novos para testar a precisão do modelo. Em um contexto de ML “aplicado”, no qual você cria recursos para a Web que usam o modelo em produção, esse processo pode envolver a coleta de dados fornecidos pelo usuário (um clique em um botão, por exemplo) para definir uma variável e enviá-la ao modelo para inferência ou avaliação.

Nestas lições, você vai descobrir como usar essas etapas para preparar, criar, testar, avaliar e fazer previsões — todas as atividades de um cientista de dados e muito mais — à medida que avança na jornada para se tornar um engenheiro de ML “full stack”.

---

## 🚀Desafio

Desenhe um fluxograma que represente as etapas do trabalho de um profissional de ML. Em que ponto do processo você se encontra agora? Em que etapa você prevê que terá dificuldade? O que parece fácil para você?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Revisão e estudo individual

Pesquise na internet entrevistas com cientistas de dados que falem sobre seu trabalho cotidiano. Aqui está [uma](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Tarefa

[Entreviste um cientista de dados](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->