# Crie um aplicativo web de recomendação de culinária

Nesta lição, você criará um modelo de classificação usando algumas das técnicas que aprendeu em lições anteriores e o delicioso conjunto de dados de culinária usado ao longo desta série. Além disso, você criará um pequeno aplicativo web para usar um modelo salvo, aproveitando o runtime web do Onnx.

Um dos usos práticos mais úteis do aprendizado de máquina é criar sistemas de recomendação, e hoje você pode dar o primeiro passo nessa direção!

[![Apresentando este aplicativo web](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Clique na imagem acima para assistir a um vídeo: Jen Looper cria um aplicativo web usando dados de culinária classificados

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Nesta lição, você aprenderá:

- Como criar um modelo e salvá-lo como um modelo Onnx
- Como usar o Netron para inspecionar o modelo
- Como usar seu modelo em um aplicativo web para fazer inferências

## Crie seu modelo

Criar sistemas de ML aplicado é uma parte importante do aproveitamento dessas tecnologias nos sistemas da sua empresa. Você pode usar modelos em seus aplicativos web (e, assim, usá-los offline, se necessário) com o Onnx.

Em uma [lição anterior](../../3-Web-App/1-Web-App/README.md), você criou um modelo de regressão sobre avistamentos de OVNIs, o serializou com "pickle" e o usou em um aplicativo Flask. Embora seja útil conhecer essa arquitetura, ela é um aplicativo Python full-stack, e seus requisitos podem incluir o uso de um aplicativo JavaScript. 

Nesta lição, você pode criar um sistema básico baseado em JavaScript para fazer inferências. Primeiro, porém, é necessário treinar um modelo e convertê-lo para uso com Onnx.

## Exercício - treine um modelo de classificação

Primeiro, treine um modelo de classificação usando o conjunto de dados de culinária limpo que usamos. 

1. Comece importando bibliotecas úteis:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Você precisa de '[skl2onnx](https://onnx.ai/sklearn-onnx/)' para ajudar a converter seu modelo do Scikit-learn para o formato Onnx.

1. Em seguida, trabalhe com seus dados da mesma forma que fez nas lições anteriores, lendo um arquivo CSV com `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Remova as duas primeiras colunas desnecessárias e salve os dados restantes como 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Salve os rótulos como 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Inicie a rotina de treinamento

Usaremos a biblioteca 'SVC', que tem boa precisão.

1. Importe as bibliotecas apropriadas do Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Separe os conjuntos de treinamento e teste, preservando as proporções das classes, e então balanceie apenas o conjunto de treinamento:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Aplicar SMOTE antes da divisão pode causar vazamento de informações e inflar as pontuações de avaliação. Mantenha o conjunto de teste inalterado: ele deve conter apenas receitas originais com sua distribuição natural de classes.

1. Crie um modelo de classificação SVC como você fez na lição anterior:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Agora, teste seu modelo, chamando `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Imprima um relatório de classificação para verificar a qualidade do modelo:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Veja aqui um exemplo de relatório com as receitas originais do conjunto de teste (os resultados podem variar conforme as versões das bibliotecas):

    ```output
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

### Converta seu modelo para Onnx

Certifique-se de fazer a conversão com o número correto de tensores. Este conjunto de dados tem 380 ingredientes listados, então você precisa indicar esse número em `FloatTensorType`:

1. Converta usando um número de tensores igual a 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Crie o onx e salve-o como um arquivo **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Observe que você pode passar [opções](https://onnx.ai/sklearn-onnx/parameterized.html) no seu script de conversão. Neste caso, passamos 'nocl' como True e 'zipmap' como False. Como este é um modelo de classificação, você pode optar por remover o ZipMap, que produz uma lista de dicionários (não é necessário). `nocl` refere-se à inclusão de informações sobre as classes no modelo. Reduza o tamanho do seu modelo definindo `nocl` como 'True'. 

Agora, ao executar o notebook inteiro, você criará um modelo Onnx e o salvará nesta pasta.

## Visualize seu modelo

Os modelos Onnx não são muito visíveis no Visual Studio Code, mas há um ótimo software gratuito que muitos pesquisadores usam para visualizar o modelo e garantir que ele tenha sido criado corretamente. Baixe o [Netron](https://github.com/lutzroeder/Netron) e abra seu arquivo model.onnx. Você poderá visualizar seu modelo simples, com suas 380 entradas e o classificador:

![Visualização do Netron](../../../../translated_images/pt-BR/netron.a05f39410211915e.webp)

O Netron é uma ferramenta útil para visualizar seus modelos.

Agora você está pronto para usar este modelo prático em um aplicativo web. Vamos criar um aplicativo que será útil quando você abrir a geladeira e tentar descobrir qual combinação dos ingredientes que sobraram pode usar para preparar um determinado tipo de culinária, conforme identificado pelo seu modelo.

## Crie um aplicativo web de recomendação

Você pode usar seu modelo diretamente em um aplicativo web. Essa arquitetura também permite executá-lo localmente e até mesmo offline, se necessário. Comece criando um `index.html` arquivo na mesma pasta em que você salvou seu `model.onnx` arquivo.

1. Neste arquivo, _index.html_, adicione a seguinte marcação:

    ```html
    <!DOCTYPE html>
    <html>
        <header>
            <title>Cuisine Matcher</title>
        </header>
        <body>
            ...
        </body>
    </html>
    ```

1. Agora, dentro das `body` tags, adicione uma pequena marcação para exibir uma lista de caixas de seleção que representem alguns ingredientes:

    ```html
    <h1>Check your refrigerator. What can you create?</h1>
            <div id="wrapper">
                <div class="boxCont">
                    <input type="checkbox" value="4" class="checkbox">
                    <label>apple</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="247" class="checkbox">
                    <label>pear</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="77" class="checkbox">
                    <label>cherry</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="126" class="checkbox">
                    <label>fenugreek</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="302" class="checkbox">
                    <label>sake</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="327" class="checkbox">
                    <label>soy sauce</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="112" class="checkbox">
                    <label>cumin</label>
                </div>
            </div>
            <div style="padding-top:10px">
                <button onClick="startInference()">What kind of cuisine can you make?</button>
            </div> 
    ```

    Observe que cada caixa de seleção recebe um valor. Isso corresponde ao índice em que o ingrediente aparece no conjunto de dados. Por exemplo, nessa lista em ordem alfabética, Apple ocupa a quinta coluna, então seu valor é '4', pois começamos a contar em 0. Você pode consultar a [planilha de ingredientes](../../../../4-Classification/data/ingredient_indexes.csv) para descobrir o índice de um determinado ingrediente.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Primeiro, importe o [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > O Onnx Runtime permite executar seus modelos Onnx em uma ampla variedade de plataformas de hardware, com otimizações e uma API para usá-los.

1. Depois que o Runtime estiver configurado, você poderá chamá-lo:

    ```html
    <script>
        const ingredients = Array(380).fill(0);
        
        const checks = [...document.querySelectorAll('.checkbox')];
        
        checks.forEach(check => {
            check.addEventListener('change', function() {
                // toggle the state of the ingredient
                // based on the checkbox's value (1 or 0)
                ingredients[check.value] = check.checked ? 1 : 0;
            });
        });

        function testCheckboxes() {
            // validate if at least one checkbox is checked
            return checks.some(check => check.checked);
        }

        async function startInference() {

            let atLeastOneChecked = testCheckboxes()

            if (!atLeastOneChecked) {
                alert('Please select at least one ingredient.');
                return;
            }
            try {
                // create a new session and load the model.
                
                const session = await ort.InferenceSession.create('./model.onnx');

                const input = new ort.Tensor(new Float32Array(ingredients), [1, 380]);
                const feeds = { float_input: input };

                // feed inputs and run
                const results = await session.run(feeds);

                // read from results
                alert('You can enjoy ' + results.label.data[0] + ' cuisine today!')

            } catch (e) {
                console.log(`failed to inference ONNX model`);
                console.error(e);
            }
        }
               
    </script>
    ```

Neste código, várias coisas estão acontecendo:

1. Você criou uma matriz com 380 valores possíveis (1 ou 0) a serem definidos e enviados ao modelo para inferência, dependendo de a caixa de seleção de um ingrediente estar marcada ou não.
2. Você criou uma matriz de caixas de seleção e uma maneira de determinar se elas foram marcadas em uma `init` função chamada quando o aplicativo é iniciado. Quando uma caixa de seleção é marcada, a `ingredients` matriz é alterada para refletir o ingrediente escolhido.
3. Você criou uma `testCheckboxes` função que verifica se alguma caixa de seleção foi marcada.
4. Você usa a `startInference` função quando o botão é pressionado e, se alguma caixa de seleção estiver marcada, inicia a inferência.
5. A rotina de inferência inclui:
   1. Configurar o carregamento assíncrono do modelo
   2. Criar uma estrutura Tensor para enviar ao modelo
   3. Criar 'feeds' que reflitam a `float_input` entrada que você criou ao treinar seu modelo (você pode usar o Netron para verificar esse nome)
   4. Enviar esses 'feeds' ao modelo e aguardar uma resposta

## Teste seu aplicativo

Abra uma sessão de terminal no Visual Studio Code, na pasta em que está seu arquivo index.html. Certifique-se de que o [http-server](https://www.npmjs.com/package/http-server) esteja instalado globalmente e digite `http-server` no prompt. Uma página localhost deverá ser aberta para que você possa visualizar seu aplicativo web. Confira qual tipo de culinária é recomendado com base em vários ingredientes:

![aplicativo web de ingredientes](../../../../translated_images/pt-BR/web-app.4c76450cabe20036.webp)

Parabéns, você criou um aplicativo web de "recomendação" com alguns campos. Reserve um tempo para expandir este sistema!
## 🚀Desafio

Seu aplicativo web é bem básico, então continue expandindo-o usando ingredientes e seus índices do conjunto de [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) dados. Quais combinações de sabores funcionam para criar um determinado prato nacional?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Revisão e estudo individual

Nesta lição, abordamos apenas brevemente a utilidade de criar um sistema de recomendação de ingredientes para pratos, mas essa área de aplicações de ML é muito rica em exemplos. Leia mais sobre como esses sistemas são criados:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Tarefa 

[Crie um novo sistema de recomendação](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->