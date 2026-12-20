# Criar uma aplicação Web de recomendação de culinária

Nesta lição, irá criar um modelo de classificação utilizando algumas das técnicas que aprendeu em lições anteriores e o delicioso conjunto de dados de culinária utilizado ao longo desta série. Além disso, irá criar uma pequena aplicação Web que utiliza um modelo guardado, aproveitando o runtime Web do Onnx.

Uma das utilizações práticas mais úteis da aprendizagem automática é a criação de sistemas de recomendação, e hoje pode dar o primeiro passo nesse sentido!

[![Apresentação desta aplicação Web](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Clique na imagem acima para ver um vídeo: Jen Looper cria uma aplicação Web utilizando dados de culinária classificados

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Nesta lição, irá aprender:

- Como criar um modelo e guardá-lo no formato Onnx
- Como utilizar o Netron para inspecionar o modelo
- Como utilizar o seu modelo numa aplicação Web para inferência

## Criar o seu modelo

A criação de sistemas de aprendizagem automática aplicada é uma parte importante da utilização destas tecnologias nos sistemas da sua empresa. Pode utilizar modelos nas suas aplicações Web (e, assim, utilizá-los num contexto offline, se necessário) recorrendo ao Onnx.

Numa [lição anterior](../../3-Web-App/1-Web-App/README.md), criou um modelo de regressão sobre avistamentos de OVNIs, serializou-o e utilizou-o numa aplicação Flask. Embora seja útil conhecer esta arquitetura, trata-se de uma aplicação Python full-stack, e os seus requisitos podem incluir a utilização de uma aplicação JavaScript. 

Nesta lição, pode criar um sistema básico baseado em JavaScript para inferência. Primeiro, porém, tem de treinar um modelo e convertê-lo para utilização com Onnx.

## Exercício - treinar um modelo de classificação

Primeiro, treine um modelo de classificação utilizando o conjunto de dados de culinária limpo que utilizámos. 

1. Comece por importar bibliotecas úteis:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Precisa de '[skl2onnx](https://onnx.ai/sklearn-onnx/)' para ajudar a converter o seu modelo Scikit-learn para o formato Onnx.

1. Depois, trabalhe com os seus dados da mesma forma que nas lições anteriores, lendo um ficheiro CSV utilizando `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Remova as duas primeiras colunas desnecessárias e guarde os dados restantes como 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Guarde os rótulos como 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Iniciar o processo de treino

Vamos utilizar a biblioteca 'SVC', que tem uma boa precisão.

1. Importe as bibliotecas adequadas do Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Separe os conjuntos de treino e de teste, preservando as proporções das classes, e depois equilibre apenas o conjunto de treino:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Aplicar SMOTE antes da divisão pode causar fuga de informação e inflacionar as pontuações de avaliação. Mantenha o conjunto de teste inalterado: deve conter apenas receitas originais com a sua distribuição natural de classes.

1. Crie um modelo de classificação SVC como fez na lição anterior:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Agora, teste o seu modelo, chamando `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Apresente um relatório de classificação para verificar a qualidade do modelo:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Segue-se um exemplo de relatório sobre as receitas originais de teste (os resultados podem variar consoante as versões das bibliotecas):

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

### Converter o seu modelo para Onnx

Certifique-se de que faz a conversão com o número de tensores correto. Este conjunto de dados tem 380 ingredientes listados, por isso tem de indicar esse número em `FloatTensorType`:

1. Converta utilizando um número de tensores igual a 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Crie o onx e guarde-o num ficheiro **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Tenha em atenção que pode passar [opções](https://onnx.ai/sklearn-onnx/parameterized.html) no seu script de conversão. Neste caso, passámos 'nocl' para True e 'zipmap' para False. Uma vez que se trata de um modelo de classificação, pode optar por remover o ZipMap, que produz uma lista de dicionários (não é necessário). `nocl` refere-se à inclusão de informações sobre as classes no modelo. Reduza o tamanho do modelo definindo `nocl` como 'True'. 

A execução do bloco de notas completo irá agora criar um modelo Onnx e guardá-lo nesta pasta.

## Ver o seu modelo

Os modelos Onnx não são muito visíveis no Visual Studio Code, mas existe um excelente software gratuito que muitos investigadores utilizam para visualizar o modelo e garantir que foi criado corretamente. Transfira [Netron](https://github.com/lutzroeder/Netron) e abra o seu ficheiro model.onnx. Pode ver uma visualização do seu modelo simples, com as respetivas 380 entradas e o classificador:

![Visualização do Netron](../../../../translated_images/pt-PT/netron.a05f39410211915e.webp)

O Netron é uma ferramenta útil para visualizar os seus modelos.

Agora está pronto para utilizar este modelo interessante numa aplicação Web. Vamos criar uma aplicação útil para quando olhar para o frigorífico e tentar perceber que combinação dos ingredientes que sobraram pode utilizar para cozinhar um determinado tipo de culinária, segundo o seu modelo.

## Criar uma aplicação Web de recomendação

Pode utilizar o seu modelo diretamente numa aplicação Web. Esta arquitetura também permite executá-lo localmente e até offline, se necessário. Comece por criar um `index.html` ficheiro na mesma pasta onde guardou o `model.onnx` ficheiro.

1. Neste ficheiro _index.html_, adicione a seguinte marcação:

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

1. Agora, no interior das etiquetas `body` adicione alguma marcação para apresentar uma lista de caixas de verificação que corresponda a alguns ingredientes:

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

    Repare que cada caixa de verificação tem um valor. Este corresponde ao índice em que o ingrediente se encontra no conjunto de dados. Por exemplo, nesta lista alfabética, a maçã ocupa a quinta coluna, pelo que o seu valor é '4', uma vez que começamos a contar a partir de 0. Pode consultar a [folha de cálculo dos ingredientes](../../../../4-Classification/data/ingredient_indexes.csv) para descobrir o índice de um determinado ingrediente.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Primeiro, importe o [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > O Onnx Runtime permite executar os seus modelos Onnx numa vasta gama de plataformas de hardware, incluindo otimizações e uma API para utilização.

1. Assim que o Runtime estiver instalado, pode chamá-lo:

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

Neste código, acontecem várias coisas:

1. Criou uma matriz com 380 valores possíveis (1 ou 0) a definir e enviar para o modelo para inferência, consoante a caixa de verificação de um ingrediente esteja ou não assinalada.
2. Criou uma matriz de caixas de verificação e uma forma de determinar se estão assinaladas numa `init` função que é chamada quando a aplicação é iniciada. Quando uma caixa de verificação é assinalada, a `ingredients` matriz é alterada para refletir o ingrediente escolhido.
3. Criou uma `testCheckboxes` função que verifica se alguma caixa de verificação está assinalada.
4. Utiliza a `startInference` função quando se prime o botão e, se alguma caixa de verificação estiver assinalada, inicia a inferência.
5. A rotina de inferência inclui:
   1. Configurar o carregamento assíncrono do modelo
   2. Criar uma estrutura Tensor para enviar ao modelo
   3. Criar 'feeds' que refletem a `float_input` entrada que criou ao treinar o modelo (pode utilizar o Netron para verificar esse nome)
   4. Enviar estes 'feeds' para o modelo e aguardar uma resposta

## Testar a sua aplicação

Abra uma sessão de terminal no Visual Studio Code, na pasta onde se encontra o ficheiro index.html. Certifique-se de que tem o [http-server](https://www.npmjs.com/package/http-server) instalado globalmente e escreva `http-server` na linha de comandos. Deverá abrir-se um localhost para poder ver a sua aplicação Web. Verifique que tipo de culinária é recomendado com base em vários ingredientes:

![Aplicação Web de ingredientes](../../../../translated_images/pt-PT/web-app.4c76450cabe20036.webp)

Parabéns, criou uma aplicação Web de «recomendação» com alguns campos. Dedique algum tempo a expandir este sistema!
## 🚀Desafio

A sua aplicação Web é muito simples, por isso continue a desenvolvê-la utilizando ingredientes e os respetivos índices dos [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) dados. Que combinações de sabores resultam na criação de um determinado prato nacional?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Revisão e estudo individual

Embora esta lição tenha abordado apenas brevemente a utilidade da criação de um sistema de recomendação de ingredientes para pratos, esta área das aplicações de aprendizagem automática é muito rica em exemplos. Leia mais sobre a forma como estes sistemas são criados:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Trabalho 

[Crie um novo sistema de recomendação](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->