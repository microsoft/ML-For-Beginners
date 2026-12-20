# Questionários

Estes questionários são os questionários pré-aula e pós-aula do currículo de ML em https://aka.ms/ml-beginners

## Configuração do projeto

```
npm ci
```

Utilize Node.js 22.12 ou posterior. A aplicação utiliza Vue 3, Vue Router 4, Vue I18n 11,
e Vite. A compilação de produção é gerada em `dist`.

### Compila e recarrega automaticamente durante o desenvolvimento

```
npm run serve
```

### Compila e minimiza para produção

```
npm run build
```

### Analisa os ficheiros

```
npm run lint
```

Utilize `npm run lint -- --fix` para aplicar correções automáticas.

### Verifica os dados dos questionários e a alternativa de idioma

```
npm test
```

O fluxo de trabalho do GitHub Actions utiliza Node 26.

### Personalizar a configuração

Consulte a [referência de configuração do Vite](https://vite.dev/config/). Para uma implementação
num subdiretório, compile com `npm run build -- --base=/your-path/` e configure
o seu alojamento para servir `index.html` em rotas do lado do cliente, como `/quiz/1`.

Créditos: agradecimentos à versão original desta aplicação de questionários: https://github.com/arpan45/simple-quiz-vue

## Implementação no Azure

Segue-se um guia passo a passo para começar:

1. Crie um fork do repositório do GitHub
Certifique-se de que o código da sua aplicação Web estática se encontra no seu repositório do GitHub. Crie um fork deste repositório.

2. Criar uma aplicação Web estática do Azure
- Crie uma [conta do Azure](https://azure.microsoft.com/)
- Aceda ao [portal do Azure](https://portal.azure.com) 
- Clique em «Criar um recurso» e procure «Static Web App».
- Clique em «Criar».

3. Configurar a aplicação Web estática
- Noções básicas: Subscrição: selecione a sua subscrição do Azure.
- Grupo de recursos: crie um novo grupo de recursos ou utilize um existente.
- Nome: indique um nome para a sua aplicação Web estática.
- Região: escolha a região mais próxima dos seus utilizadores.

- #### Detalhes da implementação:
- Origem: selecione «GitHub».
- Conta do GitHub: autorize o Azure a aceder à sua conta do GitHub.
- Organização: selecione a sua organização do GitHub.
- Repositório: escolha o repositório que contém a sua aplicação Web estática.
- Ramo: selecione o ramo a partir do qual pretende implementar.

- #### Detalhes da compilação:
- Predefinições de compilação: escolha a arquitetura utilizada na sua aplicação (por exemplo, React, Angular, Vue, etc.).
- Localização da aplicação: indique a pasta que contém o código da sua aplicação (por exemplo, / se estiver na raiz).
- Localização da API: se tiver uma API, indique a respetiva localização (opcional).
- Localização da saída: indique a pasta onde é gerada a saída da compilação (por exemplo, build ou dist).

4. Rever e criar
Reveja as suas definições e clique em «Criar». O Azure irá configurar os recursos necessários e criar um fluxo de trabalho do GitHub Actions no seu repositório.

5. Fluxo de trabalho do GitHub Actions
O Azure irá criar automaticamente um ficheiro de fluxo de trabalho do GitHub Actions no seu repositório (.github/workflows/azure-static-web-apps-<name>.yml). Este fluxo de trabalho irá tratar do processo de compilação e implementação.

6. Monitorizar a implementação
Aceda ao separador «Actions» no seu repositório do GitHub.
Deverá ver um fluxo de trabalho em execução. Este fluxo irá compilar e implementar a sua aplicação Web estática no Azure.
Quando o fluxo de trabalho terminar, a sua aplicação estará disponível no URL do Azure fornecido.

### Exemplo de ficheiro de fluxo de trabalho

Segue-se um exemplo do aspeto que o ficheiro de fluxo de trabalho do GitHub Actions poderá ter:
name: Azure Static Web Apps CI/CD
```
on:
  push:
    branches:
      - main
  pull_request:
    types: [opened, synchronize, reopened, closed]
    branches:
      - main

jobs:
  build_and_deploy_job:
    runs-on: ubuntu-latest
    name: Build and Deploy Job
    steps:
      - uses: actions/checkout@v2
      - name: Build And Deploy
        id: builddeploy
        uses: Azure/static-web-apps-deploy@v1
        with:
          azure_static_web_apps_api_token: ${{ secrets.AZURE_STATIC_WEB_APPS_API_TOKEN }}
          repo_token: ${{ secrets.GITHUB_TOKEN }}
          action: "upload"
          app_location: "/quiz-app" # App source code path
          api_location: ""API source code path optional
          output_location: "dist" #Built app content directory - optional
```

### Recursos adicionais
- [Documentação do Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Documentação do GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->