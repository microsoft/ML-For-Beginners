# Questionários

Estes questionários são os questionários pré e pós-aula do currículo de ML em https://aka.ms/ml-beginners

## Configuração do projeto

```
npm ci
```

Use Node.js 22.12 ou mais recente. O aplicativo usa Vue 3, Vue Router 4, Vue I18n 11,
e Vite. A saída de produção permanece em `dist`.

### Compila e recarrega automaticamente durante o desenvolvimento

```
npm run serve
```

### Compila e minifica para produção

```
npm run build
```

### Analisa os arquivos

```
npm run lint
```

Use `npm run lint -- --fix` para aplicar correções automaticamente.

### Verifica os dados dos questionários e o fallback de localidade

```
npm test
```

O fluxo de trabalho do GitHub Actions usa Node 26.

### Personalizar configuração

Consulte a [Referência de configuração do Vite](https://vite.dev/config/). Para uma implantação
em um subdiretório, compile com `npm run build -- --base=/your-path/` e configure
seu host para servir `index.html` para rotas do lado do cliente, como `/quiz/1`.

Créditos: agradecemos à versão original deste aplicativo de questionários: https://github.com/arpan45/simple-quiz-vue

## Implantação no Azure

Veja um guia passo a passo para começar:

1. Faça um fork de um repositório do GitHub
Certifique-se de que o código do seu aplicativo Web estático esteja no seu repositório do GitHub. Faça um fork deste repositório.

2. Criar um Azure Static Web App
- Crie uma [conta do Azure](https://azure.microsoft.com/)
- Acesse o [portal do Azure](https://portal.azure.com) 
- Clique em “Criar um recurso” e pesquise “Static Web App”.
- Clique em “Criar”.

3. Configurar o Static Web App
- Noções básicas: Assinatura: selecione sua assinatura do Azure.
- Grupo de recursos: crie um novo grupo de recursos ou use um existente.
- Nome: informe um nome para seu aplicativo Web estático.
- Região: escolha a região mais próxima dos seus usuários.

- #### Detalhes da implantação:
- Origem: selecione “GitHub”.
- Conta do GitHub: autorize o Azure a acessar sua conta do GitHub.
- Organização: selecione sua organização do GitHub.
- Repositório: escolha o repositório que contém seu aplicativo Web estático.
- Branch: selecione a branch da qual deseja fazer a implantação.

- #### Detalhes da compilação:
- Predefinições de compilação: escolha o framework usado para criar seu aplicativo (por exemplo, React, Angular, Vue etc.).
- Local do aplicativo: especifique a pasta que contém o código do seu aplicativo (por exemplo, / se estiver na raiz).
- Local da API: se você tiver uma API, especifique o local dela (opcional).
- Local de saída: especifique a pasta onde a saída da compilação é gerada (por exemplo, build ou dist).

4. Revisar e criar
Revise suas configurações e clique em “Criar”. O Azure configurará os recursos necessários e criará um fluxo de trabalho do GitHub Actions no seu repositório.

5. Fluxo de trabalho do GitHub Actions
O Azure criará automaticamente um arquivo de fluxo de trabalho do GitHub Actions no seu repositório (.github/workflows/azure-static-web-apps-<name>.yml). Esse fluxo de trabalho cuidará do processo de compilação e implantação.

6. Monitorar a implantação
Acesse a guia “Actions” no seu repositório do GitHub.
Você deverá ver um fluxo de trabalho em execução. Esse fluxo de trabalho compilará e implantará seu aplicativo Web estático no Azure.
Quando o fluxo de trabalho terminar, seu aplicativo estará disponível no URL do Azure fornecido.

### Exemplo de arquivo de fluxo de trabalho

Veja um exemplo de como pode ser o arquivo de fluxo de trabalho do GitHub Actions:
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
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->