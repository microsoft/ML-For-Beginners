# Квизови

Ови квизови су квизови пре и после предавања за наставни програм из машинског учења на https://aka.ms/ml-beginners

## Подешавање пројекта

```
npm ci
```

Користите Node.js 22.12 или новији. Апликација користи Vue 3, Vue Router 4, Vue I18n 11,
и Vite. Њен продукциони излаз остаје у `dist`.

### Компилира и аутоматски учитава измене током развоја

```
npm run serve
```

### Компилира и умањује за продукцију

```
npm run build
```

### Проверава датотеке помоћу линтера

```
npm run lint
```

Користите `npm run lint -- --fix` да бисте аутоматски применили исправке.

### Проверава податке квиза и резервни језик

```
npm test
```

GitHub Actions ток рада користи Node 26.

### Прилагођавање конфигурације

Погледајте [референцу за конфигурацију Vite-а](https://vite.dev/config/). За постављање апликације
у поддиректоријум, направите је помоћу `npm run build -- --base=/your-path/` и подесите
свој хост да опслужује `index.html` за клијентске руте као што су `/quiz/1`.

Заслуге: Захваљујемо се ауторима оригиналне верзије ове апликације за квизове: https://github.com/arpan45/simple-quiz-vue

## Постављање на Azure

Ево упутства корак по корак које ће вам помоћи да почнете:

1. Направите форк GitHub репозиторијума
Проверите да ли се код ваше статичке веб-апликације налази у GitHub репозиторијуму. Направите форк овог репозиторијума.

2. Направите Azure Static Web App
- Направите [Azure налог](https://azure.microsoft.com/)
- Отворите [Azure портал](https://portal.azure.com) 
- Кликните на „Create a resource“ и потражите „Static Web App“.
- Кликните на „Create“.

3. Конфигуришите Static Web App
- Основно: Претплата: Изаберите своју Azure претплату.
- Група ресурса: Направите нову групу ресурса или употребите постојећу.
- Назив: Наведите назив своје статичке веб-апликације.
- Регион: Изаберите регион који је најближи вашим корисницима.

- #### Детаљи о постављању:
- Извор: Изаберите „GitHub“.
- GitHub налог: Овластите Azure да приступи вашем GitHub налогу.
- Организација: Изаберите своју GitHub организацију.
- Репозиторијум: Изаберите репозиторијум који садржи вашу статичку веб-апликацију.
- Грана: Изаберите грану из које желите да постављате апликацију.

- #### Детаљи о изградњи:
- Унапред подешене опције изградње: Изаберите оквир за развој апликације (нпр. React, Angular, Vue итд.).
- Локација апликације: Наведите фасциклу која садржи код апликације (нпр. / ако се налази у основном директоријуму).
- Локација API-ја: Ако имате API, наведите његову локацију (опционално).
- Локација излаза: Наведите фасциклу у којој се генерише излаз изградње (нпр. build или dist).

4. Прегледајте и направите
Прегледајте подешавања и кликните на „Create“. Azure ће подесити неопходне ресурсе и направити GitHub Actions ток рада у вашем репозиторијуму.

5. GitHub Actions ток рада
Azure ће аутоматски направити датотеку GitHub Actions тока рада у вашем репозиторијуму (.github/workflows/azure-static-web-apps-<name>.yml). Овај ток рада ће управљати процесом изградње и постављања.

6. Надгледајте постављање
Отворите картицу „Actions“ у свом GitHub репозиторијуму.
Требало би да видите ток рада који је у току. Он ће изградити и поставити вашу статичку веб-апликацију на Azure.
Када се ток рада заврши, апликација ће бити доступна на наведеној Azure адреси.

### Пример датотеке тока рада

Ево примера како би могла да изгледа датотека GitHub Actions тока рада:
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

### Додатни ресурси
- [Документација за Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Документација за GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Изјава о одрицању одговорности**:
Овај документ је преведен коришћењем услуге за аутоматски превод [Co-op Translator](https://github.com/Azure/co-op-translator). Иако тежимо тачности, имајте у виду да аутоматски преводи могу садржати грешке или нетачности. Оригинални документ на његовом изворном језику треба сматрати ауторитативним извором. За критичне информације препоручује се професионални људски превод. Нисмо одговорни за било каква неспоразума или погрешна тумачења која произилазе из коришћења овог превода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->