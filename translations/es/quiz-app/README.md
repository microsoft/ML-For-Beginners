# Cuestionarios

Estos cuestionarios son los cuestionarios previos y posteriores a las clases del plan de estudios de ML en https://aka.ms/ml-beginners

## Configuración del proyecto

```
npm ci
```

Usa Node.js 22.12 o una versión posterior. La aplicación usa Vue 3, Vue Router 4, Vue I18n 11,
y Vite. El resultado de producción se mantiene en `dist`.

### Compila y recarga en caliente para el desarrollo

```
npm run serve
```

### Compila y minimiza para producción

```
npm run build
```

### Analiza archivos

```
npm run lint
```

Usa `npm run lint -- --fix` para aplicar correcciones automáticas.

### Comprueba los datos de los cuestionarios y la alternativa de idioma

```
npm test
```

### Personalizar la configuración

Consulta la [referencia de configuración de Vite](https://vite.dev/config/). Para una implementación
en un subdirectorio, compila con `npm run build -- --base=/your-path/` y configura
tu servidor para que sirva `index.html` para rutas del lado del cliente, como `/quiz/1`.

Créditos: Gracias a la versión original de esta aplicación de cuestionarios: https://github.com/arpan45/simple-quiz-vue

## Implementación en Azure

Aquí tienes una guía paso a paso para ayudarte a empezar:

1. Crea una bifurcación del repositorio de GitHub
Asegúrate de que el código de tu aplicación web estática esté en tu repositorio de GitHub. Bifurca este repositorio.

2. Crea una aplicación web estática de Azure
- Crea una [cuenta de Azure](http://azure.microsoft.com)
- Ve al [portal de Azure](https://portal.azure.com) 
- Haz clic en «Crear un recurso» y busca «Static Web App».
- Haz clic en «Crear».

3. Configura la aplicación web estática
- Aspectos básicos: Suscripción: selecciona tu suscripción de Azure.
- Grupo de recursos: crea un nuevo grupo de recursos o usa uno existente.
- Nombre: proporciona un nombre para tu aplicación web estática.
- Región: elige la región más cercana a tus usuarios.

- #### Detalles de implementación:
- Origen: selecciona «GitHub».
- Cuenta de GitHub: autoriza a Azure para que acceda a tu cuenta de GitHub.
- Organización: selecciona tu organización de GitHub.
- Repositorio: elige el repositorio que contiene tu aplicación web estática.
- Rama: selecciona la rama desde la que quieras implementar.

- #### Detalles de compilación:
- Ajustes preestablecidos de compilación: elige el framework con el que está creada tu aplicación (p. ej., React, Angular, Vue, etc.).
- Ubicación de la aplicación: especifica la carpeta que contiene el código de tu aplicación (p. ej., / si está en la raíz).
- Ubicación de la API: si tienes una API, especifica su ubicación (opcional).
- Ubicación de salida: especifica la carpeta donde se genera el resultado de la compilación (p. ej., build o dist).

4. Revisa y crea
Revisa la configuración y haz clic en «Crear». Azure configurará los recursos necesarios y creará un flujo de trabajo de GitHub Actions en tu repositorio.

5. Flujo de trabajo de GitHub Actions
Azure creará automáticamente un archivo de flujo de trabajo de GitHub Actions en tu repositorio (.github/workflows/azure-static-web-apps-<name>.yml). Este flujo de trabajo se encargará del proceso de compilación e implementación.

6. Supervisa la implementación
Ve a la pestaña «Actions» de tu repositorio de GitHub.
Deberías ver un flujo de trabajo en ejecución. Este flujo de trabajo compilará e implementará tu aplicación web estática en Azure.
Cuando finalice el flujo de trabajo, tu aplicación estará disponible en la URL de Azure proporcionada.

### Archivo de flujo de trabajo de ejemplo

Aquí tienes un ejemplo de cómo podría ser el archivo de flujo de trabajo de GitHub Actions:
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

### Recursos adicionales
- [Documentación de Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Documentación de GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->