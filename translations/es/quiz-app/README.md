# Cuestionarios

Estos cuestionarios son los cuestionarios previos y posteriores a las clases del plan de estudios de ML en https://aka.ms/ml-beginners

## Configuración del proyecto

```
npm ci
```

Usa Node.js 22.12 o una versión posterior. La aplicación usa Vue 3, Vue Router 4, Vue I18n 11,
y Vite. La compilación de producción se guarda en `dist`.

### Compila y recarga automáticamente para el desarrollo

```
npm run serve
```

### Compila y minimiza para producción

```
npm run build
```

### Analiza los archivos

```
npm run lint
```

Usa `npm run lint -- --fix` para aplicar correcciones automáticas.

### Comprueba los datos de los cuestionarios y la alternativa de configuración regional

```
npm test
```

El flujo de trabajo de GitHub Actions usa Node 26.

### Personalizar la configuración

Consulta la [referencia de configuración de Vite](https://vite.dev/config/). Para implementar la aplicación
en un subdirectorio, compílala con `npm run build -- --base=/your-path/` y configura
tu servidor para que sirva `index.html` para rutas del lado del cliente, como `/quiz/1`.

Créditos: Gracias a la versión original de esta aplicación de cuestionarios: https://github.com/arpan45/simple-quiz-vue

## Implementación en Azure

Aquí tienes una guía paso a paso para empezar:

1. Bifurca un repositorio de GitHub
Asegúrate de que el código de tu aplicación web estática esté en tu repositorio de GitHub. Bifurca este repositorio.

2. Crea una aplicación web estática de Azure
- Crea una [cuenta de Azure](https://azure.microsoft.com/)
- Ve al [portal de Azure](https://portal.azure.com) 
- Haz clic en «Crear un recurso» y busca «Static Web App».
- Haz clic en «Crear».

3. Configura la aplicación web estática
- Aspectos básicos: Suscripción: Selecciona tu suscripción de Azure.
- Grupo de recursos: Crea un grupo de recursos nuevo o usa uno existente.
- Nombre: Asigna un nombre a tu aplicación web estática.
- Región: Elige la región más cercana a tus usuarios.

- #### Detalles de implementación:
- Origen: Selecciona «GitHub».
- Cuenta de GitHub: Autoriza a Azure para acceder a tu cuenta de GitHub.
- Organización: Selecciona tu organización de GitHub.
- Repositorio: Elige el repositorio que contiene tu aplicación web estática.
- Rama: Selecciona la rama desde la que quieres implementar.

- #### Detalles de compilación:
- Ajustes preestablecidos de compilación: Elige el framework con el que está creada tu aplicación (p. ej., React, Angular, Vue, etc.).
- Ubicación de la aplicación: Especifica la carpeta que contiene el código de tu aplicación (p. ej., / si está en la raíz).
- Ubicación de la API: Si tienes una API, especifica su ubicación (opcional).
- Ubicación de salida: Especifica la carpeta en la que se genera la compilación (p. ej., build o dist).

4. Revisa y crea
Revisa la configuración y haz clic en «Crear». Azure configurará los recursos necesarios y creará un flujo de trabajo de GitHub Actions en tu repositorio.

5. Flujo de trabajo de GitHub Actions
Azure creará automáticamente un archivo de flujo de trabajo de GitHub Actions en tu repositorio (.github/workflows/azure-static-web-apps-<name>.yml). Este flujo de trabajo se encargará del proceso de compilación e implementación.

6. Supervisa la implementación
Ve a la pestaña «Actions» de tu repositorio de GitHub.
Deberías ver un flujo de trabajo en ejecución. Este flujo de trabajo compilará e implementará tu aplicación web estática en Azure.
Cuando termine el flujo de trabajo, tu aplicación estará disponible en la URL de Azure proporcionada.

### Archivo de flujo de trabajo de ejemplo

Este es un ejemplo de cómo podría ser el archivo de flujo de trabajo de GitHub Actions:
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