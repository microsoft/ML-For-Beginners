import { createApp } from 'vue';
import App from './App.vue';
import router from './router';
import { createI18n } from 'vue-i18n';
import messages from './assets/translations';

const i18n = createI18n({
	legacy: false,
	locale: 'en',
	fallbackLocale: 'en',
	messages,
});

const app = createApp(App).use(router).use(i18n);
router.isReady().then(() => app.mount('#app'));
