// index.js
import en from './en.json';
import tr from './tr.json';
import fr from './fr.json';
import ja from './ja.json';
import it from './it.json';
import ptbr from './ptbr.json';
import es from './es.json';

//export const defaultLocale = 'en';

const messages = {
	en: en[0],
	tr: tr[0],
	fr: fr[0],
	ja: ja[0],
	it: it[0],
	ptbr: ptbr[0],
  es: es[0]
};

export default messages;

export function getQuizzes(locale) {
	return (Object.hasOwn(messages, locale) ? messages[locale] : messages.en).quizzes;
}
