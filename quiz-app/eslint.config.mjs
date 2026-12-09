import js from '@eslint/js';
import vue from 'eslint-plugin-vue';

export default [
	{ ignores: ['dist/**'] },
	js.configs.recommended,
	...vue.configs['flat/essential'],
];
