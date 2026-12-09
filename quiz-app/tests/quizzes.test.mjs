import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { createServer } from 'vite';

let server;
let getQuizzes;

before(async () => {
  server = await createServer({
    server: { middlewareMode: true, hmr: false, watch: null },
    appType: 'custom',
  });
  ({ getQuizzes } = await server.ssrLoadModule('/src/assets/translations/index.js'));
});

after(async () => {
  await server?.close();
});

test('English quiz data retains all questions and exactly one answer key per question', () => {
  const quizzes = getQuizzes('en');
  assert.deepEqual(quizzes.map(quiz => Number(quiz.id)).sort((a, b) => a - b),
    Array.from({ length: 52 }, (_, index) => index + 1));
  for (const quiz of quizzes) {
    assert.ok(quiz.title.trim());
    assert.equal(quiz.quiz.length, 3, quiz.title);
    for (const question of quiz.quiz) {
      assert.ok(question.questionText.trim());
      assert.ok(question.answerOptions.length >= 2);
      assert.equal(question.answerOptions.filter(answer => answer.isCorrect === 'true').length,
        1, question.questionText);
      for (const answer of question.answerOptions) {
        assert.ok(answer.answerText.trim());
        assert.ok(['true', 'false'].includes(answer.isCorrect));
      }
    }
  }
});

test('unsupported locales, including inherited object keys, fall back to English data', () => {
  for (const locale of [undefined, null, 'unsupported', 'constructor', '__proto__']) {
    assert.equal(getQuizzes(locale), getQuizzes('en'));
  }
});
