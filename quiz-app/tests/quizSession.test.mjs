import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  answerCurrent,
  buildMissedQuiz,
  createSession,
  currentRecord,
  getCorrectIndex,
  goToNext,
  isAnswered,
  isCorrectOption,
  isLastQuestion,
  missedIndexes,
  summarize,
} from '../src/utils/quizSession.js';

const question = (name, correctIndex) => ({
  questionText: name,
  answerOptions: ['A', 'B', 'C'].map((label, index) => ({
    answerText: `${name}-${label}`,
    isCorrect: index === correctIndex ? 'true' : 'false',
  })),
});

const q1 = question('Q1', 1);
const q2 = question('Q2', 1);
const q3 = question('Q3', 0);

test('isCorrectOption and getCorrectIndex only accept the true flag', () => {
  assert.equal(isCorrectOption({ isCorrect: 'true' }), true);
  assert.equal(isCorrectOption({ isCorrect: true }), true);
  assert.equal(isCorrectOption({ isCorrect: 'false' }), false);
  assert.equal(isCorrectOption(undefined), false);
  assert.equal(getCorrectIndex(q1), 1);
  assert.equal(getCorrectIndex(q3), 0);
});

test('answering locks the question and rejects repeated or malformed answers', () => {
  const fresh = createSession(3);
  assert.equal(isAnswered(fresh), false);
  assert.equal(goToNext(fresh), fresh);
  assert.equal(answerCurrent(fresh, q1, -1).records[0].correct, false); // no option at -1
  const answered = answerCurrent(fresh, q1, 0);
  assert.notEqual(answered, fresh); // session state is replaced for Vue reactivity
  assert.equal(isAnswered(answered), true);
  assert.equal(answerCurrent(answered, q1, 1), answered); // locked: ignored
  assert.equal(answered.records.length, 1);
  assert.deepEqual(currentRecord(answered), { chosen: 0, correctIndex: 1, correct: false });
  assert.equal(goToNext(answered).index, 1);
});

test('the last answer stays on screen until the learner continues', () => {
  let session = createSession(3);
  session = answerCurrent(session, q1, 0); // wrong, correct is 1
  session = goToNext(session);
  session = answerCurrent(session, q2, 1); // right
  session = goToNext(session);
  assert.equal(isLastQuestion(session), true);
  session = answerCurrent(session, q3, 2); // wrong, correct is 0
  assert.equal(session.done, false); // feedback for q3 is still visible
  assert.equal(session.index, 2);
  assert.equal(currentRecord(session).correct, false);
  session = goToNext(session); // explicit continue opens the results view
  assert.equal(session.done, true);
  assert.equal(goToNext(session), session); // results view is terminal
  assert.deepEqual(summarize(session), { total: 3, correct: 1, missed: 2 });
  assert.deepEqual(missedIndexes(session), [0, 2]);
});

test('a one-question retry shows its feedback before the results', () => {
  let session = createSession(1);
  session = answerCurrent(session, q3, 2);
  assert.equal(session.done, false);
  assert.equal(currentRecord(session).correct, false);
  session = goToNext(session);
  assert.equal(session.done, true);
  assert.deepEqual(summarize(session), { total: 1, correct: 0, missed: 1 });
});

test('a perfect run has no missed questions', () => {
  let session = createSession(3);
  session = answerCurrent(session, q1, 1);
  session = goToNext(session);
  session = answerCurrent(session, q2, 1);
  session = goToNext(session);
  session = answerCurrent(session, q3, 0);
  session = goToNext(session);
  assert.equal(session.done, true);
  assert.deepEqual(summarize(session), { total: 3, correct: 3, missed: 0 });
  assert.deepEqual(missedIndexes(session), []);
});

test('buildMissedQuiz keeps only the questions that were missed', () => {
  let session = createSession(3);
  session = answerCurrent(session, q1, 0);
  session = goToNext(session);
  session = answerCurrent(session, q2, 1);
  session = goToNext(session);
  session = answerCurrent(session, q3, 2);
  const quiz = { id: 1, title: 'Demo', quiz: [q1, q2, q3] };
  const retry = buildMissedQuiz(quiz, session);
  assert.equal(retry.title, 'Demo');
  assert.deepEqual(retry.quiz, [q1, q3]);
  assert.deepEqual(missedIndexes(session), [0, 2]); // original session untouched
});
