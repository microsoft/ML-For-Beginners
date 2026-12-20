// Framework-free helpers behind the quiz screen so the behaviour can be
// unit-tested without mounting Vue.
//
// A session is a plain object:
//   { index: number, records: Array<Record>, total: number, done: boolean }
//   Record = { chosen: number, correctIndex: number, correct: boolean }
// `records` always holds one entry per answered question, in order.
// `done` only flips to true when the learner leaves the last question, so the
// feedback for the final answer stays on screen until they continue.

export function isCorrectOption(option) {
	return option?.isCorrect === 'true' || option?.isCorrect === true;
}

export function getCorrectIndex(question) {
	return question.answerOptions.findIndex(isCorrectOption);
}

export function createSession(total = 0) {
	return { index: 0, records: [], total, done: false };
}

export function isAnswered(session) {
	return session.records.length > session.index;
}

export function isLastQuestion(session) {
	return session.index >= session.total - 1;
}

export function currentRecord(session) {
	return session.records[session.index] || null;
}

/** Lock in the picked option for the current question. Repeated calls are ignored. */
export function answerCurrent(session, question, optionIndex) {
	if (session.done || isAnswered(session)) return session;
	const correctIndex = getCorrectIndex(question);
	const record = {
		chosen: optionIndex,
		correctIndex,
		correct: optionIndex === correctIndex,
	};
	const records = [...session.records, record];
	return { ...session, records };
}

/**
 * Move on once the current question has been answered. On the last question
 * this opens the results view (done) instead of skipping past the feedback.
 */
export function goToNext(session) {
	if (!isAnswered(session) || session.done) return session;
	if (isLastQuestion(session)) return { ...session, done: true };
	return { ...session, index: session.index + 1 };
}

export function summarize(session) {
	const total = session.records.length;
	const correct = session.records.filter((record) => record.correct).length;
	return { total, correct, missed: total - correct };
}

export function missedIndexes(session) {
	const indexes = [];
	session.records.forEach((record, index) => {
		if (!record.correct) indexes.push(index);
	});
	return indexes;
}

/** Build a quiz that only contains the questions missed in `session`. */
export function buildMissedQuiz(quiz, session) {
	const questions = missedIndexes(session)
		.map((index) => quiz.quiz[index])
		.filter(Boolean);
	return { ...quiz, quiz: questions };
}
