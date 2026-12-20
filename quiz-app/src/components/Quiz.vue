<template>
  <div class="card">
    <div v-for="q in questions" :key="q.id">
      <div v-if="route == q.id">
        <h2>{{ q.title }}</h2>
        <hr />
        <div v-if="session.done" class="results">
          <h2>{{ copy.results }}</h2>
          <p v-if="summary.missed === 0" class="message">{{ $t("complete") }}</p>
          <p class="score">{{ scoreText }}</p>
          <div v-if="missed.length" class="review">
            <h3>{{ copy.review }}</h3>
            <ol>
              <li v-for="item in missed" :key="item.index">
                <p class="review-question">{{ item.question.questionText }}</p>
                <p class="review-answer review-wrong">
                  {{ copy.yourAnswer }}: {{ item.chosenText }}
                </p>
                <p class="review-answer review-right">
                  {{ copy.correctAnswer }}: {{ item.correctText }}
                </p>
              </li>
            </ol>
          </div>
          <div class="actions">
            <button v-if="missed.length" class="btn" @click="retryMissed">
              {{ copy.retryMissed }}
            </button>
            <button class="btn" @click="restart">{{ copy.restart }}</button>
          </div>
        </div>
        <div v-else-if="current">
          <p class="progress">{{ progressText }}</p>
          <h2>
            {{ current.questionText }}
          </h2>
          <div class="options">
            <button
              :key="index"
              v-for="(option, index) in current.answerOptions"
              class="btn ans-btn"
              :class="optionClass(index)"
              :disabled="Boolean(record)"
              @click="handleAnswerClick(index)"
            >
              {{ option.answerText }}
            </button>
          </div>
          <p class="feedback" role="status" aria-live="polite" :class="feedbackClass">
            {{ feedbackText }}
          </p>
          <div v-if="record" class="actions">
            <button class="btn" @click="next">{{ nextLabel }}</button>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script>
import { getQuizzes } from "@/assets/translations";
import { quizCopy } from "@/utils/quizCopy";
import {
  answerCurrent,
  buildMissedQuiz,
  createSession,
  currentRecord,
  goToNext,
  isLastQuestion,
  missedIndexes,
  summarize,
} from "@/utils/quizSession";

export default {
  name: "QuizPage",
  data() {
    return {
      route: "",
      locale: "",
      // Replaced with a shorter quiz when the learner retries missed questions.
      quizOverride: null,
      session: createSession(0),
    };
  },
  computed: {
    copy() {
      return quizCopy;
    },
    questions() {
      return getQuizzes(this.$i18n.locale);
    },
    currentLocale() {
      return this.$i18n.locale;
    },
    quiz() {
      return this.questions.find((q) => String(q.id) === String(this.route));
    },
    activeQuiz() {
      return this.quizOverride || this.quiz;
    },
    activeQuestions() {
      return this.activeQuiz ? this.activeQuiz.quiz : [];
    },
    total() {
      return this.activeQuestions.length;
    },
    current() {
      return this.activeQuestions[this.session.index] || null;
    },
    record() {
      return currentRecord(this.session);
    },
    summary() {
      return summarize(this.session);
    },
    progressText() {
      return quizCopy.progress(this.session.index + 1, this.total);
    },
    scoreText() {
      return quizCopy.score(this.summary.correct, this.summary.total);
    },
    feedbackText() {
      const answer = this.record;
      if (!answer || !this.current) return "";
      const options = this.current.answerOptions;
      const chosen = options[answer.chosen];
      if (answer.correct) return `✓ ${quizCopy.correct} ${chosen.answerText}`;
      return `✗ ${quizCopy.incorrect}. ${quizCopy.correctAnswer}: ${options[answer.correctIndex].answerText}`;
    },
    feedbackClass() {
      if (!this.record) return "";
      return this.record.correct ? "ok" : "bad";
    },
    nextLabel() {
      return isLastQuestion(this.session) ? quizCopy.seeResults : quizCopy.next;
    },
    missed() {
      return missedIndexes(this.session).map((index) => {
        const question = this.activeQuestions[index];
        const answer = this.session.records[index];
        return {
          index,
          question,
          chosenText: question.answerOptions[answer.chosen]?.answerText ?? "",
          correctText: question.answerOptions[answer.correctIndex]?.answerText ?? "",
        };
      });
    },
  },
  watch: {
    currentLocale() {
      // A new language brings a different question set (and quiz count), so the
      // in-flight session and any retry subset must start over.
      this.resetQuiz();
    },
  },
  methods: {
    handleAnswerClick(optionIndex) {
      if (!this.current) return;
      this.session = answerCurrent(this.session, this.current, optionIndex);
    },
    next() {
      this.session = goToNext(this.session);
    },
    restart() {
      this.resetQuiz();
    },
    resetQuiz() {
      this.quizOverride = null;
      this.session = createSession(this.quiz ? this.quiz.quiz.length : 0);
    },
    retryMissed() {
      if (!this.quiz) return;
      const retryQuiz = buildMissedQuiz(this.activeQuiz, this.session);
      this.quizOverride = retryQuiz;
      this.session = createSession(retryQuiz.quiz.length);
    },
    optionClass(optionIndex) {
      if (!this.record) return "";
      if (optionIndex === this.record.correctIndex) return "is-correct";
      if (optionIndex === this.record.chosen) return "is-wrong";
      return "is-muted";
    },
  },
  created() {
    this.route = this.$route.params.id;
    this.locale = this.$route.query.loc;
    this.session = createSession(this.activeQuestions.length);
  },
};
</script>
