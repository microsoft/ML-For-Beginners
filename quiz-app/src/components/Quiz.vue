<template>
  <div class="card">
    <div v-for="q in questions" :key="q.id">
      <div v-if="route == q.id">
        <h2>{{ q.title }}</h2>
        <hr />
        <div v-if="session.done" class="results">
          <h2>{{ $t("results") }}</h2>
          <p v-if="summary.missed === 0" class="message">{{ $t("complete") }}</p>
          <p class="score">
            {{ $t("score", { correct: summary.correct, total: summary.total }) }}
          </p>
          <div v-if="missed.length" class="review">
            <h3>{{ $t("reviewMissed") }}</h3>
            <ol>
              <li v-for="item in missed" :key="item.index">
                <p class="review-question">{{ item.question.questionText }}</p>
                <p class="review-answer review-wrong">
                  {{ $t("yourAnswer") }}: {{ item.chosenText }}
                </p>
                <p class="review-answer review-right">
                  {{ $t("correctAnswer") }}: {{ item.correctText }}
                </p>
              </li>
            </ol>
          </div>
          <div class="actions">
            <button v-if="missed.length" class="btn" @click="retryMissed">
              {{ $t("retryMissed") }}
            </button>
            <button class="btn" @click="restart">{{ $t("restart") }}</button>
          </div>
        </div>
        <div v-else-if="current">
          <p class="progress">
            {{ $t("progress", { current: session.index + 1, total: total }) }}
          </p>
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
          <p v-if="record" class="feedback" :class="record.correct ? 'ok' : 'bad'">
            {{ record.correct ? $t("correct") : $t("incorrect") }}
            <span v-if="!record.correct">
              {{ $t("correctAnswer") }}: {{ current.answerOptions[record.correctIndex].answerText }}
            </span>
          </p>
          <div v-if="record" class="actions">
            <button class="btn" @click="next">{{ $t("next") }}</button>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script>
import { getQuizzes } from "@/assets/translations";
import {
  answerCurrent,
  buildMissedQuiz,
  createSession,
  currentRecord,
  goToNext,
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
    questions() {
      return getQuizzes(this.$i18n.locale);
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
  methods: {
    handleAnswerClick(optionIndex) {
      if (!this.current) return;
      this.session = answerCurrent(this.session, this.current, optionIndex);
    },
    next() {
      this.session = goToNext(this.session);
    },
    restart() {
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
