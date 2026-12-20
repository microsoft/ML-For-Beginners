<template>
  <div>
    <nav>
      <router-link class="navlink" to="/">Home</router-link>
      <label for="locale">locale</label>
      <select v-model="locale">
        <option>en</option>
        <option>fr</option>
        <option>it</option>
        <option>ja</option>
        <option value="ptbr">pt-br</option>
        <option>tr</option>
        <option>es</option>
      </select>
    </nav>
    <div id="app">
      <h1>{{ $t("title") }}</h1>
      <router-view :key="$route.fullPath" />
    </div>
  </div>
</template>

<script>
export default {
  name: "App",
  data() {
    return {
      locale: "en",
    };
  },
  watch: {
    locale(val) {
      this.$root.$i18n.locale = val;
    },
  },
  created() {
    if (this.$route.query.loc) {
      this.locale = this.$route.query.loc;
    }
  },
};
</script>

<style>
html {
  font-family: Avenir, Helvetica, Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  color: #252d4a;
}
nav {
  background-color: #252d4a;
  padding: 1em;
  margin-bottom: 20px;
}

nav a {
  color: white;
  text-align: right;
}

.link {
  display: list-item;
}

h1,
h2,
h3,
.message {
  text-align: center;
}
.error {
  color: red;
}
.card {
  width: 60%;
  border: #252d4a solid;
  border-radius: 5px;
  margin: auto;
  padding: 1em;
}
.btn {
  min-width: 50%;
  font-size: 16px;
  text-align: center;
  cursor: pointer;
  margin-bottom: 5px;
  width: 50%;
  font-size: 16px;
  color: #ffffff;
  background-color: #252d4a;
  border-radius: 5px;
  padding: 5px;
  justify-content: flex-start;
  align-items: center;
}
.ans-btn {
  justify-content: center;
  display: flex;
  margin: 4px auto;
}
.progress {
  text-align: center;
  color: #5a6685;
  margin: 0 0 8px;
}
.btn:disabled {
  cursor: default;
}
.btn.is-correct {
  background-color: #1f7a3f;
}
.btn.is-wrong {
  background-color: #b3261e;
}
.btn.is-muted {
  opacity: 0.45;
}
.feedback {
  text-align: center;
  font-weight: 600;
  margin: 10px 0 0;
}
.feedback.ok {
  color: #1f7a3f;
}
.feedback.bad {
  color: #b3261e;
}
.feedback span {
  display: block;
  font-weight: 400;
  margin-top: 4px;
}
.actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  justify-content: center;
  margin-top: 12px;
}
.actions .btn {
  width: auto;
  min-width: 40%;
}
.results .score {
  text-align: center;
  font-weight: 600;
}
.review {
  margin-top: 12px;
}
.review h3 {
  margin-bottom: 6px;
}
.review ol {
  padding-left: 1.4em;
}
.review li {
  margin-bottom: 10px;
}
.review-question {
  font-weight: 600;
  margin: 0 0 4px;
}
.review-answer {
  margin: 0;
}
.review-wrong {
  color: #b3261e;
}
.review-right {
  color: #1f7a3f;
}
</style>
