<template>
  <div>
    <router-link
      v-for="q in questions"
      :key="q.id"
      :to="`quiz/${q.id}`"
      class="link"
    >
      {{ q.title }}
    </router-link>
  </div>
</template>

<script>
import { getQuizzes } from "@/assets/translations";

export default {
  name: "HomePage",
  computed: {
    questions() {
      return getQuizzes(this.$i18n.locale);
    },
  },
};
</script>