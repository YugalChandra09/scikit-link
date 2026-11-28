<script setup lang="ts">
import { withBase } from 'vitepress'
import { data as posts } from '../posts.data'

const formatDate = (date: string) =>
  new Date(date).toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric' })
</script>

<template>
  <p v-if="posts.length === 0">No posts yet.</p>
  <ul v-else class="blog-index">
    <li v-for="post in posts" :key="post.url">
      <a :href="withBase(post.url)">{{ post.title }}</a>
      <time :datetime="post.date">{{ formatDate(post.date) }}</time>
      <p v-if="post.description">{{ post.description }}</p>
    </li>
  </ul>
</template>

<style scoped>
.blog-index {
  list-style: none;
  padding: 0;
}

.blog-index li {
  display: grid;
  grid-template-columns: 9rem minmax(0, 1fr);
  gap: .25rem 1.5rem;
  margin: 0;
  padding: 1.4rem 0;
  border-top: 1px solid var(--vp-c-divider);
}

.blog-index li:last-child { border-bottom: 1px solid var(--vp-c-divider); }

.blog-index a {
  grid-column: 2;
  font-family: var(--sl-display);
  font-size: 1.7rem;
  font-weight: 400;
  line-height: 1.15;
  color: var(--sl-ink);
  text-decoration: none;
}

.blog-index a:hover { color: var(--vp-c-brand-1); }

.blog-index time {
  grid-column: 1;
  grid-row: 1;
  padding-top: .45rem;
  color: var(--sl-sample);
  font: 600 .75rem/1.2 var(--vp-font-family-mono);
  letter-spacing: .04em;
  text-transform: uppercase;
}

.blog-index p {
  grid-column: 2;
  margin: .3rem 0 0;
  color: var(--vp-c-text-2);
}

@media (max-width: 640px) {
  .blog-index li { grid-template-columns: minmax(0, 1fr); }
  .blog-index a, .blog-index p, .blog-index time { grid-column: 1; grid-row: auto; }
}
</style>
