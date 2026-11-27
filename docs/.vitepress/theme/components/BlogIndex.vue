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
  margin: 0 0 24px;
}

.blog-index a {
  display: block;
  font-size: 20px;
  font-weight: 600;
}

.blog-index time {
  font-size: 14px;
  color: var(--vp-c-text-2);
}

.blog-index p {
  margin: 4px 0 0;
}
</style>
