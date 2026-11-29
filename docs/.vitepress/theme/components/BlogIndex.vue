<script setup lang="ts">
import { withBase } from 'vitepress'
import { data as posts } from '../posts.data'
import BlogThumb from './BlogThumb.vue'

const formatDate = (date: string) =>
  new Date(date).toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric' })
</script>

<template>
  <p v-if="posts.length === 0">No posts yet.</p>
  <ul v-else class="blog-index">
    <li v-for="post in posts" :key="post.url">
      <a class="thumb" :href="withBase(post.url)" tabindex="-1" aria-hidden="true">
        <BlogThumb :slug="post.slug" />
      </a>
      <div class="text">
        <time :datetime="post.date">{{ formatDate(post.date) }}</time>
        <a class="title" :href="withBase(post.url)">{{ post.title }}</a>
        <p v-if="post.description">{{ post.description }}</p>
      </div>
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
  grid-template-columns: 15rem minmax(0, 1fr);
  gap: 1.6rem;
  align-items: center;
  margin: 0;
  padding: 1.4rem 0;
  border-top: 1px solid var(--vp-c-divider);
}

.blog-index li:last-child { border-bottom: 1px solid var(--vp-c-divider); }

.thumb {
  display: block;
  border-radius: 12px;
  background: color-mix(in srgb, var(--sl-ink) 3%, var(--vp-c-bg));
  border: 1px solid var(--vp-c-divider);
  transition: border-color .2s, transform .2s;
}

.thumb :deep(svg) { display: block; width: 100%; height: auto; }

.blog-index li:hover .thumb { border-color: var(--sl-sample); transform: translateY(-2px); }

.title {
  display: block;
  margin-top: .35rem;
  font-family: var(--sl-display);
  font-size: 1.7rem;
  font-weight: 400;
  line-height: 1.15;
  color: var(--sl-ink);
  text-decoration: none;
}

.title:hover { color: var(--vp-c-brand-1); }

time {
  color: var(--sl-sample);
  font: 600 .75rem/1.2 var(--vp-font-family-mono);
  letter-spacing: .04em;
  text-transform: uppercase;
}

.text p {
  margin: .4rem 0 0;
  color: var(--vp-c-text-2);
}

@media (prefers-reduced-motion: reduce) {
  .thumb { transition: none; }
  .blog-index li:hover .thumb { transform: none; }
}

@media (max-width: 640px) {
  .blog-index li { grid-template-columns: minmax(0, 1fr); gap: .9rem; }
}
</style>
