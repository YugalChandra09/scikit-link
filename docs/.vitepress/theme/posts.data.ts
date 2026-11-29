// Blog posts are Markdown files in site/blog/ with `title`, `description` and
// `date` (YYYY-MM-DD) front matter. The index lists them newest first, and a
// post dated after the build appears from the first build on that date.
import { createContentLoader } from 'vitepress'

export interface Post {
  title: string
  description: string
  date: string
  url: string
  // File name of the post, the key of its thumbnail in blogThumbs.ts.
  slug: string
}

declare const data: Post[]
export { data }

export default createContentLoader('blog/*.md', {
  transform(pages): Post[] {
    return pages
      .filter((page) => !page.url.endsWith('/blog/'))
      // Posts dated in the future are scheduled: see scheduledPosts in config.ts.
      .filter((page) => new Date(page.frontmatter.date).toISOString().slice(0, 10) <= new Date().toISOString().slice(0, 10))
      .map((page) => ({
        title: page.frontmatter.title,
        description: page.frontmatter.description ?? '',
        date: new Date(page.frontmatter.date).toISOString().slice(0, 10),
        url: page.url,
        slug: page.url.replace(/\/$/, '').split('/').pop()!.replace(/\.html$/, ''),
      }))
      .sort((a, b) => b.date.localeCompare(a.date))
  },
})
