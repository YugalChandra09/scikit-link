// Blog posts are Markdown files in site/blog/ with `title`, `description` and
// `date` (YYYY-MM-DD) front matter. The index lists them newest first.
import { createContentLoader } from 'vitepress'

export interface Post {
  title: string
  description: string
  date: string
  url: string
}

declare const data: Post[]
export { data }

export default createContentLoader('blog/*.md', {
  transform(pages): Post[] {
    return pages
      .filter((page) => !page.url.endsWith('/blog/'))
      .map((page) => ({
        title: page.frontmatter.title,
        description: page.frontmatter.description ?? '',
        date: new Date(page.frontmatter.date).toISOString().slice(0, 10),
        url: page.url,
      }))
      .sort((a, b) => b.date.localeCompare(a.date))
  },
})
