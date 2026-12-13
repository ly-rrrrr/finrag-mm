import DOMPurify from 'dompurify'
import { marked } from 'marked'

marked.setOptions({ gfm: true, breaks: true })

/** 渲染回答：Markdown → 安全 HTML，并把 [1]、[2] 这样的引用标记变成可点击的角标。 */
export function renderAnswer(text: string, citationCount: number): string {
  const html = marked.parse(text, { async: false }) as string
  const withRefs = html.replace(/\[(\d{1,2})\]/g, (match, n) =>
    Number(n) >= 1 && Number(n) <= citationCount ? `<sup class="cite" data-cite="${n}">[${n}]</sup>` : match,
  )
  return DOMPurify.sanitize(withRefs, { ADD_ATTR: ['data-cite'] })
}
