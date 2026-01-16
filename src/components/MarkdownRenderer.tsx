/**
 * Custom Markdown renderer component
 * Uses react-markdown with KaTeX support for math
 * Supports custom interactive components via plugin system
 */

import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import rehypeRaw from 'rehype-raw';
import type { TableOfContentsItem } from '../utils/types';
import { parseInteractiveComponents, renderInteractiveComponent } from './InteractiveComponentPlugin';

// Import KaTeX CSS
import 'katex/dist/katex.min.css';

// Simple syntax highlighting function
function highlightCode(line: string, language: string): React.ReactNode {
  // Define patterns for different token types
  const patterns: { [key: string]: { regex: RegExp; className: string }[] } = {
    python: [
      { regex: /(#.*)$/gm, className: 'text-neutral-500 italic' }, // Comments
      { regex: /\b(def|class|import|from|return|if|else|elif|for|while|try|except|finally|with|as|lambda|yield|raise|assert|pass|break|continue|and|or|not|in|is|None|True|False)\b/g, className: 'text-purple-400' }, // Keywords
      { regex: /(['"])((?:\\.|(?!\1)[^\\])*)\1/g, className: 'text-green-400' }, // Strings
      { regex: /\b(\d+\.?\d*)\b/g, className: 'text-orange-400' }, // Numbers
      { regex: /\b(print|len|range|str|int|float|list|dict|set|tuple|type|isinstance)\b/g, className: 'text-cyan-400' }, // Built-ins
    ],
    javascript: [
      { regex: /(\/\/.*)$/gm, className: 'text-neutral-500 italic' }, // Comments
      { regex: /\b(const|let|var|function|return|if|else|for|while|try|catch|finally|class|extends|new|this|import|export|from|default|async|await|throw|typeof|instanceof)\b/g, className: 'text-purple-400' }, // Keywords
      { regex: /(['"`])((?:\\.|(?!\1)[^\\])*)\1/g, className: 'text-green-400' }, // Strings
      { regex: /\b(\d+\.?\d*)\b/g, className: 'text-orange-400' }, // Numbers
      { regex: /\b(console|document|window|Array|Object|String|Number|Boolean|Math|JSON|Promise)\b/g, className: 'text-cyan-400' }, // Built-ins
    ],
    typescript: [
      { regex: /(\/\/.*)$/gm, className: 'text-neutral-500 italic' }, // Comments
      { regex: /\b(const|let|var|function|return|if|else|for|while|try|catch|finally|class|extends|new|this|import|export|from|default|async|await|throw|typeof|instanceof|interface|type|enum|implements|private|public|protected|readonly)\b/g, className: 'text-purple-400' }, // Keywords
      { regex: /(['"`])((?:\\.|(?!\1)[^\\])*)\1/g, className: 'text-green-400' }, // Strings
      { regex: /\b(\d+\.?\d*)\b/g, className: 'text-orange-400' }, // Numbers
      { regex: /:\s*(string|number|boolean|void|any|never|unknown|null|undefined)\b/g, className: 'text-cyan-400' }, // Types
    ],
    html: [
      { regex: /(&lt;!--.*?--&gt;|<!--.*?-->)/g, className: 'text-neutral-500 italic' }, // Comments
      { regex: /(&lt;\/?|<\/?)([\w-]+)/g, className: 'text-pink-400' }, // Tags
      { regex: /(\w+)=/g, className: 'text-purple-400' }, // Attributes
      { regex: /(['"])((?:\\.|(?!\1)[^\\])*)\1/g, className: 'text-green-400' }, // Strings
    ],
    css: [
      { regex: /(\/\*.*?\*\/)/g, className: 'text-neutral-500 italic' }, // Comments
      { regex: /([.#][\w-]+)/g, className: 'text-pink-400' }, // Selectors
      { regex: /([\w-]+):/g, className: 'text-cyan-400' }, // Properties
      { regex: /:\s*([^;]+)/g, className: 'text-orange-400' }, // Values
    ],
  };

  // Get patterns for the language, fallback to basic highlighting
  const langPatterns = patterns[language.toLowerCase()] || patterns.javascript || [];

  // For simplicity, just return the line with basic styling
  // A more complex implementation would tokenize and apply styles
  let result = line;

  // Check for common patterns
  if (line.trim().startsWith('#') || line.trim().startsWith('//')) {
    return <span className="text-neutral-500 italic">{line}</span>;
  }

  // Check for strings
  if (line.includes('"') || line.includes("'")) {
    return <span>{line}</span>;
  }

  return <span>{line}</span>;
}

interface MarkdownRendererProps {
  content: string;
  onHeadingClick?: (id: string) => void;
  onTOCUpdate?: (toc: TableOfContentsItem[]) => void;
  className?: string;
}

export default function MarkdownRenderer({
  content,
  onHeadingClick,
  onTOCUpdate,
  className = '',
}: MarkdownRendererProps) {
  // Extract table of contents when content changes
  React.useEffect(() => {
    if (onTOCUpdate) {
      const toc = extractTableOfContents(content);
      onTOCUpdate(toc);
    }
  }, [content, onTOCUpdate]);

  // Parse interactive components from markdown
  const { content: markdownContent, components: interactiveComponents } = React.useMemo(
    () => parseInteractiveComponents(content),
    [content]
  );



  return (
    <div className={`prose prose-neutral dark:prose-invert max-w-none ${className}`}>
      {/* Render interactive components */}
      {interactiveComponents.map((config: any, index: number) => (
        <div key={index} className="my-8">
          {renderInteractiveComponent(config)}
        </div>
      ))}

      {/* Render remainig markdown content */}
      <ReactMarkdown
        remarkPlugins={[remarkMath, remarkGfm]}
        rehypePlugins={[rehypeRaw, rehypeKatex]}
        components={{
          // Custom heading component with IDs for linking
          h1: ({ node, children, ...props }) => {
            const id = generateHeadingId(String(children));
            return (
              <h1
                id={id}
                className="scroll-mt-20 cursor-pointer group relative"
                {...props}
                onClick={() => onHeadingClick?.(id)}
              >
                {children}
                <a
                  href={`#${id}`}
                  className="absolute -left-6 top-1/2 -translate-y-1/2 opacity-0 group-hover:opacity-100 text-neutral-400 hover:text-primary-500 transition-opacity duration-200"
                  aria-hidden="true"
                >
                  #
                </a>
              </h1>
            );
          },
          h2: ({ node, children, ...props }) => {
            const id = generateHeadingId(String(children));
            return (
              <h2
                id={id}
                className="scroll-mt-20 cursor-pointer group relative"
                {...props}
                onClick={() => onHeadingClick?.(id)}
              >
                {children}
                <a
                  href={`#${id}`}
                  className="absolute -left-6 top-1/2 -translate-y-1/2 opacity-0 group-hover:opacity-100 text-neutral-400 hover:text-primary-500 transition-opacity duration-200"
                  aria-hidden="true"
                >
                  #
                </a>
              </h2>
            );
          },
          h3: ({ node, children, ...props }) => {
            const id = generateHeadingId(String(children));
            return (
              <h3
                id={id}
                className="scroll-mt-20 cursor-pointer group relative"
                {...props}
                onClick={() => onHeadingClick?.(id)}
              >
                {children}
                <a
                  href={`#${id}`}
                  className="absolute -left-6 top-1/2 -translate-y-1/2 opacity-0 group-hover:opacity-100 text-neutral-400 hover:text-primary-500 transition-opacity duration-200"
                  aria-hidden="true"
                >
                  #
                </a>
              </h3>
            );
          },
          h4: ({ node, children, ...props }) => {
            const id = generateHeadingId(String(children));
            return (
              <h4
                id={id}
                className="scroll-mt-20 cursor-pointer group relative"
                {...props}
                onClick={() => onHeadingClick?.(id)}
              >
                {children}
                <a
                  href={`#${id}`}
                  className="absolute -left-6 top-1/2 -translate-y-1/2 opacity-0 group-hover:opacity-100 text-neutral-400 hover:text-primary-500 transition-opacity duration-200"
                  aria-hidden="true"
                >
                  #
                </a>
              </h4>
            );
          },
          h5: ({ node, children, ...props }) => {
            const id = generateHeadingId(String(children));
            return (
              <h5
                id={id}
                className="scroll-mt-20 cursor-pointer group relative"
                {...props}
                onClick={() => onHeadingClick?.(id)}
              >
                {children}
                <a
                  href={`#${id}`}
                  className="absolute -left-6 top-1/2 -translate-y-1/2 opacity-0 group-hover:opacity-100 text-neutral-400 hover:text-primary-500 transition-opacity duration-200"
                  aria-hidden="true"
                >
                  #
                </a>
              </h5>
            );
          },
          h6: ({ node, children, ...props }) => {
            const id = generateHeadingId(String(children));
            return (
              <h6
                id={id}
                className="scroll-mt-20 cursor-pointer group relative"
                {...props}
                onClick={() => onHeadingClick?.(id)}
              >
                {children}
                <a
                  href={`#${id}`}
                  className="absolute -left-6 top-1/2 -translate-y-1/2 opacity-0 group-hover:opacity-100 text-neutral-400 hover:text-primary-500 transition-opacity duration-200"
                  aria-hidden="true"
                >
                  #
                </a>
              </h6>
            );
          },
          // Custom paragraph component
          p: ({ node, children, ...props }) => (
            <p {...props}>{children}</p>
          ),
          // Custom link component (opens in new tab for external links)
          a: ({ node, href, children, ...props }) => {
            const isExternal = href?.startsWith('http');
            return (
              <a
                href={href}
                target={isExternal ? '_blank' : undefined}
                rel={isExternal ? 'noopener noreferrer' : undefined}
                className="text-primary-600 dark:text-primary-400 hover:text-primary-700 dark:hover:text-primary-300 underline decoration-2 underline-offset-2 transition-colors duration-200"
                {...props}
              >
                {children}
                {isExternal && (
                  <svg
                    className="inline-block w-3 h-3 ml-1"
                    fill="none"
                    stroke="currentColor"
                    viewBox="0 0 24 24"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14"
                    />
                  </svg>
                )}
              </a>
            );
          },
          // Custom code block component with syntax highlighting
          code: ({ node, className, children, inline, ...props }: any) => {
            const match = /language-(\w+)/.exec(className || '');
            const language = match ? match[1] : 'text'; // Default to text if no language
            const codeString = String(children).replace(/\n$/, '');

            // Use the inline prop to determine if this is inline code or a block
            if (!inline) {
              return (
                <div className="code-block my-6 rounded-xl overflow-hidden border border-neutral-200 dark:border-neutral-700 shadow-lg">
                  {/* Code header with language and copy button */}
                  <div className="flex items-center justify-between px-4 py-2 bg-neutral-800 dark:bg-neutral-900 border-b border-neutral-700">
                    <div className="flex items-center space-x-2">
                      <div className="flex space-x-1.5">
                        <div className="w-3 h-3 rounded-full bg-red-500" />
                        <div className="w-3 h-3 rounded-full bg-yellow-500" />
                        <div className="w-3 h-3 rounded-full bg-green-500" />
                      </div>
                      <span className="text-xs font-medium text-neutral-400 uppercase ml-2">
                        {language}
                      </span>
                    </div>
                    <button
                      className="flex items-center px-3 py-1.5 text-xs font-medium text-neutral-400 hover:text-white bg-neutral-700/50 hover:bg-neutral-600 rounded-lg transition-all duration-200"
                      onClick={() => {
                        navigator.clipboard.writeText(codeString);
                      }}
                      title="Copy code"
                    >
                      <svg className="w-3.5 h-3.5 mr-1.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z" />
                      </svg>
                      Copy
                    </button>
                  </div>
                  {/* Code content with syntax highlighting */}
                  <pre className="p-4 overflow-x-auto bg-neutral-900 dark:bg-neutral-950">
                    <code className={`language-${language} text-sm font-mono leading-relaxed`}>
                      {codeString.split('\n').map((line, i) => (
                        <div key={i} className="table-row">
                          <span className="table-cell pr-4 text-neutral-500 select-none text-right w-8">
                            {i + 1}
                          </span>
                          <span className="table-cell text-neutral-100">
                            {highlightCode(line, language)}
                          </span>
                        </div>
                      ))}
                    </code>
                  </pre>
                </div>
              );
            }

            // Inline code
            return (
              <code
                className="px-1.5 py-0.5 text-sm bg-neutral-100 dark:bg-neutral-800 text-pink-600 dark:text-pink-400 rounded font-mono"
                {...props}
              >
                {children}
              </code>
            );
          },
          // Custom table component
          table: ({ node, children, ...props }) => (
            <div className="my-6 overflow-x-auto rounded-lg border border-neutral-200 dark:border-neutral-800">
              <table className="min-w-full divide-y divide-neutral-200 dark:divide-neutral-800" {...props}>
                {children}
              </table>
            </div>
          ),
          // Custom table head component
          thead: ({ node, children, ...props }) => (
            <thead className="bg-neutral-50 dark:bg-neutral-900" {...props}>
              {children}
            </thead>
          ),
          // Custom table body component
          tbody: ({ node, children, ...props }) => (
            <tbody className="bg-white dark:bg-neutral-950 divide-y divide-neutral-200 dark:divide-neutral-800" {...props}>
              {children}
            </tbody>
          ),
          // Custom table row component
          tr: ({ node, children, ...props }) => (
            <tr className="hover:bg-neutral-50 dark:hover:bg-neutral-900 transition-colors duration-150" {...props}>
              {children}
            </tr>
          ),
          // Custom table header cell component
          th: ({ node, children, ...props }) => (
            <th
              className="px-4 py-3 text-left text-xs font-semibold text-neutral-900 dark:text-white uppercase tracking-wider"
              {...props}
            >
              {children}
            </th>
          ),
          // Custom table cell component
          td: ({ node, children, ...props }) => (
            <td
              className="px-4 py-3 text-sm text-neutral-700 dark:text-neutral-300"
              {...props}
            >
              {children}
            </td>
          ),
          // Custom blockquote component
          blockquote: ({ node, children, ...props }) => (
            <blockquote
              className="my-6 px-4 py-3 border-l-4 border-primary-500 bg-primary-50 dark:bg-primary-950 rounded-r-lg italic text-neutral-700 dark:text-neutral-300"
              {...props}
            >
              {children}
            </blockquote>
          ),
          // Custom list components
          ul: ({ node, children, ...props }) => (
            <ul className="my-4 space-y-2 list-disc list-inside" {...props}>
              {children}
            </ul>
          ),
          ol: ({ node, children, ...props }) => (
            <ol className="my-4 space-y-2 list-decimal list-inside" {...props}>
              {children}
            </ol>
          ),
          li: ({ node, children, ...props }) => (
            <li className="text-neutral-700 dark:text-neutral-300" {...props}>
              {children}
            </li>
          ),
          // Custom hr component
          hr: ({ node, ...props }) => (
            <hr
              className="my-8 border-t border-neutral-200 dark:border-neutral-800"
              {...props}
            />
          ),
          // Custom image component
          img: ({ node, src, alt, ...props }) => (
            <img
              src={src}
              alt={alt || ''}
              className="my-6 rounded-lg shadow-md"
              {...props}
            />
          ),
        }}
      >
        {markdownContent}
      </ReactMarkdown>
    </div>
  );
}

/**
 * Generate a URL-friendly ID from a heading title
 */
function generateHeadingId(title: string): string {
  return title
    .toLowerCase()
    .replace(/[^\w\s-]/g, '')
    .replace(/\s+/g, '-')
    .replace(/-+/g, '-')
    .trim();
}

/**
 * Extract table of contents from markdown content
 */
function extractTableOfContents(markdown: string): TableOfContentsItem[] {
  const toc: TableOfContentsItem[] = [];
  const headingRegex = /^(#{1,6})\s+(.+)$/gm;
  let match;

  while ((match = headingRegex.exec(markdown)) !== null) {
    const level = match[1].length;
    const title = match[2].trim();
    const id = generateHeadingId(title);

    toc.push({ id, title, level });
  }

  return toc;
}
