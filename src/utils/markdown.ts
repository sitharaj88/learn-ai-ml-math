/**
 * Utility functions for loading and parsing markdown content
 */

import type { TableOfContentsItem, MarkdownContent } from './types';

/**
 * Load markdown content from a file path
 * This is a client-side utility that expects markdown files to be served statically
 */
export async function loadMarkdownContent(category: string, topicId: string): Promise<string> {
  try {
    // Use import.meta.env.BASE_URL to handle GitHub Pages base path
    const baseUrl = import.meta.env.BASE_URL || '/';
    const response = await fetch(`${baseUrl}content/${category}/${topicId}.md`);
    if (!response.ok) {
      throw new Error(`Failed to load markdown: ${response.statusText}`);
    }
    return await response.text();
  } catch (error) {
    console.error(`Error loading markdown for ${category}/${topicId}:`, error);
    throw error;
  }
}

/**
 * Extract table of contents from markdown content
 * Parses headings (h1-h6) and creates a TOC structure
 */
export function extractTableOfContents(markdown: string): TableOfContentsItem[] {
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
 * Parse markdown content and extract metadata
 * This function extracts YAML-like frontmatter if present
 */
export function parseMarkdownMetadata(markdown: string): {
  metadata: Record<string, any>;
  content: string;
} {
  const frontmatterRegex = /^---\n([\s\S]*?)\n---\n([\s\S]*)$/;
  const match = markdown.match(frontmatterRegex);

  if (match) {
    const metadataStr = match[1];
    const content = match[2];
    const metadata: Record<string, any> = {};

    // Simple YAML-like parser
    const lines = metadataStr.split('\n');
    for (const line of lines) {
      const colonIndex = line.indexOf(':');
      if (colonIndex > 0) {
        const key = line.slice(0, colonIndex).trim();
        const value = line.slice(colonIndex + 1).trim();

        // Handle different value types
        if (value.startsWith('"') && value.endsWith('"')) {
          metadata[key] = value.slice(1, -1);
        } else if (value === 'true') {
          metadata[key] = true;
        } else if (value === 'false') {
          metadata[key] = false;
        } else if (!isNaN(Number(value))) {
          metadata[key] = Number(value);
        } else if (value.startsWith('[') && value.endsWith(']')) {
          metadata[key] = value.slice(1, -1).split(',').map(v => v.trim());
        } else {
          metadata[key] = value;
        }
      }
    }

    return { metadata, content };
  }

  return { metadata: {}, content: markdown };
}

/**
 * Load markdown content with table of contents
 */
export async function loadMarkdownWithTOC(
  category: string,
  topicId: string
): Promise<MarkdownContent> {
  try {
    const rawContent = await loadMarkdownContent(category, topicId);
    // Strip frontmatter before processing
    const { content } = parseMarkdownMetadata(rawContent);
    const tableOfContents = extractTableOfContents(content);

    return { content, tableOfContents };
  } catch (error) {
    console.error(`Error loading markdown with TOC for ${category}/${topicId}:`, error);
    throw error;
  }
}

/**
 * Get reading time estimate from markdown content
 * Approximates reading time based on word count (200 words per minute)
 */
export function calculateReadingTime(markdown: string): string {
  // Remove code blocks for more accurate word count
  const withoutCodeBlocks = markdown.replace(/```[\s\S]*?```/g, '');

  // Count words (split by whitespace)
  const words = withoutCodeBlocks.trim().split(/\s+/).filter(w => w.length > 0);
  const wordCount = words.length;

  // Calculate reading time (200 words per minute)
  const minutes = Math.ceil(wordCount / 200);

  if (minutes < 60) {
    return `${minutes} minutes`;
  }

  const hours = Math.floor(minutes / 60);
  const remainingMinutes = minutes % 60;

  return remainingMinutes > 0 ? `${hours}h ${remainingMinutes}m` : `${hours} hours`;
}

/**
 * Extract code blocks from markdown
 */
export function extractCodeBlocks(markdown: string): Array<{
  language: string;
  code: string;
}> {
  const codeBlocks: Array<{ language: string; code: string }> = [];
  const codeBlockRegex = /```(\w+)?\n([\s\S]*?)```/g;
  let match;

  while ((match = codeBlockRegex.exec(markdown)) !== null) {
    codeBlocks.push({
      language: match[1] || 'text',
      code: match[2],
    });
  }

  return codeBlocks;
}

/**
 * Extract inline math expressions from markdown
 */
export function extractMathExpressions(markdown: string): {
  inline: string[];
  display: string[];
} {
  const inline: string[] = [];
  const display: string[] = [];

  // Extract display math ($$...$$)
  const displayRegex = /\$\$([\s\S]*?)\$\$/g;
  let match;
  while ((match = displayRegex.exec(markdown)) !== null) {
    display.push(match[1].trim());
  }

  // Extract inline math ($...$)
  const inlineRegex = /\$([^$\n]+?)\$/g;
  while ((match = inlineRegex.exec(markdown)) !== null) {
    inline.push(match[1].trim());
  }

  return { inline, display };
}

/**
 * Check if markdown file exists
 */
export async function markdownFileExists(category: string, topicId: string): Promise<boolean> {
  try {
    const baseUrl = import.meta.env.BASE_URL || '/';
    const response = await fetch(`${baseUrl}content/${category}/${topicId}.md`, {
      method: 'HEAD',
    });
    return response.ok;
  } catch {
    return false;
  }
}

/**
 * Get all markdown files for a category
 * Note: This is a client-side utility and may have limitations
 * depending on how files are served
 */
export async function getMarkdownFilesForCategory(
  category: string
): Promise<string[]> {
  try {
    // This assumes a manifest or index file exists
    // In a real implementation, you might need a backend endpoint
    // or a pre-generated index file
    const response = await fetch(`/content/${category}/index.json`);
    if (!response.ok) {
      return [];
    }
    return await response.json();
  } catch {
    return [];
  }
}

/**
 * Sanitize markdown content (basic sanitization)
 * This is a basic implementation - for production, use a proper sanitizer
 */
export function sanitizeMarkdown(markdown: string): string {
  // Remove potentially dangerous HTML tags
  const dangerousTags = ['<script', '</script>', '<iframe', '</iframe>', '<object', '</object>'];
  let sanitized = markdown;

  for (const tag of dangerousTags) {
    sanitized = sanitized.replace(new RegExp(tag, 'gi'), '');
  }

  return sanitized;
}

/**
 * Preprocess markdown before rendering
 * This can include custom transformations, replacements, etc.
 */
export function preprocessMarkdown(markdown: string): string {
  let processed = markdown;

  // Replace custom syntax if needed
  // Example: Replace [[internal-link]] with actual links
  processed = processed.replace(
    /\[\[([^\]]+)\]\]/g,
    (match, content) => {
      // This is a placeholder for custom link processing
      return match;
    }
  );

  // Add custom classes to code blocks if needed
  processed = processed.replace(
    /```(\w+)?/g,
    (match, lang) => `\`\`\`${lang || 'text'}`
  );

  return processed;
}
