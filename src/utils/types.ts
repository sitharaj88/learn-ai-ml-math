/**
 * TypeScript types for the ML/AI Math documentation system
 */

export type Category = 'beginner' | 'intermediate' | 'advanced';

export type CategoryType = Category;

export interface TopicMetadata {
  id: string;
  title: string;
  category: Category;
  order: number;
  description: string;
  prerequisites: string[];
  relatedTopics: string[];
  estimatedReadingTime: string;
  learningObjectives: string[];
  keyConcepts: string[];
  mlApplications: string[];
}

export interface CategoryMetadata {
  id: Category;
  title: string;
  description: string;
  estimatedTime: string;
  topicCount: number;
  totalReadingTime: string;
}

export interface TopicMapping {
  metadata: {
    version: string;
    lastUpdated: string;
    description: string;
    totalTopics: number;
  };
  topics: {
    [key in Category]: TopicMetadata[];
  };
  categories: {
    [key in Category]: CategoryMetadata;
  };
  topicIndex: {
    byId: {
      [topicId: string]: {
        category: Category;
        order: number;
      };
    };
  };
}

export interface NavigationTopic extends TopicMetadata {
  isCompleted?: boolean;
  isLocked?: boolean;
}

export interface TableOfContentsItem {
  id: string;
  title: string;
  level: number;
}

export interface MarkdownContent {
  content: string;
  tableOfContents: TableOfContentsItem[];
}
