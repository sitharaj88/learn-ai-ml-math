/**
 * Utility functions for working with topic data from TOPIC_MAPPING.json
 */

import type {
  TopicMetadata,
  CategoryMetadata,
  Category,
  NavigationTopic,
  TopicMapping,
} from './types';

// Cache the imported topic mapping
let topicMappingCache: TopicMapping | null = null;

/**
 * Import and parse TOPIC_MAPPING.json
 */
export async function getTopicMapping(): Promise<TopicMapping | null> {
  if (topicMappingCache) {
    return topicMappingCache;
  }

  try {
    // Use import.meta.env.BASE_URL to handle GitHub Pages base path
    const baseUrl = import.meta.env.BASE_URL || '/';
    const response = await fetch(`${baseUrl}TOPIC_MAPPING.json`);
    if (!response.ok) {
      throw new Error(`Failed to load topic mapping: ${response.statusText}`);
    }
    topicMappingCache = await response.json();
    return topicMappingCache;
  } catch (error) {
    console.error('Error loading topic mapping:', error);
    throw error;
  }
}

/**
 * Get all topics for a specific category
 */
export async function getTopicsByCategory(category: Category): Promise<TopicMetadata[]> {
  try {
    const mapping = await getTopicMapping();
    if (!mapping) return [];
    return mapping.topics[category] || [];
  } catch (error) {
    console.error(`Error getting topics for category ${category}:`, error);
    return [];
  }
}

/**
 * Get a topic by its ID
 */
export async function getTopicById(topicId: string): Promise<TopicMetadata | null> {
  try {
    const mapping = await getTopicMapping();
    if (!mapping) return null;

    // Find the topic across all categories
    for (const category of ['beginner', 'intermediate', 'advanced'] as Category[]) {
      const topic = mapping.topics[category].find(t => t.id === topicId);
      if (topic) {
        return topic;
      }
    }

    return null;
  } catch (error) {
    console.error(`Error getting topic by ID ${topicId}:`, error);
    return null;
  }
}

/**
 * Get the category and order for a topic by ID
 */
export async function getTopicIndex(topicId: string): Promise<{ category: Category; order: number } | null> {
  try {
    const mapping = await getTopicMapping();
    if (!mapping) return null;
    return mapping.topicIndex.byId[topicId] || null;
  } catch (error) {
    console.error(`Error getting topic index for ${topicId}:`, error);
    return null;
  }
}

/**
 * Get prerequisites for a topic (returns full topic objects)
 */
export async function getPrerequisites(topic: TopicMetadata): Promise<TopicMetadata[]> {
  try {
    if (!topic.prerequisites || topic.prerequisites.length === 0) {
      return [];
    }

    const prerequisites: TopicMetadata[] = [];
    for (const prereqId of topic.prerequisites) {
      const prereqTopic = await getTopicById(prereqId);
      if (prereqTopic) {
        prerequisites.push(prereqTopic);
      }
    }

    return prerequisites;
  } catch (error) {
    console.error(`Error getting prerequisites for topic ${topic.id}:`, error);
    return [];
  }
}

/**
 * Get related topics for a topic (returns full topic objects)
 */
export async function getRelatedTopics(topic: TopicMetadata): Promise<TopicMetadata[]> {
  try {
    if (!topic.relatedTopics || topic.relatedTopics.length === 0) {
      return [];
    }

    const related: TopicMetadata[] = [];
    for (const relatedId of topic.relatedTopics) {
      const relatedTopic = await getTopicById(relatedId);
      if (relatedTopic) {
        related.push(relatedTopic);
      }
    }

    return related;
  } catch (error) {
    console.error(`Error getting related topics for topic ${topic.id}:`, error);
    return [];
  }
}

/**
 * Get category metadata
 */
export async function getCategoryMetadata(category: Category): Promise<CategoryMetadata | null> {
  try {
    const mapping = await getTopicMapping();
    if (!mapping) return null;
    return mapping.categories[category] || null;
  } catch (error) {
    console.error(`Error getting category metadata for ${category}:`, error);
    return null;
  }
}

/**
 * Get all category metadata
 */
export async function getAllCategories(): Promise<CategoryMetadata[]> {
  try {
    const mapping = await getTopicMapping();
    if (!mapping) return [];
    return Object.values(mapping.categories);
  } catch (error) {
    console.error('Error getting all categories:', error);
    return [];
  }
}

/**
 * Calculate total reading time for a category
 * This parses the estimatedReadingTime strings and sums them up
 */
export async function calculateCategoryReadingTime(category: Category): Promise<string> {
  try {
    const topics = await getTopicsByCategory(category);
    let totalHours = 0;

    for (const topic of topics) {
      const hours = parseReadingTime(topic.estimatedReadingTime);
      totalHours += hours;
    }

    return `${totalHours} hours`;
  } catch (error) {
    console.error(`Error calculating reading time for category ${category}:`, error);
    return '0 hours';
  }
}

/**
 * Parse reading time string (e.g., "4 hours", "5 hours") to number of hours
 */
function parseReadingTime(timeString: string): number {
  const match = timeString.match(/(\d+)\s*hours?/i);
  if (match) {
    return parseInt(match[1], 10);
  }
  return 0;
}

/**
 * Get navigation topics for sidebar with completion/lock status
 */
export async function getNavigationTopics(category?: Category): Promise<NavigationTopic[]> {
  try {
    const mapping = await getTopicMapping();
    if (!mapping) return [];
    const topics: NavigationTopic[] = [];

    const categoriesToInclude = category ? [category] : ['beginner', 'intermediate', 'advanced'] as Category[];

    for (const cat of categoriesToInclude) {
      const categoryTopics = mapping.topics[cat];
      for (const topic of categoryTopics) {
        // Check if prerequisites are met (simplified - in a real app, this would track user progress)
        const isLocked = topic.prerequisites.length > 0; // Simplified logic

        topics.push({
          ...topic,
          isCompleted: false,
          isLocked,
        });
      }
    }

    return topics;
  } catch (error) {
    console.error('Error getting navigation topics:', error);
    return [];
  }
}

/**
 * Get previous and next topics for navigation
 */
export async function getAdjacentTopics(topicId: string): Promise<{
  previous: TopicMetadata | null;
  next: TopicMetadata | null;
}> {
  try {
    const topicIndex = await getTopicIndex(topicId);

    if (!topicIndex) {
      return { previous: null, next: null };
    }

    const categoryTopics = await getTopicsByCategory(topicIndex.category);
    const currentIndex = topicIndex.order - 1; // order is 1-based

    const previous = currentIndex > 0 ? categoryTopics[currentIndex - 1] : null;
    const next = currentIndex < categoryTopics.length - 1 ? categoryTopics[currentIndex + 1] : null;

    return { previous, next };
  } catch (error) {
    console.error(`Error getting adjacent topics for ${topicId}:`, error);
    return { previous: null, next: null };
  }
}

/**
 * Get featured topics (first topic from each category)
 */
export async function getFeaturedTopics(): Promise<TopicMetadata[]> {
  try {
    const mapping = await getTopicMapping();
    if (!mapping) return [];
    const featured: TopicMetadata[] = [];

    for (const category of ['beginner', 'intermediate', 'advanced'] as Category[]) {
      const topics = mapping.topics[category];
      if (topics.length > 0) {
        featured.push(topics[0]);
      }
    }

    return featured;
  } catch (error) {
    console.error('Error getting featured topics:', error);
    return [];
  }
}

/**
 * Get suggested learning path for a category
 * Returns topics in order, with prerequisite information
 */
export async function getLearningPath(category: Category): Promise<{
  topics: TopicMetadata[];
  hasPrerequisites: boolean;
}> {
  try {
    const topics = await getTopicsByCategory(category);

    // Sort by order
    const sortedTopics = [...topics].sort((a, b) => a.order - b.order);

    // Check if any topic has prerequisites
    const hasPrerequisites = sortedTopics.some(t => t.prerequisites.length > 0);

    return {
      topics: sortedTopics,
      hasPrerequisites,
    };
  } catch (error) {
    console.error(`Error getting learning path for category ${category}:`, error);
    return { topics: [], hasPrerequisites: false };
  }
}

/**
 * Get total reading time across all categories
 */
export async function getTotalReadingTime(): Promise<string> {
  try {
    const mapping = await getTopicMapping();
    if (!mapping) return '0 hours';
    let totalHours = 0;

    for (const category of ['beginner', 'intermediate', 'advanced'] as Category[]) {
      const topics = mapping.topics[category];
      for (const topic of topics) {
        const hours = parseReadingTime(topic.estimatedReadingTime);
        totalHours += hours;
      }
    }

    return `${totalHours} hours`;
  } catch (error) {
    console.error('Error calculating total reading time:', error);
    return '0 hours';
  }
}

/**
 * Get total topic count
 */
export async function getTotalTopicCount(): Promise<number> {
  try {
    const mapping = await getTopicMapping();
    if (!mapping) return 0;
    return mapping.metadata.totalTopics;
  } catch (error) {
    console.error('Error getting total topic count:', error);
    return 0;
  }
}

/**
 * Search topics by title or description
 */
export async function searchTopics(query: string): Promise<TopicMetadata[]> {
  try {
    const mapping = await getTopicMapping();
    if (!mapping) return [];
    const results: TopicMetadata[] = [];
    const lowerQuery = query.toLowerCase();

    for (const category of ['beginner', 'intermediate', 'advanced'] as Category[]) {
      const topics = mapping.topics[category];
      for (const topic of topics) {
        if (
          topic.title.toLowerCase().includes(lowerQuery) ||
          topic.description.toLowerCase().includes(lowerQuery) ||
          topic.keyConcepts.some(concept => concept.toLowerCase().includes(lowerQuery))
        ) {
          results.push(topic);
        }
      }
    }

    return results;
  } catch (error) {
    console.error(`Error searching topics for query "${query}":`, error);
    return [];
  }
}
