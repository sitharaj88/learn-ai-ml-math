/**
 * Intermediate Category Page component
 * Displays all topics in intermediate category with descriptions, key concepts, and ML applications
 */

import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import {
  getTopicsByCategory,
  getCategoryMetadata,
  getLearningPath,
} from '../../utils/topicData';
import type { TopicMetadata, CategoryMetadata, Category } from '../../utils/types';

const CATEGORY: Category = 'intermediate';

export default function IntermediateCategoryPage() {
  const [topics, setTopics] = useState<TopicMetadata[]>([]);
  const [metadata, setMetadata] = useState<CategoryMetadata | null>(null);
  const [learningPath, setLearningPath] = useState<{ topics: TopicMetadata[]; hasPrerequisites: boolean }>({
    topics: [],
    hasPrerequisites: false,
  });
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    async function loadData() {
      setIsLoading(true);
      try {
        const [categoryTopics, categoryMetadata, path] = await Promise.all([
          getTopicsByCategory(CATEGORY),
          getCategoryMetadata(CATEGORY),
          getLearningPath(CATEGORY),
        ]);

        setTopics(categoryTopics);
        setMetadata(categoryMetadata);
        setLearningPath(path);
      } catch (error) {
        console.error(`Error loading ${CATEGORY} category:`, error);
      } finally {
        setIsLoading(false);
      }
    }

    loadData();
  }, []);

  if (isLoading) {
    return (
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <div className="space-y-4">
          {[...Array(3)].map((_, i) => (
            <div key={i} className="skeleton h-32 rounded-xl"></div>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen">
      {/* Category Header */}
      <section className="relative overflow-hidden bg-gradient-to-br from-secondary-50 via-white to-accent-50 dark:from-neutral-950 dark:via-neutral-900 dark:to-neutral-950 py-16 md:py-24">
        <div className="absolute inset-0 overflow-hidden">
          <div className="absolute -top-20 -right-20 w-64 h-64 bg-secondary-200 dark:bg-secondary-900 rounded-full opacity-20 blur-3xl animate-float"></div>
          <div className="absolute -bottom-20 -left-20 w-64 h-64 bg-accent-200 dark:bg-accent-900 rounded-full opacity-20 blur-3xl animate-float" style={{ animationDelay: '1s' }}></div>
        </div>

        <div className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex items-center mb-6">
            <div className="w-16 h-16 flex items-center justify-center rounded-2xl bg-gradient-to-br from-secondary-500 to-secondary-600 shadow-lg">
              <span className="text-3xl">📖</span>
            </div>
          </div>

          <h1 className="text-4xl md:text-5xl font-bold text-neutral-900 dark:text-white mb-4">
            {metadata?.title || 'Intermediate Topics'}
          </h1>
          <p className="text-lg text-neutral-600 dark:text-neutral-400 max-w-3xl mb-8">
            {metadata?.description || 'Advanced topics and practical applications for ML/AI'}
          </p>

          {metadata && (
            <div className="flex flex-wrap gap-6">
              <div className="flex items-center space-x-2">
                <div className="w-10 h-10 flex items-center justify-center rounded-lg bg-secondary-100 dark:bg-secondary-900 text-secondary-600 dark:text-secondary-400">
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10" />
                  </svg>
                </div>
                <div>
                  <div className="text-sm text-neutral-500 dark:text-neutral-400">Topics</div>
                  <div className="text-lg font-semibold text-neutral-900 dark:text-white">{metadata.topicCount}</div>
                </div>
              </div>

              <div className="flex items-center space-x-2">
                <div className="w-10 h-10 flex items-center justify-center rounded-lg bg-accent-100 dark:bg-accent-900 text-accent-600 dark:text-accent-400">
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                </div>
                <div>
                  <div className="text-sm text-neutral-500 dark:text-neutral-400">Reading Time</div>
                  <div className="text-lg font-semibold text-neutral-900 dark:text-white">{metadata.totalReadingTime}</div>
                </div>
              </div>

              <div className="flex items-center space-x-2">
                <div className="w-10 h-10 flex items-center justify-center rounded-lg bg-primary-100 dark:bg-primary-900 text-primary-600 dark:text-primary-400">
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 7V3m8 4V3m-9 8h10M5 21h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2v12a2 2 0 002 2z" />
                  </svg>
                </div>
                <div>
                  <div className="text-sm text-neutral-500 dark:text-neutral-400">Estimated</div>
                  <div className="text-lg font-semibold text-neutral-900 dark:text-white">{metadata.estimatedTime}</div>
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Learning Path Section */}
      {learningPath.hasPrerequisites && (
        <section className="py-16 bg-white dark:bg-neutral-950">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
            <div className="text-center mb-12">
              <h2 className="text-3xl font-bold text-neutral-900 dark:text-white mb-4">
                Suggested Learning Path
              </h2>
              <p className="text-neutral-600 dark:text-neutral-400 max-w-2xl mx-auto">
                Topics are ordered to build upon previous concepts. Complete topics in order
                for best learning experience.
              </p>
            </div>

            <div className="max-w-4xl mx-auto">
              <div className="relative">
                {/* Connecting line */}
                <div className="absolute left-8 top-0 bottom-0 w-0.5 bg-gradient-to-b from-secondary-500 to-accent-500 hidden md:block"></div>

                <div className="space-y-8">
                  {learningPath.topics.map((topic, index) => (
                    <div key={topic.id} className="relative flex items-start md:pl-16">
                      {/* Step number circle */}
                      <div className="absolute left-0 md:left-6 w-4 h-4 rounded-full bg-secondary-500 border-4 border-white dark:border-neutral-950 shadow-md"></div>

                      <Link
                        to={`/${CATEGORY}/${topic.id}`}
                        className="card-hover flex-1 bg-neutral-50 dark:bg-neutral-900 rounded-xl p-6 border border-neutral-200 dark:border-neutral-800"
                      >
                        <div className="flex items-start justify-between mb-2">
                          <h3 className="text-lg font-bold text-neutral-900 dark:text-white">
                            {topic.title}
                          </h3>
                          <span className="badge badge-secondary">Step {index + 1}</span>
                        </div>
                        {topic.prerequisites.length > 0 && (
                          <div className="flex items-center text-sm text-neutral-500 dark:text-neutral-400 mt-2">
                            <svg className="w-4 h-4 mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13.828 10.172a4 4 0 00-5.656 0l-4 4a4 4 0 105.656 5.656l1.102-1.101m-.758-4.899a4 4 0 005.656 0l4-4a4 4 0 00-5.656-5.656l-1.1 1.1" />
                            </svg>
                            Requires {topic.prerequisites.length} prerequisite(s)
                          </div>
                        )}
                      </Link>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* All Topics Section */}
      <section className="py-16 bg-neutral-50 dark:bg-neutral-900">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="text-center mb-12">
            <h2 className="text-3xl font-bold text-neutral-900 dark:text-white mb-4">
              All Topics
            </h2>
            <p className="text-neutral-600 dark:text-neutral-400 max-w-2xl mx-auto">
              Explore all topics in this category
            </p>
          </div>

          <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
            {topics.map((topic) => (
              <Link
                key={topic.id}
                to={`/${CATEGORY}/${topic.id}`}
                className="card-hover group bg-white dark:bg-neutral-950 rounded-xl shadow-md overflow-hidden border border-neutral-200 dark:border-neutral-800"
              >
                <div className="p-6">
                  <div className="flex items-start justify-between mb-3">
                    <h3 className="text-lg font-bold text-neutral-900 dark:text-white group-hover:text-secondary-600 dark:group-hover:text-secondary-400 transition-colors">
                      {topic.title}
                    </h3>
                    <span className="text-xs font-medium text-neutral-400 dark:text-neutral-500">
                      #{topic.order}
                    </span>
                  </div>

                  <p className="text-sm text-neutral-600 dark:text-neutral-400 mb-4 line-clamp-2">
                    {topic.description}
                  </p>

                  <div className="space-y-3 mb-4">
                    <div>
                      <h4 className="text-xs font-semibold text-neutral-500 dark:text-neutral-400 uppercase tracking-wide mb-2">
                        Key Concepts
                      </h4>
                      <ul className="space-y-1">
                        {topic.keyConcepts.slice(0, 3).map((concept: string, index: number) => (
                          <li key={index} className="text-xs text-neutral-600 dark:text-neutral-400 flex items-start">
                            <span className="text-secondary-500 mr-2">•</span>
                            <span className="line-clamp-1">{concept}</span>
                          </li>
                        ))}
                        {topic.keyConcepts.length > 3 && (
                          <li className="text-xs text-neutral-400 dark:text-neutral-500">
                            +{topic.keyConcepts.length - 3} more
                          </li>
                        )}
                      </ul>
                    </div>

                    <div>
                      <h4 className="text-xs font-semibold text-neutral-500 dark:text-neutral-400 uppercase tracking-wide mb-2">
                        ML/AI Applications
                      </h4>
                      <ul className="space-y-1">
                        {topic.mlApplications.slice(0, 2).map((app: string, index: number) => (
                          <li key={index} className="text-xs text-neutral-600 dark:text-neutral-400 flex items-start">
                            <span className="text-accent-500 mr-2">•</span>
                            <span className="line-clamp-1">{app}</span>
                          </li>
                        ))}
                        {topic.mlApplications.length > 2 && (
                          <li className="text-xs text-neutral-400 dark:text-neutral-500">
                            +{topic.mlApplications.length - 2} more
                          </li>
                        )}
                      </ul>
                    </div>
                  </div>

                  <div className="flex items-center justify-between pt-4 border-t border-neutral-200 dark:border-neutral-800">
                    <div className="flex items-center space-x-3 text-xs text-neutral-500 dark:text-neutral-400">
                      <span className="flex items-center" title="Estimated reading time">
                        <svg className="w-3 h-3 mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
                        </svg>
                        {topic.estimatedReadingTime}
                      </span>
                      {topic.prerequisites.length > 0 && (
                        <span className="flex items-center" title="Has prerequisites">
                          <svg className="w-3 h-3 mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13.828 10.172a4 4 0 00-5.656 0l-4 4a4 4 0 105.656 5.656l1.102-1.101m-.758-4.899a4 4 0 005.656 0l4-4a4 4 0 00-5.656-5.656l-1.1 1.1" />
                          </svg>
                          {topic.prerequisites.length} prerequisite(s)
                        </span>
                      )}
                    </div>
                    <span className="text-sm font-medium text-secondary-600 dark:text-secondary-400 group-hover:text-secondary-700 dark:group-hover:text-secondary-300 transition-colors">
                      View Topic →
                    </span>
                  </div>
                </div>
              </Link>
            ))}
          </div>
        </div>
      </section>

      {/* Navigation */}
      <section className="py-8 bg-white dark:bg-neutral-950">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <Link
            to="/"
            className="inline-flex items-center text-neutral-600 dark:text-neutral-400 hover:text-secondary-600 dark:hover:text-secondary-400 transition-colors duration-200"
          >
            <svg className="w-5 h-5 mr-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 19l-7-7m0 0l7-7m-7 7h18" />
            </svg>
            Back to Home
          </Link>
        </div>
      </section>
    </div>
  );
}
