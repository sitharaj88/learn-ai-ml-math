/**
 * Topic Page component
 * Displays individual topic content with markdown rendering, navigation, and related topics
 */

import React, { useState, useEffect } from 'react';
import { useParams, Link, useNavigate } from 'react-router-dom';
import MarkdownRenderer from '../components/MarkdownRenderer';
import {
  getTopicById,
  getPrerequisites,
  getRelatedTopics,
  getAdjacentTopics,
} from '../utils/topicData';
import { loadMarkdownWithTOC } from '../utils/markdown';
import type { TopicMetadata, TableOfContentsItem, Category } from '../utils/types';

export default function TopicPage() {
  const { category, topic } = useParams<{ category: Category; topic: string }>();
  const navigate = useNavigate();

  const [topicData, setTopicData] = useState<TopicMetadata | null>(null);
  const [markdownContent, setMarkdownContent] = useState<string>('');
  const [tableOfContents, setTableOfContents] = useState<TableOfContentsItem[]>([]);
  const [prerequisites, setPrerequisites] = useState<TopicMetadata[]>([]);
  const [relatedTopics, setRelatedTopics] = useState<TopicMetadata[]>([]);
  const [adjacentTopics, setAdjacentTopics] = useState<{
    previous: TopicMetadata | null;
    next: TopicMetadata | null;
  }>({ previous: null, next: null });
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadTopicData() {
      if (!category || !topic) {
        setError('Invalid topic URL');
        setIsLoading(false);
        return;
      }

      setIsLoading(true);
      setError(null);

      try {
        // Load topic metadata
        const topicInfo = await getTopicById(topic);
        if (!topicInfo) {
          setError(`Topic "${topic}" not found`);
          setIsLoading(false);
          return;
        }

        // Verify category matches
        if (topicInfo.category !== category) {
          setError(`Topic "${topic}" is not in "${category}" category`);
          setIsLoading(false);
          return;
        }

        setTopicData(topicInfo);

        // Load related data
        const [prereqs, related, adjacent] = await Promise.all([
          getPrerequisites(topicInfo),
          getRelatedTopics(topicInfo),
          getAdjacentTopics(topic),
        ]);

        setPrerequisites(prereqs);
        setRelatedTopics(related);
        setAdjacentTopics(adjacent);

        // Load markdown content
        try {
          const markdownData = await loadMarkdownWithTOC(category, topic);
          setMarkdownContent(markdownData.content);
          setTableOfContents(markdownData.tableOfContents);
        } catch (markdownError) {
          console.error('Error loading markdown:', markdownError);
          setError(`Content for topic "${topic}" is not yet available`);
        }
      } catch (error) {
        console.error('Error loading topic:', error);
        setError('Failed to load topic. Please try again later.');
      } finally {
        setIsLoading(false);
      }
    }

    loadTopicData();
  }, [category, topic]);

  const handleHeadingClick = (id: string) => {
    const element = document.getElementById(id);
    if (element) {
      element.scrollIntoView({ behavior: 'smooth' });
    }
  };

  if (isLoading) {
    return (
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <div className="space-y-4">
          <div className="skeleton h-12 w-3/4 rounded-xl"></div>
          <div className="skeleton h-6 w-1/2 rounded-xl"></div>
          <div className="skeleton h-64 rounded-xl"></div>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <div className="bg-danger-50 dark:bg-danger-950 border border-danger-200 dark:border-danger-800 rounded-xl p-8 text-center">
          <div className="text-4xl mb-4">⚠️</div>
          <h2 className="text-2xl font-bold text-danger-900 dark:text-danger-100 mb-4">Error</h2>
          <p className="text-danger-700 dark:text-danger-300 mb-6">{error}</p>
          <Link
            to={`/${category}`}
            className="btn btn-primary"
          >
            ← Back to {category} topics
          </Link>
        </div>
      </div>
    );
  }

  if (!topicData) {
    return null;
  }

  const getCategoryGradient = (cat: string) => {
    switch (cat) {
      case 'beginner':
        return 'from-emerald-500 to-teal-500';
      case 'intermediate':
        return 'from-blue-500 to-indigo-500';
      case 'advanced':
        return 'from-purple-500 to-pink-500';
      default:
        return 'from-blue-500 to-purple-500';
    }
  };

  const getCategoryBg = (cat: string) => {
    switch (cat) {
      case 'beginner':
        return 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300';
      case 'intermediate':
        return 'bg-blue-100 text-blue-700 dark:bg-blue-900/50 dark:text-blue-300';
      case 'advanced':
        return 'bg-purple-100 text-purple-700 dark:bg-purple-900/50 dark:text-purple-300';
      default:
        return 'bg-blue-100 text-blue-700 dark:bg-blue-900/50 dark:text-blue-300';
    }
  };

  const categoryGradient = getCategoryGradient(topicData.category);

  return (
    <div className="min-h-screen bg-white dark:bg-neutral-950">
      {/* Topic Header - Gradient bar at top */}
      <div className={`h-1 bg-gradient-to-r ${categoryGradient}`} />

      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="flex flex-col lg:flex-row gap-8">
          {/* Main Content */}
          <div className="flex-1 min-w-0">
            {/* Topic Header */}
            <header className="mb-8">
              {/* Breadcrumb */}
              <nav className="flex items-center space-x-2 text-sm mb-6">
                <Link to="/" className="text-neutral-500 hover:text-blue-600 dark:hover:text-blue-400 transition-colors">
                  Home
                </Link>
                <svg className="w-4 h-4 text-neutral-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                </svg>
                <Link to={`/${topicData.category}`} className="text-neutral-500 hover:text-blue-600 dark:hover:text-blue-400 transition-colors capitalize">
                  {topicData.category}
                </Link>
                <svg className="w-4 h-4 text-neutral-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                </svg>
                <span className="text-neutral-900 dark:text-white font-medium truncate">{topicData.title}</span>
              </nav>

              {/* Title and Description */}
              <div className="mb-6">
                <h1 className="text-3xl md:text-4xl font-bold text-neutral-900 dark:text-white mb-4">
                  {topicData.title}
                </h1>
                <p className="text-lg text-neutral-600 dark:text-neutral-400">
                  {topicData.description}
                </p>
              </div>

              {/* Metadata */}
              <div className="flex flex-wrap gap-4 mb-6">
                <div className="flex items-center space-x-2 px-4 py-2 bg-neutral-100 dark:bg-neutral-800 rounded-lg">
                  <svg className="w-4 h-4 text-neutral-500 dark:text-neutral-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                  <span className="text-sm text-neutral-700 dark:text-neutral-300">
                    {topicData.estimatedReadingTime}
                  </span>
                </div>

                <div className="flex items-center space-x-2 px-4 py-2 rounded-lg">
                  <span className={`px-3 py-1 text-xs font-semibold rounded-full capitalize ${getCategoryBg(topicData.category)}`}>
                    {topicData.category}
                  </span>
                </div>

                {prerequisites.length > 0 && (
                  <div className="flex items-center space-x-2 px-4 py-2 bg-neutral-100 dark:bg-neutral-800 rounded-lg">
                    <svg className="w-4 h-4 text-neutral-500 dark:text-neutral-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13.828 10.172a4 4 0 00-5.656 0l-4 4a4 4 0 105.656 5.656l1.102-1.101m-.758-4.899a4 4 0 005.656 0l4-4a4 4 0 00-5.656-5.656l-1.1 1.1" />
                    </svg>
                    <span className="text-sm text-neutral-700 dark:text-neutral-300">
                      {prerequisites.length} prerequisite(s)
                    </span>
                  </div>
                )}
              </div>

              {/* Prerequisites */}
              {prerequisites.length > 0 && (
                <div className="mb-6">
                  <h3 className="text-sm font-semibold text-neutral-500 dark:text-neutral-400 uppercase tracking-wide mb-3">
                    Prerequisites
                  </h3>
                  <div className="flex flex-wrap gap-2">
                    {prerequisites.map((prereq) => (
                      <Link
                        key={prereq.id}
                        to={`/${prereq.category}/${prereq.id}`}
                        className="inline-flex items-center px-3 py-1.5 bg-neutral-100 dark:bg-neutral-800 text-neutral-700 dark:text-neutral-300 rounded-lg hover:bg-neutral-200 dark:hover:bg-neutral-700 transition-colors duration-200 text-sm"
                      >
                        <span className="mr-1">📚</span>
                        {prereq.title}
                      </Link>
                    ))}
                  </div>
                </div>
              )}
            </header>

            {/* Topic Content */}
            <main className="prose max-w-none">
              {markdownContent ? (
                <MarkdownRenderer
                  content={markdownContent}
                  onHeadingClick={handleHeadingClick}
                  onTOCUpdate={setTableOfContents}
                />
              ) : (
                <div className="bg-warning-50 dark:bg-warning-950 border border-warning-200 dark:border-warning-800 rounded-xl p-8 text-center">
                  <div className="text-4xl mb-4">📝</div>
                  <h3 className="text-xl font-bold text-warning-900 dark:text-warning-100 mb-2">
                    Content Coming Soon
                  </h3>
                  <p className="text-warning-700 dark:text-warning-300">
                    Content for this topic is not yet available. Please check back later.
                  </p>
                </div>
              )}

              {/* Learning Objectives */}
              {topicData.learningObjectives.length > 0 && (
                <section className="mt-8 mb-8 p-6 bg-success-50 dark:bg-success-950 border border-success-200 dark:border-success-800 rounded-xl">
                  <h3 className="text-xl font-bold text-success-900 dark:text-success-100 mb-4 flex items-center">
                    <svg className="w-6 h-6 mr-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                    </svg>
                    Learning Objectives
                  </h3>
                  <ul className="space-y-2">
                    {topicData.learningObjectives.map((objective, index) => (
                      <li key={index} className="flex items-start text-success-800 dark:text-success-200">
                        <svg className="w-5 h-5 mr-2 mt-0.5 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                        </svg>
                        {objective}
                      </li>
                    ))}
                  </ul>
                </section>
              )}

              {/* ML/AI Applications */}
              {topicData.mlApplications.length > 0 && (
                <section className="mt-8 mb-8">
                  <h3 className="text-2xl font-bold text-neutral-900 dark:text-white mb-4 flex items-center">
                    <svg className="w-6 h-6 mr-2 text-primary-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9.75 17L9 20l-1 1h8l-1-1-.75-3M3 13h18M5 17h14a2 2 0 002-2V5a2 2 0 00-2-2H5a2 2 0 00-2 2v10a2 2 0 002 2z" />
                    </svg>
                    ML/AI Applications
                  </h3>
                  <div className="grid md:grid-cols-2 gap-4">
                    {topicData.mlApplications.map((app, index) => (
                      <div
                        key={index}
                        className="p-4 bg-neutral-50 dark:bg-neutral-900 border border-neutral-200 dark:border-neutral-800 rounded-lg"
                      >
                        <div className="flex items-start">
                          <div className="w-8 h-8 flex items-center justify-center rounded-lg bg-primary-100 dark:bg-primary-900 text-primary-600 dark:text-primary-400 mr-3 flex-shrink-0">
                            <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
                            </svg>
                          </div>
                          <span className="text-neutral-700 dark:text-neutral-300">{app}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </section>
              )}
            </main>
          </div>

          {/* Sidebar - Table of Contents */}
          <aside className="hidden lg:block w-72 flex-shrink-0">
            <div className="sticky top-24">
              {tableOfContents.length > 0 && (
                <div className="bg-white dark:bg-neutral-950 rounded-xl shadow-md border border-neutral-200 dark:border-neutral-800 p-4">
                  <h3 className="text-sm font-semibold text-neutral-500 dark:text-neutral-400 uppercase tracking-wide mb-4">
                    Table of Contents
                  </h3>
                  <nav className="space-y-2">
                    {tableOfContents.map((item) => (
                      <button
                        key={item.id}
                        onClick={() => handleHeadingClick(item.id)}
                        className={`
                          toc-item block text-left w-full text-sm transition-colors duration-200
                          ${item.level === 2 ? 'toc-item-sub' : ''}
                        `}
                      >
                        {item.title}
                      </button>
                    ))}
                  </nav>
                </div>
              )}
            </div>
          </aside>
        </div>

        {/* Related Topics */}
        {relatedTopics.length > 0 && (
          <section className="mt-12 mb-12">
            <h3 className="text-2xl font-bold text-neutral-900 dark:text-white mb-6">
              Related Topics
            </h3>
            <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
              {relatedTopics.map((related) => (
                <Link
                  key={related.id}
                  to={`/${related.category}/${related.id}`}
                  className="card-hover group bg-white dark:bg-neutral-950 rounded-xl shadow-md overflow-hidden border border-neutral-200 dark:border-neutral-800"
                >
                  <div className="p-6">
                    <div className="flex items-start justify-between mb-2">
                      <h4 className="text-lg font-bold text-neutral-900 dark:text-white group-hover:text-primary-600 dark:group-hover:text-primary-400 transition-colors">
                        {related.title}
                      </h4>
                      <span className={`px-3 py-1 text-xs font-semibold rounded-full capitalize ${getCategoryBg(related.category)}`}>
                        {related.category}
                      </span>
                    </div>
                    <p className="text-sm text-neutral-600 dark:text-neutral-400 line-clamp-2">
                      {related.description}
                    </p>
                  </div>
                </Link>
              ))}
            </div>
          </section>
        )}

        {/* Navigation */}
        <nav className="flex flex-col sm:flex-row gap-4 mb-12">
          {adjacentTopics.previous && (
            <Link
              to={`/${adjacentTopics.previous.category}/${adjacentTopics.previous.id}`}
              className="flex-1 card-hover bg-white dark:bg-neutral-950 rounded-xl shadow-md border border-neutral-200 dark:border-neutral-800 p-6 text-left"
            >
              <div className="flex items-center text-sm text-neutral-500 dark:text-neutral-400 mb-2">
                <svg className="w-4 h-4 mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
                </svg>
                Previous
              </div>
              <div className="font-semibold text-neutral-900 dark:text-white">
                {adjacentTopics.previous.title}
              </div>
            </Link>
          )}

          <Link
            to={`/${topicData.category}`}
            className="flex-1 card-hover bg-neutral-100 dark:bg-neutral-900 rounded-xl p-6 text-center"
          >
            <div className="flex items-center justify-center text-sm text-neutral-500 dark:text-neutral-400 mb-2">
              <svg className="w-4 h-4 mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 10l7-7m0 0l7 7m-7-7v18" />
              </svg>
              Back to {topicData.category} topics
            </div>
          </Link>

          {adjacentTopics.next && (
            <Link
              to={`/${adjacentTopics.next.category}/${adjacentTopics.next.id}`}
              className="flex-1 card-hover bg-white dark:bg-neutral-950 rounded-xl shadow-md border border-neutral-200 dark:border-neutral-800 p-6 text-right"
            >
              <div className="flex items-center justify-end text-sm text-neutral-500 dark:text-neutral-400 mb-2">
                Next
                <svg className="w-4 h-4 ml-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                </svg>
              </div>
              <div className="font-semibold text-neutral-900 dark:text-white">
                {adjacentTopics.next.title}
              </div>
            </Link>
          )}
        </nav>
      </div>
    </div>
  );
}
