/**
 * Sidebar component with dynamic topic navigation
 * Works on both mobile (slide-in) and desktop (collapsible)
 */

import React, { useState, useEffect } from 'react';
import { Link, useLocation } from 'react-router-dom';
import {
  getNavigationTopics,
  getCategoryMetadata,
} from '../utils/topicData';
import type { Category, NavigationTopic } from '../utils/types';

interface CategorySection {
  category: Category;
  metadata: {
    title: string;
    description: string;
    topicCount: number;
  } | null;
  topics: NavigationTopic[];
  isExpanded: boolean;
}

interface SidebarProps {
  isOpen?: boolean;
  onClose?: () => void;
}

export default function Sidebar({ isOpen = false, onClose }: SidebarProps) {
  const location = useLocation();
  const [categories, setCategories] = useState<CategorySection[]>([]);
  const [isLoading, setIsLoading] = useState(true);

  // Load navigation topics
  useEffect(() => {
    async function loadTopics() {
      setIsLoading(true);
      try {
        const allTopics = await getNavigationTopics();

        // Group topics by category
        const grouped: Record<Category, NavigationTopic[]> = {
          beginner: [],
          intermediate: [],
          advanced: [],
        };

        for (const topic of allTopics) {
          grouped[topic.category].push(topic);
        }

        // Create category sections
        const categoryList: CategorySection[] = [];
        for (const cat of ['beginner', 'intermediate', 'advanced'] as Category[]) {
          const metadata = await getCategoryMetadata(cat);
          categoryList.push({
            category: cat,
            metadata: metadata ? {
              title: metadata.title,
              description: metadata.description,
              topicCount: metadata.topicCount,
            } : null,
            topics: grouped[cat],
            isExpanded: cat === 'beginner', // Expand beginner by default
          });
        }

        setCategories(categoryList);
      } catch (error) {
        console.error('Error loading topics:', error);
      } finally {
        setIsLoading(false);
      }
    }

    loadTopics();
  }, []);

  const toggleCategory = (index: number) => {
    setCategories(prev =>
      prev.map((cat, i) =>
        i === index ? { ...cat, isExpanded: !cat.isExpanded } : cat
      )
    );
  };

  // Check if a topic link is active
  const isTopicActive = (topicId: string, category: string) => {
    return location.pathname === `/${category}/${topicId}`;
  };

  // Check if home is active
  const isHomeActive = () => location.pathname === '/';

  return (
    <>
      {/* Mobile backdrop */}
      {isOpen && (
        <div
          className="fixed inset-0 bg-black/60 backdrop-blur-sm z-40 lg:hidden"
          onClick={onClose}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`
          fixed inset-y-0 left-0 z-50 lg:z-30
          w-80 max-w-[85vw]
          bg-white dark:bg-neutral-950
          border-r border-neutral-200 dark:border-neutral-800
          flex flex-col
          transform transition-transform duration-300 ease-out
          ${isOpen ? 'translate-x-0' : '-translate-x-full'}
          lg:translate-x-0 lg:static lg:h-auto
          shadow-2xl lg:shadow-none
        `}
        style={{ top: 0, height: '100dvh' }}
      >
        {/* Sidebar Header */}
        <div className="flex items-center justify-between px-4 py-4 border-b border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/50">
          <h2 className="text-lg font-bold text-neutral-900 dark:text-white flex items-center">
            <svg className="w-5 h-5 mr-2 text-blue-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 6h16M4 12h16M4 18h7" />
            </svg>
            Navigation
          </h2>
          {/* Close button for mobile */}
          <button
            onClick={onClose}
            className="lg:hidden p-2 rounded-lg hover:bg-neutral-200 dark:hover:bg-neutral-800 text-neutral-500 dark:text-neutral-400 transition-colors"
            aria-label="Close menu"
          >
            <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>

        {/* Navigation */}
        <nav className="flex-1 overflow-y-auto">
          <ul className="p-3 space-y-1">
            {/* Home Link */}
            <li>
              <Link
                to="/"
                onClick={onClose}
                className={`
                  flex items-center px-4 py-3 rounded-xl transition-all duration-200
                  ${isHomeActive()
                    ? 'bg-gradient-to-r from-blue-500 to-purple-500 text-white shadow-lg shadow-blue-500/25'
                    : 'text-neutral-700 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800'
                  }
                `}
              >
                <span className="text-xl mr-3">🏠</span>
                <span className="font-medium">Home</span>
              </Link>
            </li>
          </ul>

          {isLoading ? (
            <div className="p-4 space-y-3">
              {[...Array(3)].map((_, i) => (
                <div key={i} className="h-14 bg-neutral-100 dark:bg-neutral-800 rounded-xl animate-pulse" />
              ))}
            </div>
          ) : (
            <ul className="p-3 space-y-2">
              {categories.map((section, index) => (
                <li key={section.category}>
                  {/* Category Header */}
                  <button
                    onClick={() => toggleCategory(index)}
                    className="flex items-center justify-between w-full px-4 py-3 rounded-xl hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-all duration-200 group"
                  >
                    <div className="flex items-center">
                      <div className={`
                        w-10 h-10 rounded-xl flex items-center justify-center text-lg
                        ${section.category === 'beginner' ? 'bg-gradient-to-br from-green-400 to-emerald-500 shadow-md shadow-green-500/20' : ''}
                        ${section.category === 'intermediate' ? 'bg-gradient-to-br from-blue-400 to-indigo-500 shadow-md shadow-blue-500/20' : ''}
                        ${section.category === 'advanced' ? 'bg-gradient-to-br from-purple-400 to-pink-500 shadow-md shadow-purple-500/20' : ''}
                      `}>
                        {section.category === 'beginner' && '📚'}
                        {section.category === 'intermediate' && '📖'}
                        {section.category === 'advanced' && '🎓'}
                      </div>
                      <div className="ml-3 text-left">
                        <span className="block font-semibold text-neutral-900 dark:text-white capitalize">
                          {section.category}
                        </span>
                        <span className="text-xs text-neutral-500 dark:text-neutral-400">
                          {section.topics.length} topics
                        </span>
                      </div>
                    </div>
                    <svg
                      className={`w-5 h-5 text-neutral-400 transition-transform duration-200 ${section.isExpanded ? 'rotate-180' : ''}`}
                      fill="none"
                      stroke="currentColor"
                      viewBox="0 0 24 24"
                    >
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
                    </svg>
                  </button>

                  {/* Topic List - Animated collapse */}
                  <div
                    className={`overflow-hidden transition-all duration-300 ease-out ${section.isExpanded ? 'max-h-[2000px] opacity-100' : 'max-h-0 opacity-0'
                      }`}
                  >
                    <ul className="mt-1 ml-4 pl-4 space-y-0.5 border-l-2 border-neutral-200 dark:border-neutral-700">
                      {section.topics.map((topic) => (
                        <li key={topic.id} className="relative">
                          {/* Active indicator */}
                          {isTopicActive(topic.id, topic.category) && (
                            <div className="absolute left-[-10px] top-2 bottom-2 w-1 bg-gradient-to-b from-blue-500 to-purple-500 rounded-full" />
                          )}
                          <Link
                            to={`/${topic.category}/${topic.id}`}
                            onClick={onClose}
                            className={`
                              flex items-center px-3 py-2.5 rounded-lg transition-all duration-200
                              ${isTopicActive(topic.id, topic.category)
                                ? 'bg-blue-50 dark:bg-blue-900/30 text-blue-700 dark:text-blue-300 font-medium'
                                : 'text-neutral-600 dark:text-neutral-400 hover:bg-neutral-100 dark:hover:bg-neutral-800/50 hover:text-neutral-900 dark:hover:text-white'
                              }
                            `}
                          >
                            <div className="flex-1 min-w-0">
                              <span className="block text-sm truncate">
                                {topic.title}
                              </span>
                              <span className="text-xs text-neutral-400 dark:text-neutral-500 flex items-center mt-0.5">
                                <svg className="w-3 h-3 mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
                                </svg>
                                {topic.estimatedReadingTime}
                              </span>
                            </div>
                          </Link>
                        </li>
                      ))}
                    </ul>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </nav>

        {/* Sidebar Footer */}
        <div className="p-4 border-t border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/50">
          <p className="text-xs text-center text-neutral-500 dark:text-neutral-400">
            ML/AI Math Documentation
          </p>
        </div>
      </aside>
    </>
  );
}
