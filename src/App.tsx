/**
 * App component with routing configuration
 * Handles all application routes including error handling for invalid routes
 */

import { BrowserRouter, Routes, Route } from 'react-router-dom';
import ErrorBoundary from './components/ErrorBoundary';
import Layout from './components/Layout';
import Home from './pages/Home';
import BeginnerCategoryPage from './pages/beginner/CategoryPage';
import IntermediateCategoryPage from './pages/intermediate/CategoryPage';
import AdvancedCategoryPage from './pages/advanced/CategoryPage';
import TopicPage from './pages/TopicPage';
import './App.css';

// Valid categories
const VALID_CATEGORIES = ['beginner', 'intermediate', 'advanced'] as const;

/**
 * Check if a category is valid
 */
function isValidCategory(category: string): category is typeof VALID_CATEGORIES[number] {
  return VALID_CATEGORIES.includes(category as any);
}

function App() {
  return (
    <ErrorBoundary>
      <BrowserRouter basename="/ml_ai_math/">
        <Routes>
          <Route path="/" element={<Layout />}>
            {/* Home route */}
            <Route index element={<Home />} />

            {/* Category routes */}
            <Route path="beginner" element={<BeginnerCategoryPage />} />
            <Route path="intermediate" element={<IntermediateCategoryPage />} />
            <Route path="advanced" element={<AdvancedCategoryPage />} />

            {/* Topic routes */}
            <Route
              path=":category/:topic"
              element={
                <CategoryRouteGuard />
              }
            />

            {/* Catch-all for invalid routes */}
            <Route path="*" element={<NotFoundPage />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </ErrorBoundary>
  );
}

/**
 * Route guard for category/topic routes
 * Validates category and redirects to appropriate page
 */
function CategoryRouteGuard() {
  // This component is a placeholder - the actual TopicPage handles category validation
  // We keep the route structure simple and let TopicPage handle validation
  return <TopicPage />;
}

/**
 * 404 Not Found page
 */
function NotFoundPage() {
  return (
    <div className="not-found-page">
      <h1>404 - Page Not Found</h1>
      <p>The page you're looking for doesn't exist.</p>
      <a href="/" className="back-home-link">
        ← Back to Home
      </a>
    </div>
  );
}

export default App;
