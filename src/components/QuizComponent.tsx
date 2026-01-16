/**
 * QuizComponent - Interactive quiz for each topic
 * Multiple choice questions, instant feedback, progress tracking, score display,
 * link to relevant content sections
 */

import React, { useState, useEffect } from 'react';

interface QuizQuestion {
  id: string;
  question: string;
  options: string[];
  correctAnswer: number;
  explanation: string;
  contentLink?: string;
}

interface QuizComponentProps {
  questions?: QuizQuestion[];
  title?: string;
  showProgress?: boolean;
  showScore?: boolean;
  shuffleQuestions?: boolean;
  className?: string;
}

const defaultQuestions: QuizQuestion[] = [
  {
    id: '1',
    question: 'What is derivative of f(x) = x²?',
    options: ['x', '2x', 'x²', '2'],
    correctAnswer: 1,
    explanation: 'The power rule states that d/dx(x^n) = nx^(n-1). For f(x) = x², n = 2, so derivative is 2x^(2-1) = 2x.',
    contentLink: '#derivatives',
  },
  {
    id: '2',
    question: 'What is integral of f(x) = 2x?',
    options: ['x²', 'x² + C', '2x²', '2x + C'],
    correctAnswer: 1,
    explanation: 'The power rule for integration states that ∫x^n dx = x^(n+1)/(n+1) + C. For f(x) = 2x, we have ∫2x dx = 2 * x²/2 + C = x² + C.',
    contentLink: '#integrals',
  },
  {
    id: '3',
    question: 'What is gradient of function f(x,y) = x² + y² at point (1,2)?',
    options: ['(2,4)', '(2,2)', '(1,2)', '(0,0)'],
    correctAnswer: 0,
    explanation: 'The gradient is a vector of partial derivatives: ∂f/∂x = 2x and ∂f/∂y = 2y. At (1,2), gradient is (2*1, 2*2) = (2,4).',
    contentLink: '#multivariate-calculus',
  },
  {
    id: '4',
    question: 'In a normal distribution, what percentage of values fall within one standard deviation of mean?',
    options: ['50%', '68%', '95%', '99.7%'],
    correctAnswer: 1,
    explanation: 'According to empirical rule (68-95-99.7 rule), approximately 68% of values fall within one standard deviation of mean in a normal distribution.',
    contentLink: '#probability-distributions',
  },
  {
    id: '5',
    question: 'What is dot product of vectors a = (1,2,3) and b = (4,5,6)?',
    options: ['32', '20', '15', '42'],
    correctAnswer: 0,
    explanation: 'The dot product is calculated as a·b = a₁b₁ + a₂b₂ + a₃b₃ = 1×4 + 2×5 + 3×6 = 4 + 10 + 18 = 32.',
    contentLink: '#linear-algebra',
  },
];

export default function QuizComponent({
  questions = defaultQuestions,
  title = 'Math Quiz',
  showProgress = true,
  showScore = true,
  shuffleQuestions = false,
  className = '',
}: QuizComponentProps) {
  const [currentQuestionIndex, setCurrentQuestionIndex] = useState(0);
  const [selectedAnswer, setSelectedAnswer] = useState<number | null>(null);
  const [showFeedback, setShowFeedback] = useState(false);
  const [score, setScore] = useState(0);
  const [answeredQuestions, setAnsweredQuestions] = useState<Set<string>>(new Set());
  const [quizComplete, setQuizComplete] = useState(false);
  const [shuffledQuestions, setShuffledQuestions] = useState<QuizQuestion[]>(questions);

  // Shuffle questions on mount if requested
  useEffect(() => {
    if (shuffleQuestions) {
      const shuffled = [...questions].sort(() => Math.random() - 0.5);
      setShuffledQuestions(shuffled);
    }
  }, [questions, shuffleQuestions]);

  const currentQuestion = shuffledQuestions[currentQuestionIndex];
  const progress = ((currentQuestionIndex + 1) / shuffledQuestions.length) * 100;
  const finalScore = answeredQuestions.size > 0 ? Math.round((score / answeredQuestions.size) * 100) : 0;

  const handleAnswerSelect = (index: number) => {
    if (showFeedback) return; // Prevent changing answer after submission

    setSelectedAnswer(index);
  };

  const handleSubmit = () => {
    if (selectedAnswer === null || showFeedback) return;

    setShowFeedback(true);

    if (selectedAnswer === currentQuestion.correctAnswer) {
      setScore(prev => prev + 1);
    }

    setAnsweredQuestions(prev => new Set([...prev, currentQuestion.id]));
  };

  const handleNext = () => {
    if (currentQuestionIndex < shuffledQuestions.length - 1) {
      setCurrentQuestionIndex(prev => prev + 1);
      setSelectedAnswer(null);
      setShowFeedback(false);
    } else {
      setQuizComplete(true);
    }
  };

  const handlePrevious = () => {
    if (currentQuestionIndex > 0) {
      setCurrentQuestionIndex(prev => prev - 1);
      setSelectedAnswer(null);
      setShowFeedback(false);
    }
  };

  const resetQuiz = () => {
    setCurrentQuestionIndex(0);
    setSelectedAnswer(null);
    setShowFeedback(false);
    setScore(0);
    setAnsweredQuestions(new Set());
    setQuizComplete(false);

    if (shuffleQuestions) {
      const shuffled = [...questions].sort(() => Math.random() - 0.5);
      setShuffledQuestions(shuffled);
    }
  };

  const getAnswerClass = (index: number) => {
    if (!showFeedback) return '';
    if (index === currentQuestion.correctAnswer) return 'correct';
    if (index === selectedAnswer) return 'incorrect';
    return '';
  };

  return (
    <div className={`quiz-component ${className}`}>
      {quizComplete ? (
        <div className="bg-white dark:bg-neutral-950 rounded-2xl shadow-xl p-8 max-w-2xl mx-auto">
          <div className="text-center">
            <div className="inline-flex items-center justify-center w-20 h-20 rounded-full bg-gradient-to-br from-primary-500 to-secondary-500 mb-6">
              <svg className="w-10 h-10 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
            </div>

            <h2 className="text-3xl font-bold text-neutral-900 dark:text-white mb-4">
              Quiz Complete!
            </h2>

            <div className="mb-8">
              <div className="inline-flex items-center justify-center w-32 h-32 rounded-full bg-gradient-to-br from-success-400 to-success-500 mb-4 shadow-lg">
                <span className="text-4xl font-bold text-white">{finalScore}%</span>
              </div>
              <p className="text-neutral-600 dark:text-neutral-400">
                You answered correctly on {score} out of {shuffledQuestions.length} questions.
              </p>
            </div>

            <div className="mb-8 p-6 bg-neutral-50 dark:bg-neutral-900 rounded-xl">
              {finalScore >= 80 && (
                <p className="text-success-700 dark:text-success-300 font-medium flex items-center justify-center">
                  <svg className="w-5 h-5 mr-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                  </svg>
                  Excellent! You have a strong understanding of material.
                </p>
              )}
              {finalScore >= 60 && finalScore < 80 && (
                <p className="text-info-700 dark:text-info-300 font-medium flex items-center justify-center">
                  <svg className="w-5 h-5 mr-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                  Good job! You have a solid grasp of concepts.
                </p>
              )}
              {finalScore < 60 && (
                <p className="text-warning-700 dark:text-warning-300 font-medium flex items-center justify-center">
                  <svg className="w-5 h-5 mr-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.932-3.713L12.068 5.318c-.667-.946-1.632-1.818-2.732-1.818-.9 0-1.766.326-2.428.886l-3.182 3.182c-.78.776-1.738 1.167-2.818 1.167z" />
                  </svg>
                  Keep practicing! Review material and try again.
                </p>
              )}
            </div>

            <button
              onClick={resetQuiz}
              className="btn btn-primary btn-lg"
            >
              Try Again
            </button>
          </div>
        </div>
      ) : (
        <div className="bg-white dark:bg-neutral-950 rounded-2xl shadow-xl overflow-hidden">
          {/* Quiz Header */}
          <div className="bg-gradient-to-r from-primary-500 to-secondary-500 px-6 py-4">
            <div className="flex items-center justify-between">
              <h2 className="text-2xl font-bold text-white">{title}</h2>

              {showProgress && (
                <div className="flex items-center space-x-4">
                  <div className="w-48 bg-white/20 rounded-full h-2 overflow-hidden">
                    <div
                      className="h-full bg-white transition-all duration-500 ease-out"
                      style={{ width: `${progress}%` }}
                    />
                  </div>
                  <span className="text-sm font-medium text-white">
                    Question {currentQuestionIndex + 1} of {shuffledQuestions.length}
                  </span>
                </div>
              )}

              {showScore && (
                <div className="flex items-center space-x-2 bg-white/20 px-4 py-2 rounded-lg">
                  <span className="text-sm text-white/80">Score:</span>
                  <span className="text-lg font-bold text-white">{score}/{answeredQuestions.size}</span>
                </div>
              )}
            </div>
          </div>

          {/* Quiz Content */}
          <div className="p-6">
            <div className="mb-6">
              <div className="inline-flex items-center justify-center w-10 h-10 rounded-full bg-primary-100 dark:bg-primary-900 text-primary-600 dark:text-primary-400 font-bold mb-4">
                {currentQuestionIndex + 1}
              </div>
              <h3 className="text-xl font-bold text-neutral-900 dark:text-white mb-6">
                {currentQuestion.question}
              </h3>

              <div className="space-y-3 mb-6">
                {currentQuestion.options.map((option, index) => (
                  <button
                    key={index}
                    onClick={() => handleAnswerSelect(index)}
                    disabled={showFeedback}
                    className={`
                      w-full text-left p-4 rounded-xl border-2 transition-all duration-200
                      ${selectedAnswer === index
                        ? 'border-primary-500 bg-primary-50 dark:bg-primary-950'
                        : 'border-neutral-200 dark:border-neutral-700 hover:border-primary-300 dark:hover:border-primary-600 hover:bg-neutral-50 dark:hover:bg-neutral-900'
                      }
                      ${getAnswerClass(index) === 'correct' ? 'border-success-500 bg-success-50 dark:bg-success-950' : ''}
                      ${getAnswerClass(index) === 'incorrect' ? 'border-danger-500 bg-danger-50 dark:bg-danger-950' : ''}
                      ${showFeedback ? 'cursor-not-allowed' : 'cursor-pointer'}
                    `}
                  >
                    <div className="flex items-start">
                      <span className={`
                        flex-shrink-0 w-8 h-8 flex items-center justify-center rounded-lg font-bold mr-3
                        ${getAnswerClass(index) === 'correct' ? 'bg-success-500 text-white' : ''}
                        ${getAnswerClass(index) === 'incorrect' ? 'bg-danger-500 text-white' : ''}
                        ${!showFeedback ? 'bg-neutral-200 dark:bg-neutral-700 text-neutral-600 dark:text-neutral-400' : ''}
                      `}>
                        {String.fromCharCode(65 + index)}
                      </span>
                      <span className={`
                        flex-1
                        ${getAnswerClass(index) === 'correct' ? 'text-success-700 dark:text-success-300 font-medium' : ''}
                        ${getAnswerClass(index) === 'incorrect' ? 'text-danger-700 dark:text-danger-300' : ''}
                        ${!showFeedback ? 'text-neutral-700 dark:text-neutral-300' : ''}
                      `}>
                        {option}
                      </span>
                    </div>
                  </button>
                ))}
              </div>
            </div>

            {/* Feedback */}
            {showFeedback && (
              <div className={`
                p-4 rounded-xl mb-6
                ${selectedAnswer === currentQuestion.correctAnswer
                  ? 'bg-success-50 dark:bg-success-950 border border-success-200 dark:border-success-800'
                  : 'bg-danger-50 dark:bg-danger-950 border border-danger-200 dark:border-danger-800'
                }
              `}>
                <div className="flex items-start">
                  <div className={`
                    flex-shrink-0 w-8 h-8 flex items-center justify-center rounded-full mr-3
                    ${selectedAnswer === currentQuestion.correctAnswer ? 'bg-success-500' : 'bg-danger-500'}
                  `}>
                    {selectedAnswer === currentQuestion.correctAnswer ? (
                      <svg className="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                      </svg>
                    ) : (
                      <svg className="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                      </svg>
                    )}
                  </div>
                  <div className="flex-1">
                    <h4 className={`
                      text-lg font-bold mb-2
                      ${selectedAnswer === currentQuestion.correctAnswer
                        ? 'text-success-700 dark:text-success-300'
                        : 'text-danger-700 dark:text-danger-300'
                      }
                    `}>
                      {selectedAnswer === currentQuestion.correctAnswer ? 'Correct!' : 'Incorrect'}
                    </h4>
                    <p className={`
                      text-sm
                      ${selectedAnswer === currentQuestion.correctAnswer
                        ? 'text-success-600 dark:text-success-400'
                        : 'text-danger-600 dark:text-danger-400'
                      }
                    `}>
                      {currentQuestion.explanation}
                    </p>
                    {currentQuestion.contentLink && (
                      <a
                        href={currentQuestion.contentLink}
                        className="inline-flex items-center mt-2 text-sm font-medium text-primary-600 dark:text-primary-400 hover:text-primary-700 dark:hover:text-primary-300 transition-colors"
                      >
                        Review relevant content
                        <svg className="w-4 h-4 ml-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                        </svg>
                      </a>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* Navigation */}
            <div className="flex justify-between items-center">
              <button
                onClick={handlePrevious}
                disabled={currentQuestionIndex === 0}
                className="btn btn-ghost disabled:opacity-50 disabled:cursor-not-allowed"
              >
                <svg className="w-4 h-4 mr-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
                </svg>
                Previous
              </button>

              {!showFeedback ? (
                <button
                  onClick={handleSubmit}
                  disabled={selectedAnswer === null}
                  className="btn btn-primary disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  Submit Answer
                </button>
              ) : (
                <button
                  onClick={handleNext}
                  disabled={currentQuestionIndex === shuffledQuestions.length - 1}
                  className="btn btn-primary disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  {currentQuestionIndex === shuffledQuestions.length - 1 ? 'Finish' : 'Next'}
                  <svg className="w-4 h-4 ml-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                  </svg>
                </button>
              )}
            </div>
          </div>

          {/* Footer */}
          <div className="bg-neutral-50 dark:bg-neutral-900 px-6 py-4 border-t border-neutral-200 dark:border-neutral-800">
            <button
              onClick={resetQuiz}
              className="btn btn-ghost text-sm"
            >
              Reset Quiz
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

