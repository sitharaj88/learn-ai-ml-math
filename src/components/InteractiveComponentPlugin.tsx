/**
 * InteractiveComponentPlugin - Plugin system for rendering interactive components from markdown
 * Supports custom syntax to embed interactive components in markdown content
 */

import React from 'react';
import InteractiveGraph from './InteractiveGraph';
import VectorVisualizer from './VectorVisualizer';
import ProbabilityDistributionVisualizer from './ProbabilityDistributionVisualizer';
import GradientDescentVisualizer from './GradientDescentVisualizer';
import CodePlayground from './CodePlayground';
import QuizComponent from './QuizComponent';
import FormulaCalculator from './FormulaCalculator';
import NeuralNetworkVisualizer from './NeuralNetworkVisualizer';

interface ComponentConfig {
  component: string;
  props?: Record<string, any>;
}

// Parse component syntax from markdown
// Syntax: :::component-name { prop1: value1, prop2: value2 } :::
export function parseInteractiveComponents(markdown: string): {
  content: string;
  components: ComponentConfig[];
} {
  // Pattern to match :::ComponentName props::: blocks
  const componentBlockRegex = /:::([\w]+)(?:\s+([^:]*?))?:::/g;

  const components: ComponentConfig[] = [];
  let match;

  while ((match = componentBlockRegex.exec(markdown)) !== null) {
    const componentName = match[1];
    const propsString = match[2] || '';

    // Parse props
    const props: Record<string, any> = {};
    if (propsString.trim()) {
      const propPairs = propsString.split(',').map(p => p.trim()).filter(p => p);
      propPairs.forEach(propPair => {
        const [key, ...valueParts] = propPair.split('=');
        if (key && valueParts.length > 0) {
          const value = valueParts.join('=').trim();

          // Try to parse as number
          const numValue = parseFloat(value);
          if (!isNaN(numValue)) {
            props[key.trim()] = numValue;
          } else if (value === 'true' || value === 'false') {
            props[key.trim()] = value === 'true';
          } else {
            props[key.trim()] = value;
          }
        }
      });
    }

    components.push({
      component: componentName,
      props: Object.keys(props).length > 0 ? props : undefined,
    });
  }

  // Remove component blocks from content, keeping the rest intact
  const cleanedContent = markdown.replace(componentBlockRegex, '').trim();

  return { content: cleanedContent, components };
}

// Render interactive component based on config
export function renderInteractiveComponent(config: ComponentConfig): React.ReactNode {
  switch (config.component) {
    case 'InteractiveGraph':
      return <InteractiveGraph {...config.props} />;
    case 'VectorVisualizer':
      return <VectorVisualizer {...config.props} />;
    case 'ProbabilityDistributionVisualizer':
      return <ProbabilityDistributionVisualizer {...config.props} />;
    case 'GradientDescentVisualizer':
      return <GradientDescentVisualizer {...config.props} />;
    case 'CodePlayground':
      return <CodePlayground {...config.props} />;
    case 'QuizComponent':
      return <QuizComponent {...config.props} />;
    case 'FormulaCalculator':
      return <FormulaCalculator {...config.props} />;
    case 'NeuralNetworkVisualizer':
      return <NeuralNetworkVisualizer {...config.props} />;
    default:
      return (
        <div className="component-error">
          <p>Unknown component: {config.component}</p>
        </div>
      );
  }
}

// Component registry for easy access
export const interactiveComponents = {
  InteractiveGraph: {
    name: 'Interactive Graph',
    description: 'Visualize mathematical functions with interactive controls',
    category: 'Mathematics',
  },
  VectorVisualizer: {
    name: 'Vector Visualizer',
    description: 'Interactive 2D/3D vector and matrix visualization',
    category: 'Linear Algebra',
  },
  ProbabilityDistributionVisualizer: {
    name: 'Probability Distribution Visualizer',
    description: 'Visualize common probability distributions',
    category: 'Probability',
  },
  GradientDescentVisualizer: {
    name: 'Gradient Descent Visualizer',
    description: 'Interactive gradient descent optimization demonstration',
    category: 'Optimization',
  },
  CodePlayground: {
    name: 'Code Playground',
    description: 'Interactive Python code execution environment',
    category: 'Programming',
  },
  QuizComponent: {
    name: 'Quiz Component',
    description: 'Interactive quiz with instant feedback',
    category: 'Assessment',
  },
  FormulaCalculator: {
    name: 'Formula Calculator',
    description: 'Calculate ML/AI formulas with real-time results',
    category: 'Machine Learning',
  },
  NeuralNetworkVisualizer: {
    name: 'Neural Network Visualizer',
    description: 'Interactive neural network architecture visualization',
    category: 'Deep Learning',
  },
};

// Get component props schema
export function getComponentPropsSchema(componentName: string): Record<string, { type: string; description: string; defaultValue?: any }> {
  switch (componentName) {
    case 'InteractiveGraph':
      return {
        functionType: { type: 'select', description: 'Type of function to visualize', defaultValue: 'linear' },
        initialParams: { type: 'object', description: 'Initial parameters for the function', defaultValue: {} },
        xRange: { type: 'array', description: 'X-axis range [min, max]', defaultValue: [-10, 10] },
        showEquation: { type: 'boolean', description: 'Show function equation', defaultValue: true },
        showGrid: { type: 'boolean', description: 'Show grid lines', defaultValue: true },
      };
    case 'VectorVisualizer':
      return {
        mode: { type: 'select', description: 'Visualization mode (2D or 3D)', defaultValue: '2d' },
        initialVectors: { type: 'array', description: 'Initial vectors', defaultValue: [] },
        initialMatrix: { type: 'object', description: 'Initial transformation matrix', defaultValue: {} },
        showOperations: { type: 'boolean', description: 'Show vector operations', defaultValue: true },
      };
    case 'ProbabilityDistributionVisualizer':
      return {
        distributionType: { type: 'select', description: 'Type of distribution', defaultValue: 'normal' },
        initialParams: { type: 'object', description: 'Initial parameters', defaultValue: {} },
        showPDF: { type: 'boolean', description: 'Show PDF curve', defaultValue: true },
        showCDF: { type: 'boolean', description: 'Show CDF curve', defaultValue: false },
      };
    case 'GradientDescentVisualizer':
      return {
        functionType: { type: 'select', description: 'Objective function type', defaultValue: 'quadratic' },
        optimizationMethod: { type: 'select', description: 'Optimization algorithm', defaultValue: 'sgd' },
        initialLearningRate: { type: 'number', description: 'Initial learning rate', defaultValue: 0.1 },
        maxIterations: { type: 'number', description: 'Maximum iterations', defaultValue: 100 },
        showContour: { type: 'boolean', description: 'Show contour plot', defaultValue: true },
        showPath: { type: 'boolean', description: 'Show optimization paths', defaultValue: true },
      };
    case 'CodePlayground':
      return {
        initialCode: { type: 'text', description: 'Initial code to display', defaultValue: '' },
        language: { type: 'select', description: 'Programming language', defaultValue: 'python' },
        showExamples: { type: 'boolean', description: 'Show example code snippets', defaultValue: true },
      };
    case 'QuizComponent':
      return {
        questions: { type: 'array', description: 'Quiz questions array', defaultValue: [] },
        title: { type: 'text', description: 'Quiz title', defaultValue: 'Math Quiz' },
        showProgress: { type: 'boolean', description: 'Show progress bar', defaultValue: true },
        showScore: { type: 'boolean', description: 'Show score display', defaultValue: true },
        shuffleQuestions: { type: 'boolean', description: 'Randomize question order', defaultValue: false },
      };
    case 'FormulaCalculator':
      return {
        initialFormula: { type: 'text', description: 'Initial formula ID', defaultValue: '' },
        showCategories: { type: 'boolean', description: 'Show category filter', defaultValue: true },
      };
    case 'NeuralNetworkVisualizer':
      return {
        initialLayers: { type: 'array', description: 'Initial network layers', defaultValue: [] },
        showWeights: { type: 'boolean', description: 'Show connection weights', defaultValue: true },
        showActivations: { type: 'boolean', description: 'Show neuron activations', defaultValue: true },
        allowLayerModification: { type: 'boolean', description: 'Allow adding/removing layers', defaultValue: true },
      };
    default:
      return {};
  }
}
