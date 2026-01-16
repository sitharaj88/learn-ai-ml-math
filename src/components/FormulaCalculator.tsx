/**
 * FormulaCalculator - Interactive formula calculator
 * Common ML/AI formulas, input fields for variables,
 * real-time calculation, display results with proper formatting
 */

import React, { useState, useMemo, useEffect } from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';

interface Formula {
  id: string;
  name: string;
  category: string;
  formula: string;
  variables: Variable[];
  calculate: (values: Record<string, number>) => number;
}

interface Variable {
  name: string;
  label: string;
  defaultValue: number;
  min?: number;
  max?: number;
  step?: number;
}

interface FormulaCalculatorProps {
  initialFormula?: string;
  showCategories?: boolean;
  className?: string;
}

const formulas: Formula[] = [
  {
    id: 'linear-regression',
    name: 'Linear Regression Prediction',
    category: 'Machine Learning',
    formula: '\\hat{y} = w_0 + w_1x',
    variables: [
      { name: 'w0', label: 'Bias (w₀)', defaultValue: 0 },
      { name: 'w1', label: 'Weight (w₁)', defaultValue: 1 },
      { name: 'x', label: 'Input (x)', defaultValue: 5 },
    ],
    calculate: (values) => values.w0 + values.w1 * values.x,
  },
  {
    id: 'sigmoid',
    name: 'Sigmoid Activation',
    category: 'Neural Networks',
    formula: '\\sigma(z) = \\frac{1}{1 + e^{-z}}',
    variables: [
      { name: 'z', label: 'Input (z)', defaultValue: 0, min: -10, max: 10, step: 0.1 },
    ],
    calculate: (values) => 1 / (1 + Math.exp(-values.z)),
  },
  {
    id: 'softmax',
    name: 'Softmax',
    category: 'Neural Networks',
    formula: '\\sigma(z)_i = \\frac{e^{z_i}}{\\sum_{j=1}^{K} e^{z_j}}',
    variables: [
      { name: 'z1', label: 'Input z₁', defaultValue: 2 },
      { name: 'z2', label: 'Input z₂', defaultValue: 1 },
      { name: 'z3', label: 'Input z₃', defaultValue: 0.5 },
    ],
    calculate: (values) => {
      const expZ1 = Math.exp(values.z1);
      const expZ2 = Math.exp(values.z2);
      const expZ3 = Math.exp(values.z3);
      const sum = expZ1 + expZ2 + expZ3;
      return expZ1 / sum;
    },
  },
  {
    id: 'cross-entropy',
    name: 'Binary Cross-Entropy Loss',
    category: 'Loss Functions',
    formula: 'L = -[y\\log(\\hat{y}) + (1-y)\\log(1-\\hat{y})]',
    variables: [
      { name: 'y', label: 'True Label (y)', defaultValue: 1, min: 0, max: 1, step: 1 },
      { name: 'y_hat', label: 'Prediction (ŷ)', defaultValue: 0.8, min: 0, max: 1, step: 0.01 },
    ],
    calculate: (values) => {
      const epsilon = 1e-15;
      const y_hat_clamped = Math.max(epsilon, Math.min(1 - epsilon, values.y_hat));
      return -(values.y * Math.log(y_hat_clamped) + (1 - values.y) * Math.log(1 - y_hat_clamped));
    },
  },
  {
    id: 'mse',
    name: 'Mean Squared Error',
    category: 'Loss Functions',
    formula: 'MSE = \\frac{1}{n}\\sum_{i=1}^{n}(y_i - \\hat{y}_i)^2',
    variables: [
      { name: 'y_true', label: 'True Value', defaultValue: 5 },
      { name: 'y_pred', label: 'Predicted Value', defaultValue: 4.5 },
    ],
    calculate: (values) => Math.pow(values.y_true - values.y_pred, 2),
  },
  {
    id: 'gradient',
    name: 'Gradient Descent Update',
    category: 'Optimization',
    formula: '\\theta_{new} = \\theta - \\alpha \\nabla J(\\theta)',
    variables: [
      { name: 'theta', label: 'Parameter (θ)', defaultValue: 2 },
      { name: 'alpha', label: 'Learning Rate (α)', defaultValue: 0.1, min: 0.001, max: 1, step: 0.001 },
      { name: 'gradient', label: 'Gradient (∇J)', defaultValue: 0.5 },
    ],
    calculate: (values) => values.theta - values.alpha * values.gradient,
  },
  {
    id: 'euclidean-distance',
    name: 'Euclidean Distance',
    category: 'Distance Metrics',
    formula: 'd(x,y) = \\sqrt{\\sum_{i=1}^{n}(x_i - y_i)^2}',
    variables: [
      { name: 'x1', label: 'x₁', defaultValue: 1 },
      { name: 'x2', label: 'x₂', defaultValue: 2 },
      { name: 'y1', label: 'y₁', defaultValue: 4 },
      { name: 'y2', label: 'y₂', defaultValue: 6 },
    ],
    calculate: (values) => {
      return Math.sqrt(Math.pow(values.x1 - values.y1, 2) + Math.pow(values.x2 - values.y2, 2));
    },
  },
  {
    id: 'cosine-similarity',
    name: 'Cosine Similarity',
    category: 'Similarity Metrics',
    formula: '\\cos(\\theta) = \\frac{A \\cdot B}{||A|| ||B||}',
    variables: [
      { name: 'a1', label: 'Vector A₁', defaultValue: 1 },
      { name: 'a2', label: 'Vector A₂', defaultValue: 2 },
      { name: 'b1', label: 'Vector B₁', defaultValue: 3 },
      { name: 'b2', label: 'Vector B₂', defaultValue: 4 },
    ],
    calculate: (values) => {
      const dotProduct = values.a1 * values.b1 + values.a2 * values.b2;
      const normA = Math.sqrt(values.a1 * values.a1 + values.a2 * values.a2);
      const normB = Math.sqrt(values.b1 * values.b1 + values.b2 * values.b2);
      return dotProduct / (normA * normB);
    },
  },
  {
    id: 'normal-pdf',
    name: 'Normal Distribution PDF',
    category: 'Probability',
    formula: 'f(x) = \\frac{1}{\\sigma\\sqrt{2\\pi}} e^{-\\frac{(x-\\mu)^2}{2\\sigma^2}}',
    variables: [
      { name: 'x', label: 'Value (x)', defaultValue: 0 },
      { name: 'mu', label: 'Mean (μ)', defaultValue: 0 },
      { name: 'sigma', label: 'Std Dev (σ)', defaultValue: 1, min: 0.1, max: 5, step: 0.1 },
    ],
    calculate: (values) => {
      const exponent = -0.5 * Math.pow((values.x - values.mu) / values.sigma, 2);
      return (1 / (values.sigma * Math.sqrt(2 * Math.PI))) * Math.exp(exponent);
    },
  },
  {
    id: 'mae',
    name: 'Mean Absolute Error',
    category: 'Loss Functions',
    formula: 'MAE = \\frac{1}{n}\\sum_{i=1}^{n}|y_i - \\hat{y}_i|',
    variables: [
      { name: 'y_true', label: 'True Value', defaultValue: 5 },
      { name: 'y_pred', label: 'Predicted Value', defaultValue: 4.5 },
    ],
    calculate: (values) => Math.abs(values.y_true - values.y_pred),
  },
];

const categories = Array.from(new Set(formulas.map(f => f.category)));

export default function FormulaCalculator({
  initialFormula,
  showCategories = true,
  className = '',
}: FormulaCalculatorProps) {
  const [selectedFormulaId, setSelectedFormulaId] = useState(initialFormula || formulas[0].id);
  const [selectedCategory, setSelectedCategory] = useState<string>('All');
  const [values, setValues] = useState<Record<string, number>>({});

  const selectedFormula = formulas.find(f => f.id === selectedFormulaId);
  const filteredFormulas = selectedCategory === 'All' 
    ? formulas 
    : formulas.filter(f => f.category === selectedCategory);

  // Initialize values when formula changes
  useEffect(() => {
    if (selectedFormula) {
      const initialValues: Record<string, number> = {};
      selectedFormula.variables.forEach(v => {
        initialValues[v.name] = v.defaultValue;
      });
      setValues(initialValues);
    }
  }, [selectedFormulaId]);

  // Calculate result
  const result = useMemo(() => {
    if (!selectedFormula) return null;

    try {
      const calculatedResult = selectedFormula.calculate(values);
      return {
        value: calculatedResult,
        formatted: calculatedResult.toFixed(6),
        scientific: calculatedResult.toExponential(4),
      };
    } catch (error) {
      return {
        value: NaN,
        formatted: 'Error',
        scientific: 'Error',
      };
    }
  }, [values, selectedFormula]);

  const handleValueChange = (variableName: string, value: number) => {
    setValues(prev => ({ ...prev, [variableName]: value }));
  };

  const resetValues = () => {
    if (selectedFormula) {
      const initialValues: Record<string, number> = {};
      selectedFormula.variables.forEach(v => {
        initialValues[v.name] = v.defaultValue;
      });
      setValues(initialValues);
    }
  };

  return (
    <div className={`formula-calculator ${className}`}>
      <div className="calculator-header">
        <h2>ML/AI Formula Calculator</h2>
      </div>

      <div className="calculator-layout">
        <div className="formula-selector">
          {showCategories && (
            <div className="category-filter">
              <h4>Categories</h4>
              <select
                value={selectedCategory}
                onChange={(e) => setSelectedCategory(e.target.value)}
              >
                <option value="All">All Categories</option>
                {categories.map(category => (
                  <option key={category} value={category}>{category}</option>
                ))}
              </select>
            </div>
          )}

          <div className="formula-list">
            <h4>Formulas</h4>
            {filteredFormulas.map(formula => (
              <button
                key={formula.id}
                className={selectedFormulaId === formula.id ? 'active' : ''}
                onClick={() => setSelectedFormulaId(formula.id)}
              >
                {formula.name}
              </button>
            ))}
          </div>
        </div>

        <div className="formula-display">
          {selectedFormula && (
            <React.Fragment>
              <div className="formula-card">
                <h3>{selectedFormula.name}</h3>
                <div className="category-badge">{selectedFormula.category}</div>
                <div className="formula-math">
                  <div dangerouslySetInnerHTML={{ 
                    __html: katex.renderToString(selectedFormula.formula) 
                  }} />
                </div>
              </div>

              <div className="variables-input">
                <h4>Variables</h4>
                {selectedFormula.variables.map(variable => (
                  <div key={variable.name} className="variable-input">
                    <label>{variable.label}</label>
                    <input
                      type="number"
                      value={values[variable.name] ?? variable.defaultValue}
                      onChange={(e) => handleValueChange(variable.name, parseFloat(e.target.value))}
                      min={variable.min}
                      max={variable.max}
                      step={variable.step || 0.01}
                    />
                  </div>
                ))}
                <button onClick={resetValues} className="reset-button">
                  Reset Variables
                </button>
              </div>

              <div className="result-display">
                <h4>Result</h4>
                <div className="result-value">
                  <div className="result-main">
                    {result?.formatted}
                  </div>
                  <div className="result-scientific">
                    {result?.scientific}
                  </div>
                </div>
              </div>
            </React.Fragment>
          )}
        </div>
      </div>

      <div className="calculator-info">
        <h4>Formula Guide</h4>
        <div className="guide-sections">
          <div className="guide-section">
            <h5>Machine Learning</h5>
            <ul>
              <li><strong>Linear Regression:</strong> Predict continuous values using weighted inputs</li>
              <li><strong>Loss Functions:</strong> Measure prediction error (MSE, MAE, Cross-Entropy)</li>
              <li><strong>Optimization:</strong> Update parameters to minimize loss</li>
            </ul>
          </div>
          <div className="guide-section">
            <h5>Neural Networks</h5>
            <ul>
              <li><strong>Sigmoid:</strong> Squashes values to (0,1) range for binary classification</li>
              <li><strong>Softmax:</strong> Converts outputs to probability distribution</li>
            </ul>
          </div>
          <div className="guide-section">
            <h5>Metrics</h5>
            <ul>
              <li><strong>Distance:</strong> Euclidean distance measures straight-line distance</li>
              <li><strong>Similarity:</strong> Cosine similarity measures angle between vectors</li>
              <li><strong>Probability:</strong> Normal distribution describes natural phenomena</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}
