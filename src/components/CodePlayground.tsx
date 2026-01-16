/**
 * CodePlayground - Interactive code execution playground
 * Support Python code execution (using Pyodide)
 * Pre-loaded examples for key concepts, live output display, error handling and feedback
 */

import React, { useState, useEffect, useRef } from 'react';

interface CodeExample {
  name: string;
  code: string;
  description: string;
}

interface CodePlaygroundProps {
  initialCode?: string;
  language?: 'python';
  showExamples?: boolean;
  className?: string;
}

const pythonExamples: CodeExample[] = [
  {
    name: 'Linear Regression',
    description: 'Simple linear regression using numpy',
    code: `import numpy as np
import matplotlib.pyplot as plt

# Generate sample data
np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)

# Fit linear regression
X_b = np.c_[np.ones((100, 1)), X]
theta_best = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)

# Make predictions
X_new = np.array([[0], [2]])
y_predict = X_new.dot(theta_best)

print("Intercept:", theta_best[0][0])
print("Slope:", theta_best[1][0])
print("Prediction for x=2:", y_predict[1][0])`,
  },
  {
    name: 'Gradient Descent',
    description: 'Implement gradient descent for optimization',
    code: `import numpy as np

def gradient_descent(f, df, x0, learning_rate=0.01, max_iter=100, tol=1e-6):
    """
    Gradient descent optimization algorithm
    """
    x = x0
    history = [x]
    
    for i in range(max_iter):
        grad = df(x)
        x_new = x - learning_rate * grad
        history.append(x_new)
        
        if abs(x_new - x) < tol:
            break
            
        x = x_new
    
    return x, history

# Example: minimize f(x) = x^2
f = lambda x: x**2
df = lambda x: 2*x

result, history = gradient_descent(f, df, x0=5.0, learning_rate=0.1)
print(f"Minimum found at x = {result:.6f}")
print(f"Function value: {f(result):.6f}")`,
  },
  {
    name: 'Probability Distribution',
    description: 'Generate and visualize normal distribution',
    code: `import numpy as np

# Parameters
mu = 0      # mean
sigma = 1    # standard deviation
n_samples = 1000

# Generate samples from normal distribution
samples = np.random.normal(mu, sigma, n_samples)

# Calculate statistics
sample_mean = np.mean(samples)
sample_std = np.std(samples)

print(f"True mean: {mu}")
print(f"Sample mean: {sample_mean:.4f}")
print(f"True std: {sigma}")
print(f"Sample std: {sample_std:.4f}")

# Calculate PDF at a point
x = 1.0
pdf = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma)**2)
print(f"PDF at x={x}: {pdf:.6f}")`,
  },
  {
    name: 'Matrix Operations',
    description: 'Basic matrix operations with numpy',
    code: `import numpy as np

# Create matrices
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
v = np.array([1, 2])

# Matrix operations
print("Matrix A:")
print(A)
print("\\nMatrix B:")
print(B)

print("\\nA + B:")
print(A + B)

print("\\nA @ B (matrix multiplication):")
print(A @ B)

print("\\nA @ v (matrix-vector multiplication):")
print(A @ v)

print("\\nDeterminant of A:")
print(np.linalg.det(A))

print("\\nInverse of A:")
print(np.linalg.inv(A))`,
  },
  {
    name: 'Neural Network',
    description: 'Simple neural network forward pass',
    code: `import numpy as np

# Activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Neural network parameters
input_size = 2
hidden_size = 3
output_size = 1

# Initialize weights and biases
np.random.seed(42)
W1 = np.random.randn(input_size, hidden_size)
b1 = np.zeros((1, hidden_size))
W2 = np.random.randn(hidden_size, output_size)
b2 = np.zeros((1, output_size))

# Forward pass
def forward(X):
    z1 = np.dot(X, W1) + b1
    a1 = sigmoid(z1)
    z2 = np.dot(a1, W2) + b2
    a2 = sigmoid(z2)
    return a2

# Test with sample input
X = np.array([[0.5, 0.8]])
output = forward(X)

print("Input:", X[0])
print("Hidden layer weights:")
print(W1)
print("Output layer weights:")
print(W2)
print("Network output:", output[0][0])`,
  },
];

export default function CodePlayground({
  initialCode = pythonExamples[0].code,
  language = 'python',
  showExamples = true,
  className = '',
}: CodePlaygroundProps) {
  const [code, setCode] = useState(initialCode);
  const [output, setOutput] = useState<string[]>([]);
  const [isRunning, setIsRunning] = useState(false);
  const [selectedExample, setSelectedExample] = useState(0);
  const [pyodide, setPyodide] = useState<any>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const outputRef = useRef<HTMLDivElement>(null);

  // Load Pyodide
  useEffect(() => {
    const loadPyodide = async () => {
      try {
        setIsLoading(true);
        // @ts-ignore
        const pyodide = await loadPyodide();
        setPyodide(pyodide);
        setIsLoading(false);
      } catch (err) {
        console.error('Failed to load Pyodide:', err);
        setError('Failed to load Python environment. Please refresh the page.');
        setIsLoading(false);
      }
    };

    loadPyodide();
  }, []);

  // Scroll output to bottom
  useEffect(() => {
    if (outputRef.current) {
      outputRef.current.scrollTop = outputRef.current.scrollHeight;
    }
  }, [output]);

  const runCode = async () => {
    if (!pyodide || isRunning) return;

    setIsRunning(true);
    setError(null);
    setOutput([]);

    try {
      // Capture print statements
      const printOutput: string[] = [];
      
      // @ts-ignore
      pyodide.setStdout({
        batched: (text: string) => {
          printOutput.push(text);
        },
      });

      // Run the code
      // @ts-ignore
      await pyodide.runPythonAsync(code);

      setOutput(printOutput);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsRunning(false);
    }
  };

  const clearOutput = () => {
    setOutput([]);
    setError(null);
  };

  const loadExample = (index: number) => {
    setSelectedExample(index);
    setCode(pythonExamples[index].code);
    clearOutput();
  };

  const resetCode = () => {
    setCode(initialCode);
    clearOutput();
  };

  return (
    <div className={`code-playground ${className}`}>
      <div className="playground-header">
        <h3>Python Code Playground</h3>
        {isLoading && <span className="loading-indicator">Loading Python environment...</span>}
      </div>

      {showExamples && (
        <div className="examples-panel">
          <h4>Examples</h4>
          <div className="examples-list">
            {pythonExamples.map((example, index) => (
              <button
                key={index}
                className={selectedExample === index ? 'active' : ''}
                onClick={() => loadExample(index)}
              >
                {example.name}
              </button>
            ))}
          </div>
          {pythonExamples[selectedExample] && (
            <div className="example-description">
              <p>{pythonExamples[selectedExample].description}</p>
            </div>
          )}
        </div>
      )}

      <div className="editor-panel">
        <div className="editor-header">
          <h4>Code Editor</h4>
          <div className="editor-actions">
            <button onClick={resetCode}>Reset</button>
            <button onClick={clearOutput}>Clear Output</button>
            <button
              onClick={runCode}
              disabled={isRunning || isLoading}
              className={isRunning ? 'running' : 'run-button'}
            >
              {isRunning ? 'Running...' : 'Run Code'}
            </button>
          </div>
        </div>
        <textarea
          value={code}
          onChange={(e) => setCode(e.target.value)}
          placeholder="Enter your Python code here..."
          className="code-editor"
          spellCheck={false}
        />
      </div>

      <div className="output-panel">
        <div className="output-header">
          <h4>Output</h4>
          {error && <span className="error-badge">Error</span>}
        </div>
        <div ref={outputRef} className="output-content">
          {error && (
            <div className="error-message">
              <strong>Error:</strong> {error}
            </div>
          )}
          {output.length === 0 && !error && (
            <div className="empty-output">
              Run your code to see the output here...
            </div>
          )}
          {output.map((line, index) => (
            <div key={index} className="output-line">
              {line}
            </div>
          ))}
        </div>
      </div>

      <div className="playground-info">
        <h4>Available Libraries</h4>
        <ul className="libraries-list">
          <li><strong>NumPy:</strong> Numerical computing</li>
          <li><strong>SciPy:</strong> Scientific computing</li>
          <li><strong>Pandas:</strong> Data manipulation</li>
          <li><strong>Matplotlib:</strong> Plotting (limited support)</li>
        </ul>

        <h4>Tips</h4>
        <ul className="tips-list">
          <li>Use <code>print()</code> to display output</li>
          <li>Import libraries at the beginning of your code</li>
          <li>Use <code>np.random.seed()</code> for reproducible results</li>
          <li>Complex visualizations may not render properly</li>
        </ul>
      </div>
    </div>
  );
}

// Load Pyodide dynamically
declare function loadPyodide(): Promise<any>;
