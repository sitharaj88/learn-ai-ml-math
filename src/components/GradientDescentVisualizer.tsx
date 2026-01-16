/**
 * GradientDescentVisualizer - Interactive gradient descent demonstration
 * Visualize optimization landscape, show gradient descent path,
 * interactive learning rate control, compare different optimization methods (SGD, momentum, Adam)
 */

import React, { useState, useMemo, useCallback, useEffect } from 'react';
import Plot from 'react-plotly.js';
import katex from 'katex';
import 'katex/dist/katex.min.css';

interface OptimizationPath {
  x: number;
  y: number;
  iteration: number;
}

interface GradientDescentVisualizerProps {
  functionType?: 'quadratic' | 'rosenbrock' | 'rastrigin' | 'ackley';
  optimizationMethod?: 'sgd' | 'momentum' | 'adam';
  initialLearningRate?: number;
  maxIterations?: number;
  showContour?: boolean;
  showPath?: boolean;
  className?: string;
}

export default function GradientDescentVisualizer({
  functionType = 'quadratic',
  optimizationMethod = 'sgd',
  initialLearningRate = 0.1,
  maxIterations = 100,
  showContour = true,
  showPath = true,
  className = '',
}: GradientDescentVisualizerProps) {
  const [learningRate, setLearningRate] = useState(initialLearningRate);
  const [iterations, setIterations] = useState(maxIterations);
  const [isRunning, setIsRunning] = useState(false);
  const [currentIteration, setCurrentIteration] = useState(0);
  const [paths, setPaths] = useState<Record<string, OptimizationPath[]>>({});
  const [startPoint, setStartPoint] = useState({ x: -2, y: -2 });
  const [currentFunctionType, setCurrentFunctionType] = useState(functionType);
  const [currentOptimizationMethod, setCurrentOptimizationMethod] = useState(optimizationMethod);
  const [currentShowContour, setCurrentShowContour] = useState(showContour);
  const [currentShowPath, setCurrentShowPath] = useState(showPath);

  // Generate contour data
  const contourData = useMemo(() => {
    const z: number[][] = [];
    const x: number[] = [];
    const y: number[] = [];
    const range = [-3, 3];
    const step = 0.1;

    for (let i = range[0]; i <= range[1]; i += step) {
      x.push(parseFloat(i.toFixed(2)));
      y.push(parseFloat(i.toFixed(2)));
    }

    for (let j = 0; j < y.length; j++) {
      const row: number[] = [];
      for (let i = 0; i < x.length; i++) {
        row.push(calculateObjectiveFunction(x[i], y[j], currentFunctionType));
      }
      z.push(row);
    }

    return { x, y, z };
  }, [currentFunctionType]);

  // Run gradient descent
  const runGradientDescent = useCallback(() => {
    if (isRunning) return;

    setIsRunning(true);
    setCurrentIteration(0);

    const methods: Array<'sgd' | 'momentum' | 'adam'> = ['sgd', 'momentum', 'adam'];
    const newPaths: Record<string, OptimizationPath[]> = {};

    methods.forEach(method => {
      const path = optimize(
        startPoint.x,
        startPoint.y,
        learningRate,
        iterations,
        method,
        currentFunctionType
      );
      newPaths[method] = path;
    });

    setPaths(newPaths);

    // Animate path
    let iter = 0;
    const interval = setInterval(() => {
      iter += 1;
      setCurrentIteration(iter);
      if (iter >= iterations) {
        clearInterval(interval);
        setIsRunning(false);
      }
    }, 50);

    return () => clearInterval(interval);
  }, [isRunning, startPoint, learningRate, iterations, currentFunctionType]);

  // Calculate gradient at a point
  const calculateGradient = (x: number, y: number, type: string): [number, number] => {
    const h = 0.0001;
    const fx = calculateObjectiveFunction(x, y, type);
    const dfdx = (calculateObjectiveFunction(x + h, y, type) - fx) / h;
    const dfdy = (calculateObjectiveFunction(x, y + h, type) - fx) / h;
    return [dfdx, dfdy];
  };

  // Calculate objective function value
  const calculateObjectiveFunction = (x: number, y: number, type: string): number => {
    switch (type) {
      case 'quadratic':
        return x * x + y * y;
      case 'rosenbrock':
        return Math.pow(1 - x, 2) + 100 * Math.pow(y - x * x, 2);
      case 'rastrigin':
        return 20 + x * x + y * y - 10 * (Math.cos(2 * Math.PI * x) + Math.cos(2 * Math.PI * y));
      case 'ackley':
        return -20 * Math.exp(-0.2 * Math.sqrt(0.5 * (x * x + y * y))) -
               Math.exp(0.5 * (Math.cos(2 * Math.PI * x) + Math.cos(2 * Math.PI * y))) +
               Math.E + 20;
      default:
        return x * x + y * y;
    }
  };

  // Optimization algorithm
  const optimize = (
    startX: number,
    startY: number,
    lr: number,
    maxIter: number,
    method: 'sgd' | 'momentum' | 'adam',
    funcType: string
  ): OptimizationPath[] => {
    let x = startX;
    let y = startY;
    const path: OptimizationPath[] = [{ x, y, iteration: 0 }];

    let vx = 0; // Velocity x for momentum
    let vy = 0; // Velocity y for momentum
    const beta = 0.9; // Momentum coefficient

    let mx = 0; // First moment estimate x for Adam
    let my = 0; // First moment estimate y for Adam
    let vxAdam = 0; // Second moment estimate x for Adam
    let vyAdam = 0; // Second moment estimate y for Adam
    const beta1 = 0.9; // Adam beta1
    const beta2 = 0.999; // Adam beta2
    const epsilon = 1e-8; // Adam epsilon

    for (let i = 1; i <= maxIter; i++) {
      const [gradX, gradY] = calculateGradient(x, y, funcType);

      if (method === 'sgd') {
        // Standard SGD
        x = x - lr * gradX;
        y = y - lr * gradY;
      } else if (method === 'momentum') {
        // Momentum
        vx = beta * vx - lr * gradX;
        vy = beta * vy - lr * gradY;
        x = x + vx;
        y = y + vy;
      } else if (method === 'adam') {
        // Adam
        mx = beta1 * mx + (1 - beta1) * gradX;
        my = beta1 * my + (1 - beta1) * gradY;
        vxAdam = beta2 * vxAdam + (1 - beta2) * gradX * gradX;
        vyAdam = beta2 * vyAdam + (1 - beta2) * gradY * gradY;

        const mxHat = mx / (1 - Math.pow(beta1, i));
        const myHat = my / (1 - Math.pow(beta1, i));
        const vxHat = vxAdam / (1 - Math.pow(beta2, i));
        const vyHat = vyAdam / (1 - Math.pow(beta2, i));

        x = x - lr * mxHat / (Math.sqrt(vxHat) + epsilon);
        y = y - lr * myHat / (Math.sqrt(vyHat) + epsilon);
      }

      path.push({ x, y, iteration: i });

      // Check for convergence
      if (Math.abs(gradX) < 0.0001 && Math.abs(gradY) < 0.0001) {
        break;
      }
    }

    return path;
  };

  // Plotly traces
  const traces = useMemo(() => {
    const traces: any[] = [];

    // Contour plot
    if (currentShowContour) {
      traces.push({
        type: 'contour',
        z: contourData.z,
        x: contourData.x,
        y: contourData.y,
        colorscale: 'Viridis',
        showscale: true,
        name: 'Loss Landscape',
        opacity: 0.8,
      });
    }

    // Optimization paths
    if (currentShowPath && paths.sgd) {
      traces.push({
        type: 'scatter',
        mode: 'lines+markers',
        x: paths.sgd.map(p => p.x),
        y: paths.sgd.map(p => p.y),
        name: 'SGD',
        line: { color: '#ff0000', width: 3 },
        marker: { size: 4, color: '#ff0000' },
      });
    }

    if (currentShowPath && paths.momentum) {
      traces.push({
        type: 'scatter',
        mode: 'lines+markers',
        x: paths.momentum.map(p => p.x),
        y: paths.momentum.map(p => p.y),
        name: 'Momentum',
        line: { color: '#00ff00', width: 3 },
        marker: { size: 4, color: '#00ff00' },
      });
    }

    if (currentShowPath && paths.adam) {
      traces.push({
        type: 'scatter',
        mode: 'lines+markers',
        x: paths.adam.map(p => p.x),
        y: paths.adam.map(p => p.y),
        name: 'Adam',
        line: { color: '#0000ff', width: 3 },
        marker: { size: 4, color: '#0000ff' },
      });
    }

    // Start point
    traces.push({
      type: 'scatter',
      mode: 'markers',
      x: [startPoint.x],
      y: [startPoint.y],
      name: 'Start',
      marker: { size: 15, color: 'yellow', symbol: 'star' },
    });

    return traces;
  }, [contourData, paths, currentShowPath, startPoint]);

  const layout: any = {
    title: {
      text: `Gradient Descent - ${currentFunctionType.charAt(0).toUpperCase() + currentFunctionType.slice(1)} Function`,
      font: { size: 16 },
    },
    showlegend: true,
    hovermode: 'closest',
    xaxis: { title: 'x', range: [-3, 3] },
    yaxis: { title: 'y', range: [-3, 3] },
    margin: { l: 50, r: 50, t: 50, b: 50 },
  };

  const reset = () => {
    setPaths({});
    setCurrentIteration(0);
    setIsRunning(false);
  };

  return (
    <div className={`gradient-descent-visualizer ${className}`}>
      <div className="gd-controls">
        <div className="function-selector">
          <h4>Objective Function</h4>
          <select
            value={currentFunctionType}
            onChange={(e) => {
              reset();
              setCurrentFunctionType(e.target.value as any);
            }}
          >
            <option value="quadratic">Quadratic (x² + y²)</option>
            <option value="rosenbrock">Rosenbrock</option>
            <option value="rastrigin">Rastrigin</option>
            <option value="ackley">Ackley</option>
          </select>
        </div>

        <div className="method-selector">
          <h4>Optimization Method</h4>
          <select
            value={currentOptimizationMethod}
            onChange={(e) => setCurrentOptimizationMethod(e.target.value as any)}
          >
            <option value="sgd">SGD (Stochastic Gradient Descent)</option>
            <option value="momentum">Momentum</option>
            <option value="adam">Adam</option>
          </select>
        </div>

        <div className="param-controls">
          <h4>Parameters</h4>
          <label>
            Learning Rate: {learningRate}
            <input
              type="range"
              min="0.001"
              max="1"
              step="0.001"
              value={learningRate}
              onChange={(e) => setLearningRate(parseFloat(e.target.value))}
            />
          </label>
          <label>
            Max Iterations: {iterations}
            <input
              type="range"
              min="10"
              max="500"
              step="10"
              value={iterations}
              onChange={(e) => setIterations(parseInt(e.target.value))}
            />
          </label>
        </div>

        <div className="start-point-controls">
          <h4>Start Point</h4>
          <label>
            X: {startPoint.x}
            <input
              type="range"
              min="-3"
              max="3"
              step="0.1"
              value={startPoint.x}
              onChange={(e) => setStartPoint(prev => ({ ...prev, x: parseFloat(e.target.value) }))}
            />
          </label>
          <label>
            Y: {startPoint.y}
            <input
              type="range"
              min="-3"
              max="3"
              step="0.1"
              value={startPoint.y}
              onChange={(e) => setStartPoint(prev => ({ ...prev, y: parseFloat(e.target.value) }))}
            />
          </label>
        </div>

        <div className="display-controls">
          <h4>Display Options</h4>
          <label>
            <input
              type="checkbox"
              checked={currentShowContour}
              onChange={(e) => setCurrentShowContour(e.target.checked)}
            />
            Show Contour
          </label>
          <label>
            <input
              type="checkbox"
              checked={currentShowPath}
              onChange={(e) => setCurrentShowPath(e.target.checked)}
            />
            Show Paths
          </label>
        </div>

        <div className="action-buttons">
          <button
            onClick={runGradientDescent}
            disabled={isRunning}
            className={isRunning ? 'running' : ''}
          >
            {isRunning ? 'Running...' : 'Run Optimization'}
          </button>
          <button onClick={reset}>Reset</button>
        </div>

        <div className="iteration-info">
          <h4>Progress</h4>
          <p><strong>Iteration:</strong> {currentIteration} / {iterations}</p>
          {paths.sgd && paths.sgd[currentIteration] && (
            <>
              <p><strong>Current Position:</strong> ({paths.sgd[currentIteration].x.toFixed(4)}, {paths.sgd[currentIteration].y.toFixed(4)})</p>
              <p><strong>Loss:</strong> {calculateObjectiveFunction(paths.sgd[currentIteration].x, paths.sgd[currentIteration].y, currentFunctionType).toFixed(6)}</p>
            </>
          )}
        </div>
      </div>

      <div className="gd-plot">
        <Plot
          data={traces}
          layout={layout}
          config={{ responsive: true }}
          style={{ width: '100%', height: '600px' }}
        />
      </div>

      <div className="gd-info">
        <h4>Optimization Methods</h4>
        <div className="method-descriptions">
          <div className="method-desc">
            <h5>SGD (Stochastic Gradient Descent)</h5>
            <p>Updates parameters using gradient of loss function. Simple but can be slow to converge and may get stuck in local minima.</p>
            <p><strong>Formula:</strong> θ = θ - η∇J(θ)</p>
          </div>
          <div className="method-desc">
            <h5>Momentum</h5>
            <p>Accelerates SGD by adding a fraction of previous update vector. Helps overcome local minima and accelerates convergence.</p>
            <p><strong>Formula:</strong> v = βv - η∇J(θ), θ = θ + v</p>
          </div>
          <div className="method-desc">
            <h5>Adam</h5>
            <p>Adaptive moment estimation that combines ideas from RMSProp and Momentum. Adapts learning rates for each parameter.</p>
            <p><strong>Formula:</strong> Combines first and second moment estimates with bias correction</p>
          </div>
        </div>

        <div className="function-formula">
          <h4>Objective Function</h4>
          <div className="formula" dangerouslySetInnerHTML={{ __html: getFunctionFormula(currentFunctionType) }} />
        </div>
      </div>
    </div>
  );
}

function getFunctionFormula(type: string): string {
  switch (type) {
    case 'quadratic':
      return katex.renderToString(`f(x, y) = x^2 + y^2`);
    case 'rosenbrock':
      return katex.renderToString(`f(x, y) = (1-x)^2 + 100(y-x^2)^2`);
    case 'rastrigin':
      return katex.renderToString(`f(x, y) = 20 + x^2 + y^2 - 10(\\cos(2\\pi x) + \\cos(2\\pi y))`);
    case 'ackley':
      return katex.renderToString(`f(x, y) = -20e^{-0.2\\sqrt{0.5(x^2+y^2)}} - e^{0.5(\\cos(2\\pi x)+\\cos(2\\pi y))} + e + 20`);
    default:
      return '';
  }
}
