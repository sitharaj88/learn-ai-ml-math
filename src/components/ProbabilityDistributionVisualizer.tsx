/**
 * ProbabilityDistributionVisualizer - Interactive probability distributions
 * Visualize common distributions (normal, binomial, Poisson, exponential)
 * with interactive parameter controls, PDF/CDF curves, and statistical properties
 */

import React, { useState, useMemo } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  AreaChart,
  Area,
} from 'recharts';
import katex from 'katex';
import 'katex/dist/katex.min.css';

interface DistributionParams {
  normal: { mean: number; stdDev: number };
  binomial: { n: number; p: number };
  poisson: { lambda: number };
  exponential: { lambda: number };
}

interface ProbabilityDistributionVisualizerProps {
  distributionType?: 'normal' | 'binomial' | 'poisson' | 'exponential';
  initialParams?: Partial<DistributionParams>;
  showPDF?: boolean;
  showCDF?: boolean;
  className?: string;
}

const defaultParams: DistributionParams = {
  normal: { mean: 0, stdDev: 1 },
  binomial: { n: 10, p: 0.5 },
  poisson: { lambda: 5 },
  exponential: { lambda: 1 },
};

export default function ProbabilityDistributionVisualizer({
  distributionType = 'normal',
  initialParams = {},
  showPDF = true,
  showCDF = false,
  className = '',
}: ProbabilityDistributionVisualizerProps) {
  const [params, setParams] = useState<DistributionParams>({
    ...defaultParams,
    ...initialParams,
  });
  const [xRange, setXRange] = useState<[number, number]>([-5, 5]);
  const [currentDistributionType, setCurrentDistributionType] = useState(distributionType);
  const [currentShowPDF, setCurrentShowPDF] = useState(showPDF);
  const [currentShowCDF, setCurrentShowCDF] = useState(showCDF);

  // Generate data points for the distribution
  const data = useMemo(() => {
    const points: Array<{ x: number; pdf: number; cdf: number }> = [];
    const step = (xRange[1] - xRange[0]) / 200;

    for (let x = xRange[0]; x <= xRange[1]; x += step) {
      const pdf = calculatePDF(x, currentDistributionType, params);
      const cdf = calculateCDF(x, currentDistributionType, params);
      points.push({
        x: parseFloat(x.toFixed(2)),
        pdf: parseFloat(pdf.toFixed(6)),
        cdf: parseFloat(cdf.toFixed(6)),
      });
    }

    return points;
  }, [params, xRange, currentDistributionType]);

  // Calculate statistical properties
  const stats = useMemo(() => {
    switch (currentDistributionType) {
      case 'normal':
        return {
          mean: params.normal.mean,
          variance: params.normal.stdDev * params.normal.stdDev,
          stdDev: params.normal.stdDev,
          skewness: 0,
          kurtosis: 3,
        };
      case 'binomial':
        const { n, p } = params.binomial;
        return {
          mean: n * p,
          variance: n * p * (1 - p),
          stdDev: Math.sqrt(n * p * (1 - p)),
          skewness: (1 - 2 * p) / Math.sqrt(n * p * (1 - p)),
          kurtosis: 3 + (1 - 6 * p * (1 - p)) / (n * p * (1 - p)),
        };
      case 'poisson':
        const lambda = params.poisson.lambda;
        return {
          mean: lambda,
          variance: lambda,
          stdDev: Math.sqrt(lambda),
          skewness: 1 / Math.sqrt(lambda),
          kurtosis: 3 + 1 / lambda,
        };
      case 'exponential':
        const expLambda = params.exponential.lambda;
        return {
          mean: 1 / expLambda,
          variance: 1 / (expLambda * expLambda),
          stdDev: 1 / expLambda,
          skewness: 2,
          kurtosis: 9,
        };
      default:
        return { mean: 0, variance: 0, stdDev: 0, skewness: 0, kurtosis: 0 };
    }
  }, [params, currentDistributionType]);

  const handleParamChange = (distribution: keyof DistributionParams, param: string, value: number) => {
    setParams(prev => ({
      ...prev,
      [distribution]: {
        ...prev[distribution],
        [param]: value,
      },
    }));
  };

  const resetParams = () => {
    setParams({ ...defaultParams });
  };

  return (
    <div className={`probability-distribution-visualizer ${className}`}>
      <div className="distribution-controls">
        <div className="distribution-selector">
          <h4>Distribution Type</h4>
          <select
            value={currentDistributionType}
            onChange={(e) => setCurrentDistributionType(e.target.value as any)}
          >
            <option value="normal">Normal Distribution</option>
            <option value="binomial">Binomial Distribution</option>
            <option value="poisson">Poisson Distribution</option>
            <option value="exponential">Exponential Distribution</option>
          </select>
        </div>

        <div className="param-controls">
          <h4>Parameters</h4>
          {currentDistributionType === 'normal' && (
            <div className="param-group">
              <label>
                Mean (μ): {params.normal.mean}
                <input
                  type="range"
                  min="-5"
                  max="5"
                  step="0.1"
                  value={params.normal.mean}
                  onChange={(e) => handleParamChange('normal', 'mean', parseFloat(e.target.value))}
                />
              </label>
              <label>
                Standard Deviation (σ): {params.normal.stdDev}
                <input
                  type="range"
                  min="0.1"
                  max="3"
                  step="0.1"
                  value={params.normal.stdDev}
                  onChange={(e) => handleParamChange('normal', 'stdDev', parseFloat(e.target.value))}
                />
              </label>
            </div>
          )}

          {currentDistributionType === 'binomial' && (
            <div className="param-group">
              <label>
                Number of Trials (n): {params.binomial.n}
                <input
                  type="range"
                  min="1"
                  max="50"
                  step="1"
                  value={params.binomial.n}
                  onChange={(e) => handleParamChange('binomial', 'n', parseFloat(e.target.value))}
                />
              </label>
              <label>
                Probability of Success (p): {params.binomial.p}
                <input
                  type="range"
                  min="0.01"
                  max="0.99"
                  step="0.01"
                  value={params.binomial.p}
                  onChange={(e) => handleParamChange('binomial', 'p', parseFloat(e.target.value))}
                />
              </label>
            </div>
          )}

          {currentDistributionType === 'poisson' && (
            <div className="param-group">
              <label>
                Rate Parameter (λ): {params.poisson.lambda}
                <input
                  type="range"
                  min="0.1"
                  max="20"
                  step="0.1"
                  value={params.poisson.lambda}
                  onChange={(e) => handleParamChange('poisson', 'lambda', parseFloat(e.target.value))}
                />
              </label>
            </div>
          )}

          {currentDistributionType === 'exponential' && (
            <div className="param-group">
              <label>
                Rate Parameter (λ): {params.exponential.lambda}
                <input
                  type="range"
                  min="0.1"
                  max="5"
                  step="0.1"
                  value={params.exponential.lambda}
                  onChange={(e) => handleParamChange('exponential', 'lambda', parseFloat(e.target.value))}
                />
              </label>
            </div>
          )}
        </div>

        <div className="display-controls">
          <h4>Display Options</h4>
          <label>
            <input
              type="checkbox"
              checked={currentShowPDF}
              onChange={(e) => setCurrentShowPDF(e.target.checked)}
            />
            Show PDF
          </label>
          <label>
            <input
              type="checkbox"
              checked={currentShowCDF}
              onChange={(e) => setCurrentShowCDF(e.target.checked)}
            />
            Show CDF
          </label>
          <button onClick={resetParams}>Reset Parameters</button>
        </div>
      </div>

      <div className="distribution-plot">
        <ResponsiveContainer width="100%" height={400}>
          <LineChart data={data} margin={{ top: 5, right: 30, left: 20, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis
              dataKey="x"
              type="number"
              domain={[xRange[0], xRange[1]]}
              label={{ value: 'x', position: 'insideBottom', offset: -5 }}
            />
            <YAxis
              domain={['auto', 'auto']}
              label={{ value: 'Probability', angle: -90, position: 'insideLeft' }}
            />
            <Tooltip
              formatter={(value: number | undefined) => [value?.toFixed(6) ?? '', '']}
              labelFormatter={(label) => `x = ${label}`}
            />
            <Legend />
            {currentShowPDF && (
              <Line
                type="monotone"
                dataKey="pdf"
                stroke="#8884d8"
                strokeWidth={2}
                dot={false}
                name="PDF"
              />
            )}
            {currentShowCDF && (
              <Line
                type="monotone"
                dataKey="cdf"
                stroke="#ff7300"
                strokeWidth={2}
                strokeDasharray="5 5"
                dot={false}
                name="CDF"
              />
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="distribution-info">
        <h4>Statistical Properties</h4>
        <div className="stats-grid">
          <div className="stat-item">
            <strong>Mean (μ):</strong> {stats.mean.toFixed(4)}
          </div>
          <div className="stat-item">
            <strong>Variance (σ²):</strong> {stats.variance.toFixed(4)}
          </div>
          <div className="stat-item">
            <strong>Standard Deviation (σ):</strong> {stats.stdDev.toFixed(4)}
          </div>
          <div className="stat-item">
            <strong>Skewness:</strong> {stats.skewness.toFixed(4)}
          </div>
          <div className="stat-item">
            <strong>Kurtosis:</strong> {stats.kurtosis.toFixed(4)}
          </div>
        </div>

        <div className="distribution-formula">
          <h4>Probability Density Function</h4>
          <div className="formula" dangerouslySetInnerHTML={{ __html: getPDFFormula(currentDistributionType, params) }} />
        </div>

        <div className="distribution-formula">
          <h4>Cumulative Distribution Function</h4>
          <div className="formula" dangerouslySetInnerHTML={{ __html: getCDFFormula(currentDistributionType, params) }} />
        </div>
      </div>
    </div>
  );
}

// Helper functions
function calculatePDF(x: number, type: string, params: DistributionParams): number {
  switch (type) {
    case 'normal':
      const { mean, stdDev } = params.normal;
      const exponent = -0.5 * Math.pow((x - mean) / stdDev, 2);
      return (1 / (stdDev * Math.sqrt(2 * Math.PI))) * Math.exp(exponent);
    case 'binomial':
      const { n, p } = params.binomial;
      if (x < 0 || x > n || !Number.isInteger(x)) return 0;
      return binomialCoefficient(n, x) * Math.pow(p, x) * Math.pow(1 - p, n - x);
    case 'poisson':
      const lambda = params.poisson.lambda;
      if (x < 0 || !Number.isInteger(x)) return 0;
      return (Math.pow(lambda, x) * Math.exp(-lambda)) / factorial(x);
    case 'exponential':
      const expLambda = params.exponential.lambda;
      if (x < 0) return 0;
      return expLambda * Math.exp(-expLambda * x);
    default:
      return 0;
  }
}

function calculateCDF(x: number, type: string, params: DistributionParams): number {
  switch (type) {
    case 'normal':
      const { mean, stdDev } = params.normal;
      return 0.5 * (1 + erf((x - mean) / (stdDev * Math.sqrt(2))));
    case 'binomial':
      const { n, p } = params.binomial;
      let cdf = 0;
      for (let i = 0; i <= Math.min(Math.floor(x), n); i++) {
        cdf += binomialCoefficient(n, i) * Math.pow(p, i) * Math.pow(1 - p, n - i);
      }
      return cdf;
    case 'poisson':
      const lambda = params.poisson.lambda;
      let poissonCdf = 0;
      for (let i = 0; i <= Math.floor(x); i++) {
        poissonCdf += (Math.pow(lambda, i) * Math.exp(-lambda)) / factorial(i);
      }
      return poissonCdf;
    case 'exponential':
      const expLambda = params.exponential.lambda;
      if (x < 0) return 0;
      return 1 - Math.exp(-expLambda * x);
    default:
      return 0;
  }
}

function binomialCoefficient(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  let result = 1;
  for (let i = 0; i < k; i++) {
    result = result * (n - i) / (i + 1);
  }
  return result;
}

function factorial(n: number): number {
  if (n < 0) return 0;
  if (n <= 1) return 1;
  let result = 1;
  for (let i = 2; i <= n; i++) {
    result *= i;
  }
  return result;
}

// Error function approximation
function erf(x: number): number {
  const sign = x >= 0 ? 1 : -1;
  x = Math.abs(x);
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const p = 0.3275911;

  const t = 1.0 / (1.0 + p * x);
  const y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-x * x);

  return sign * y;
}

function getPDFFormula(type: string, params: DistributionParams): string {
  switch (type) {
    case 'normal':
      return katex.renderToString(`f(x) = \\frac{1}{\\sigma\\sqrt{2\\pi}} e^{-\\frac{(x-\\mu)^2}{2\\sigma^2}}`);
    case 'binomial':
      return katex.renderToString(`P(X = k) = \\binom{n}{k} p^k (1-p)^{n-k}`);
    case 'poisson':
      return katex.renderToString(`P(X = k) = \\frac{\\lambda^k e^{-\\lambda}}{k!}`);
    case 'exponential':
      return katex.renderToString(`f(x) = \\lambda e^{-\\lambda x}`);
    default:
      return '';
  }
}

function getCDFFormula(type: string, params: DistributionParams): string {
  switch (type) {
    case 'normal':
      return katex.renderToString(`F(x) = \\frac{1}{2}\\left[1 + \\text{erf}\\left(\\frac{x-\\mu}{\\sigma\\sqrt{2}}\\right)\\right]`);
    case 'binomial':
      return katex.renderToString(`F(x) = \\sum_{k=0}^{\\lfloor x \\rfloor} \\binom{n}{k} p^k (1-p)^{n-k}`);
    case 'poisson':
      return katex.renderToString(`F(x) = \\sum_{k=0}^{\\lfloor x \\rfloor} \\frac{\\lambda^k e^{-\\lambda}}{k!}`);
    case 'exponential':
      return katex.renderToString(`F(x) = 1 - e^{-\\lambda x}`);
    default:
      return '';
  }
}
