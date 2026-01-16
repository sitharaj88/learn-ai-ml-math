/**
 * InteractiveGraph - Interactive mathematical function visualization
 * Supports plotting various functions (linear, quadratic, exponential, logarithmic)
 * with interactive controls for parameters, zoom, and pan capabilities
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
  ReferenceLine,
  Brush,
} from 'recharts';
import 'katex/dist/katex.min.css';

interface FunctionParams {
  a: number;
  b: number;
  c: number;
  d: number;
}

interface InteractiveGraphProps {
  functionType?: 'linear' | 'quadratic' | 'exponential' | 'logarithmic' | 'sine' | 'cosine';
  initialParams?: Partial<FunctionParams>;
  xRange?: [number, number];
  showEquation?: boolean;
  showGrid?: boolean;
  className?: string;
}

const defaultParams: FunctionParams = {
  a: 1,
  b: 0,
  c: 0,
  d: 0,
};

export default function InteractiveGraph({
  functionType = 'linear',
  initialParams = {},
  xRange = [-10, 10],
  showEquation = true,
  showGrid = true,
  className = '',
}: InteractiveGraphProps) {
  const [params, setParams] = useState<FunctionParams>({ ...defaultParams, ...initialParams });
  const [zoomRange, setZoomRange] = useState<[number, number]>(xRange);
  const [showTangent, setShowTangent] = useState(false);
  const [tangentX, setTangentX] = useState(0);
  const [currentFunctionType, setCurrentFunctionType] = useState(functionType);

  // Generate data points for the function
  const data = useMemo(() => {
    const points: Array<{ x: number; y: number; tangent?: number }> = [];
    const step = (zoomRange[1] - zoomRange[0]) / 200;

    for (let x = zoomRange[0]; x <= zoomRange[1]; x += step) {
      const y = evaluateFunction(x, currentFunctionType, params);
      const point: { x: number; y: number; tangent?: number } = { x: parseFloat(x.toFixed(2)), y: parseFloat(y.toFixed(2)) };

      if (showTangent && Math.abs(x - tangentX) < step * 2) {
        const slope = evaluateDerivative(x, currentFunctionType, params);
        point.tangent = parseFloat((y + slope * (x - tangentX)).toFixed(2));
      }

      points.push(point);
    }

    return points;
  }, [params, zoomRange, currentFunctionType, showTangent, tangentX]);

  // Get function equation for display
  const equation = useMemo(() => {
    return getEquation(currentFunctionType, params);
  }, [currentFunctionType, params]);

  // Get derivative equation for display
  const derivativeEquation = useMemo(() => {
    return getDerivativeEquation(currentFunctionType, params);
  }, [currentFunctionType, params]);

  const handleParamChange = (key: keyof FunctionParams, value: number) => {
    setParams(prev => ({ ...prev, [key]: value }));
  };

  const handleZoom = (startIndex: number, endIndex: number) => {
    const start = data[startIndex]?.x ?? zoomRange[0];
    const end = data[endIndex]?.x ?? zoomRange[1];
    setZoomRange([start, end]);
  };

  const resetZoom = () => {
    setZoomRange(xRange);
  };

  return (
    <div className={`interactive-graph ${className}`}>
      {showEquation && (
        <div className="equation-display">
          <h3>Function</h3>
          <div className="equation" dangerouslySetInnerHTML={{ __html: equation }} />
          {showTangent && (
            <>
              <h4>Derivative</h4>
              <div className="equation" dangerouslySetInnerHTML={{ __html: derivativeEquation }} />
            </>
          )}
        </div>
      )}

      <div className="graph-controls">
        <div className="param-controls">
          <h4>Parameters</h4>
          <div className="param-group">
            <label>
              a: {params.a}
              <input
                type="range"
                min="-5"
                max="5"
                step="0.1"
                value={params.a}
                onChange={(e) => handleParamChange('a', parseFloat(e.target.value))}
              />
            </label>
            <label>
              b: {params.b}
              <input
                type="range"
                min="-5"
                max="5"
                step="0.1"
                value={params.b}
                onChange={(e) => handleParamChange('b', parseFloat(e.target.value))}
              />
            </label>
            <label>
              c: {params.c}
              <input
                type="range"
                min="-5"
                max="5"
                step="0.1"
                value={params.c}
                onChange={(e) => handleParamChange('c', parseFloat(e.target.value))}
              />
            </label>
            <label>
              d: {params.d}
              <input
                type="range"
                min="-5"
                max="5"
                step="0.1"
                value={params.d}
                onChange={(e) => handleParamChange('d', parseFloat(e.target.value))}
              />
            </label>
          </div>
        </div>

        <div className="function-selector">
          <h4>Function Type</h4>
          <select
            value={currentFunctionType}
            onChange={(e) => setCurrentFunctionType(e.target.value as any)}
          >
            <option value="linear">Linear (ax + b)</option>
            <option value="quadratic">Quadratic (ax² + bx + c)</option>
            <option value="exponential">Exponential (a·e^(bx) + c)</option>
            <option value="logarithmic">Logarithmic (a·ln(bx + c) + d)</option>
            <option value="sine">Sine (a·sin(bx + c) + d)</option>
            <option value="cosine">Cosine (a·cos(bx + c) + d)</option>
          </select>
        </div>

        <div className="display-controls">
          <h4>Display Options</h4>
          <label>
            <input
              type="checkbox"
              checked={showTangent}
              onChange={(e) => setShowTangent(e.target.checked)}
            />
            Show Tangent Line
          </label>
          {showTangent && (
            <label>
              Tangent at x: {tangentX}
              <input
                type="range"
                min={zoomRange[0]}
                max={zoomRange[1]}
                step="0.1"
                value={tangentX}
                onChange={(e) => setTangentX(parseFloat(e.target.value))}
              />
            </label>
          )}
          <button onClick={resetZoom} className="reset-zoom-btn">
            Reset Zoom
          </button>
        </div>
      </div>

      <div className="graph-container">
        <ResponsiveContainer width="100%" height={400}>
          <LineChart data={data} margin={{ top: 5, right: 30, left: 20, bottom: 5 }}>
            {showGrid && <CartesianGrid strokeDasharray="3 3" />}
            <XAxis
              dataKey="x"
              type="number"
              domain={[zoomRange[0], zoomRange[1]]}
              label={{ value: 'x', position: 'insideBottom', offset: -5 }}
            />
            <YAxis
              domain={['auto', 'auto']}
              label={{ value: 'f(x)', angle: -90, position: 'insideLeft' }}
            />
            <Tooltip
              formatter={(value: number | undefined) => [value?.toFixed(4) ?? '', 'y']}
              labelFormatter={(label) => `x = ${label}`}
            />
            <Legend />
            <Line
              type="monotone"
              dataKey="y"
              stroke="#8884d8"
              strokeWidth={2}
              dot={false}
              name="f(x)"
            />
            {showTangent && (
              <Line
                type="monotone"
                dataKey="tangent"
                stroke="#ff7300"
                strokeWidth={2}
                strokeDasharray="5 5"
                dot={false}
                name="Tangent"
              />
            )}
            <ReferenceLine x={0} stroke="#666" strokeDasharray="2 2" />
            <ReferenceLine y={0} stroke="#666" strokeDasharray="2 2" />
            <Brush
              dataKey="x"
              height={30}
              stroke="#8884d8"
              onChange={(e: any) => {
                if (e && e.startIndex !== undefined && e.endIndex !== undefined) {
                  handleZoom(e.startIndex, e.endIndex);
                }
              }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="graph-info">
        <h4>Key Points</h4>
        <div className="key-points">
          {currentFunctionType === 'linear' && (
            <>
              <p><strong>Y-intercept:</strong> ({0}, {params.b})</p>
              <p><strong>X-intercept:</strong> ({(-params.b / params.a).toFixed(2)}, 0)</p>
              <p><strong>Slope:</strong> {params.a}</p>
            </>
          )}
          {currentFunctionType === 'quadratic' && (
            <>
              <p><strong>Y-intercept:</strong> ({0}, {params.c})</p>
              <p><strong>Vertex:</strong> ({(-params.b / (2 * params.a)).toFixed(2)}, {(params.c - params.b * params.b / (4 * params.a)).toFixed(2)})</p>
              <p><strong>Axis of symmetry:</strong> x = {(-params.b / (2 * params.a)).toFixed(2)}</p>
            </>
          )}
          {currentFunctionType === 'exponential' && (
            <>
              <p><strong>Y-intercept:</strong> ({0}, {(params.a + params.c).toFixed(2)})</p>
              <p><strong>Horizontal asymptote:</strong> y = {params.c}</p>
              <p><strong>Growth rate:</strong> {params.b > 0 ? 'Growing' : 'Decaying'}</p>
            </>
          )}
          {currentFunctionType === 'logarithmic' && (
            <>
              <p><strong>Domain:</strong> x &gt; {(-params.c / params.b).toFixed(2)}</p>
              <p><strong>X-intercept:</strong> ({((Math.exp(-params.d / params.a) - params.c) / params.b).toFixed(2)}, 0)</p>
              <p><strong>Vertical asymptote:</strong> x = {(-params.c / params.b).toFixed(2)}</p>
            </>
          )}
          {currentFunctionType === 'sine' && (
            <>
              <p><strong>Amplitude:</strong> {Math.abs(params.a)}</p>
              <p><strong>Period:</strong> {(2 * Math.PI / Math.abs(params.b)).toFixed(2)}</p>
              <p><strong>Phase shift:</strong> {(-params.c / params.b).toFixed(2)}</p>
              <p><strong>Vertical shift:</strong> {params.d}</p>
            </>
          )}
          {currentFunctionType === 'cosine' && (
            <>
              <p><strong>Amplitude:</strong> {Math.abs(params.a)}</p>
              <p><strong>Period:</strong> {(2 * Math.PI / Math.abs(params.b)).toFixed(2)}</p>
              <p><strong>Phase shift:</strong> {(-params.c / params.b).toFixed(2)}</p>
              <p><strong>Vertical shift:</strong> {params.d}</p>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

// Helper functions
function evaluateFunction(x: number, type: string, params: FunctionParams): number {
  const { a, b, c, d } = params;

  switch (type) {
    case 'linear':
      return a * x + b;
    case 'quadratic':
      return a * x * x + b * x + c;
    case 'exponential':
      return a * Math.exp(b * x) + c;
    case 'logarithmic':
      const arg = b * x + c;
      return arg > 0 ? a * Math.log(arg) + d : NaN;
    case 'sine':
      return a * Math.sin(b * x + c) + d;
    case 'cosine':
      return a * Math.cos(b * x + c) + d;
    default:
      return 0;
  }
}

function evaluateDerivative(x: number, type: string, params: FunctionParams): number {
  const { a, b, c } = params;

  switch (type) {
    case 'linear':
      return a;
    case 'quadratic':
      return 2 * a * x + b;
    case 'exponential':
      return a * b * Math.exp(b * x);
    case 'logarithmic':
      const arg = b * x + c;
      return arg > 0 ? (a * b) / arg : 0;
    case 'sine':
      return a * b * Math.cos(b * x + c);
    case 'cosine':
      return -a * b * Math.sin(b * x + c);
    default:
      return 0;
  }
}

function getEquation(type: string, params: FunctionParams): string {
  const { a, b, c, d } = params;

  switch (type) {
    case 'linear':
      return katex.renderToString(`${a === 1 ? '' : a === -1 ? '-' : a}x ${b >= 0 ? '+' : '-'} ${Math.abs(b)}`);
    case 'quadratic':
      return katex.renderToString(`${a === 1 ? '' : a === -1 ? '-' : a}x^2 ${b >= 0 ? '+' : '-'} ${Math.abs(b)}x ${c >= 0 ? '+' : '-'} ${Math.abs(c)}`);
    case 'exponential':
      return katex.renderToString(`${a === 1 ? '' : a === -1 ? '-' : a}e^{${b}x} ${c >= 0 ? '+' : '-'} ${Math.abs(c)}`);
    case 'logarithmic':
      return katex.renderToString(`${a === 1 ? '' : a === -1 ? '-' : a}\\ln(${b === 1 ? '' : b}x ${c >= 0 ? '+' : '-'} ${Math.abs(c)}) ${d >= 0 ? '+' : '-'} ${Math.abs(d)}`);
    case 'sine':
      return katex.renderToString(`${a === 1 ? '' : a === -1 ? '-' : a}\\sin(${b === 1 ? '' : b}x ${c >= 0 ? '+' : '-'} ${Math.abs(c)}) ${d >= 0 ? '+' : '-'} ${Math.abs(d)}`);
    case 'cosine':
      return katex.renderToString(`${a === 1 ? '' : a === -1 ? '-' : a}\\cos(${b === 1 ? '' : b}x ${c >= 0 ? '+' : '-'} ${Math.abs(c)}) ${d >= 0 ? '+' : '-'} ${Math.abs(d)}`);
    default:
      return '';
  }
}

function getDerivativeEquation(type: string, params: FunctionParams): string {
  const { a, b, c } = params;

  switch (type) {
    case 'linear':
      return katex.renderToString(`f'(x) = ${a}`);
    case 'quadratic':
      return katex.renderToString(`f'(x) = ${2 * a}x ${b >= 0 ? '+' : '-'} ${Math.abs(b)}`);
    case 'exponential':
      return katex.renderToString(`f'(x) = ${a * b}e^{${b}x}`);
    case 'logarithmic':
      return katex.renderToString(`f'(x) = \\frac{${a * b}}{${b === 1 ? '' : b}x ${c >= 0 ? '+' : '-'} ${Math.abs(c)}}`);
    case 'sine':
      return katex.renderToString(`f'(x) = ${a * b}\\cos(${b === 1 ? '' : b}x ${c >= 0 ? '+' : '-'} ${Math.abs(c)})`);
    case 'cosine':
      return katex.renderToString(`f'(x) = ${-a * b}\\sin(${b === 1 ? '' : b}x ${c >= 0 ? '+' : '-'} ${Math.abs(c)})`);
    default:
      return '';
  }
}

// Import katex for equation rendering
import katex from 'katex';
