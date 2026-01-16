/**
 * VectorVisualizer - Interactive vector and matrix visualization
 * Supports 2D/3D vector visualization, matrix transformation visualization,
 * interactive controls for vector operations, and visual representation of dot/cross products
 */

import React, { useState, useMemo } from 'react';
import Plot from 'react-plotly.js';
import 'katex/dist/katex.min.css';

interface Vector2D {
  x: number;
  y: number;
}

interface Vector3D {
  x: number;
  y: number;
  z: number;
}

interface Matrix3x3 {
  m00: number; m01: number; m02: number;
  m10: number; m11: number; m12: number;
  m20: number; m21: number; m22: number;
}

interface VectorOperations2D {
  dot: string;
  magnitude1: string;
  magnitude2: string;
  angle: string;
  add: Vector2D;
  subtract: Vector2D;
}

interface VectorOperations3D {
  dot: string;
  magnitude1: string;
  magnitude2: string;
  angle: string;
  cross: Vector3D;
  add: Vector3D;
  subtract: Vector3D;
}

interface VectorVisualizerProps {
  mode?: '2d' | '3d';
  initialVectors?: (Vector2D | Vector3D)[];
  initialMatrix?: Partial<Matrix3x3>;
  showOperations?: boolean;
  className?: string;
}

const identityMatrix: Matrix3x3 = {
  m00: 1, m01: 0, m02: 0,
  m10: 0, m11: 1, m12: 0,
  m20: 0, m21: 0, m22: 1,
};

export default function VectorVisualizer({
  mode = '2d',
  initialVectors = [],
  initialMatrix = {},
  showOperations = true,
  className = '',
}: VectorVisualizerProps) {
  const [vectors, setVectors] = useState<(Vector2D | Vector3D)[]>(
    initialVectors.length > 0 ? initialVectors : [{ x: 1, y: 1 }, { x: 2, y: 0 }]
  );
  const [matrix, setMatrix] = useState<Matrix3x3>({ ...identityMatrix, ...initialMatrix });
  const [showMatrix, setShowMatrix] = useState(false);
  const [selectedOperation, setSelectedOperation] = useState<'none' | 'dot' | 'cross' | 'add' | 'subtract'>('none');
  const [animationSpeed, setAnimationSpeed] = useState(1);

  // Calculate vector operations
  const operations = useMemo(() => {
    if (vectors.length < 2) return null;

    const v1 = vectors[0];
    const v2 = vectors[1];

    if (mode === '2d') {
      const v1_2d = v1 as Vector2D;
      const v2_2d = v2 as Vector2D;

      const dotProduct = v1_2d.x * v2_2d.x + v1_2d.y * v2_2d.y;
      const mag1 = Math.sqrt(v1_2d.x * v1_2d.x + v1_2d.y * v1_2d.y);
      const mag2 = Math.sqrt(v2_2d.x * v2_2d.x + v2_2d.y * v2_2d.y);
      const angleRad = Math.acos(dotProduct / (mag1 * mag2));
      const angleDeg = (angleRad * 180) / Math.PI;

      const result: VectorOperations2D = {
        dot: dotProduct.toFixed(4),
        magnitude1: mag1.toFixed(4),
        magnitude2: mag2.toFixed(4),
        angle: angleDeg.toFixed(2),
        add: { x: v1_2d.x + v2_2d.x, y: v1_2d.y + v2_2d.y },
        subtract: { x: v1_2d.x - v2_2d.x, y: v1_2d.y - v2_2d.y },
      };

      return result;
    } else {
      const v1_3d = v1 as Vector3D;
      const v2_3d = v2 as Vector3D;

      const dotProduct = v1_3d.x * v2_3d.x + v1_3d.y * v2_3d.y + v1_3d.z * v2_3d.z;
      const mag1 = Math.sqrt(v1_3d.x * v1_3d.x + v1_3d.y * v1_3d.y + v1_3d.z * v1_3d.z);
      const mag2 = Math.sqrt(v2_3d.x * v2_3d.x + v2_3d.y * v2_3d.y + v2_3d.z * v2_3d.z);
      const angleRad = Math.acos(dotProduct / (mag1 * mag2));
      const angleDeg = (angleRad * 180) / Math.PI;

      const result: VectorOperations3D = {
        dot: dotProduct.toFixed(4),
        magnitude1: mag1.toFixed(4),
        magnitude2: mag2.toFixed(4),
        angle: angleDeg.toFixed(2),
        cross: {
          x: v1_3d.y * v2_3d.z - v1_3d.z * v2_3d.y,
          y: v1_3d.z * v2_3d.x - v1_3d.x * v2_3d.z,
          z: v1_3d.x * v2_3d.y - v1_3d.y * v2_3d.x,
        },
        add: { x: v1_3d.x + v2_3d.x, y: v1_3d.y + v2_3d.y, z: v1_3d.z + v2_3d.z },
        subtract: { x: v1_3d.x - v2_3d.x, y: v1_3d.y - v2_3d.y, z: v1_3d.z - v2_3d.z },
      };

      return result;
    }
  }, [vectors, mode]);

  // Apply matrix transformation
  const transformedVectors = useMemo(() => {
    if (!showMatrix) return vectors;

    return vectors.map(v => {
      if (mode === '2d') {
        const v2d = v as Vector2D;
        return {
          x: matrix.m00 * v2d.x + matrix.m01 * v2d.y + matrix.m02,
          y: matrix.m10 * v2d.x + matrix.m11 * v2d.y + matrix.m12,
        };
      } else {
        const v3d = v as Vector3D;
        return {
          x: matrix.m00 * v3d.x + matrix.m01 * v3d.y + matrix.m02 * v3d.z,
          y: matrix.m10 * v3d.x + matrix.m11 * v3d.y + matrix.m12 * v3d.z,
          z: matrix.m20 * v3d.x + matrix.m21 * v3d.y + matrix.m22 * v3d.z,
        };
      }
    });
  }, [vectors, matrix, showMatrix, mode]);

  // Generate plotly data
  const plotData = useMemo(() => {
    const data: any[] = [];

    // Add original vectors
    vectors.forEach((v, index) => {
      const color = `hsl(${index * 60}, 70%, 50%)`;
      const trace: any = {
        type: mode === '2d' ? 'scatter' : 'scatter3d',
        mode: 'lines+markers',
        name: `Vector ${index + 1}`,
        line: { color, width: 3 },
        marker: { size: 8, color },
      };

      if (mode === '2d') {
        const v2d = v as Vector2D;
        trace.x = [0, v2d.x];
        trace.y = [0, v2d.y];
      } else {
        const v3d = v as Vector3D;
        trace.x = [0, v3d.x];
        trace.y = [0, v3d.y];
        trace.z = [0, v3d.z];
      }

      data.push(trace);
    });

    // Add transformed vectors
    if (showMatrix) {
      transformedVectors.forEach((v, index) => {
        const color = `hsl(${index * 60}, 70%, 70%)`;
        const trace: any = {
          type: mode === '2d' ? 'scatter' : 'scatter3d',
          mode: 'lines+markers',
          name: `Transformed ${index + 1}`,
          line: { color, width: 3, dash: 'dash' },
          marker: { size: 6, color },
        };

        if (mode === '2d') {
          const v2d = v as Vector2D;
          trace.x = [0, v2d.x];
          trace.y = [0, v2d.y];
        } else {
          const v3d = v as Vector3D;
          trace.x = [0, v3d.x];
          trace.y = [0, v3d.y];
          trace.z = [0, v3d.z];
        }

        data.push(trace);
      });
    }

    // Add operation result
    if (showOperations && operations && selectedOperation !== 'none') {
      let resultVector: Vector2D | Vector3D | null = null;
      let resultName = '';

      if (selectedOperation === 'add' && 'add' in operations) {
        resultVector = operations.add as Vector2D | Vector3D;
        resultName = 'Sum';
      } else if (selectedOperation === 'subtract' && 'subtract' in operations) {
        resultVector = operations.subtract as Vector2D | Vector3D;
        resultName = 'Difference';
      } else if (selectedOperation === 'cross' && 'cross' in operations) {
        resultVector = operations.cross as Vector2D | Vector3D;
        resultName = 'Cross Product';
      }

      if (resultVector) {
        const trace: any = {
          type: mode === '2d' ? 'scatter' : 'scatter3d',
          mode: 'lines+markers',
          name: resultName,
          line: { color: 'black', width: 4 },
          marker: { size: 10, color: 'black' },
        };

        if (mode === '2d') {
          const v2d = resultVector as Vector2D;
          trace.x = [0, v2d.x];
          trace.y = [0, v2d.y];
        } else {
          const v3d = resultVector as Vector3D;
          trace.x = [0, v3d.x];
          trace.y = [0, v3d.y];
          trace.z = [0, v3d.z];
        }

        data.push(trace);
      }
    }

    return data;
  }, [vectors, transformedVectors, showMatrix, showOperations, operations, selectedOperation, mode]);

  // Plotly layout
  const layout = useMemo(() => ({
    title: { text: `${mode === '2d' ? '2D' : '3D'} Vector Visualization` },
    showlegend: true,
    hovermode: 'closest' as const,
    xaxis: mode === '2d' ? { title: { text: 'X' }, range: [-5, 5], zeroline: true } : undefined,
    yaxis: mode === '2d' ? { title: { text: 'Y' }, range: [-5, 5], zeroline: true } : undefined,
    scene: mode === '3d' ? {
      xaxis: { title: { text: 'X' }, range: [-5, 5] },
      yaxis: { title: { text: 'Y' }, range: [-5, 5] },
      zaxis: { title: { text: 'Z' }, range: [-5, 5] },
    } : undefined,
    margin: { l: 0, r: 0, t: 30, b: 0 },
  }), [mode]);

  const handleVectorChange = (index: number, axis: 'x' | 'y' | 'z', value: number) => {
    setVectors(prev => {
      const newVectors = [...prev];
      newVectors[index] = { ...newVectors[index], [axis]: value };
      return newVectors;
    });
  };

  const handleMatrixChange = (key: keyof Matrix3x3, value: number) => {
    setMatrix(prev => ({ ...prev, [key]: value }));
  };

  const addVector = () => {
    if (mode === '2d') {
      setVectors(prev => [...prev, { x: 1, y: 1 }]);
    } else {
      setVectors(prev => [...prev, { x: 1, y: 1, z: 1 }]);
    }
  };

  const removeVector = (index: number) => {
    setVectors(prev => prev.filter((_, i) => i !== index));
  };

  const resetMatrix = () => {
    setMatrix({ ...identityMatrix });
  };

  return (
    <div className={`vector-visualizer ${className}`}>
      <div className="vector-controls">
        <div className="mode-selector">
          <h4>Visualization Mode</h4>
          <button
            className={mode === '2d' ? 'active' : ''}
            onClick={() => {
              setVectors([{ x: 1, y: 1 }, { x: 2, y: 0 }]);
            }}
          >
            2D
          </button>
          <button
            className={mode === '3d' ? 'active' : ''}
            onClick={() => {
              setVectors([{ x: 1, y: 1, z: 1 }, { x: 2, y: 0, z: 0 }]);
            }}
          >
            3D
          </button>
        </div>

        <div className="vector-list">
          <h4>Vectors</h4>
          {vectors.map((v, index) => (
            <div key={index} className="vector-item">
              <span>Vector {index + 1}:</span>
              <label>
                x: {v.x}
                <input
                  type="range"
                  min="-5"
                  max="5"
                  step="0.1"
                  value={v.x}
                  onChange={(e) => handleVectorChange(index, 'x', parseFloat(e.target.value))}
                />
              </label>
              <label>
                y: {v.y}
                <input
                  type="range"
                  min="-5"
                  max="5"
                  step="0.1"
                  value={v.y}
                  onChange={(e) => handleVectorChange(index, 'y', parseFloat(e.target.value))}
                />
              </label>
              {mode === '3d' && (
                <label>
                  z: {(v as Vector3D).z}
                  <input
                    type="range"
                    min="-5"
                    max="5"
                    step="0.1"
                    value={(v as Vector3D).z}
                    onChange={(e) => handleVectorChange(index, 'z', parseFloat(e.target.value))}
                  />
                </label>
              )}
              <button onClick={() => removeVector(index)}>Remove</button>
            </div>
          ))}
          <button onClick={addVector}>Add Vector</button>
        </div>

        {showOperations && operations && (
          <div className="vector-operations">
            <h4>Vector Operations</h4>
            <select
              value={selectedOperation}
              onChange={(e) => setSelectedOperation(e.target.value as any)}
            >
              <option value="none">None</option>
              <option value="dot">Dot Product</option>
              {mode === '3d' && <option value="cross">Cross Product</option>}
              <option value="add">Addition</option>
              <option value="subtract">Subtraction</option>
            </select>

            {selectedOperation === 'dot' && (
              <div className="operation-result">
                <p><strong>Dot Product:</strong> {operations.dot}</p>
                <p><strong>Angle between vectors:</strong> {operations.angle}°</p>
              </div>
            )}

            {selectedOperation === 'cross' && 'cross' in operations && (
              <div className="operation-result">
                <p><strong>Cross Product:</strong> ({(operations.cross as Vector3D).x.toFixed(2)}, {(operations.cross as Vector3D).y.toFixed(2)}, {(operations.cross as Vector3D).z.toFixed(2)})</p>
              </div>
            )}
          </div>
        )}

        <div className="matrix-controls">
          <h4>Matrix Transformation</h4>
          <label>
            <input
              type="checkbox"
              checked={showMatrix}
              onChange={(e) => setShowMatrix(e.target.checked)}
            />
            Enable Transformation
          </label>

          {showMatrix && (
            <>
              <div className="matrix-grid">
                {Object.entries(matrix).map(([key, value]) => (
                  <div key={key} className="matrix-cell">
                    <label>{key}:</label>
                    <input
                      type="number"
                      step="0.1"
                      value={value}
                      onChange={(e) => handleMatrixChange(key as keyof Matrix3x3, parseFloat(e.target.value))}
                    />
                  </div>
                ))}
              </div>
              <button onClick={resetMatrix}>Reset to Identity</button>
            </>
          )}
        </div>
      </div>

      <div className="vector-plot">
        <Plot
          data={plotData}
          layout={layout}
          config={{ responsive: true }}
          style={{ width: '100%', height: '500px' }}
        />
      </div>

      {operations && (
        <div className="vector-info">
          <h4>Vector Properties</h4>
          <div className="vector-properties">
            <p><strong>Vector 1 Magnitude:</strong> {operations.magnitude1}</p>
            <p><strong>Vector 2 Magnitude:</strong> {operations.magnitude2}</p>
          </div>
        </div>
      )}
    </div>
  );
}
