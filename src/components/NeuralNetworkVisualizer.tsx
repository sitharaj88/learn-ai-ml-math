/**
 * NeuralNetworkVisualizer - Interactive neural network visualization
 * Visualize network architecture, show forward propagation,
 * interactive layer controls, display weights and activations
 */

import React, { useState, useMemo, useCallback } from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';

interface Layer {
  id: string;
  name: string;
  neurons: number;
  activation: 'sigmoid' | 'relu' | 'tanh' | 'softmax';
  weights: number[][];
  biases: number[];
}

interface NeuralNetworkVisualizerProps {
  initialLayers?: Layer[];
  showWeights?: boolean;
  showActivations?: boolean;
  allowLayerModification?: boolean;
  className?: string;
}

const defaultLayers: Layer[] = [
  {
    id: 'input',
    name: 'Input Layer',
    neurons: 3,
    activation: 'sigmoid',
    weights: [[0.5, -0.3, 0.8]],
    biases: [0, 0, 0],
  },
  {
    id: 'hidden1',
    name: 'Hidden Layer 1',
    neurons: 4,
    activation: 'relu',
    weights: [[0.7, -0.2, 0.4, 0.6], [-0.1, 0.2, 0]],
    biases: [0.1, -0.1, 0.2, 0],
  },
  {
    id: 'hidden2',
    name: 'Hidden Layer 2',
    neurons: 2,
    activation: 'tanh',
    weights: [[0.3, -0.5]],
    biases: [0.05, 0.05],
  },
  {
    id: 'output',
    name: 'Output Layer',
    neurons: 2,
    activation: 'softmax',
    weights: [[0.8, -0.4]],
    biases: [0, 0],
  },
];

const activationFunctions = {
  sigmoid: (x: number) => 1 / (1 + Math.exp(-x)),
  relu: (x: number) => Math.max(0, x),
  tanh: (x: number) => Math.tanh(x),
  softmax: (x: number[], index: number) => {
    const expX = x.map(val => Math.exp(val));
    const sumExp = expX.reduce((a, b) => a + b, 0);
    return expX[index] / sumExp;
  },
};

export default function NeuralNetworkVisualizer({
  initialLayers = defaultLayers,
  showWeights = true,
  showActivations = true,
  allowLayerModification = true,
  className = '',
}: NeuralNetworkVisualizerProps) {
  const [layers, setLayers] = useState<Layer[]>(initialLayers);
  const [inputValues, setInputValues] = useState<number[]>([0.5, 0.3, 0.8]);
  const [isAnimating, setIsAnimating] = useState(false);
  const [animationStep, setAnimationStep] = useState(0);
  const [selectedLayer, setSelectedLayer] = useState<string | null>(null);
  const [currentShowWeights, setCurrentShowWeights] = useState(showWeights);
  const [currentShowActivations, setCurrentShowActivations] = useState(showActivations);

  // Calculate forward propagation
  const forwardPropagation = useCallback((input: number[]): Record<string, { activations: number[]; outputs: number[] }> => {
    let currentInput = [...input];
    const layerData: Record<string, { activations: number[]; outputs: number[] }> = {};

    layers.forEach((layer, layerIndex) => {
      const layerInputs = currentInput;
      const activations: number[] = [];

      // Calculate activations for each neuron
      for (let i = 0; i < layer.neurons; i++) {
        let sum = layer.biases[i];

        // Sum weighted inputs
        for (let j = 0; j < layerInputs.length; j++) {
          const weight = layer.weights[i]?.[j] || 0;
          sum += weight * layerInputs[j];
        }

        // Apply activation function
        let activation = 0;
        if (layer.activation === 'sigmoid') {
          activation = activationFunctions.sigmoid(sum);
        } else if (layer.activation === 'relu') {
          activation = activationFunctions.relu(sum);
        } else if (layer.activation === 'tanh') {
          activation = activationFunctions.tanh(sum);
        } else if (layer.activation === 'softmax') {
          // For softmax, we need all neuron outputs
          const allSums = new Array(layer.neurons).fill(0);
          for (let k = 0; k < layer.neurons; k++) {
            let neuronSum = layer.biases[k];
            for (let j = 0; j < layerInputs.length; j++) {
              const weight = layer.weights[k]?.[j] || 0;
              neuronSum += weight * layerInputs[j];
            }
            allSums[k] = neuronSum;
          }
          activation = activationFunctions.softmax(allSums, i);
        }

        activations.push(activation);
      }

      layerData[layer.id] = {
        activations,
        outputs: activations,
      };

      // Set current input to current activations for next layer
      currentInput = activations;
    });

    return layerData;
  }, [layers]);

  // Calculate network output
  const networkOutput = useMemo(() => {
    const layerData = forwardPropagation(inputValues);
    const lastLayerId = layers[layers.length - 1].id;
    return layerData[lastLayerId]?.outputs || [];
  }, [inputValues, layers, forwardPropagation]);

  // Get all layer activations
  const allActivations = useMemo(() => {
    return forwardPropagation(inputValues);
  }, [inputValues, layers, forwardPropagation]);

  // Animate forward propagation
  const animateForwardPropagation = useCallback(() => {
    setIsAnimating(true);
    setAnimationStep(0);

    const totalSteps = layers.length;
    let currentStep = 0;

    const interval = setInterval(() => {
      if (currentStep >= totalSteps) {
        setIsAnimating(false);
        clearInterval(interval);
        return;
      }

      setAnimationStep(currentStep);
      currentStep++;
    }, 500);

    return () => clearInterval(interval);
  }, [layers.length]);

  // Reset animation
  const resetAnimation = () => {
    setIsAnimating(false);
    setAnimationStep(0);
  };

  // Add layer
  const addLayer = () => {
    const newLayer: Layer = {
      id: `layer-${layers.length}`,
      name: `Layer ${layers.length}`,
      neurons: 3,
      activation: 'relu',
      weights: new Array(3).fill([]).map(() => new Array(3).fill(0).map(() => (Math.random() - 0.5) * 2)),
      biases: new Array(3).fill(0).map(() => (Math.random() - 0.5)),
    };
    setLayers([...layers, newLayer]);
  };

  // Remove layer
  const removeLayer = (layerId: string) => {
    if (layers.length > 1) {
      setLayers(layers.filter(l => l.id !== layerId));
    }
  };

  // Update layer
  const updateLayer = (layerId: string, updates: Partial<Layer>) => {
    setLayers(layers.map(l => {
      if (l.id === layerId) {
        return { ...l, ...updates };
      }
      return l;
    }));
  };

  // Reset network
  const resetNetwork = () => {
    setLayers([...defaultLayers]);
    setInputValues([0.5, 0.3, 0.8]);
    setIsAnimating(false);
    setAnimationStep(0);
  };

  // Generate network visualization SVG
  const networkSVG = useMemo(() => {
    const layerWidth = 120;
    const layerGap = 100;
    const neuronRadius = 20;
    const totalWidth = layers.length * layerWidth + (layers.length - 1) * layerGap;
    const totalHeight = Math.max(...layers.map(l => l.neurons)) * (neuronRadius * 2.5);

    let svg = '<svg width="' + totalWidth + '" height="' + totalHeight + '" viewBox="0 0 ' + totalWidth + ' ' + totalHeight + '">';

    // Draw connections and neurons
    layers.forEach((layer, layerIndex) => {
      const x = layerIndex * (layerWidth + layerGap) + layerWidth / 2;
      const layerActivations = allActivations[layer.id]?.activations || [];
      const prevLayer = layers[layerIndex - 1];

      // Draw connections from previous layer
      if (prevLayer) {
        const prevX = (layerIndex - 1) * (layerWidth + layerGap) + layerWidth / 2;
        const prevActivations = allActivations[prevLayer.id]?.activations || [];

        for (let i = 0; i < layer.neurons; i++) {
          for (let j = 0; j < prevLayer.neurons; j++) {
            const prevY = (totalHeight / (prevLayer.neurons + 1)) * (j + 0.5);
            const currY = (totalHeight / (layer.neurons + 1)) * (i + 0.5);

            const weight = layer.weights[i]?.[j] || 0;
            const activation = layerActivations[i] || 0;

            // Color based on weight
            const color = weight > 0 ? '#4CAF50' : '#F44336';
            const opacity = Math.min(Math.abs(weight), 1);
            const lineWidth = Math.abs(weight) * 2;

            svg += '<line x1="' + (prevX + neuronRadius) + '" y1="' + prevY + '" x2="' + (x - neuronRadius) + '" y2="' + currY + '" stroke="' + color + '" stroke-width="' + lineWidth + '" opacity="' + opacity + '" />';
          }
        }
      }

      // Draw neurons
      for (let i = 0; i < layer.neurons; i++) {
        const y = (totalHeight / (layer.neurons + 1)) * (i + 0.5);
        const activation = layerActivations[i] || 0;
        const activationColor = Math.abs(activation);

        // Neuron circle
        svg += '<circle cx="' + x + '" cy="' + y + '" r="' + neuronRadius + '" fill="#2196F3" stroke="#4CAF50" stroke-width="2" />';

        // Activation value text
        svg += '<text x="' + x + '" y="' + (y + 4) + '" text-anchor="middle" font-size="10" fill="#FFF">' + activation.toFixed(2) + '</text>';
      }

      // Layer label
      svg += '<text x="' + x + '" y="' + (totalHeight + 20) + '" text-anchor="middle" font-size="12" fill="#333">' + layer.name + '</text>';
    });

    svg += '</svg>';

    return svg;
  }, [layers, allActivations]);

  // Get activation formula
  const getActivationFormula = (type: string): string => {
    switch (type) {
      case 'sigmoid':
        return katex.renderToString('\\sigma(x) = \\frac{1}{1 + e^{-x}}');
      case 'relu':
        return katex.renderToString('\\text{ReLU}(x) = \\max(0, x)');
      case 'tanh':
        return katex.renderToString('\\tanh(x) = \\frac{e^{x} - e^{-x}}{e^{x} + e^{-x}}');
      case 'softmax':
        return katex.renderToString('\\sigma(z)_i = \\frac{e^{z_i}}{\\sum_{j=1}^{K} e^{z_j}}');
      default:
        return '';
    }
  };

  return (
    <div className={`neural-network-visualizer ${className}`}>
      <div className="nn-header">
        <h2>Neural Network Visualizer</h2>
      </div>

      <div className="nn-layout">
        <div className="nn-controls">
          <div className="network-config">
            <h3>Network Architecture</h3>
            <div className="layers-list">
              {layers.map((layer, index) => (
                <div
                  key={layer.id}
                  className={`layer-card ${selectedLayer === layer.id ? 'selected' : ''}`}
                  onClick={() => setSelectedLayer(layer.id)}
                >
                  <div className="layer-header">
                    <h4>{layer.name}</h4>
                    {allowLayerModification && (
                      <div className="layer-actions">
                        <button
                          onClick={() => removeLayer(layer.id)}
                          disabled={layers.length <= 1}
                          className="remove-layer-btn"
                        >
                          ×
                        </button>
                      </div>
                    )}
                  </div>
                  <div className="layer-info">
                    <p><strong>Neurons:</strong> {layer.neurons}</p>
                    <p><strong>Activation:</strong> {layer.activation}</p>
                  </div>
                  <div className="layer-formula">
                    <div dangerouslySetInnerHTML={{ 
                      __html: getActivationFormula(layer.activation)
                    }} />
                  </div>
                </div>
              ))}
            </div>

            {allowLayerModification && (
              <button onClick={addLayer} className="add-layer-btn">
                + Add Layer
              </button>
            )}
          </div>

          <div className="input-controls">
            <h3>Input Values</h3>
            <div className="input-grid">
              {inputValues.map((value, index) => (
                <div key={index} className="input-item">
                  <label>Input {index + 1}</label>
                  <input
                    type="number"
                    step="0.1"
                    value={value}
                    onChange={(e) => {
                      const newValues = [...inputValues];
                      newValues[index] = parseFloat(e.target.value);
                      setInputValues(newValues);
                    }}
                  />
                </div>
              ))}
            </div>
            <button onClick={() => setInputValues([0.5, 0.3, 0.8])} className="reset-input-btn">
              Reset Inputs
            </button>
          </div>

          <div className="animation-controls">
            <h3>Animation</h3>
            <button
              onClick={animateForwardPropagation}
              disabled={isAnimating}
              className={isAnimating ? 'animating' : 'animate-btn'}
            >
              {isAnimating ? 'Running...' : 'Run Forward Pass'}
            </button>
            <button onClick={resetAnimation} disabled={isAnimating} className="reset-btn">
              Reset Animation
            </button>
            {isAnimating && (
              <div className="animation-progress">
                <p><strong>Step:</strong> {animationStep} / {layers.length}</p>
              </div>
            )}
          </div>

          <div className="display-options">
            <h3>Display Options</h3>
            <label>
              <input
                type="checkbox"
                checked={currentShowWeights}
                onChange={(e) => setCurrentShowWeights(e.target.checked)}
              />
              Show Weights
            </label>
            <label>
              <input
                type="checkbox"
                checked={currentShowActivations}
                onChange={(e) => setCurrentShowActivations(e.target.checked)}
              />
              Show Activations
            </label>
          </div>

          <button onClick={resetNetwork} className="reset-network-btn">
            Reset Network
          </button>
        </div>

        <div className="nn-visualization">
          <div className="network-svg" dangerouslySetInnerHTML={{ __html: networkSVG }} />

          {currentShowWeights && selectedLayer && (
            <div className="weights-display">
              <h4>Weights for {layers.find(l => l.id === selectedLayer)?.name}</h4>
              <div className="weights-grid">
                {layers.find(l => l.id === selectedLayer)?.weights.map((weightsRow, index) => (
                  <div key={index} className="weight-row">
                    {weightsRow.map((weight, weightIndex) => (
                      <span key={weightIndex} className={weight > 0 ? 'positive' : 'negative'}>
                        {weight.toFixed(3)}
                      </span>
                    ))}
                  </div>
                ))}
              </div>
            </div>
          )}

          {currentShowActivations && (
            <div className="activations-display">
              <h4>Layer Activations</h4>
              {Object.entries(allActivations).map(([layerId, data]) => (
                <div key={layerId} className="layer-activations">
                  <h5>{layers.find(l => l.id === layerId)?.name}</h5>
                  <div className="activation-values">
                    {data?.activations.map((activation, index) => (
                      <span key={index} className="activation-value">
                        {activation.toFixed(3)}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="network-output">
            <h4>Network Output</h4>
            <div className="output-values">
              {networkOutput.map((value, index) => (
                <div key={index} className="output-item">
                  <span className="output-label">Output {index + 1}:</span>
                  <span className="output-value">{value.toFixed(4)}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="nn-info">
          <h3>Network Information</h3>
          <div className="info-grid">
            <div className="info-item">
              <h4>Total Parameters</h4>
              <p>{layers.reduce((total, layer, layerIndex) => {
                const inputSize = layerIndex > 0 ? layers[layerIndex - 1].neurons : inputValues.length;
                const weightsCount = layer.weights.reduce((count, row) => count + row.length, 0);
                return total + (inputSize * layer.neurons + layer.neurons) + weightsCount + layer.neurons;
              }, 0)}</p>
            </div>
            <div className="info-item">
              <h4>Total Layers</h4>
              <p>{layers.length}</p>
            </div>
            <div className="info-item">
              <h4>Input Size</h4>
              <p>{inputValues.length}</p>
            </div>
            <div className="info-item">
              <h4>Output Size</h4>
              <p>{networkOutput.length}</p>
            </div>
          </div>

          <div className="activation-guide">
            <h3>Activation Functions</h3>
            <div className="activation-list">
              <div className="activation-item">
                <h4>Sigmoid</h4>
                <p>Squashes values to (0,1) range. Good for binary classification output.</p>
                <div className="formula" dangerouslySetInnerHTML={{ 
                  __html: getActivationFormula('sigmoid')
                }} />
              </div>
              <div className="activation-item">
                <h4>ReLU (Rectified Linear Unit)</h4>
                <p>Returns max(0, x). Helps with vanishing gradient problem.</p>
                <div className="formula" dangerouslySetInnerHTML={{ 
                  __html: getActivationFormula('relu')
                }} />
              </div>
              <div className="activation-item">
                <h4>Tanh</h4>
                <p>Squashes values to (-1,1) range. Zero-centered output.</p>
                <div className="formula" dangerouslySetInnerHTML={{ 
                  __html: getActivationFormula('tanh')
                }} />
              </div>
              <div className="activation-item">
                <h4>Softmax</h4>
                <p>Converts outputs to probability distribution. Used for multi-class classification.</p>
                <div className="formula" dangerouslySetInnerHTML={{ 
                  __html: getActivationFormula('softmax')
                }} />
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
