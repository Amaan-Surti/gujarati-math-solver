import React, { useState, useRef, useEffect, useCallback } from 'react';
import './index.css';

function App() {
  const [mode, setMode] = useState('draw'); // 'draw' or 'upload'
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [selectedModel, setSelectedModel] = useState('model_05_aug_residual_cnn');
  const [brushSize, setBrushSize] = useState(6);
  const [isDrawing, setIsDrawing] = useState(false);
  const [history, setHistory] = useState([]);
  
  const canvasRef = useRef(null);
  const contextRef = useRef(null);

  // Initialize canvas
  const initCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    
    const rect = canvas.getBoundingClientRect();
    // Set canvas internal size to match CSS size exactly — no DPI scaling
    canvas.width = rect.width;
    canvas.height = rect.height;
    
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#000000';
    ctx.lineWidth = brushSize;
    contextRef.current = ctx;
    
    setHistory([canvas.toDataURL()]);
  }, [mode]);

  useEffect(() => { initCanvas(); }, [initCanvas]);

  useEffect(() => {
    if (contextRef.current) {
      contextRef.current.lineWidth = brushSize;
    }
  }, [brushSize]);

  const getPos = (e) => {
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    if (e.touches) {
      return {
        x: (e.touches[0].clientX - rect.left) * scaleX,
        y: (e.touches[0].clientY - rect.top) * scaleY
      };
    }
    return {
      x: (e.nativeEvent.clientX - rect.left) * scaleX,
      y: (e.nativeEvent.clientY - rect.top) * scaleY
    };
  };

  const startDrawing = (e) => {
    e.preventDefault();
    const { x, y } = getPos(e);
    contextRef.current.beginPath();
    contextRef.current.moveTo(x, y);
    setIsDrawing(true);
  };

  const draw = (e) => {
    e.preventDefault();
    if (!isDrawing) return;
    const { x, y } = getPos(e);
    contextRef.current.lineTo(x, y);
    contextRef.current.stroke();
  };

  const stopDrawing = (e) => {
    if (e) e.preventDefault();
    if (!isDrawing) return;
    contextRef.current.closePath();
    setIsDrawing(false);
    // Save state for undo
    const canvas = canvasRef.current;
    setHistory(prev => [...prev, canvas.toDataURL()]);
    setResults(null);
    setError(null);
  };

  const clearCanvas = () => {
    const canvas = canvasRef.current;
    const ctx = contextRef.current;
    const rect = canvas.getBoundingClientRect();
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, rect.width, rect.height);
    setHistory([canvas.toDataURL()]);
    setResults(null);
    setError(null);
  };

  const undo = () => {
    if (history.length <= 1) return;
    const newHistory = history.slice(0, -1);
    setHistory(newHistory);
    const img = new Image();
    img.onload = () => {
      const canvas = canvasRef.current;
      const ctx = contextRef.current;
      const rect = canvas.getBoundingClientRect();
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, rect.width, rect.height);
      ctx.drawImage(img, 0, 0, rect.width, rect.height);
    };
    img.src = newHistory[newHistory.length - 1];
    setResults(null);
  };

  const processCanvas = async () => {
    const canvas = canvasRef.current;
    
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
    
    setLoading(true);
    setError(null);
    
    const formData = new FormData();
    formData.append('image', blob, 'canvas.png');
    formData.append('model_name', selectedModel);
    
    try {
      const response = await fetch('http://localhost:5000/predict', {
        method: 'POST',
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Failed to process');
      setResults(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleImageChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setImage(file);
      setPreview(URL.createObjectURL(file));
      setResults(null);
      setError(null);
    }
  };

  const processImage = async () => {
    if (!image) return;
    setLoading(true);
    setError(null);
    
    const formData = new FormData();
    formData.append('image', image);
    formData.append('model_name', selectedModel);
    
    try {
      const response = await fetch('http://localhost:5000/predict', {
        method: 'POST',
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Failed to process');
      setResults(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      <header>
        <h1>Gujarati Math Digitizer</h1>
        <p>Draw or upload a Gujarati equation (૦-૯, +, -, ×, ÷)</p>
      </header>

      <main>
        {/* Model Selector */}
        <div className="glass-card" style={{ marginBottom: '1.5rem' }}>
          <label className="field-label">Select Model</label>
          <select 
            value={selectedModel} 
            onChange={(e) => setSelectedModel(e.target.value)}
            className="model-select"
          >
            <option value="model_01_raw_simple_cnn">01 — Simple CNN (Raw)</option>
            <option value="model_02_raw_regularized_cnn">02 — Regularized CNN (Raw)</option>
            <option value="model_03_aug_simple_cnn">03 — Simple CNN (Augmented)</option>
            <option value="model_04_aug_deep_cnn">04 — Deep CNN (Augmented)</option>
            <option value="model_05_aug_residual_cnn">05 — Residual CNN ★</option>
            <option value="model_06_v2_raw">06 — V2 Residual CNN (Raw)</option>
            <option value="model_07_v2_aug">07 — V2 Residual CNN (Augmented)</option>
          </select>
        </div>

        {/* Mode Tabs */}
        <div className="tab-bar">
          <button 
            className={`tab ${mode === 'draw' ? 'active' : ''}`}
            onClick={() => { setMode('draw'); setResults(null); setError(null); }}
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M12 19l7-7 3 3-7 7-3-3z"/><path d="M18 13l-1.5-7.5L2 2l3.5 14.5L13 18l5-5z"/><path d="M2 2l7.586 7.586"/><circle cx="11" cy="11" r="2"/></svg>
            Draw
          </button>
          <button 
            className={`tab ${mode === 'upload' ? 'active' : ''}`}
            onClick={() => { setMode('upload'); setResults(null); setError(null); }}
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
            Upload
          </button>
        </div>

        {/* Draw Mode */}
        {mode === 'draw' && (
          <div className="glass-card">
            <div className="canvas-toolbar">
              <div className="brush-control">
                <label>Brush: {brushSize}px</label>
                <input 
                  type="range" min="2" max="16" value={brushSize}
                  onChange={(e) => setBrushSize(Number(e.target.value))}
                  className="slider"
                />
              </div>
              <div className="toolbar-buttons">
                <button className="tool-btn" onClick={undo} title="Undo">
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>
                </button>
                <button className="tool-btn danger" onClick={clearCanvas} title="Clear">
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>
                </button>
              </div>
            </div>

            <div className="canvas-wrapper">
              <canvas
                ref={canvasRef}
                className="draw-canvas"
                onMouseDown={startDrawing}
                onMouseMove={draw}
                onMouseUp={stopDrawing}
                onMouseLeave={stopDrawing}
                onTouchStart={startDrawing}
                onTouchMove={draw}
                onTouchEnd={stopDrawing}
              />
              <div className="canvas-hint">Write your Gujarati equation here</div>
            </div>

            <button 
              className="btn primary full-width" 
              onClick={processCanvas} 
              disabled={loading || history.length <= 1}
            >
              {loading ? 'Processing...' : 'Digitize & Solve'}
            </button>
          </div>
        )}

        {/* Upload Mode */}
        {mode === 'upload' && (
          <div className="glass-card upload-section">
            <div className="file-input-wrapper">
              <button className="btn secondary">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                  <polyline points="17 8 12 3 7 8"></polyline>
                  <line x1="12" y1="3" x2="12" y2="15"></line>
                </svg>
                Choose Image
              </button>
              <input type="file" accept="image/*" capture="environment" onChange={handleImageChange} />
            </div>

            {(results?.annotated_image || preview) && (
              <img src={results?.annotated_image || preview} alt="Equation preview" className="image-preview" />
            )}

            {preview && !loading && (
              <button 
                className="btn primary full-width" 
                onClick={processImage} 
                disabled={loading}
              >
                {loading ? 'Processing...' : 'Digitize & Solve'}
              </button>
            )}
          </div>
        )}

        {/* Loading */}
        {loading && <div className="loader"></div>}
        
        {/* Error */}
        {error && (
          <div className="error-box">{error}</div>
        )}

        {/* Results */}
        {results && (
          <div className="glass-card results-section">
            <h2>Results</h2>
            
            {results.annotated_image && mode === 'draw' && (
              <img src={results.annotated_image} alt="Annotated" className="annotated-preview" />
            )}
            
            <div className="result-box">
              <div className="result-item">
                <div className="result-label">Recognized Gujarati Equation</div>
                <div className="result-value gujarati">{results.gujarati_equation}</div>
              </div>
              
              <div className="result-item">
                <div className="result-label">Parsed Math Expression</div>
                <div className="result-value math">{results.math_expression}</div>
              </div>
              
              <div className="result-item answer-row">
                <div className="result-label">Final Answer</div>
                <div className="result-value answer">{results.result}</div>
              </div>
            </div>

            {results.predictions && results.predictions.length > 0 && (
              <div className="confidence-strip">
                {results.predictions.map((p, i) => (
                  <div key={i} className="conf-chip">
                    <span className="conf-label">{p.label}</span>
                    <span className="conf-bar" style={{ width: `${p.confidence * 100}%` }}></span>
                    <span className="conf-pct">{(p.confidence * 100).toFixed(0)}%</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
