import { useRef, useState, useEffect, useCallback } from "react";

const REGION_COLORS = [
  "#4ade80", "#60a5fa", "#f472b6", "#fbbf24", "#a78bfa", "#34d399",
  "#f87171", "#38bdf8", "#fb923c", "#e879f9", "#facc15", "#2dd4bf",
];
const MIN_GRID = 2;
const MAX_GRID = 8;

// Continuous hover-to-steer, matching the published gaze.baulab.info demo:
// hover the image and the model's attention is redirected live to whatever
// cell the cursor is over; scroll to grow/shrink the spotlight (grid
// resolution); text streams in, tinted by whichever cell was steering it
// when it was generated. WebGPU there runs the model in-browser; here the
// same interaction drives a server-side model over a WebSocket, generating
// a few tokens at a time re-targeted to the latest hovered cell.
export default function DynamicPanel({ imageDataUrl, heads, hasPrecomputed }) {
  const imgRef = useRef(null);
  const wsRef = useRef(null);
  const [gridSize, setGridSize] = useState(4); // spotlight resolution: rows = cols = gridSize
  const [hoverCell, setHoverCell] = useState(null); // {row, col} or null when cursor is off-image
  const [prompt, setPrompt] = useState("Describe what you see.");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);
  const [chunks, setChunks] = useState([]); // [{text, region}, ...] in generation order

  useEffect(() => {
    setChunks([]);
    setHoverCell(null);
  }, [imageDataUrl]);

  useEffect(() => () => wsRef.current?.close(), []);

  const sendHover = useCallback((row, col) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "hover", row, col }));
    }
  }, []);

  const handleMouseMove = (e) => {
    const rect = imgRef.current.getBoundingClientRect();
    const fracX = (e.clientX - rect.left) / rect.width;
    const fracY = (e.clientY - rect.top) / rect.height;
    if (fracX < 0 || fracX > 1 || fracY < 0 || fracY > 1) return;
    const col = Math.min(gridSize - 1, Math.max(0, Math.floor(fracX * gridSize)));
    const row = Math.min(gridSize - 1, Math.max(0, Math.floor(fracY * gridSize)));
    setHoverCell((prev) => {
      if (prev && prev.row === row && prev.col === col) return prev;
      sendHover(row, col);
      return { row, col };
    });
  };

  const handleWheel = (e) => {
    e.preventDefault();
    setGridSize((g) => Math.min(MAX_GRID, Math.max(MIN_GRID, g + (e.deltaY > 0 ? -1 : 1))));
  };

  const start = () => {
    if (!imageDataUrl) {
      setError("Load an image first.");
      return;
    }
    if (!heads || heads.length === 0) {
      setError(hasPrecomputed ? "Still loading validated heads, try again in a moment." : "No validated heads available for this model.");
      return;
    }
    setError(null);
    setChunks([]);
    setRunning(true);

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/api/ws/generate_live`);
    wsRef.current = ws;

    ws.onopen = () => {
      ws.send(JSON.stringify({
        image: imageDataUrl,
        prompt,
        heads,
        grid_rows: gridSize,
        grid_cols: gridSize,
        max_new_tokens: 200,
      }));
    };
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.type === "chunk") {
        setChunks((c) => [...c, { text: msg.text, region: msg.region }]);
      } else if (msg.type === "error") {
        setError(msg.message);
        setRunning(false);
      } else if (msg.type === "done") {
        setRunning(false);
      }
    };
    ws.onerror = () => setError("WebSocket connection failed.");
    ws.onclose = () => setRunning(false);
  };

  const stop = () => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "stop" }));
      wsRef.current.close();
    }
    setRunning(false);
  };

  const colorFor = (cell) => REGION_COLORS[cell % REGION_COLORS.length];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div style={{ fontSize: 11, color: "#999" }}>
        Hover the image below to steer attention there live &mdash; scroll to
        grow/shrink the spotlight ({gridSize}&times;{gridSize} cells right
        now). Click Start to begin streaming; the generated text is tinted by
        whichever cell was steering it when it was written.
      </div>

      {imageDataUrl && (
        <div
          style={{ position: "relative", width: 480, userSelect: "none", cursor: "crosshair" }}
          onMouseMove={running ? handleMouseMove : undefined}
          onMouseLeave={() => setHoverCell(null)}
          onWheel={handleWheel}
        >
          <img ref={imgRef} src={imageDataUrl} alt="" style={{ width: "100%", display: "block", borderRadius: 6 }} draggable={false} />
          <svg
            width="100%"
            height="100%"
            style={{ position: "absolute", top: 0, left: 0, pointerEvents: "none" }}
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
          >
            {Array.from({ length: gridSize + 1 }, (_, i) => (
              <line key={`v${i}`} x1={(i * 100) / gridSize} y1={0} x2={(i * 100) / gridSize} y2={100} stroke="#ffffff33" strokeWidth={0.3} />
            ))}
            {Array.from({ length: gridSize + 1 }, (_, i) => (
              <line key={`h${i}`} x1={0} y1={(i * 100) / gridSize} x2={100} y2={(i * 100) / gridSize} stroke="#ffffff33" strokeWidth={0.3} />
            ))}
            {hoverCell && (
              <rect
                x={(hoverCell.col * 100) / gridSize}
                y={(hoverCell.row * 100) / gridSize}
                width={100 / gridSize}
                height={100 / gridSize}
                fill={colorFor(hoverCell.row * gridSize + hoverCell.col) + "44"}
                stroke={colorFor(hoverCell.row * gridSize + hoverCell.col)}
                strokeWidth={0.8}
              />
            )}
          </svg>
        </div>
      )}

      <label style={{ fontSize: 13 }}>
        Prompt
        <textarea
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          rows={2}
          disabled={running}
          style={{ display: "block", width: "100%", marginTop: 4, padding: 6, fontFamily: "inherit" }}
        />
      </label>

      <div style={{ display: "flex", gap: 8 }}>
        {!running ? (
          <button onClick={start} style={{ padding: "10px 16px", fontSize: 14, fontWeight: 600, cursor: "pointer" }}>
            Start (hover to steer)
          </button>
        ) : (
          <button onClick={stop} style={{ padding: "10px 16px", fontSize: 14, fontWeight: 600, cursor: "pointer", background: "#7f1d1d" }}>
            Stop
          </button>
        )}
      </div>

      {error && <div style={{ color: "#f87171", fontSize: 13 }}>{error}</div>}

      {chunks.length > 0 && (
        <div style={{ background: "#1a1a1a", padding: 12, borderRadius: 6, fontSize: 14, lineHeight: 1.6 }}>
          {chunks.map((c, i) => (
            <span key={i} style={{ color: colorFor(c.region), backgroundColor: colorFor(c.region) + "1a" }}>
              {c.text}
            </span>
          ))}
          {running && <span style={{ opacity: 0.5 }}>▍</span>}
        </div>
      )}
    </div>
  );
}
