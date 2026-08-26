import { useRef, useState, useEffect, useMemo } from "react";

const ACTIVE_COLOR = "#4ade80";   // selected VIR head -- togglable/ablatable
const OTHER_COLOR = "#60a5fa";    // redundant/non-selected head -- observational only
const OFF_COLOR = "#3f3f46";
const WIRE_COLOR = "#52525b";

// Live "circuit board" of the selected VIR heads: one node per (layer, head),
// arranged in rows by layer -- image tokens conceptually flow in at the top,
// the predicted token comes out at the bottom. Each node's glow is its REAL
// per-step attention mass on the image (streamed from /api/ws/circuit, not
// simulated), so nodes visibly light up token by token as generation
// proceeds. Click a node to toggle it off -- that head's output is zeroed
// (ablated) at the residual stream for the rest of the generation, so you
// can watch image-grounded content degrade as more heads are switched off.
// A real percentage of the WHOLE tracked circuit (selected + redundant
// heads combined), not just the curated selected subset -- 100% disables
// every head shown, no ">100%" needed.
const DISABLE_PRESETS = [10, 25, 50, 75, 100];

export default function CircuitPanel({ imageDataUrl, heads, hasPrecomputed }) {
  const wsRef = useRef(null);
  const [prompt, setPrompt] = useState("Describe the image.");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);
  const [text, setText] = useState("");
  const [activity, setActivity] = useState({}); // "layer_head" -> latest attention mass
  const [disabled, setDisabled] = useState(() => new Set()); // "layer_head" keys
  const [customPct, setCustomPct] = useState(50);
  const [meta, setMeta] = useState(null); // {n_heads, layers, selected} from backend, once connected

  const selectedKeys = useMemo(() => new Set((heads || []).map(([l, h]) => `${l}_${h}`)), [heads]);

  // Every tracked (layer, head) that ISN'T in the selected set.
  const allRedundantKeys = useMemo(() => {
    if (!meta || !meta.n_heads) return [];
    const keys = [];
    for (const l of meta.layers) {
      for (let h = 0; h < meta.n_heads; h++) {
        const key = `${l}_${h}`;
        if (!selectedKeys.has(key)) keys.push(key);
      }
    }
    return keys;
  }, [meta, selectedKeys]);

  // One combined ranking over the ENTIRE visible circuit: selected heads
  // first (already rank-ordered strongest-first from discovery), then
  // redundant heads ordered by their current real live attention (highest
  // first) -- so "the top N%" always means N% of everything actually shown,
  // not N% of the curated subset with a separate overflow scheme.
  const combinedRanking = useMemo(() => {
    const selectedList = (heads || []).map(([l, h]) => `${l}_${h}`);
    const redundantRanked = [...allRedundantKeys].sort((a, b) => (activity[b] ?? 0) - (activity[a] ?? 0));
    return [...selectedList, ...redundantRanked];
  }, [heads, allRedundantKeys, activity]);

  // Rows to render: every head 0..n_heads-1 in each layer that has at least
  // one SELECTED head, once we know n_heads from the backend's "meta"
  // message -- shows the selected VIR heads (green, ablatable) alongside
  // every "redundant" head in the same layer (blue, observational), so the
  // real live attention on non-selected heads is visible too. Before meta
  // arrives (not started yet), fall back to selected-only so something
  // renders immediately.
  const byLayer = useMemo(() => {
    if (meta && meta.n_heads) {
      return meta.layers.map((l) => [l, Array.from({ length: meta.n_heads }, (_, h) => h)]);
    }
    const rows = {};
    for (const [l, h] of heads || []) {
      (rows[l] ??= []).push(h);
    }
    return Object.entries(rows)
      .map(([l, hs]) => [parseInt(l, 10), hs.sort((a, b) => a - b)])
      .sort((a, b) => a[0] - b[0]);
  }, [heads, meta]);

  const maxActivity = useMemo(() => {
    const vals = Object.values(activity);
    return vals.length ? Math.max(...vals, 1e-6) : 1e-6;
  }, [activity]);

  useEffect(() => {
    // Reset on image change AND on model switch (heads reference changes
    // whenever a different model's precomputed heads are fetched) -- without
    // this, switching models mid-session left the OLD model's meta (n_heads,
    // tracked layers) rendered until a fresh generation was started, showing
    // the wrong node count/layout for the newly-selected model.
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setRunning(false);
    setText("");
    setActivity({});
    setDisabled(new Set());
    setMeta(null);
  }, [imageDataUrl, heads]);

  useEffect(() => () => wsRef.current?.close(), []);

  const sendToggle = (l, h, enabled) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "toggle", layer: l, head: h, enabled }));
    }
  };

  const toggle = (l, h) => {
    const key = `${l}_${h}`;
    setDisabled((prev) => {
      const next = new Set(prev);
      const willBeEnabled = next.has(key);
      if (willBeEnabled) next.delete(key);
      else next.add(key);
      sendToggle(l, h, willBeEnabled);
      return next;
    });
  };

  // Disable the top `pct`% of the WHOLE tracked circuit (combinedRanking:
  // selected heads first, then redundant heads by live activity) -- a real
  // percentage of everything shown, not just the curated selected subset.
  // A HARD disable: each newly-disabled head's output is fully zeroed at
  // the residual stream (same ablation mechanism as a single-node click),
  // just applied to many heads at once instead of one. Diffs against the
  // union of the previous and new target sets so only heads whose state
  // actually changes get a toggle message.
  const applyDisablePercent = (pct) => {
    if (combinedRanking.length === 0) return;
    const clamped = Math.max(0, Math.min(100, pct));
    const count = Math.round((combinedRanking.length * clamped) / 100);
    const targetKeys = new Set(combinedRanking.slice(0, count));

    setDisabled((prev) => {
      const union = new Set([...prev, ...targetKeys]);
      for (const key of union) {
        const shouldBeDisabled = targetKeys.has(key);
        const isDisabled = prev.has(key);
        if (shouldBeDisabled !== isDisabled) {
          const [l, h] = key.split("_").map(Number);
          sendToggle(l, h, !shouldBeDisabled);
        }
      }
      return targetKeys;
    });
  };

  // Full reset: re-enables EVERY currently-disabled head, selected or
  // redundant -- applyDisablePercent(0) alone would only reconcile the
  // selected pool and silently desync from any redundant heads toggled off
  // individually (frontend would show all-enabled while the backend kept
  // ablating them).
  const enableAll = () => {
    setDisabled((prev) => {
      for (const key of prev) {
        const [l, h] = key.split("_").map(Number);
        sendToggle(l, h, true);
      }
      return new Set();
    });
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
    setText("");
    setActivity({});
    setRunning(true);

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/api/ws/circuit`);
    wsRef.current = ws;

    ws.onopen = () => {
      ws.send(JSON.stringify({ image: imageDataUrl, prompt, heads, max_new_tokens: 200 }));
      // Replay any heads already toggled off before Start was pressed --
      // the backend's disabled set starts empty, so nodes picked (or a
      // percentage applied) beforehand must be re-sent now that the socket
      // is actually open, or they'd silently have no effect on generation.
      for (const key of disabled) {
        const [l, h] = key.split("_").map(Number);
        ws.send(JSON.stringify({ type: "toggle", layer: l, head: h, enabled: false }));
      }
    };
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.type === "meta") {
        setMeta({ n_heads: msg.n_heads, layers: msg.layers, selected: msg.selected });
      } else if (msg.type === "chunk") {
        setText((t) => t + msg.text);
        setActivity(msg.activity || {});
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

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div style={{ fontSize: 11, color: "#999" }}>
        Every node in a layer with a selected head is shown, real-time; glow =
        its actual attention mass on the image this step (not simulated).
        Click ANY node -- selected (green) or redundant/non-selected (blue) --
        to ablate that head (zero its output) for the rest of generation, and
        watch how the description degrades. This lets you see that redundant
        heads carry real image-grounding signal too, which is why ablating
        only the selected set doesn't fully block image-specific generation.
      </div>

      <div style={{ display: "flex", gap: 12, alignItems: "center", fontSize: 11, color: "#999" }}>
        <span><span style={{ display: "inline-block", width: 10, height: 10, borderRadius: "50%", background: ACTIVE_COLOR, marginRight: 4 }} />selected (click to ablate)</span>
        <span><span style={{ display: "inline-block", width: 10, height: 10, borderRadius: "50%", background: OTHER_COLOR, marginRight: 4 }} />redundant / non-selected (observe only)</span>
      </div>

      <div style={{ background: "#111", borderRadius: 8, padding: "16px 12px", display: "flex", flexDirection: "column", alignItems: "center", gap: 4, overflowX: "auto" }}>
        <div style={{ fontSize: 10, color: "#666", marginBottom: 4 }}>image tokens in</div>
        {byLayer.map(([layerIdx, hs], rowIdx) => (
          <div key={layerIdx} style={{ display: "flex", flexDirection: "column", alignItems: "center", width: "100%" }}>
            {rowIdx > 0 && <div style={{ width: 1, height: 10, background: WIRE_COLOR }} />}
            <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
              <div style={{ fontSize: 10, color: "#666", width: 30, textAlign: "right", flexShrink: 0 }}>L{layerIdx}</div>
              {hs.map((h) => {
                const key = `${layerIdx}_${h}`;
                const isSelected = selectedKeys.has(key);
                const isOff = disabled.has(key);
                const val = activity[key] ?? 0;
                const glow = isOff ? 0 : Math.min(1, val / maxActivity);
                const color = isOff ? OFF_COLOR : isSelected ? ACTIVE_COLOR : OTHER_COLOR;
                return (
                  <div
                    key={h}
                    onClick={() => toggle(layerIdx, h)}
                    title={`layer ${layerIdx}, head ${h} (${isSelected ? "selected" : "redundant, not selected"})${isOff ? " -- ablated" : ""}`}
                    style={{
                      width: 14, height: 14, borderRadius: "50%", flexShrink: 0,
                      cursor: "pointer",
                      background: color,
                      opacity: isOff ? 0.3 : 0.25 + glow * 0.75,
                      boxShadow: isOff ? "none" : `0 0 ${3 + glow * 9}px ${color}`,
                      border: `1px solid ${isOff ? "#666" : color}`,
                      transition: "opacity 80ms linear, box-shadow 80ms linear",
                    }}
                  />
                );
              })}
            </div>
          </div>
        ))}
        <div style={{ width: 1, height: 10, background: WIRE_COLOR }} />
        <div style={{ fontSize: 10, color: "#666" }}>predicted token out</div>
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <span style={{ fontSize: 12, color: "#999" }}>Disable top % of circuit:</span>
        {DISABLE_PRESETS.map((pct) => (
          <button
            key={pct}
            onClick={() => applyDisablePercent(pct)}
            style={{ padding: "4px 10px", fontSize: 12, cursor: "pointer" }}
          >
            {pct}%
          </button>
        ))}
        <button onClick={enableAll} style={{ padding: "4px 10px", fontSize: 12, cursor: "pointer" }}>
          Enable all
        </button>
        <span style={{ display: "flex", alignItems: "center", gap: 4, marginLeft: 8 }}>
          <input
            type="number"
            min={0}
            max={100}
            value={customPct}
            onChange={(e) => setCustomPct(Math.max(0, Math.min(100, parseInt(e.target.value, 10) || 0)))}
            style={{ width: 56, padding: 4, fontSize: 12 }}
          />
          <span style={{ fontSize: 12, color: "#999" }}>%</span>
          <button onClick={() => applyDisablePercent(customPct)} style={{ padding: "4px 10px", fontSize: 12, cursor: "pointer" }}>
            Apply
          </button>
        </span>
      </div>

      <div style={{ fontSize: 11, color: "#999" }}>
        {disabled.size > 0
          ? `${disabled.size}/${meta ? meta.layers.length * meta.n_heads : heads?.length ?? 0} head(s) ablated (fully zeroed)`
          : "All heads active"} &middot; click any node (selected or redundant) to toggle individually
      </div>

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
            Start
          </button>
        ) : (
          <button onClick={stop} style={{ padding: "10px 16px", fontSize: 14, fontWeight: 600, cursor: "pointer", background: "#7f1d1d" }}>
            Stop
          </button>
        )}
      </div>

      {error && <div style={{ color: "#f87171", fontSize: 13 }}>{error}</div>}

      {text && (
        <div style={{ background: "#1a1a1a", padding: 12, borderRadius: 6, fontSize: 14, whiteSpace: "pre-wrap" }}>
          {text}
          {running && <span style={{ opacity: 0.5 }}>▍</span>}
        </div>
      )}
    </div>
  );
}
