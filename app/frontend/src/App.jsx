import React, { useState, useRef, useEffect } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import "./App.css";

// In single-service production (this app built and served by FastAPI from the
// same origin -- the normal Render deployment), VITE_API_BASE is not set at
// build time, so this falls back to "" -- a relative path, meaning fetch calls
// below resolve against the current page's own origin, which is correct there.
// Previously this fell back to "http://localhost:8000" unconditionally, which
// broke the deployed site entirely: the browser tried to reach localhost on the
// *visitor's own machine* (which doesn't exist) instead of the actual deployed
// backend, surfacing as a generic "Failed to fetch" with no more specific error.
// For local dev with the Vite dev server running separately (see README "Option
// A"), set VITE_API_BASE=http://localhost:8000 explicitly in .env, as already
// documented in .env.example -- that path does not depend on this fallback.
const API_BASE = import.meta.env.VITE_API_BASE || "";

function ToolTrace({ trace }) {
  if (!trace || trace.length === 0) return null;
  return (
    <div className="trace-panel">
      <div className="trace-panel-title">Agent trace</div>
      {trace.map((step, i) => (
        <div className="trace-step" key={i}>
          <div className="trace-step-header">
            <span className="trace-step-index">{i + 1}</span>
            <span className="trace-step-tool">{step.tool_name}</span>
          </div>
          <div className="trace-step-args">
            {Object.entries(step.tool_arguments).map(([k, v]) => (
              <span className="trace-arg" key={k}>
                <span className="trace-arg-key">{k}</span>=
                <span className="trace-arg-val">{String(v)}</span>
              </span>
            ))}
          </div>
          <div className="trace-step-output">{step.tool_output_summary}</div>
        </div>
      ))}
    </div>
  );
}

function Citations({ citations }) {
  if (!citations || citations.length === 0) return null;
  const unique = Array.from(new Map(citations.map((c) => [`${c.doc_id}-${c.section}`, c])).values());
  return (
    <div className="citations-row">
      {unique.map((c, i) => (
        <span className="citation-pill" key={i} title={`similarity ${c.score}`}>
          {c.doc_id} &middot; {c.section}
        </span>
      ))}
    </div>
  );
}

function Message({ msg }) {
  return (
    <div className={`message message-${msg.role}`}>
      <div className="message-bubble">
        {msg.role === "assistant" ? (
          <div className="message-text message-markdown">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.answer || ""}</ReactMarkdown>
          </div>
        ) : (
          <div className="message-text">{msg.content}</div>
        )}
        {msg.role === "assistant" && <Citations citations={msg.citations} />}
      </div>
      {msg.role === "assistant" && msg.escalated && (
        <div className="escalation-flag">Flagged for human follow-up</div>
      )}
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      answer:
        "Hi, I'm the Northwind Robotics HR Assistant. Ask me about PTO, remote work, benefits, expenses, or onboarding — try something like \"Can I take 3 days PTO next week? I'm E1001.\"",
      citations: [],
    },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [lastTrace, setLastTrace] = useState([]);
  const [sessionId] = useState(() => `session-${Date.now()}`);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function send() {
    const text = input.trim();
    if (!text || loading) return;
    setInput("");
    setMessages((m) => [...m, { role: "user", content: text }]);
    setLoading(true);

    try {
      const resp = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, session_id: sessionId }),
      });
      if (!resp.ok) throw new Error(`Server returned ${resp.status}`);
      const data = await resp.json();
      setMessages((m) => [
        ...m,
        { role: "assistant", answer: data.answer, citations: data.citations, escalated: data.escalated },
      ]);
      setLastTrace(data.trace || []);
    } catch (err) {
      setMessages((m) => [
        ...m,
        { role: "assistant", answer: `Something went wrong reaching the agent: ${err.message}`, citations: [] },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function onKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  }

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <span className="brand-mark">N</span>
          <span className="brand-name">Northwind Robotics &middot; HR Assistant</span>
        </div>
      </header>

      <main className="app-main">
        <section className="chat-column">
          <div className="chat-scroll">
            {messages.map((msg, i) => (
              <Message msg={msg} key={i} />
            ))}
            {loading && (
              <div className="message message-assistant">
                <div className="message-bubble message-bubble-loading">
                  <span className="dot" />
                  <span className="dot" />
                  <span className="dot" />
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>
          <div className="composer">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={onKeyDown}
              placeholder="Ask about PTO, remote work, benefits, expenses..."
              rows={2}
            />
            <button onClick={send} disabled={loading || !input.trim()}>
              Send
            </button>
          </div>
        </section>

        <aside className="side-column">
          <ToolTrace trace={lastTrace} />
        </aside>
      </main>
    </div>
  );
}
