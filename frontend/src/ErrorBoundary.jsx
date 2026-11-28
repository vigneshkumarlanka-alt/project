import { Component } from "react";

/**
 * ErrorBoundary — catches render-time exceptions in any child component tree.
 *
 * Without this, a single runtime error in DashboardPage (e.g., calling .length
 * on an undefined prop) collapses the entire page to a blank white screen with
 * no visible feedback. This boundary replaces that blank page with a clear,
 * actionable error message.
 */
export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, info) {
    console.error("[FireSight ErrorBoundary] Render error caught:", error, info);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div style={{
          minHeight: "100vh",
          background: "var(--bg-base, #0f0f0f)",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          fontFamily: "'Inter', sans-serif",
          padding: 40,
          textAlign: "center",
        }}>
          <div style={{ fontSize: 48, marginBottom: 20 }}>⚠️</div>
          <h2 style={{ fontSize: 22, fontWeight: 700, color: "#ff5c2b", marginBottom: 12 }}>
            Page Render Error
          </h2>
          <p style={{ fontSize: 14, color: "#aaa", maxWidth: 480, lineHeight: 1.7, marginBottom: 8 }}>
            {this.state.error?.message || "An unexpected error occurred while rendering this page."}
          </p>
          <p style={{ fontSize: 12, color: "#666", marginBottom: 28 }}>
            Check the browser console for full error details.
          </p>
          <button
            onClick={() => { this.setState({ hasError: false, error: null }); window.location.href = "/"; }}
            style={{
              background: "rgba(255,92,43,0.15)",
              border: "1px solid rgba(255,92,43,0.4)",
              borderRadius: 10,
              padding: "10px 24px",
              color: "#ff5c2b",
              fontSize: 14,
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            ← Return to Map
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
