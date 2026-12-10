import { useEffect, useState } from "react";

// Mirrors faceguard/core/events.py (Event). Keep in sync with the server.
type AccessEvent = {
  event_id: string;
  device_id: string;
  timestamp: string;
  decision: "GRANTED" | "DENIED_SPOOF" | "DENIED_UNKNOWN" | "REVIEW";
  user_id: string | null;
  s_liveness: number;
  s_identity: number | null;
  needs_review: boolean;
};

const API = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

export default function App() {
  const [events, setEvents] = useState<AccessEvent[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${API}/events?limit=100`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((page) => setEvents(page.items))
      .catch((e) => setError(String(e)));
    // TODO(Thinh): filters, pagination, auto-refresh.
  }, []);

  return (
    <main style={{ fontFamily: "sans-serif", padding: 16 }}>
      <h1>FaceGuard - access events</h1>
      {error && <p style={{ color: "crimson" }}>Cannot load events: {error}</p>}
      <table border={1} cellPadding={6} style={{ borderCollapse: "collapse" }}>
        <thead>
          <tr>
            <th>Time</th>
            <th>Device</th>
            <th>Decision</th>
            <th>User</th>
            <th>s_L</th>
            <th>s_ID</th>
            <th>Review</th>
          </tr>
        </thead>
        <tbody>
          {events.map((e) => (
            <tr key={e.event_id}>
              <td>{new Date(e.timestamp).toLocaleString()}</td>
              <td>{e.device_id}</td>
              <td>{e.decision}</td>
              <td>{e.user_id ?? "-"}</td>
              <td>{e.s_liveness.toFixed(2)}</td>
              <td>{e.s_identity === null ? "-" : e.s_identity.toFixed(2)}</td>
              <td>{e.needs_review ? "yes" : ""}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </main>
  );
}
