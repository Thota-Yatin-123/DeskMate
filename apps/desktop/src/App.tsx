function App() {
  return (
    <main className="terminal">
      <header className="terminal-header">
        <span className="status-indicator" />
        <span className="terminal-title">DESKMATE</span>
        <span className="terminal-version">0.1.0</span>
      </header>

      <section className="terminal-body">
        <span className="prompt-symbol">›</span>
        <span className="cursor" />
      </section>
    </main>
  );
}

export default App;
