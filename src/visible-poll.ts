export function pollWhileVisible(poll: (signal: AbortSignal) => Promise<void>) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  let active: AbortController | undefined;
  let stopped = false;

  async function run() {
    if (active || stopped || document.hidden) return;
    const attempt = new AbortController();
    active = attempt;
    try {
      await poll(attempt.signal);
    } finally {
      active = undefined;
      if (!stopped && !document.hidden) {
        // A window can become visible again before its aborted request settles.
        timer = setTimeout(run, attempt.signal.aborted ? 0 : 1200);
      }
    }
  }

  function visibilityChanged() {
    clearTimeout(timer);
    if (document.hidden) active?.abort();
    else void run();
  }

  document.addEventListener("visibilitychange", visibilityChanged);
  void run();
  return () => {
    stopped = true;
    active?.abort();
    clearTimeout(timer);
    document.removeEventListener("visibilitychange", visibilityChanged);
  };
}
