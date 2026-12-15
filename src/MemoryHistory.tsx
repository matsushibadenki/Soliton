import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Info } from "lucide-react";
import { words, type Language } from "./i18n";

export type MemoryPoint = {
  at: number;
  macUsedBytes: number | null;
  engineUsedBytes: number | null;
  pid: number | null;
  inferring: boolean;
};
export type MemoryEvent = {
  at: number;
  kind:
    | "settings"
    | "engineStart"
    | "engineStop"
    | "inferenceStart"
    | "inferenceEnd";
  context: number | null;
};
const bytes = (n: number | null | undefined) =>
  n == null
    ? "—"
    : n < 2 ** 30
      ? `${(n / 2 ** 20).toFixed(1)} MiB`
      : `${(n / 2 ** 30).toFixed(2)} GiB`;
const emptyHistory: MemoryPoint[] = [];
const emptyEvents: MemoryEvent[] = [];
const series = [
  ["macUsedBytes", "memoryMac", 10],
  ["engineUsedBytes", "memoryEngine", 116],
] as const;

function chartGeometry(history: MemoryPoint[], events: MemoryEvent[], start: number, end: number) {
  const points = history.filter((point) => point.at >= start);
  const x = (at: number) => 48 + ((at - start) / (end - start)) * 536;
  const positions = points.map((point) => x(point.at).toFixed(2));
  const paths = series.map(([key, label, top]) => {
    let low = Infinity;
    let high = -Infinity;
    for (const point of points) {
      const value = point[key];
      if (value == null) continue;
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
    const available = low !== Infinity;
    if (!available) low = high = 0;
    const margin = Math.max((high - low) * 0.15, key === "macUsedBytes" ? 64 * 2 ** 20 : 2 ** 20);
    const min = Math.max(0, low - margin);
    const max = high + margin;
    const y = (value: number) => top + 78 - ((value - min) / (max - min)) * 54;
    let path = "";
    let previous: MemoryPoint | undefined;
    for (const [index, point] of points.entries()) {
      const value = point[key];
      if (value == null) {
        previous = undefined;
        continue;
      }
      const connected = previous && point.at - previous.at <= 3500 &&
        (key !== "engineUsedBytes" || point.pid === previous.pid);
      path += `${connected ? "L" : "M"}${positions[index]},${y(value).toFixed(2)} `;
      previous = point;
    }
    return { key, label, top, available, min, max, y, path };
  });
  const visibleEvents = events.filter((event) => event.at >= start && event.at <= end);
  const markers = visibleEvents
    .filter((event) => event.kind !== "inferenceStart" && event.kind !== "inferenceEnd")
    .map((event) => ({ event, position: x(event.at) }));

  // Include intervals that began before the visible time window.
  const bands: { position: number; width: number }[] = [];
  const addBand = (from: number, to: number) => {
    if (to >= from) bands.push({ position: x(from), width: Math.max(1, x(to) - x(from)) });
  };
  const firstInference = events.find(
    (event) => event.kind === "inferenceStart" || event.kind === "inferenceEnd",
  );
  let active = points[0]?.inferring && (!firstInference || firstInference.kind === "inferenceEnd") ? 1 : 0;
  let since = start;
  for (const event of events) {
    if (event.kind === "inferenceStart" && active++ === 0) since = event.at;
    if (event.kind === "inferenceEnd" && active > 0 && --active === 0 && event.at >= start) {
      addBand(Math.max(start, since), Math.min(end, event.at));
    }
  }
  if (active > 0) addBand(Math.max(start, since), end);
  return { points, x, paths, visibleEvents, markers, bands };
}

function closestPoint(points: MemoryPoint[], at: number) {
  return points.reduce<MemoryPoint | undefined>(
    (closest, point) =>
      !closest || Math.abs(point.at - at) < Math.abs(closest.at - at) ? point : closest,
    undefined,
  );
}

export function MemoryHistory({
  history = emptyHistory,
  events = emptyEvents,
  language,
}: {
  history?: MemoryPoint[];
  events?: MemoryEvent[];
  language: Language;
}) {
  const t = words[language];
  const [minutes, setMinutes] = useState(2);
  const [hover, setHover] = useState<number | null>(null);
  const chartRef = useRef<SVGSVGElement>(null);
  const chartBounds = useRef<DOMRect | null>(null);
  const hoverFrame = useRef<number | null>(null);
  const pendingPointer = useRef<{ chart: SVGSVGElement; clientX: number } | null>(null);
  const hoverRange = useRef<{ points: MemoryPoint[]; start: number; end: number } | null>(null);
  const end = history.at(-1)?.at ?? Date.now();
  const start = end - minutes * 60_000;
  const { points, x, paths, visibleEvents, markers, bands } = useMemo(
    () => chartGeometry(history, events, start, end),
    [history, events, start, end],
  );
  const clock = useMemo(
    () => new Intl.DateTimeFormat(language === "zh" ? "zh-CN" : language, {
      hour: "numeric",
      minute: "numeric",
      second: "numeric",
    }).format,
    [language],
  );
  const hasSamples = paths.some((path) => path.available);
  useLayoutEffect(() => {
    hoverRange.current = { points, start, end };
    // The status panel can move when the surrounding telemetry changes.
    chartBounds.current = null;
  }, [points, start, end, events, language]);
  useLayoutEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;
    const invalidate = () => { chartBounds.current = null; };
    const observer = new ResizeObserver(invalidate);
    observer.observe(chart);
    if (chart.parentElement) observer.observe(chart.parentElement);
    const viewport = window.visualViewport;
    window.addEventListener("scroll", invalidate, true);
    window.addEventListener("resize", invalidate);
    viewport?.addEventListener("scroll", invalidate);
    viewport?.addEventListener("resize", invalidate);
    return () => {
      observer.disconnect();
      window.removeEventListener("scroll", invalidate, true);
      window.removeEventListener("resize", invalidate);
      viewport?.removeEventListener("scroll", invalidate);
      viewport?.removeEventListener("resize", invalidate);
      invalidate();
    };
  }, [hasSamples]);
  useEffect(() => () => {
    if (hoverFrame.current !== null) cancelAnimationFrame(hoverFrame.current);
  }, []);

  function resetHover() {
    if (hoverFrame.current !== null) cancelAnimationFrame(hoverFrame.current);
    hoverFrame.current = null;
    pendingPointer.current = null;
    chartBounds.current = null;
    setHover(null);
  }

  function scheduleHover(chart: SVGSVGElement, clientX: number) {
    pendingPointer.current = { chart, clientX };
    if (hoverFrame.current !== null) return;
    hoverFrame.current = requestAnimationFrame(() => {
      hoverFrame.current = null;
      const pointer = pendingPointer.current;
      pendingPointer.current = null;
      const range = hoverRange.current;
      if (!pointer || !range) return;
      const rect = chartBounds.current ?? pointer.chart.getBoundingClientRect();
      if (!rect.width) return;
      chartBounds.current = rect;
      const chartX = ((pointer.clientX - rect.left) / rect.width) * 600;
      const fraction = Math.max(0, Math.min(1, (chartX - 48) / 536));
      const target = range.start + fraction * (range.end - range.start);
      setHover(closestPoint(range.points, target)?.at ?? null);
    });
  }

  const selected = hover === null ? points.at(-1) : closestPoint(points, hover);
  const eventName = (e: MemoryEvent) =>
    `${t[e.kind]}${e.context ? ` · ${e.context}` : ""}`;
  return (
    <section className="memory-history" aria-label={t.memoryHistory}>
      <div className="memory-history-heading">
        <strong>{t.memoryHistory}</strong>
        <span
          title={t.memoryHistoryHelp}
          tabIndex={0}
          aria-label={t.memoryHistoryHelp}
        >
          <Info size={12} />
        </span>
        <div role="group" aria-label={t.memoryTimeRange}>
          {[2, 5, 10].map((m) => (
            <button
              type="button"
              key={m}
              aria-pressed={minutes === m}
              onClick={() => {
                setMinutes(m);
                resetHover();
              }}
            >
              {m}
              {t.memoryMinutes}
            </button>
          ))}
        </div>
      </div>
      {!hasSamples ? (
        <small className="memory-history-empty">{t.memoryHistoryWaiting}</small>
      ) : (
        <>
          <div className="memory-history-readout">
            <time>{selected ? clock(selected.at) : "—"}</time>
            <span className="mac-series">
              {t.memoryMac}: {bytes(selected?.macUsedBytes)}
            </span>
            <span className="engine-series">
              {t.memoryEngine}: {bytes(selected?.engineUsedBytes)}
            </span>
          </div>
          <svg
            ref={chartRef}
            className="memory-history-chart"
            viewBox="0 0 600 226"
            role="img"
            aria-label={t.memoryHistory}
            onPointerMove={(event) => scheduleHover(event.currentTarget, event.clientX)}
            onPointerLeave={resetHover}
          >
            {paths.map(({ key, label, top, available, min, max, y, path }) => {
              return (
                <g
                  key={key}
                  className={
                    key === "macUsedBytes" ? "mac-series" : "engine-series"
                  }
                >
                  <text x="48" y={top + 12} className="history-series-title">
                    {t[label]}
                  </text>
                  <text x="584" y={top + 12} textAnchor="end">
                    {available ? `${bytes(min)} – ${bytes(max)}` : "—"}
                  </text>
                  <path
                    className="history-grid"
                    d={`M48 ${top + 24}H584 M48 ${top + 78}H584`}
                  />
                  {bands.map(({ position, width }, i) => (
                    <rect key={i} className="history-inference" x={position}
                      y={top + 18} width={width} height="64" />
                  ))}
                  {markers.map(({ event, position }, i) => (
                    <line key={i} className={`history-event ${event.kind}`}
                      x1={position} x2={position} y1={top + 18} y2={top + 82}>
                      <title>{clock(event.at)} · {eventName(event)}</title>
                    </line>
                  ))}
                  <path
                    data-history-series={key}
                    className="history-line"
                    d={path}
                  />
                  {selected && (
                    <line
                      className="history-cursor"
                      x1={x(selected.at)}
                      x2={x(selected.at)}
                      y1={top + 18}
                      y2={top + 82}
                    />
                  )}
                  {selected?.[key] != null && (
                    <circle
                      cx={x(selected.at)}
                      cy={y(selected[key]!)}
                      r="2.5"
                    />
                  )}
                </g>
              );
            })}
            <text x="48" y="223">
              {clock(start)}
            </text>
            <text x="584" y="223" textAnchor="end">
              {clock(end)}
            </text>
          </svg>
          <div className="memory-history-legend">
            <span>
              <i className="history-inference-key" />
              {t.memoryInferring}
            </span>
            <span>
              <i className="history-settings-key" />
              {t.settings}
            </span>
            <span>
              <i className="history-engine-key" />
              {t.memoryLifecycle}
            </span>
          </div>
          <div className="memory-history-events">
            {visibleEvents
              .slice(-4)
              .reverse()
              .map((e, i) => (
                <span
                  key={`${e.at}-${i}`}
                  title={`${clock(e.at)} · ${eventName(e)}`}
                >
                  <time>{clock(e.at)}</time> {eventName(e)}
                </span>
              ))}
          </div>
        </>
      )}
    </section>
  );
}
