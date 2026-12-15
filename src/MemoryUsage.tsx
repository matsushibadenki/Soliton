import type { MemoryPoint, MemoryEvent } from "./MemoryHistory";
import { Info } from "lucide-react";
import { words, type Language } from "./i18n";

type Sample = {
  sampledAt: number;
  totalBytes: number;
  usedBytes: number;
  availableBytes: number;
  freeBytes: number;
};
export type MemoryUsageState = {
  history?: MemoryPoint[];
  events?: MemoryEvent[];
  cursor?: string;
  historyRetained?: number;
  eventsRetained?: number;
  current: Sample | null;
  beforeChange: Sample | null;
  engine?: {
    current: { sampledAt: number; pid: number; usedBytes: number } | null;
    beforeChange: { sampledAt: number; pid: number; usedBytes: number } | null;
  };
};
export function mergeMemoryHistory(
  previous: MemoryUsageState | undefined,
  next: MemoryUsageState,
): MemoryUsageState | undefined {
  const { historyRetained, eventsRetained, history, events, ...current } = next;
  if (historyRetained === undefined && eventsRetained === undefined) return next;
  const oldHistory = previous?.history ?? [];
  const oldEvents = previous?.events ?? [];
  if (!previous?.cursor || !current.cursor ||
      historyRetained === undefined || eventsRetained === undefined ||
      !Number.isSafeInteger(historyRetained) || !Number.isSafeInteger(eventsRetained) ||
      historyRetained < 0 || historyRetained > oldHistory.length ||
      eventsRetained < 0 || eventsRetained > oldEvents.length) return undefined;
  return {
    ...current,
    history: historyRetained === oldHistory.length && !history?.length
      ? oldHistory : [...oldHistory.slice(oldHistory.length - historyRetained), ...(history ?? [])],
    events: eventsRetained === oldEvents.length && !events?.length
      ? oldEvents : [...oldEvents.slice(oldEvents.length - eventsRetained), ...(events ?? [])],
  };
}
const gib = (n: number) => `${(n / 2 ** 30).toFixed(1)} GiB`;
const engineBytes = (n: number) =>
  n < 2 ** 30
    ? `${(n / 2 ** 20).toFixed(1)} MiB`
    : `${(n / 2 ** 30).toFixed(2)} GiB`;
function engineDelta(n: number) {
  const amount = Number((Math.abs(n) / 2 ** 20).toFixed(1));
  return `${amount === 0 ? "" : n > 0 ? "+" : "−"}${amount.toFixed(1)} MiB`;
}
function delta(n: number) {
  const amount = Number((Math.abs(n) / 2 ** 30).toFixed(2));
  return `${amount === 0 ? "" : n > 0 ? "+" : "−"}${amount.toFixed(2)} GiB`;
}

export function MemoryUsage({
  usage,
  language,
  selectedEngine,
  selectedModel,
}: {
  usage?: MemoryUsageState;
  language: Language;
  selectedEngine: string;
  selectedModel?: string;
}) {
  const t = words[language];
  const now = usage?.current;
  const before = usage?.beforeChange;
  function systemStat(key: "usedBytes" | "availableBytes", label: string) {
    return (
      <div className="memory-live-stat">
        <span>{label}</span>
        <strong data-memory={key}>{now ? gib(now[key]) : "—"}</strong>
        <small
          title={
            before
              ? new Date(before.sampledAt).toLocaleTimeString()
              : undefined
          }
        >
          {t.memoryBefore}: {before ? gib(before[key]) : "—"}
          <span data-delta={key}>
            {" "}
            {t.memoryDelta}:{" "}
            {now && before ? delta(now[key] - before[key]) : "—"}
          </span>
        </small>
      </div>
    );
  }
  return (
    <section className="memory-usage" aria-label={t.memoryLive}>
      <div className="memory-live-heading">
        <span>{t.memoryLive}</span>
        <span
          title={t.memoryUsageHelp}
          tabIndex={0}
          aria-label={t.memoryUsageHelp}
        >
          <Info size={12} />
        </span>
        <small>
          {now
            ? new Date(now.sampledAt).toLocaleTimeString(
                language === "zh" ? "zh-CN" : language,
              )
            : t.memoryUnavailable}
        </small>
      </div>
      <div className="memory-live-values">
        {systemStat("usedBytes", t.memoryUsed)}
        <div className="memory-engine memory-live-stat">
          <span>
            {t.memoryEngine}{" "}
            <span
              title={t.memoryEngineHelp}
              tabIndex={0}
              aria-label={t.memoryEngineHelp}
            >
              <Info size={12} />
            </span>
          </span>
          <strong data-memory="engine">
            {usage?.engine?.current
              ? engineBytes(usage.engine.current.usedBytes)
              : "—"}
          </strong>
          <small
            title={
              usage?.engine?.beforeChange
                ? new Date(
                    usage.engine.beforeChange.sampledAt,
                  ).toLocaleTimeString()
                : undefined
            }
          >
            {t.memoryBefore}:{" "}
            {usage?.engine?.beforeChange
              ? engineBytes(usage.engine.beforeChange.usedBytes)
              : "—"}
            <span data-delta="engine">
              {t.memoryDelta}:{" "}
              {usage?.engine?.current && usage.engine.beforeChange
                ? engineDelta(
                    usage.engine.current.usedBytes -
                      usage.engine.beforeChange.usedBytes,
                  )
                : "—"}
            </span>
          </small>
        </div>
        {systemStat("availableBytes", t.memoryAvailable)}
        <div className="memory-live-stat memory-selection">
          <span>{t.engine} / {t.model}</span>
          <b>{selectedEngine}</b>
          <span title={selectedModel}>{selectedModel || "—"}</span>
        </div>
      </div>
      <div
        className="memory-meter"
        role="meter"
        aria-label={t.memoryUsed}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={
          now ? Math.round((now.usedBytes / now.totalBytes) * 100) : undefined
        }
        aria-valuetext={
          now
            ? `${gib(now.usedBytes)} / ${gib(now.totalBytes)}`
            : t.memoryUnavailable
        }
      >
        <i
          style={{
            width: now ? `${(now.usedBytes / now.totalBytes) * 100}%` : "0%",
          }}
        />
      </div>
    </section>
  );
}
