const PORTFOLIO_URL = import.meta.env.VITE_PORTFOLIO_URL;

/**
 * Small "live demo" pill for the public deployment. Renders nothing unless
 * VITE_PORTFOLIO_URL is set at build time, so local dev is unchanged.
 *
 * Fixed bottom-left because the map page is full-bleed: a top bar would push
 * the map, and the other corners hold the legend, notices and attribution.
 */
export function DemoBanner() {
  if (!PORTFOLIO_URL) return null;
  return (
    <aside
      aria-label="Live demo"
      className="fixed bottom-3 left-3 z-40 flex max-w-[calc(100vw-1.5rem)] items-center gap-2 rounded-full border border-rule bg-card/95 px-3 py-1.5 text-xs text-ink-2 shadow-[0_12px_28px_-16px_rgba(43,29,18,.5)] backdrop-blur"
    >
      <span className="mono rounded-full bg-ok-bg px-2 py-0.5 text-[10.5px] font-medium uppercase tracking-wide text-ok">
        Live demo
      </span>
      <span className="hidden sm:inline">AI answers are rate-limited; nothing you type is stored.</span>
      <a href={PORTFOLIO_URL} className="font-medium text-ink underline underline-offset-2">
        Portfolio ↗
      </a>
    </aside>
  );
}
