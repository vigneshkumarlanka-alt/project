const LEVELS = {
  low: { label: "Low", className: "bg-danger-low/20 text-danger-low border-danger-low/40" },
  moderate: { label: "Moderate", className: "bg-danger-moderate/20 text-danger-moderate border-danger-moderate/40" },
  high: { label: "High", className: "bg-danger-high/20 text-danger-high border-danger-high/40" },
  "very-high": { label: "Very High", className: "bg-danger-veryhigh/20 text-danger-veryhigh border-danger-veryhigh/40" },
  extreme: { label: "Extreme", className: "bg-danger-extreme/25 text-red-300 border-danger-extreme/50" },
};

export default function RiskBadge({ level, size = "sm" }) {
  const cfg = LEVELS[level] ?? LEVELS.moderate;
  const sizeClass = size === "lg" ? "text-sm px-3 py-1" : "text-xs px-2 py-0.5";
  const isExtreme = level === "extreme";
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-mono uppercase tracking-wide whitespace-nowrap shrink-0 ${sizeClass} ${cfg.className} ${isExtreme ? "animate-pulseSoft" : ""}`}
    >
      <span className="h-1.5 w-1.5 rounded-full bg-current" />
      {cfg.label}
    </span>
  );
}
