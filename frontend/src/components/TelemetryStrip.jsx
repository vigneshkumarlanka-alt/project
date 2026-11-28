import { Flame, MapPinned, Wind, Clock } from "lucide-react";

function Stat({ icon: Icon, label, value, accent, pulse, noBorderBelowSm }) {
  return (
    <div
      className={`flex items-center gap-2.5 px-4 py-2.5 border-night-border last:border-r-0
        ${noBorderBelowSm ? "border-r-0 sm:border-r" : "border-r"}`}
    >
      <Icon size={15} className={accent ?? "text-ink-muted"} strokeWidth={2} />
      <div className="flex flex-col leading-none">
        <span className="text-[10px] uppercase tracking-wider text-ink-faint font-mono mb-0.5">{label}</span>
        <span className={`font-mono text-sm font-medium ${pulse ? "text-ember animate-pulseSoft" : "text-ink"}`}>
          {value}
        </span>
      </div>
    </div>
  );
}

export default function TelemetryStrip({ telemetry }) {
  return (
    <div className="w-full bg-night-surface border-b border-night-border overflow-x-auto">
      <div className="flex items-stretch min-w-max">
        <Stat icon={Flame} label="Active Fires" value={telemetry.activeFireCount} accent="text-ember" pulse />
        <Stat
          icon={MapPinned}
          label="Highest Risk"
          value={telemetry.highestRiskVillage}
          accent="text-danger-veryhigh"
          noBorderBelowSm
        />
        <div className="hidden sm:contents">
          <Stat icon={Wind} label="Region AQI" value={telemetry.regionAqi} accent="text-smoke" />
          <Stat icon={Clock} label="Last Updated" value={telemetry.lastUpdated} />
        </div>
      </div>
    </div>
  );
}
