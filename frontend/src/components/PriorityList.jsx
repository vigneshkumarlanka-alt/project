import { useState } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import RiskBadge from "./RiskBadge";
import useSmoothScroll from "../hooks/useSmoothScroll";

const RANK = { low: 0, moderate: 1, high: 2, "very-high": 3, extreme: 4 };

export default function PriorityList({ villages, onSelectVillage, selectedVillageId, className = "" }) {
  const [collapsed, setCollapsed] = useState(false);
  const scrollRef = useSmoothScroll();
  const sorted = [...villages].sort((a, b) => RANK[b.dangerRating] - RANK[a.dangerRating]);

  return (
    <div className={`bg-night-surface border border-night-border rounded-xl shadow-panel overflow-hidden ${className}`}>
      <button
        onClick={() => setCollapsed((v) => !v)}
        aria-expanded={!collapsed}
        className="w-full flex items-center justify-between px-3 py-2 text-left
                   hover:bg-night-surface2/60 transition-colors duration-150
                   focus-visible:outline focus-visible:outline-2 focus-visible:outline-ember"
      >
        <span className="text-[10px] uppercase tracking-wider text-ink-faint font-mono">
          Villages by Risk
        </span>
        {collapsed ? <ChevronDown size={14} className="text-ink-faint" /> : <ChevronUp size={14} className="text-ink-faint" />}
      </button>

      {!collapsed && (
        <ul ref={scrollRef} className="max-h-64 overflow-y-auto" aria-label="Villages ranked by risk">
          {sorted.map((v) => {
            const isSelected = v.id === selectedVillageId;
            return (
              <li key={v.id}>
                <button
                  onClick={() => onSelectVillage(v.id)}
                  aria-pressed={isSelected}
                  className={`w-full flex items-center justify-between gap-2 px-3 py-2 text-left text-sm
                    transition-colors duration-150 border-t border-night-border first:border-t-0
                    focus-visible:outline focus-visible:outline-2 focus-visible:outline-ember focus-visible:relative focus-visible:z-10
                    ${isSelected ? "bg-night-surface2 text-ink" : "text-ink-muted hover:bg-night-surface2/60"}`}
                >
                  <span className="truncate min-w-0">{v.name}</span>
                  <RiskBadge level={v.dangerRating} />
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
