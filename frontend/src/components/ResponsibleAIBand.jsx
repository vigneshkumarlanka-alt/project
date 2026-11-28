import { Info } from "lucide-react";

export default function ResponsibleAIBand() {
  return (
    <div style={{
      position: "absolute",
      bottom: 20,
      right: 20,
      zIndex: 1000,
      display: "flex",
      alignItems: "center",
      gap: 8,
      pointerEvents: "auto",
    }}>
      <Info size={14} color="var(--text-tertiary)" />
      <span style={{
        fontSize: 10,
        fontWeight: 600,
        color: "var(--text-tertiary)",
        letterSpacing: "0.08em",
        textTransform: "uppercase"
      }}>
        AI Assistance · Not an emergency authority
      </span>
    </div>
  );
}
