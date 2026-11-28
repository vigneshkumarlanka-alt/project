import { motion } from "framer-motion";

const RANK = { low: 0, moderate: 1, high: 2, "very-high": 3, extreme: 4 };

export default function SituationHeadline({ villages, fires }) {
  const highRisk = villages.filter((v) => RANK[v.dangerRating] >= 3);
  const nearest = villages.reduce(
    (min, v) => (v.fireDistanceKm < min ? v.fireDistanceKm : min),
    Infinity
  );

  let sentence;
  if (highRisk.length === 0) {
    sentence = `${fires.length} active fire${fires.length === 1 ? "" : "s"} detected — no villages currently at Very High or Extreme risk.`;
  } else {
    sentence = `${highRisk.length} village${highRisk.length === 1 ? "" : "s"} at Very High or Extreme risk — nearest fire ${nearest.toFixed(1)} km away.`;
  }

  return (
    <motion.p
      initial={{ opacity: 0, y: -6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.15 }}
      className="px-4 py-2 text-sm text-ink bg-night-surface2/60 border-b border-night-border"
    >
      {sentence}
    </motion.p>
  );
}
