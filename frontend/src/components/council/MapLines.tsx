import { useId } from "react";
import type { Edge } from "./mapData";
export function Lines({
  points,
  size,
  edges,
  paused = false,
  skip = false,
  opacity = 1,
  pace = 80,
}: {
  points: Record<string, { x: number; y: number }>;
  size: number;
  edges: Edge[];
  paused?: boolean;
  skip?: boolean;
  opacity?: number;
  pace?: number;
}) {
  const prefix = useId().replace(/:/g, "");
  return (
    <svg className="map-lines" aria-hidden="true" width="1" height="1" style={{ opacity }}>
      {edges.map(({ from, to, color, dash, old }, i) => {
        const a = points[from],
          b = points[to];
        if (!a || !b || from === to) return null;
        const id = prefix + "a" + i;
        const len = Math.hypot(b.x - a.x, b.y - a.y);
        const bend = Math.min(len * 0.32, 22 + (i % 4) * 6);
        const x = (a.x + b.x) / 2 - ((b.y - a.y) * bend) / len,
          y = (a.y + b.y) / 2 + ((b.x - a.x) * bend) / len;
        const clip = (p: typeof a) => {
          const scale = Math.min(0.84, (size * 0.55 + 2) / Math.hypot(x - p.x, y - p.y));
          return [p.x + (x - p.x) * scale, p.y + (y - p.y) * scale].join(",");
        };
        const d = "M" + clip(a) + " Q" + x + "," + y + " " + clip(b);
        const style = {
          animationDelay: i * Math.min(pace, 3500 / edges.length) + "ms",
          animationPlayState: paused ? "paused" : "running",
          animationName: skip ? "none" : undefined,
        };
        return (
          <g key={id + from + to} opacity={old ? 0.36 : 1}>
            <defs>
              <marker
                id={id}
                markerUnits="userSpaceOnUse"
                markerWidth="12"
                markerHeight="12"
                refX="11"
                refY="6"
                orient="auto"
              >
                <path d="M0 0L12 6 0 12 3 6Z" fill={color} />
              </marker>
            </defs>
            <path
              className="map-stroke"
              d={d}
              style={style}
              fill="none"
              stroke={color}
              strokeWidth={old ? 1.4 : 2.4}
              strokeDasharray={dash ? "5 4" : undefined}
              markerEnd={"url(#" + id + ")"}
            />
          </g>
        );
      })}
    </svg>
  );
}
