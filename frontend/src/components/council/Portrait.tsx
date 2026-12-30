import "./portrait.css";

// The server assigns the human p0 and the same 16 names to p1…p16.
// Keep portraits independent of roles, deaths and the order in the view.
export function Portrait({ playerId, className = "" }: { playerId: string; className?: string }) {
  const index = Number(playerId.slice(1)) - 1;
  const villager = /^p([1-9]|1[0-6])$/.test(playerId);
  return (
    <span
      aria-hidden="true"
      className={`portrait ${villager ? "portrait--villager" : "portrait--self"} ${className}`}
      style={villager ? { backgroundPosition: `${(index % 4) * 100 / 3}% ${Math.floor(index / 4) * 100 / 3}%` } : undefined}
    />
  );
}
