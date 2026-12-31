// Walk the ellipse by arc length. Equal angles would crowd the players at
// the ends of the table when the phone rotates. Seat zero faces the window.
export function seating(width: number, height: number, count: number) {
  const size = Math.max(36, Math.min(104, Math.min(width, height) * .166, (width + height) * .066));
  const rx = Math.max(1, (width - size - 12) / 2);
  const ry = Math.max(1, (height - size - 26) / 2);
  const point = (angle: number) => ({ x: -rx * Math.sin(angle), y: ry * Math.cos(angle) });
  const steps = 360;
  const path = [0];
  let prev = point(0);
  for (let i = 1; i <= steps; i++) {
    const next = point(i * Math.PI * 2 / steps);
    path.push(path[i - 1] + Math.hypot(next.x - prev.x, next.y - prev.y));
    prev = next;
  }

  let i = 1;
  const seats = Array.from({ length: count }, (_, index) => {
    const distance = path[steps] * index / count;
    while (path[i] < distance) i++;
    const fraction = (distance - path[i - 1]) / (path[i] - path[i - 1]);
    return point((i - 1 + fraction) * Math.PI * 2 / steps);
  });
  return { rx, ry, size, seats };
}

// An axis-aligned rectangle with corners at (.8 rx, .6 ry) is inscribed
// in the ellipse. Keep each seat's portrait, badge and name outside the
// speech rectangle by reserving their projected half-size on both axes.
export function speechLayout(rx: number, ry: number, size: number, from?: { x: number; y: number }) {
  const clearX = .8 * rx - size * .57 - 4;
  const clearY = .6 * ry - size * .54 - 8;
  const format = clearY < 68 ? "short" : clearY >= 84 && rx < 235 ? "tall" : "regular";
  const height = format === "short" ? 68 : format === "tall" ? 162 : 134;
  const width = Math.max(100, Math.min(365, clearX * 2));
  return {
    format, width,
    x: (from?.x ?? 0) * Math.min(.42, Math.max(0, (clearX - width / 2) / rx)),
    y: (from?.y ?? 0) * Math.min(.45, Math.max(0, (clearY - height / 2) / ry)),
  } as const;
}
