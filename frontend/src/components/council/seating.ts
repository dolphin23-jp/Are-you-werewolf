// Walk the ellipse by arc length. Equal angles would crowd the players at
// the ends of the table when the phone rotates. Seat zero faces the window.
export function seating(width: number, height: number, count: number) {
  const size = Math.max(40, Math.min(104, Math.min(width, height) * .166, (width + height) * .066));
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
