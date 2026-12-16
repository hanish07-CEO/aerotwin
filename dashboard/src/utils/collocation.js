
export function generateCollocationPoints(count = 100) {
  return Array.from({ length: count }, () => ({
    x: Math.random() * 2,
    y: (Math.random() - 0.5) * 0.24,
    z: Math.random() * 5
  }));
}
