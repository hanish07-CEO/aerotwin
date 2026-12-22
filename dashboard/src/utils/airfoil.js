export function thickness(x, t = 0.12) {
  return 5 * t * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4);
}

export function airfoilPoints(n = 60, chord = 1, t = 0.12) {
  // cosine spacing puts more points near the rounded leading edge
  const xs = Array.from({ length: n + 1 }, (_, i) => (1 - Math.cos((Math.PI * i) / n)) / 2);
  const top = [...xs].reverse().map((x) => [x * chord, thickness(x, t) * chord]);
  const bottom = xs.slice(1, -1).map((x) => [x * chord, -thickness(x, t) * chord]);
  return [...top, ...bottom];
}
