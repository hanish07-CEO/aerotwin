
import { airfoilPoints } from "./airfoil";

export function exportGeometry() {
  const points = airfoilPoints(60, 2, 0.12);

  const data = {
    blade: "NACA 0012",
    chord: 2,
    thickness: 0.12,
    coordinates: points
  };

  const blob = new Blob(
    [JSON.stringify(data, null, 2)],
    { type: "application/json" }
  );

  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");

  link.href = url;
  link.download = "blade-geometry.json";
  link.click();

  URL.revokeObjectURL(url);
}
