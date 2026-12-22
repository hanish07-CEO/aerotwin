
import { useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { airfoilPoints } from "../utils/airfoil";
import { generateCollocationPoints } from "../utils/collocation";

function Blade({ time }) {
  const geometry = useMemo(() => {
    const points = airfoilPoints(60, 2, 0.12);
    const shape = new THREE.Shape();

    shape.moveTo(points[0][0], points[0][1]);

    points.slice(1).forEach(([x, y]) => {
      shape.lineTo(x, y);
    });

    shape.closePath();

    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: 5,
      bevelEnabled: false,
    });

    const position = geo.attributes.position;
    const colors = [];

    for (let i = 0; i < position.count; i++) {
      const y = position.getY(i);

      const temp = Math.max(
        0,
        Math.min(1, (y + 0.12) / 0.24 + time * 0.05)
      );

      const color = new THREE.Color();
      color.setHSL(0.66 * (1 - temp), 1, 0.5);

      colors.push(color.r, color.g, color.b);
    }

    geo.setAttribute(
      "color",
      new THREE.Float32BufferAttribute(colors, 3)
    );

    return geo;
  }, [time]);

  return (
    <mesh geometry={geometry} rotation={[Math.PI / 2, 0, 0]}>
      <meshStandardMaterial
        vertexColors
        metalness={0.5}
        roughness={0.4}
        side={THREE.DoubleSide}
      />
    </mesh>
  );
}

export default function BladeViewer({ time }) {
  const points = useMemo(() => generateCollocationPoints(100), []);

  const positions = useMemo(
    () => new Float32Array(points.flatMap(p => [p.x, p.y, p.z])),
    [points]
  );

  return (
    <Canvas camera={{ position: [4, 4, 7], fov: 45 }}>
      <ambientLight intensity={1} />
      <directionalLight position={[5, 5, 5]} intensity={2} />

      <Blade time={time} />

      <points>
        <bufferGeometry>
          <bufferAttribute
            attach="attributes-position"
            args={[positions, 3]}
          />
        </bufferGeometry>
        <pointsMaterial color="yellow" size={0.045} />
      </points>

      <OrbitControls />
    </Canvas>
  );
}
