
import {
  LineChart, Line, XAxis, YAxis,
  CartesianGrid, Tooltip, ResponsiveContainer
} from "recharts";

const data = [
  { time: 0, temperature: 100 },
  { time: 2, temperature: 180 },
  { time: 4, temperature: 260 },
  { time: 6, temperature: 320 },
  { time: 8, temperature: 390 },
  { time: 10, temperature: 450 }
];

export default function TemperatureChart() {
  return (
    <div style={{ width: "90%", height: 300, margin: "20px auto" }}>
      <h3 style={{ color: "white" }}>Temperature vs Time</h3>

      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="time" stroke="white" />
          <YAxis stroke="white" />
          <Tooltip />
          <Line
            type="monotone"
            dataKey="temperature"
            stroke="#ff6b35"
            strokeWidth={3}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
