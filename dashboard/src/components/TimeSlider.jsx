
export default function TimeSlider({ time, setTime }) {
  return (
    <div style={{ color: "white", padding: "20px" }}>
      <h3>Simulation Time: {time.toFixed(1)} seconds</h3>

      <input
        type="range"
        min="0"
        max="10"
        step="0.1"
        value={time}
        onChange={(e) => setTime(Number(e.target.value))}
        style={{ width: "100%" }}
      />
    </div>
  );
}
