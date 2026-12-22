
import { useState } from "react";
import Sidebar from "./components/Sidebar";
import BladeViewer from "./components/BladeViewer";
import TimeSlider from "./components/TimeSlider";
import TemperatureChart from "./components/TemperatureChart";
import { exportGeometry } from "./utils/exportGeometry";

function App() {
  const [time, setTime] = useState(0);

  return (
    <div style={{
      display: "flex",
      minHeight: "100vh",
      width: "100%",
      background: "#0b1120",
      color: "white"
    }}>

      <Sidebar />

      <main id="overview" style={{
        flex: 1,
        minWidth: 0,
        padding: "25px",
        overflowY: "auto"
      }}>

        <h2 style={{ textAlign: "center" }}>
          AeroTwin Dashboard
        </h2>

        <div id="visualization">
          <h3>3D Blade Visualization</h3>

          <button onClick={exportGeometry}>
            Export Geometry JSON
          </button>

          <div style={{ height: "500px" }}>
            <BladeViewer time={time} />
          </div>
        </div>

        <div id="simulation" style={{ padding: "25px 0" }}>
          <TimeSlider time={time} setTime={setTime} />
        </div>

        <div id="thermal" style={{ padding: "25px 0" }}>
          <TemperatureChart />
        </div>

        <div id="performance" style={{ minHeight: "250px" }}>
          <h3>Model Performance</h3>
          <p>PINN vs Numerical Solver comparison – coming soon.</p>
        </div>

        <div id="reports" style={{ minHeight: "200px" }}>
          <h3>Reports & Export</h3>
          <p>Simulation reports – coming soon.</p>
        </div>

      </main>
    </div>
  );
}

export default App;
