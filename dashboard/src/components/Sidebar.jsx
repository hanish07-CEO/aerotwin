
import "./Sidebar.css";

const menuItems = [
  { icon: "◉", label: "Overview", target: "overview" },
  { icon: "◇", label: "3D Visualization", target: "visualization" },
  { icon: "▤", label: "Thermal Analysis", target: "thermal" },
  { icon: "◷", label: "Time Simulation", target: "simulation" },
  { icon: "▥", label: "Model Performance", target: "performance" },
  { icon: "⇩", label: "Reports & Export", target: "reports" },
];

export default function Sidebar() {
  return (
    <aside className="sidebar">
      <div className="sidebar-logo">
        <span className="logo-icon">✦</span>
        <h2>AeroTwin</h2>
      </div>

      <p className="sidebar-heading">WORKSPACE</p>

      <nav className="sidebar-menu">
        {menuItems.map((item, index) => (
          <div
            key={item.label}
            className={`sidebar-item ${index === 0 ? "active" : ""}`}
            onClick={() =>
              document.getElementById(item.target)?.scrollIntoView({
                behavior: "smooth",
                block: "start",
              })
            }
          >
            <span className="sidebar-icon">{item.icon}</span>
            <span>{item.label}</span>
          </div>
        ))}
      </nav>
    </aside>
  );
}
