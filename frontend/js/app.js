/** AeroTwin Phase 1 (Week 1) React 18 + Three.js Digital Twin Dashboard. */

import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { AeroTwinApi } from "/js/apiClient.js";
import { BladeViewport } from "/js/bladeViewport.js";

const h = React.createElement;

function App() {
  const [health, setHealth] = useState(null);
  const [meshes, setMeshes] = useState([]);
  const [selectedMeshId, setSelectedMeshId] = useState("");
  const [activeMeshMeta, setActiveMeshMeta] = useState(null);
  const [wireframe, setWireframe] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  // Week 1 PyTorch Heat PDE & T(x, y, z, t) query state
  const [pdeType, setPdeType] = useState("HEAT_3D_TRANSIENT");
  const [coordX, setCoordX] = useState(0.15);
  const [coordY, setCoordY] = useState(-0.05);
  const [coordZ, setCoordZ] = useState(0.5);
  const [coordT, setCoordT] = useState(2.5);
  const [alpha, setAlpha] = useState(0.08);
  const [predicting, setPredicting] = useState(false);
  const [predictionResult, setPredictionResult] = useState(null);

  const canvasMountRef = useRef(null);
  const viewportRef = useRef(null);

  useEffect(() => {
    if (canvasMountRef.current && !viewportRef.current) {
      viewportRef.current = new BladeViewport(canvasMountRef.current);
    }
    return () => {
      viewportRef.current?.dispose();
      viewportRef.current = null;
    };
  }, []);

  useEffect(() => {
    viewportRef.current?.setWireframe(wireframe);
  }, [wireframe]);

  async function refreshCatalog() {
    try {
      const [hData, mList] = await Promise.all([
        AeroTwinApi.getHealth(),
        AeroTwinApi.listMeshes(),
      ]);
      setHealth(hData);
      setMeshes(mList);
      if (mList.length > 0 && !selectedMeshId) {
        setSelectedMeshId(mList[0].mesh_id);
        setActiveMeshMeta(mList[0]);
      }
    } catch (err) {
      setErrorMsg(err.message);
    }
  }

  useEffect(() => {
    refreshCatalog();
  }, []);

  useEffect(() => {
    if (!selectedMeshId) return;
    const found = meshes.find((m) => m.mesh_id === selectedMeshId) || null;
    setActiveMeshMeta(found);
    AeroTwinApi.getMeshGeometry(selectedMeshId)
      .then((geom) => viewportRef.current?.setMeshGeometry(geom))
      .catch((err) => setErrorMsg(err.message));
  }, [selectedMeshId, meshes]);

  async function handleMeshUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg("");
    try {
      const uploaded = await AeroTwinApi.uploadMesh(file.name.replace(/\.[^.]+$/, ""), file);
      await refreshCatalog();
      setSelectedMeshId(uploaded.mesh_id);
    } catch (err) {
      setErrorMsg(err.message);
    }
  }

  async function handlePredict(e) {
    e.preventDefault();
    setErrorMsg("");
    setPredicting(true);
    try {
      const res = await AeroTwinApi.predictWeek1HeatPINN({
        pde_type: pdeType,
        coords_xyzt: [[Number(coordX), Number(coordY), Number(coordZ), Number(coordT)]],
        thermal_diffusivity: Number(alpha),
      });
      setPredictionResult(res);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setPredicting(false);
    }
  }

  return h(
    "div",
    { className: "app-shell" },
    h(
      "header",
      { className: "topbar" },
      h(
        "div",
        { className: "brand" },
        h("span", { className: "brand-badge" }, "AEROTWIN · PHASE 1"),
        h("h1", null, "Week 1: Heat PDE Modeling & 3D Turbine Blade Scaffolding")
      ),
      h(
        "div",
        { className: "status-pills" },
        h("span", { className: "pill" }, "API: /api/v1"),
        h(
          "span",
          { className: `pill ${health ? "ok" : "warn"}` },
          health ? `PyTorch Device: ${health.compute.active_device.toUpperCase()}` : "Connecting..."
        )
      )
    ),
    h(
      "main",
      { className: "workspace" },
      // Left Panel: CAD Mesh Loader + PyTorch T(x, y, z, t) Probe
      h(
        "aside",
        { className: "panel" },
        h("h2", null, "1. Base Turbine Blade Mesh"),
        errorMsg ? h("div", { className: "error-banner" }, errorMsg) : null,
        h(
          "div",
          { className: "form-group" },
          h("label", null, "Select Normalized 3D Mesh"),
          h(
            "select",
            { value: selectedMeshId, onChange: (e) => setSelectedMeshId(e.target.value) },
            meshes.map((m) =>
              h("option", { key: m.mesh_id, value: m.mesh_id }, `${m.name} (${m.vertex_count}v)`)
            )
          )
        ),
        h(
          "div",
          { className: "form-group" },
          h("label", null, "Upload Custom CAD Mesh (.stl, .obj, .ply)"),
          h("input", { type: "file", accept: ".stl,.obj,.ply", onChange: handleMeshUpload })
        ),
        h("h2", null, "2. PyTorch T(x, y, z, t) Probe"),
        h(
          "form",
          { onSubmit: handlePredict, style: { display: "flex", flexDirection: "column", gap: "10px" } },
          h(
            "div",
            { className: "form-group" },
            h("label", null, "Heat Equation PDE"),
            h(
              "select",
              { value: pdeType, onChange: (e) => setPdeType(e.target.value) },
              h("option", { value: "HEAT_3D_TRANSIENT" }, "3D Heat PDE (dT/dt = alpha * div(grad T))"),
              h("option", { value: "HEAT_2D_TRANSIENT" }, "2D Heat PDE (dT/dt = alpha * (Txx + Tyy))")
            )
          ),
          h(
            "div",
            { className: "form-row" },
            h(
              "div",
              { className: "form-group" },
              h("label", null, "x (normalized)"),
              h("input", { type: "number", step: "0.05", min: -1, max: 1, value: coordX, onChange: (e) => setCoordX(e.target.value) })
            ),
            h(
              "div",
              { className: "form-group" },
              h("label", null, "y (normalized)"),
              h("input", { type: "number", step: "0.05", min: -1, max: 1, value: coordY, onChange: (e) => setCoordY(e.target.value) })
            )
          ),
          h(
            "div",
            { className: "form-row" },
            h(
              "div",
              { className: "form-group" },
              h("label", null, "z (span)"),
              h("input", { type: "number", step: "0.05", min: -1, max: 1, value: coordZ, onChange: (e) => setCoordZ(e.target.value) })
            ),
            h(
              "div",
              { className: "form-group" },
              h("label", null, "t (seconds)"),
              h("input", { type: "number", step: "0.1", min: 0, max: 10, value: coordT, onChange: (e) => setCoordT(e.target.value) })
            )
          ),
          h(
            "div",
            { className: "form-group" },
            h("label", null, "Thermal Diffusivity (alpha)"),
            h("input", { type: "number", step: "0.01", min: 0.001, max: 5, value: alpha, onChange: (e) => setAlpha(e.target.value) })
          ),
          h(
            "button",
            { className: "btn-primary", type: "submit", disabled: predicting },
            predicting ? "Evaluating PyTorch Network..." : "Evaluate T(x, y, z, t)"
          )
        )
      ),
      // Center 3D WebGL Canvas (Three.js)
      h(
        "section",
        { className: "viewport-column" },
        h(
          "div",
          { className: "canvas-wrapper", style: { height: "100%" } },
          h("div", { className: "canvas-mount", ref: canvasMountRef }),
          h(
            "div",
            { className: "canvas-overlay" },
            h("div", null, "Three.js 3D Turbine Blade Canvas · Drag to orbit, Scroll to zoom"),
            h(
              "label",
              { style: { display: "flex", gap: "6px", alignItems: "center", marginTop: "6px", cursor: "pointer" } },
              h("input", {
                type: "checkbox",
                checked: wireframe,
                onChange: (e) => setWireframe(e.target.checked),
              }),
              "Wireframe Mesh Overlay"
            )
          )
        ),
        h(
          "div",
          { className: "playback-bar" },
          h(
            "span",
            { style: { fontSize: "12px", color: "var(--text-muted)" } },
            "Phase 1 (Week 1) Active: Base 3D geometric mesh scaffolding + 2D/3D Heat PDE PyTorch network."
          )
        )
      ),
      // Right Panel: Geometry Metadata & Week 1 Mathematical Output
      h(
        "aside",
        { className: "panel" },
        h("h2", null, "3. Mesh Geometry Inspection"),
        activeMeshMeta
          ? h(
              "div",
              { className: "metric-grid" },
              h(
                "div",
                { className: "metric-card" },
                h("div", { className: "metric-label" }, "Vertices"),
                h("div", { className: "metric-value" }, activeMeshMeta.vertex_count.toLocaleString())
              ),
              h(
                "div",
                { className: "metric-card" },
                h("div", { className: "metric-label" }, "Triangle Faces"),
                h("div", { className: "metric-value" }, activeMeshMeta.face_count.toLocaleString())
              ),
              h(
                "div",
                { className: "metric-card", style: { gridColumn: "1 / -1" } },
                h("div", { className: "metric-label" }, "Normalized Domain Bounds"),
                h(
                  "div",
                  { className: "metric-value", style: { fontSize: "11px" } },
                  `min: [${activeMeshMeta.bounds.min_corner.map((n) => n.toFixed(2)).join(", ")}] · max: [${activeMeshMeta.bounds.max_corner.map((n) => n.toFixed(2)).join(", ")}]`
                )
              )
            )
          : null,
        h("h2", null, "4. PyTorch PDE Evaluation"),
        predictionResult
          ? h(
              "div",
              { className: "metric-grid" },
              h(
                "div",
                { className: "metric-card" },
                h("div", { className: "metric-label" }, "Predicted Temp T"),
                h("div", { className: "metric-value", style: { color: "var(--accent-cyan)" } }, `${predictionResult.predictions_k[0]} K`)
              ),
              h(
                "div",
                { className: "metric-card" },
                h("div", { className: "metric-label" }, "PDE Residual |R|"),
                h("div", { className: "metric-value", style: { color: "var(--accent-amber)" } }, Math.abs(predictionResult.pde_residuals[0]).toExponential(3))
              ),
              h(
                "div",
                { className: "metric-card", style: { gridColumn: "1 / -1" } },
                h("div", { className: "metric-label" }, "Network Architecture"),
                h("div", { className: "metric-value", style: { fontSize: "11px" } }, predictionResult.architecture)
              )
            )
          : h(
              "div",
              { style: { fontSize: "12px", color: "var(--text-muted)", lineHeight: 1.5 } },
              "Click 'Evaluate T(x, y, z, t)' to run a PyTorch forward pass and compute the 2D/3D heat equation autograd residual."
            )
      )
    )
  );
}

createRoot(document.getElementById("root")).render(h(App));
