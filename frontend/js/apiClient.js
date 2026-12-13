/** Versioned /api/v1 REST & WebSocket client with binary Float32 frame parsing. */

const API_BASE = "/api/v1";

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const err = await response.json();
      detail = err.detail || err.title || detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  if (response.status === 204) {
    return null;
  }
  return response.json();
}

export const AeroTwinApi = {
  getHealth() {
    return requestJson("/health");
  },

  listMeshes() {
    return requestJson("/meshes");
  },

  uploadMesh(name, file) {
    const form = new FormData();
    form.append("name", name);
    form.append("file", file);
    return requestJson("/meshes", { method: "POST", body: form });
  },

  getMeshGeometry(meshId) {
    return requestJson(`/meshes/${meshId}/geometry`);
  },

  predictWeek1HeatPINN(payload) {
    return requestJson("/models/heat-pinn/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },
};
