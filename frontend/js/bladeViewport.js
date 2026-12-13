/** Three.js WebGL 3D turbine blade renderer with smooth thermal vertex-color mapping. */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// Plasma-inspired 5-stop thermal colormap (Kelvin normalized [0, 1])
const COLOR_STOPS = [
  [0.05, 0.03, 0.53],
  [0.49, 0.01, 0.66],
  [0.80, 0.28, 0.47],
  [0.97, 0.58, 0.25],
  [0.94, 0.98, 0.13],
];

function sampleThermalColor(tNorm) {
  const clamped = Math.max(0, Math.min(1, tNorm));
  const scaled = clamped * (COLOR_STOPS.length - 1);
  const idx = Math.min(COLOR_STOPS.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const c0 = COLOR_STOPS[idx];
  const c1 = COLOR_STOPS[idx + 1];
  return [
    c0[0] + (c1[0] - c0[0]) * frac,
    c0[1] + (c1[1] - c0[1]) * frac,
    c0[2] + (c1[2] - c0[2]) * frac,
  ];
}

export class BladeViewport {
  constructor(containerEl) {
    this.container = containerEl;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.05, 50);
    this.camera.position.set(2.2, 1.5, 2.6);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    containerEl.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    const ambient = new THREE.AmbientLight(0xffffff, 0.72);
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
    keyLight.position.set(3, 5, 4);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.45);
    rimLight.position.set(-4, -2, -3);
    this.scene.add(ambient, keyLight, rimLight);

    const grid = new THREE.GridHelper(4, 16, 0x233252, 0x131d33);
    grid.position.y = -1.25;
    this.scene.add(grid);

    this.meshObject = null;
    this.geometry = null;
    this.material = null;
    this._rafId = null;

    this._onResize = () => this.resize();
    window.addEventListener("resize", this._onResize);
    this.resize();
    this._animate();
  }

  resize() {
    const w = this.container.clientWidth || 640;
    const h = this.container.clientHeight || 420;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  setMeshGeometry(geomPayload) {
    if (this.meshObject) {
      this.scene.remove(this.meshObject);
      this.geometry?.dispose();
      this.material?.dispose();
    }

    const geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(geomPayload.vertices);
    const normals = new Float32Array(geomPayload.normals);
    const vertexCount = geomPayload.vertex_count;
    const colors = new Float32Array(vertexCount * 3);
    for (let i = 0; i < vertexCount; i += 1) {
      colors[i * 3 + 0] = 0.28;
      colors[i * 3 + 1] = 0.46;
      colors[i * 3 + 2] = 0.68;
    }

    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geometry.setIndex(geomPayload.indices);
    geometry.computeBoundingSphere();

    const material = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.38,
      metalness: 0.18,
      side: THREE.DoubleSide,
    });

    this.geometry = geometry;
    this.material = material;
    this.meshObject = new THREE.Mesh(geometry, material);
    this.scene.add(this.meshObject);
  }

  setWireframe(enabled) {
    if (this.material) {
      this.material.wireframe = Boolean(enabled);
    }
  }

  applyThermalFrame(frameTemperatures, minTempK, maxTempK) {
    if (!this.geometry) {
      return;
    }
    const colorAttr = this.geometry.getAttribute("color");
    const colors = colorAttr.array;
    const span = Math.max(1e-3, maxTempK - minTempK);
    const count = Math.min(colorAttr.count, frameTemperatures.length);
    for (let i = 0; i < count; i += 1) {
      const norm = (frameTemperatures[i] - minTempK) / span;
      const [r, g, b] = sampleThermalColor(norm);
      colors[i * 3 + 0] = r;
      colors[i * 3 + 1] = g;
      colors[i * 3 + 2] = b;
    }
    colorAttr.needsUpdate = true;
  }

  _animate() {
    this._rafId = requestAnimationFrame(() => this._animate());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
    }
    window.removeEventListener("resize", this._onResize);
    this.controls.dispose();
    this.geometry?.dispose();
    this.material?.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
