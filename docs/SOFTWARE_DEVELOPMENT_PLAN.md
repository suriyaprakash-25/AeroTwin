# AeroTwin — Software Development Plan (SDP)

**Project:** `"AeroTwin": Physics-Informed Neural Networks (PINNs)`  
**Organization:** Infotact Solutions (Ref. No.: `ITS/DSML/1768`)  
**Role / Domain:** Data Associate L1. Intern — Data Science & Machine Learning (Industrial Digital Twins & SciML)  
**Timeline:** 4 Weeks (`05/12/2026` – `05/01/2027`)  
**Version:** `1.0.0`

---

## 1. Executive Summary & Project Context

In aerospace and industrial engineering, collecting real-world thermal failure data on next-generation turbine blades is prohibitively expensive, while traditional Computational Fluid Dynamics (CFD) simulations require thousands of compute hours per design iteration. Purely data-driven deep learning models fail in sparse-data regimes because they can violate conservation laws (e.g., predicting non-physical mass or energy creation).

**AeroTwin** solves this by embedding governing thermodynamic and fluid-dynamics partial differential equations (PDEs)—specifically the 2D/3D transient heat equation and coupled Navier–Stokes thermal constraints—directly into a neural network's loss function using **PyTorch** and **DeepXDE**. Trained on sparse sensor readings and thousands-to-millions of spatial/temporal collocation points, AeroTwin predicts full 3D blade temperature distributions in milliseconds, performs **Inverse Discovery** to infer unknown material properties (such as thermal conductivity $k$), and streams results to an interactive **React + Three.js / Plotly 3D** WebGL Digital Twin dashboard.

### Infotact Deliverables Alignment
This plan governs the engineering of all required internship deliverables:
1. **Source Code** (Backend SciML Engine, Meshing Pipeline, API Service, 3D WebGL Frontend)
2. **Project Documentation** (Architecture, LLD, API Specs, Runbooks)
3. **Project Report & Model Evaluation Results** (Physics Audit proofs, Inverse Discovery error metrics, PINN vs. CFD benchmarks)
4. **Presentation (PPT) & Final Project Demonstration**

---

## 2. Design Thinking Approach

AeroTwin's engineering plan follows the five-stage **Design Thinking** methodology to ensure mathematical rigor translates into an intuitive engineering tool.

### 2.1 Empathize
- **Primary Persona — Aerospace Thermal Engineer:** Needs rapid, physics-compliant thermal stress previews on turbine blade CAD geometries without waiting days for meshing and CFD solver convergence. Distrusts "black-box" AI predictions unless conservation residuals are provably near zero.
- **Secondary Persona — R&D / Materials Scientist:** Has sparse thermocouple readings from a physical test rig and needs to infer unknown material thermal conductivity ($k$) under operating heat loads.
- **Tertiary Persona — ML / SciML Reviewer & Mentor:** Needs reproducible experiments, clear training telemetry, residual convergence plots, and verifiable benchmark comparisons against CFD baselines.

### 2.2 Define
> *"Aerospace engineers lack a fast, physics-consistent way to visualize full-field 3D turbine blade heat propagation and infer unknown material parameters from sparse sensor data without incurring prohibitive CFD compute costs."*

Core problem pillars:
1. **Physics Compliance:** Predictions must satisfy PDE residuals, boundary conditions (BCs), and initial conditions (ICs) even in zero-sensor regions.
2. **Sparse-Data Inverse Discovery:** Infer unknown physical constants from noisy, sparse sensor telemetry.
3. **Interactive Real-Time Twin:** Render smooth scalar thermal gradients onto 3D blade meshes with a 10-second time-series playback scrubber and CFD speed/accuracy comparisons.

### 2.3 Ideate
- **Core Solver Strategy:** Composite loss optimization over a coordinate-based MLP / Fourier-feature PINN $T_\theta(x, y, z, t)$ using automatic differentiation (`torch.autograd` + `DeepXDE`).
- **Mesh-to-Tensor Bridge:** Parse 3D CAD/mesh files (`.stl`, `.obj`, `.ply`) via Python/NumPy into normalized vertex coordinates, surface normals (for Neumann/convective BCs), and interior/boundary collocation point clouds.
- **WebGL Optimization:** Decouple GPU training from the UI via asynchronous job orchestration and transmit evaluated temperature fields as compact `Float32` typed buffers mapped onto Three.js vertex colors.

### 2.4 Prototype
- **Week 1–2 Vertical Slice:**
  - 2D/3D heat equation PyTorch prototype + DeepXDE integration + collocation sampler.
  - React + Three.js canvas loading a base turbine blade mesh with scalar heatmap shader/vertex coloring.
- **Mid-Project Checkpoint:** Physics Audit proving zero-data regions obey $\frac{\partial T}{\partial t} - \alpha \nabla^2 T \approx 0$ and visual verification of smooth gradient rendering.

### 2.5 Test
- **Mathematical Physics Audit:** Measure $L_2$ relative error against analytical/CFD reference solutions and track PDE residual norm $\|\mathcal{R}_{\text{PDE}}\|_2$.
- **Inverse Discovery Accuracy:** Inject synthetic sensor readings with known ground-truth thermal conductivity $k_{\text{true}}$ (plus controlled Gaussian noise) and verify $|k_{\text{pred}} - k_{\text{true}}| / k_{\text{true}} < 5\%$.
- **UI & System Testing:** Validate 60 FPS WebGL interaction, 10s playback scrubbing latency, API schema contracts, and GPU batch scalability up to millions of collocation points.

---

## 3. Requirements Specification

### 3.1 Functional Requirements (FR)

| ID | Requirement | Module | Priority |
| :--- | :--- | :--- | :--- |
| **FR-01** | Ingest 3D turbine blade CAD/mesh files (`.stl`, `.obj`, `.ply`) and extract normalized spatial coordinates $(x, y, z)$, bounding boxes, and surface boundary regions. | Data Ingestion & Meshing | Must Have |
| **FR-02** | Generate configurable interior, boundary, and initial-condition collocation points (uniform grid, Latin Hypercube Sampling, or Sobol sequences). | Data Ingestion & Meshing | Must Have |
| **FR-03** | Configure and train a forward PINN $T_\theta(x, y, z, t)$ solving the 2D/3D transient heat conduction PDE with configurable Dirichlet, Neumann, and convective boundary conditions. | SciML Engine | Must Have |
| **FR-04** | Compute composite physics-informed loss $\mathcal{L} = \lambda_{\text{data}}\mathcal{L}_{\text{data}} + \lambda_{\text{pde}}\mathcal{L}_{\text{pde}} + \lambda_{\text{bc}}\mathcal{L}_{\text{bc}} + \lambda_{\text{ic}}\mathcal{L}_{\text{ic}}$ using automatic differentiation (`autograd`). | Physics Loss Engine | Must Have |
| **FR-05** | Perform Inverse Discovery: ingest sparse/mock time-stamped sensor readings $(x_i, y_i, z_i, t_i, T_i)$ and jointly optimize trainable physical parameters (e.g., thermal conductivity $k$, diffusivity $\alpha$). | SciML Engine | Must Have |
| **FR-06** | Execute a Physics Audit returning spatial/temporal PDE residual maps, conservation error summaries, and accuracy metrics in un-sensed regions. | Physics Loss / Audit | Must Have |
| **FR-07** | Render the 3D turbine blade mesh in an interactive WebGL viewport with smooth thermal color gradients (viridis/plasma/inferno colormaps), orbit/zoom, and point-probe inspection. | Digital Twin Dashboard | Must Have |
| **FR-08** | Provide a 10-second time-series playback scrubber ($t \in [0, 10]\text{ s}$) showing dynamic heat propagation across the 3D blade geometry. | Digital Twin Dashboard | Must Have |
| **FR-09** | Display analytic benchmark charts comparing PINN inference latency and throughput against traditional CFD simulation timings, plus training loss/residual curves. | Digital Twin Dashboard | Should Have |
| **FR-10** | Provide versioned REST APIs and WebSocket/SSE streams to launch training/inference jobs, stream live epoch telemetry, and export evaluated fields/reports. | API & Control Plane | Must Have |

### 3.2 Non-Functional Requirements (NFR)

| Category | Requirement & Measurable Target |
| :--- | :--- |
| **Performance** | • Trained PINN inference over 100k mesh vertices for a single timestamp in **< 250 ms** on GPU (< 1.5 s on CPU).<br>• Precomputed/cached 10-second playback scrubbing at **≥ 30–60 FPS** in WebGL.<br>• GPU acceleration (CUDA/MPS mixed precision where compatible) capable of processing **1M+ collocation points** via mini-batch/chunked autograd.<br>• Standard REST metadata endpoints respond in **< 150 ms (P95)**. |
| **Security** | • JWT-based authentication with Role-Based Access Control (`ENGINEER`, `RESEARCHER`, `ADMIN`).<br>• Strict CAD/mesh upload validation (extension allowlist, magic-byte/parser sanitization, 100 MB max payload, path-traversal prevention).<br>• TLS 1.3 in transit, parameterized queries (ORM/DAO), rate limiting on training triggers, and zero hardcoded secrets. |
| **Availability** | • Control-plane API & Dashboard target **99.5% uptime**; long-running GPU jobs remain decoupled from HTTP request lifecycles so worker restarts do not drop the UI. |
| **Reliability** | • Automatic periodic model checkpointing every $N$ epochs.<br>• NaN/Inf loss detection with automatic learning-rate rollback or run termination.<br>• Idempotent job submission keys and Dead-Letter Queue (DLQ) handling for failed async tasks. |
| **Maintainability** | • Strict adherence to SOLID principles and modular interfaces (new PDEs, sampling strategies, or loss weighters added without modifying core trainers).<br>• Automated unit/integration tests for PDE residuals, mesh normalization, and API contracts; type hints (`mypy`/`pydantic` in Python, TypeScript in React). |
| **Usability** | • Intuitive 3D viewport with colormap legend, min/max temperature clamp controls, play/pause/scrub bar for the 10s window, and clear error feedback when sensor CSVs or meshes are malformed. |

---

## 4. Architectural Style: Hybrid SOA + Layered Architecture

### 4.1 Architectural Decision
AeroTwin combines **Service-Oriented Architecture (SOA)** at the macro level with **Strict Layered Architecture** inside each backend service:

- **Why SOA at the System Boundary?**  
  Interactive 3D dashboard requests (sub-second metadata, playback slices) and heavy PyTorch/DeepXDE GPU training (minutes-long autograd loops over millions of collocation points) have fundamentally different resource profiles (CPU/I/O-bound vs. GPU/VRAM-bound). Separating them into cohesive services prevents training jobs from starving API responsiveness and enables independent scaling onto GPU nodes.
- **Why Layered Architecture Inside Each Service?**  
  Inside the Backend Control Service and SciML Compute Service, a 5-layer stack ensures clean separation of concerns, testability, and adherence to SOLID principles:
  1. **Presentation Layer:** React + Three.js + Plotly 3D SPA (browser WebGL client).
  2. **Controller / API Layer:** Versioned FastAPI REST routers (`/api/v1/...`) & WebSocket endpoints; handles HTTP validation, DTOs, auth, and status codes only.
  3. **Service Layer:** Business & scientific orchestration (simulation lifecycle, inverse discovery coordination, CFD benchmark aggregation, physics audit evaluation).
  4. **Repository / DAO Layer:** Abstracted persistence interfaces for PostgreSQL metadata, sensor telemetry, and object/checkpoint storage.
  5. **Database & Storage Layer:** PostgreSQL (relational + time-series sensor data), Redis (hot inference frames & job state), and Object Storage (meshes, `.pt` checkpoints, binary field snapshots).

```mermaid
flowchart TB
    subgraph Presentation["1. Presentation Layer (WebGL Client)"]
        UI["React + Three.js 3D Viewport + Plotly Analytics"]
    end

    subgraph Gateway["API Gateway / Load Balancer"]
        GW["Nginx / Reverse Proxy (TLS, Rate Limit, /api/v1)"]
    end

    subgraph ControlService["SOA Service A: Twin Control & API Service (Layered)"]
        CTRL["2. Controller / API Layer (FastAPI /api/v1)"]
        SVC["3. Service Layer (Simulation, Mesh, Benchmark, Audit Services)"]
        REPO["4. Repository / DAO Layer (SQLAlchemy + Artifact Repo)"]
    end

    subgraph Broker["Messaging & Cache"]
        MQ["Message Broker (Redis Streams / RabbitMQ)"]
        CACHE["Redis Cache (Inference Grids, Playback Frames, Status)"]
    end

    subgraph ComputeService["SOA Service B: SciML Compute Service (GPU Workers)"]
        WORKER["Worker Controller (Celery / Consumer)"]
        INGEST["Meshing & Collocation Engine (NumPy / Trimesh)"]
        PINN["SciML PINN & Physics Loss Engine (PyTorch / DeepXDE)"]
    end

    subgraph DataLayer["5. Database & Storage Layer"]
        PG[("PostgreSQL (Metadata, Runs, Sensors, Benchmarks)")]
        OBJ[("Object Store / Volume (STL/OBJ Meshes, .pt Weights, Float32 Grids)")]
    end

    UI -->|"HTTPS + WSS"| GW
    GW --> CTRL
    CTRL --> SVC
    SVC --> REPO
    SVC --> CACHE
    SVC -->|"Publish Training/Inference Job"| MQ
    MQ --> WORKER
    WORKER --> INGEST
    WORKER --> PINN
    PINN -->|"Stream Metrics / Progress"| MQ
    REPO --> PG
    REPO --> OBJ
    PINN --> OBJ
```

---

## 5. High-Level Design (12-Step HLD Process)

### Step 1 — Requirements
Captured in **Section 3** (FR-01 to FR-10 and NFRs covering forward 2D/3D heat equation solving, composite physics loss, inverse parameter discovery, 10s time-series playback, and CFD benchmark comparison).

### Step 2 — Estimate Scale
Assuming an engineering R&D team / internship evaluation deployment (up to 50 concurrent engineers, 5–10 concurrent training/evaluation jobs):
- **3D Turbine Blade Mesh:** $50{,}000$ to $250{,}000$ vertices per CAD model (~6–30 MB binary STL/PLY).
- **Collocation Points:**
  - Standard run: $50{,}000$ interior + $10{,}000$ boundary + $5{,}000$ initial points.
  - GPU-accelerated Week 4 stress test: **$1{,}000{,}000$ to $5{,}000{,}000$ collocation points** (processed in GPU mini-batches of $32{,}768$–$65{,}536$ points).
- **10-Second Time-Series Playback:**
  - $10\text{ s}$ window sampled at $20\text{ Hz}$ ($0.05\text{ s}$ step) = **$201$ time frames**.
  - At $100{,}000$ vertices $\times$ `float32` ($4\text{ bytes}$): $400\text{ KB/frame} \times 201 \approx \mathbf{80.4\text{ MB}}$ uncompressed per full simulation playback (compressible to ~25–35 MB gzip/zstd, or streamed frame-by-frame / chunked).
- **API QPS:** ~20–100 RPS peak (control plane + frame chunk fetches + WebSocket telemetry).
- **GPU VRAM Budget:** MLP (e.g., 6–8 layers $\times$ 128–256 neurons) + 2nd-order autograd graph for batch size $65{,}536$ requires ~**2–6 GB VRAM**, comfortably fitting single consumer/cloud GPUs (e.g., T4 / RTX 3060–4090 / A10G).

### Step 3 — Identify Major Components
1. **Digital Twin Dashboard (`frontend/`):** React SPA, Three.js / React Three Fiber 3D blade canvas, custom thermal shader/vertex-color mapper, 10s time-series scrubber, Plotly 3D / Recharts for PINN vs. CFD benchmarks & residual convergence.
2. **API Gateway & Control Plane (`api/`):** FastAPI service exposing versioned `/api/v1` endpoints and WebSocket training/playback feeds.
3. **Data Ingestion & Meshing Engine (`meshing/`):** Parses `.stl`/`.obj`/`.ply`, normalizes geometry to $[-1, 1]^3$, extracts boundary faces/normals, and generates interior/BC/IC collocation tensors.
4. **SciML Engine (`sciml/`):** PyTorch + DeepXDE neural solver supporting forward PDE training, inverse parameter discovery ($k$, $\alpha$), and GPU-accelerated batched inference.
5. **Physics-Based Loss & Audit Module (`physics/`):** Automatic differentiation residual evaluators for transient heat conduction ($\partial_t T - \alpha \nabla^2 T = 0$), boundary flux, and Navier–Stokes thermal coupling.
6. **Artifact & Data Stores:** PostgreSQL + Redis + Object/File Storage.

### Step 4 — Define Data Flow

#### Flow A: Forward PINN Training & Physics Audit
```mermaid
sequenceDiagram
    actor Eng as Engineer (React UI)
    participant API as FastAPI Control Plane
    participant MQ as Task Queue (Redis/RabbitMQ)
    participant GPU as SciML GPU Worker
    participant Store as Object Store & Postgres

    Eng->>API: POST /api/v1/simulations (mesh_id, PDE params, collocation config)
    API->>Store: Create Simulation record (status=QUEUED)
    API->>MQ: Enqueue train_pinn_job(sim_id)
    API-->>Eng: 202 Accepted {job_id, sim_id}
    Eng->>API: WS /api/v1/ws/jobs/{job_id} (subscribe progress)
    MQ->>GPU: Consume train_pinn_job
    GPU->>Store: Fetch normalized mesh & generate collocation points
    loop Every Epoch / Checkpoint Interval
        GPU->>GPU: Forward pass + Autograd PDE/BC/IC residuals + Adam/L-BFGS step
        GPU-->>MQ: Publish telemetry (epoch, L_total, L_pde, L_bc, L_data)
        MQ-->>API: Relay via Pub/Sub
        API-->>Eng: Stream live loss & residual metrics
    end
    GPU->>GPU: Run Physics Audit on zero-data holdout collocation grid
    GPU->>Store: Save .pt weights, audit report, and Float32 10s field frames
    GPU->>Store: Update Simulation status=COMPLETED
    API-->>Eng: Push completion event + benchmark summary
```

#### Flow B: Inverse Discovery & 10-Second Time-Series Playback
1. **Inverse Discovery:** Engineer uploads sparse sensor CSV `(x, y, z, t, T_measured)` → Service registers `sensor_dataset_id` → GPU Worker instantiates trainable `torch.nn.Parameter` for thermal conductivity $k$ (constrained positive via `softplus` or `exp`) → Jointly minimizes $\mathcal{L}_{\text{data}} + \mathcal{L}_{\text{pde}}(k)$ → Returns converged $k_{\text{discovered}}$ with confidence/residual curve.
2. **10s Playback Scrubbing:** UI requests `GET /api/v1/simulations/{id}/frames?t_start=0&t_end=10&step=0.05` (or chunked binary `application/octet-stream` Float32 buffer) → Served from **Redis Cache** (hot runs) or **Object Store** → Three.js updates the `BufferAttribute` color buffer in place on the GPU without re-uploading geometry vertices.

### Step 5 — Choose Database
- **PostgreSQL (Primary Relational + Time-Series Metadata):** Stores `projects`, `meshes`, `simulations`, `sensor_readings` (indexed on `(dataset_id, timestamp)`), `physics_audits`, `cfd_benchmarks`, and `users`. ACID compliance ensures experiment lineage (mesh + hyperparameters + checkpoint + audit) stays consistent.
- **Object Storage (S3-compatible / MinIO in prod, local versioned artifact store in dev):** Stores large binary assets that do not belong in relational rows: raw `.stl`/`.obj` CAD files, precomputed collocation `.npz` arrays, PyTorch `.pt` model checkpoints, and evaluated `Float32` temperature field tensors.

### Step 6 — Add Cache
- **Redis Cache:**
  - Caches **hot 10-second playback frame chunks** (key: `sim:{id}:frames:{chunk_idx}`, TTL 1 hour) to guarantee smooth scrubbing without hitting disk/object storage.
  - Caches **mesh vertex/index buffers** and **job status snapshots** (`job:{id}:status`, TTL 15 min).
  - Cache-aside pattern with explicit invalidation if a simulation is re-run or overwritten.

### Step 7 — Add Load Balancing
- **L7 Reverse Proxy / Load Balancer (Nginx / Traefik):**
  - Routes `/api/v1/*` HTTP traffic across stateless FastAPI replicas (round-robin / least-connections).
  - Routes WebSocket connections (`/api/v1/ws/*`) with HTTP/1.1 Upgrade support backed by **Redis Pub/Sub**, eliminating strict sticky-session fragility across API replicas.
  - GPU compute load is balanced via **competing consumers** pulling from the message broker rather than HTTP load balancing.

### Step 8 — Add Messaging
- **Task Queue (Celery + Redis / RabbitMQ):**
  - Decouples heavy GPU tasks (`mesh.preprocess`, `pinn.train_forward`, `pinn.train_inverse`, `pinn.evaluate_grid`) from HTTP threads.
  - **Pub/Sub Channel (`sim.progress.{job_id}`):** Streams epoch-by-epoch losses, GPU utilization, and discovered parameter convergence ($k_t$) to connected WebSocket clients.
  - **Dead-Letter Queue (DLQ):** Captures tasks that exhaust retries for post-mortem inspection.

### Step 9 — Handle Failures
- **Training Checkpointing:** Persist `{model_state_dict, optimizer_state_dict, physical_params, epoch}` every $N$ epochs; resume from last valid checkpoint on worker preemption.
- **Physics Divergence Guard:** If $\mathcal{L}_{\text{total}}$ becomes `NaN`/`Inf` or spikes $> 10\times$ moving average, roll back to last healthy checkpoint with halved learning rate, or mark job `FAILED_DIVERGED` with diagnostic payload.
- **GPU OOM Mitigation:** Automatic adaptive collocation mini-batch size reduction (`batch_size //= 2`) on `torch.cuda.OutOfMemoryError` and fallback to CPU/chunked evaluation for inference grids.
- **API Resilience:** Timeouts + circuit breakers around Redis/Object Store; idempotency keys (`Idempotency-Key` header) on `POST /simulations` to prevent duplicate GPU jobs on network retry.

### Step 10 — Security
- **Authentication & Authorization:** OAuth2 / JWT access tokens with RBAC (`ENGINEER`, `RESEARCHER`, `ADMIN`).
- **CAD / File Upload Hardening:** Enforce 100 MB upload cap, validate file signatures, parse meshes inside an isolated helper with vertex-count limits (preventing zip-bomb / malformed STL memory exhaustion), and store under UUID keys (never user-supplied filesystem paths).
- **Input Validation:** Strict Pydantic bounds on PDE coefficients ($\alpha > 0$), loss weights ($\lambda \ge 0$), and simulation duration ($0 < T_{\max} \le 60\text{ s}$).
- **Network & Transport:** TLS 1.3 termination at gateway, CORS restricted to dashboard origin, per-user rate limiting on training endpoints (`POST /simulations`).

### Step 11 — Identify Bottlenecks
1. **Higher-Order Automatic Differentiation Memory:** Computing $\nabla^2 T = \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2}$ creates deep second-order computation graphs.  
   *Mitigation:* Mini-batch collocation points, `torch.amp` carefully applied (keeping PDE residual derivatives in `float32` while optionally accelerating forward/data passes), and gradient checkpointing where needed.
2. **Millions of Collocation Points (Week 4 Scale):** Sampling/transferring 5M points CPU→GPU per step stalls the GPU.  
   *Mitigation:* Pre-allocate collocation tensors directly in pinned/GPU memory (`pin_memory=True` / on-device Sobol sampling) and iterate using index slicing.
3. **WebGL Payload Serialization:** Sending 201 frames $\times$ 100k vertices as JSON balloons to >300 MB and freezes browser main-thread JSON parsing.  
   *Mitigation:* Stream **binary `Float32Array` buffers** (`application/octet-stream`) + gzip compression, and update Three.js `InstancedBufferAttribute` / vertex color `BufferAttribute` directly in a Web Worker.

### Step 12 — Discuss Trade-offs

| Decision | Chosen Option | Alternative | Trade-off Rationale |
| :--- | :--- | :--- | :--- |
| **System Architecture** | Hybrid SOA (API + GPU Worker) + Layered internals | Single Monolith | Slightly more deployment config (Docker Compose with 2–3 services), but prevents GPU training from blocking the UI/API and mirrors production SciML systems. |
| **SciML Framework** | PyTorch + DeepXDE wrapper | Pure PyTorch only | DeepXDE accelerates geometry/BC/PDE scaffolding in Weeks 1–2; exposing PyTorch `autograd` hooks preserves full customizability for Week 3–4 GPU batching and Inverse Discovery. |
| **Playback Transport** | Binary `Float32` frame chunks + Redis cache | JSON arrays or per-frame live GPU inference | Binary chunks cut payload size ~5–8x and enable 60 FPS scrubbing even on client machines without a GPU, at the cost of ~80 MB artifact storage per simulation. |
| **Database** | PostgreSQL + Object Store | MongoDB / Pure Filesystem | Strong relational integrity linking CAD meshes, hyperparameters, checkpoints, and CFD benchmarks; binary arrays stay out of DB bloat. |
| **PINN vs. Traditional CFD** | PINN Surrogate + CFD Benchmark Comparison | Full-order FVM/FEM CFD | PINN gives 100x–1000x faster inference and seamless inverse parameter discovery, trading ~1–3% approximation tolerance (verified via Physics Audit) for real-time Digital Twin interactivity. |

---

## 6. Low-Level Design (LLD): SOLID Principles & Design Patterns

### 6.1 SOLID Principles Mapping

1. **Single Responsibility Principle (SRP):**
   - `MeshParser` only parses and normalizes 3D geometry (`.stl`/`.obj`).
   - `CollocationSampler` only generates interior/boundary/initial spatial-temporal points.
   - `HeatEquationResidual` only computes PDE residuals using `autograd`.
   - `PINNTrainer` only runs the optimization loop, delegating checkpointing and telemetry to dedicated observers.
2. **Open/Closed Principle (OCP):**
   - Adding a new governing equation (e.g., 3D Navier–Stokes conjugate heat transfer or thermo-elastic stress) only requires implementing a new `PhysicsLossStrategy` subclass—no edits to `PINNTrainer`.
   - Adding a new sampling algorithm (e.g., Adaptive Residual Refinement / RAR) only requires a new `SamplingStrategy`.
3. **Liskov Substitution Principle (LSP):**
   - Any `PDESolver` implementation (`DeepXDESolver`, `PurePyTorchPINNSolver`, `FourierFeaturePINNSolver`) adheres to the same `train()`, `predict(coords)`, and `compute_residuals(coords)` contract and can replace another seamlessly in `SimulationService`.
4. **Interface Segregation Principle (ISP):**
   - Split fat solver interfaces into focused protocols: `TrainableSolver`, `PredictableField`, `InverseDiscoverable`, and `PhysicsAuditable`—so an inference-only evaluator does not depend on training or inverse-parameter APIs.
5. **Dependency Inversion Principle (DIP):**
   - High-level `SimulationService` depends on abstractions (`AbstractModelRepository`, `AbstractPhysicsLoss`, `AbstractTaskQueue`), injected at startup rather than hardcoded to PostgreSQL, local disk, or Celery.

### 6.2 LLD Design Patterns

| Pattern | Component / Class | Purpose in AeroTwin |
| :--- | :--- | :--- |
| **Singleton** | `ConfigManager`, `ComputeDeviceRegistry` | Ensures one consistent configuration source and centralized CUDA/MPS/CPU device + memory allocator management across the SciML worker process. |
| **Factory** | `PDESolverFactory`, `MeshLoaderFactory` | Instantiates the appropriate solver (`2D_HEAT`, `3D_HEAT`, `INVERSE_HEAT`, `THERMAL_STRESS`) or mesh parser (`.stl`, `.obj`, `.ply`) from API config strings without exposing concrete classes to controllers. |
| **Strategy** | `PhysicsLossStrategy`, `CollocationSamplingStrategy`, `LRSchedulerStrategy` | Swaps PDE residual equations, loss weighting schemes (fixed vs. adaptive NTK/GradNorm), and sampling methods (`Uniform`, `LHS`, `Sobol`, `RAR`) cleanly at runtime. |
| **Observer** | `TrainingSubject` → `WebSocketProgressObserver`, `CheckpointObserver`, `WandBMetricsObserver` | Decouples the training loop from UI streaming, disk checkpointing, and experiment tracking—each observer reacts to `on_epoch_end` and `on_divergence` events. |
| **Repository** | `SimulationRepository`, `MeshArtifactRepository` | Encapsulates SQLAlchemy queries and S3/local file I/O behind clean domain interfaces (`save_checkpoint`, `get_frame_chunk`). |
| **Template Method** | `BasePINNWorkflow` | Defines the invariant simulation skeleton (`load_mesh → sample_collocation → build_model → optimize → run_physics_audit → export_frames`) while subclasses customize forward vs. inverse steps. |

```mermaid
classDiagram
    class SimulationService {
        -solverFactory: PDESolverFactory
        -simRepo: SimulationRepository
        -taskQueue: TaskQueuePort
        +createSimulation(dto) SimulationDTO
        +getPlaybackFrames(simId, tStart, tEnd) bytes
    }

    class PDESolverFactory {
        +createSolver(equationType, config) TrainableSolver
    }

    class TrainableSolver {
        <<interface>>
        +train(collocationData, observers) TrainingResult
    }

    class PredictableField {
        <<interface>>
        +predict(coordsXYZT) Tensor
    }

    class InverseDiscoverable {
        <<interface>>
        +getDiscoveredParameters() dict
    }

    class PhysicsLossStrategy {
        <<interface>>
        +computeResidual(model, coords) Tensor
        +computeBoundaryLoss(model, bcCoords) Tensor
    }

    class TransientHeat3DLoss {
        -alpha: Parameter
        +computeResidual(model, coords) Tensor
        +computeBoundaryLoss(model, bcCoords) Tensor
    }

    class CollocationSamplingStrategy {
        <<interface>>
        +sampleInterior(meshBounds, nPoints) Tensor
        +sampleBoundary(mesh, nPoints) Tensor
    }

    class TrainingObserver {
        <<interface>>
        +onEpochEnd(metrics) void
        +onRunComplete(result) void
    }

    class WebSocketTelemetryObserver {
        +onEpochEnd(metrics) void
    }

    class CheckpointObserver {
        +onEpochEnd(metrics) void
    }

    class ComputeDeviceRegistry {
        -instance: ComputeDeviceRegistry
        +getInstance() ComputeDeviceRegistry
        +getDevice() torch.device
    }

    SimulationService --> PDESolverFactory
    PDESolverFactory ..> TrainableSolver : creates
    BasePINNSolver ..|> TrainableSolver
    BasePINNSolver ..|> PredictableField
    InverseHeatPINNSolver --|> BasePINNSolver
    InverseHeatPINNSolver ..|> InverseDiscoverable
    BasePINNSolver --> PhysicsLossStrategy : uses
    BasePINNSolver --> CollocationSamplingStrategy : uses
    BasePINNSolver --> TrainingObserver : notifies
    BasePINNSolver --> ComputeDeviceRegistry : uses
    TransientHeat3DLoss ..|> PhysicsLossStrategy
    WebSocketTelemetryObserver ..|> TrainingObserver
    CheckpointObserver ..|> TrainingObserver
```

---

## 7. RESTful API Design with Versioning

### 7.1 API Standards & Versioning Strategy
- **URI Path Versioning:** All endpoints are prefixed with `/api/v1` (e.g., `/api/v1/simulations`). Breaking schema changes introduce `/api/v2` while `/api/v1` remains supported with `Deprecation` and `Sunset` headers.
- **Content Negotiation:** JSON (`application/json`) for control-plane metadata; binary streams (`application/octet-stream`) with `X-Tensor-Shape` and `X-Dtype: float32` headers for 3D thermal field frames.
- **Standard Error Envelope (RFC 7807):**
  ```json
  {
    "type": "https://aerotwin.infotact.internal/errors/validation-error",
    "title": "Invalid Collocation Configuration",
    "status": 422,
    "detail": "interior_points must be between 1000 and 10000000",
    "instance": "/api/v1/simulations",
    "trace_id": "req_9f8a21c4"
  }
  ```

### 7.2 Versioned Endpoint Catalog (`/api/v1`)

| Resource | Method & Endpoint | Description | Success Code |
| :--- | :--- | :--- | :--- |
| **Health** | `GET /api/v1/health` | Service, Redis, DB, and GPU worker readiness check | `200 OK` |
| **Meshes** | `POST /api/v1/meshes` | Upload CAD mesh (`.stl`/`.obj`/`.ply`), normalize bounds, extract vertices/normals | `201 Created` |
| **Meshes** | `GET /api/v1/meshes/{mesh_id}` | Retrieve mesh metadata, bounding box, vertex/face counts | `200 OK` |
| **Meshes** | `GET /api/v1/meshes/{mesh_id}/geometry` | Stream normalized geometry vertices/indices for Three.js rendering | `200 OK` |
| **Sensors** | `POST /api/v1/sensor-datasets` | Upload/inject sparse or mock sensor readings `(x, y, z, t, T)` for Inverse Discovery | `201 Created` |
| **Simulations** | `POST /api/v1/simulations` | Create and enqueue a Forward PINN or Inverse Discovery training job | `202 Accepted` |
| **Simulations** | `GET /api/v1/simulations` | List simulations with pagination (`?limit=20&offset=0&mode=INVERSE`) | `200 OK` |
| **Simulations** | `GET /api/v1/simulations/{sim_id}` | Get simulation config, status, discovered parameters ($k$, $\alpha$), and metrics | `200 OK` |
| **Simulations** | `DELETE /api/v1/simulations/{sim_id}` | Cancel active job or delete simulation artifacts | `204 No Content` |
| **Playback** | `GET /api/v1/simulations/{sim_id}/frames` | Fetch 10s time-series thermal predictions (`?t_start=0&t_end=10&step=0.05&format=float32`) | `200 OK` |
| **Inference** | `POST /api/v1/simulations/{sim_id}/infer` | Real-time point/grid query for custom $(x, y, z, t)$ coordinates | `200 OK` |
| **Physics Audit** | `GET /api/v1/simulations/{sim_id}/physics-audit` | Retrieve PDE residual statistics in zero-data regions + pass/fail conservation check | `200 OK` |
| **Benchmarks** | `GET /api/v1/simulations/{sim_id}/benchmarks` | Compare PINN inference speed & error against CFD baseline records | `200 OK` |
| **Jobs** | `GET /api/v1/jobs/{job_id}` | Poll async training/meshing job status and epoch progress | `200 OK` |
| **Live Stream** | `WS /api/v1/ws/jobs/{job_id}` | Real-time epoch loss, PDE residual, and GPU telemetry stream | `101 Switching Protocols` |

### 7.3 Sample API Contracts

#### `POST /api/v1/simulations` (Forward or Inverse PINN Run)
**Request:**
```json
{
  "name": "Turbine-Blade-Thermal-Stress-Run-01",
  "mesh_id": "mesh_7b3f10a2",
  "mode": "INVERSE",
  "pde_type": "HEAT_3D_TRANSIENT",
  "sampling": {
    "strategy": "SOBOL",
    "interior_points": 250000,
    "boundary_points": 40000,
    "initial_points": 20000
  },
  "physics": {
    "time_window_sec": 10.0,
    "initial_temp_k": 300.0,
    "boundary_temp_k": 1150.0,
    "sensor_dataset_id": "sens_441c9e01",
    "discover_parameters": ["thermal_conductivity"]
  },
  "training": {
    "backend": "DEEPXDE_PYTORCH",
    "epochs": 10000,
    "batch_size": 32768,
    "learning_rate": 0.001,
    "loss_weights": { "data": 1.0, "pde": 1.0, "bc": 1.0, "ic": 1.0 }
  }
}
```
**Response (`202 Accepted`):**
```json
{
  "simulation_id": "sim_91e2c408",
  "job_id": "job_88ab31d0",
  "status": "QUEUED",
  "links": {
    "self": "/api/v1/simulations/sim_91e2c408",
    "job": "/api/v1/jobs/job_88ab31d0",
    "ws_stream": "/api/v1/ws/jobs/job_88ab31d0"
  }
}
```

#### `GET /api/v1/simulations/{sim_id}/physics-audit`
**Response (`200 OK`):**
```json
{
  "simulation_id": "sim_91e2c408",
  "audit_passed": true,
  "holdout_collocation_points": 100000,
  "metrics": {
    "mean_pde_residual": 0.000412,
    "max_pde_residual": 0.00389,
    "boundary_rmse_k": 0.74,
    "energy_conservation_drift_pct": 0.18
  },
  "inverse_discovery": {
    "thermal_conductivity_w_mk": {
      "predicted": 21.84,
      "ground_truth_reference": 22.10,
      "relative_error_pct": 1.18
    }
  }
}
```

---

## 8. Four-Week Delivery Roadmap (Aligned with Infotact Schedule)

| Milestone | Scientific ML & Backend Track | Simulation, Meshing & UI Track | Verification Gate |
| :--- | :--- | :--- | :--- |
| **Week 1** | **Mathematical Modeling:** Define 2D/3D heat equation PDE; implement layered project skeleton, `ComputeDeviceRegistry`, and baseline PyTorch MLP predicting $T(x,y,z,t)$. | **3D Scaffolding:** Initialize React + TypeScript + Three.js canvas; build `.stl`/`.obj` mesh parser and render base turbine blade geometry. | Basic PyTorch forward pass + 3D blade mesh visible in browser. |
| **Week 2** | **PINN Architecture:** Integrate DeepXDE & `autograd` `PhysicsLossStrategy` (PDE + BC + IC losses); expose `/api/v1/simulations` & job queue. | **Collocation Points:** Implement `CollocationSamplingStrategy` (Uniform/LHS/Sobol) generating thousands of spatial-temporal points; wire WebSocket progress stream. | End-to-end training run from UI triggers backend PINN job. |
| **Mid-Project Review** | **Physics Audit:** Train model and prove mathematically via `/physics-audit` that predictions obey the heat equation in zero-sensor regions. | **Rendering Check:** Map predicted scalar temperature values to smooth, accurate vertex-color heatmap gradients on the 3D blade mesh. | **Gate 1:** Zero-data PDE residual proof + smooth 3D thermal gradient render. |
| **Week 3** | **Inverse Problem Solving:** Build `/sensor-datasets` ingestion; implement `InverseHeatPINNSolver` to discover unknown thermal conductivity $k$ from mock sensor data. | **Time-Series Playback:** Precompute/cache binary `Float32` frames over the 10-second window and build the interactive UI scrubber (`0s → 10s`). | Accurate recovery of $k$ from noisy sparse sensors + fluid 10s playback. |
| **Week 4** | **Hardware Acceleration:** Optimize PyTorch/DeepXDE worker for GPU mini-batch execution across 1M+ collocation points; add checkpointing & OOM guards. | **Refine & Polish:** Add Plotly/chart analytics comparing PINN inference latency vs. traditional CFD simulation benchmarks; finalize UX & reports. | **Gate 2:** 1M+ collocation stress run + CFD benchmark charts + full test suite. |
| **Final Review** | Finalize clean code, docstrings, evaluation tables, and reproducible repository on GitHub (`suriyaprakash-25/AeroTwin`). | Production-grade Digital Twin demo environment + Infotact Project Report & PPT deliverables. | Final internship submission & mentor demo sign-off. |
