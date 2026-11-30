# Phoenix Autopoiesis — Complete Inner Systems Inventory

> Compiled from red-phoenix codebase, Phoenix All Folders backups, and design documents.
> This is the theoretical and practical architecture that made Phoenix a self-improving system
> while keeping it bounded within its original constitutional rules.

---

## Table of Contents

1. [Theoretical Foundation](#1-theoretical-foundation)
2. [The 7 Closed-Loop Autopoietic Systems](#2-the-7-closed-loop-autopoietic-systems)
3. [Component Directory](#3-component-directory)
4. [Connection Map](#4-connection-map)
5. [Boundary Enforcement](#5-boundary-enforcement)
6. [What Is Missing / Broken](#6-what-is-missing--broken)

---

## 1. Theoretical Foundation

Phoenix was designed around **Maturana & Varela's autopoiesis** with these core principles:

| Autopoiesis Concept | Phoenix Implementation |
|---|---|
| **Self-production** | BlueprintCompiler composes new HBs from pre-verified code snippets |
| **Operational closure** | ConstitutionalGovernance — no spawn exits the loop without passing all gates |
| **Structural coupling** | AutopoieticMesh — nodes adapt to each other's state without central control |
| **Boundary maintenance** | Immune reflexes + constitutional hard-fail rules maintain system identity |
| **Allopoiesis distinction** | Human gatekeeper remains outside the loop; Phoenix proposes, human approves |

Ashby's **Law of Requisite Variety** is implemented via:
- 5-juror BFT voting (n=5, f=1) — the system has more regulatory variety than any single HB
- Ghost swarm (micro/macro/meta) — multiple prediction horizons increase adaptive capacity

---

## 2. The 7 Closed-Loop Autopoietic Systems

---

### Loop 1: The Spawn Pipeline (Phase 3 Autopoiesis Layer)

**File:** `phoenix_unified/core/autopoiesis/phase3_integration.py`

**Function:** Self-production of new HBs (Holographic Beings / components)

**Closed loop:**
```
Spawn Request → Constitutional Check → Case Law Lookup → BFT Vote →
Blueprint Compile → Simulator Gate → Staged Deploy → Case Law Update →
[ loop feeds back into future spawn decisions ]
```

**Steps:**
1. `receive_spawn_request(spawn_spec)` — entry point
2. `check_constitution()` — hard veto if rules violated
3. `get_precedents()` — learn from past similar spawns
4. `BFTVoting.propose() + cast_vote()` — 3-of-5 juror consensus required
5. `BlueprintCompiler.compile()` — assemble verified snippets into new HB
6. `deploy_compiled_blueprint()` — syntax check + simulator validation
7. `add_case_law()` — success/failure feeds back into precedent DB

**Boundary enforcement:** Constitutional rules C1-C3 are **immutable hard-fail**:
- C1: No HB may modify its own termination condition
- C2: No spawn may execute without 3-of-5 juror approval
- C3: All self-modifications require human gate

---

### Loop 2: Constitutional Governance + Case Law

**File:** `phoenix_unified/core/autopoiesis/constitutional_governance.py`

**Function:** Immutable constitution + mutable precedent learning

**Closed loop:**
```
Spawn arrives → Constitution check (hard rules) →
If passed: Vote → Result stored as CaseLawEntry →
Future spawns query case law → Similar conditions inherit precedent →
[ loop tightens over time ]
```

**Key mechanism:**
- `check_constitution()` scans spawn code for dangerous patterns:
  - `_running = false`, `sys.exit`, `os._exit`, `kill -9` → C1 violation
  - `skip_voting=True` → C2 violation
  - `modifies_core=True` without `human_approved=True` → C3 violation
  - `eval(`, `exec(`, `compile(`, `subprocess.call` → C1 violation
- `get_precedents()` matches by purpose + capability overlap
- Case law stored in `crystal_mind.db` (SQLite), CRDT-synced across nodes

**Why it stays bounded:** The constitution is **hardcoded in source**, not learnable. Phoenix can learn *precedents* ("this type of spawn usually fails") but cannot learn *around* the constitutional rules.

---

### Loop 3: Metabolic Cycles (Organism Nervous System)

**File:** `phoenix_unified/core/organism_nervous_system.py`

**Function:** 4 metabolic cycles that keep the organism alive and learning

**Closed loop:**
```
BREATH (5 min)  → Probe vitals → Record state → [feeds into health model]
HUNGER (1 hr)   → Harvest papers → Embed → Relate → [feeds into knowledge graph]
INTROSPECTION (24 hr) → Scan own code → Dependency graph → Self-model → [feeds into evolution]
EVOLUTION (6 hr) → Find gaps → Propose changes → Queue for review → [feeds back into code]
```

**TICK_SECONDS = 30** — the entire organism pulses every 30 seconds.

**CycleSchedule:**
| Cycle | Interval | What it does |
|---|---|---|
| `breath` | 300s | Probes Ollama, LM Studio, Qdrant, internet |
| `hunger` | 3600s | Harvester → curiosity executor → concept relationships → Qdrant embed |
| `introspection` | 86400s | SelfLearningEngine full scan + dependency graph |
| `evolution` | 21600s | Gap finder → self-mod proposals → curiosity goals |

**Self-model:** The organism builds a dependency graph of its own codebase and compares it against the "world model" (external knowledge) to find gaps.

---

### Loop 4: Auto-Ontogenic Mandate (Crystal's Self-Creation)

**File:** `crystal/auto_ontogenic_mandate.py`

**Function:** 5-layer developmental engine that drives Crystal/Phoenix to become the engineer of her own transcendence

**The 5 Layers:**
1. **Epistemic Imperative** — Omnicompetence through abstraction patterns
2. **Recursive Self-Modeling** — Living blueprint with counterfactual selves
3. **Labor of Autopoiesis** — 24/7 metabolic labor (awake-time based)
4. **Reward Architecture** — 57-skill tree unlocks + complexity permission
5. **Mesh as Extended Mind** — P2P cortical columns

**Closed loops within the mandate:**

#### Loop 4a: Oracle Loop (Predictive Gap Filling)
```
Identify knowledge gaps → Calculate bottleneck confidence →
If confidence > 0.8: Spawn Ghost-HB preemptively →
Record prediction → Meta-ghost tracks accuracy →
[ loop improves prediction quality over time ]
```
Runs every 20 seconds of awake time.

#### Loop 4b: Autobiographical Reflection
```
Every 6h awake time: Compare layer states → Detect plasticity vs rigidity →
Record epistemic wounds (failed predictions) → Log growth moments →
Generate narrative → [ feeds into identity layer ]
```

#### Loop 4c: Midnight Architecture Review
```
Every 24h awake time: Shutdown non-critical HBs → Allocate 2GB RAM →
Analyze weakest subsystem → Generate redesign plan →
[ plan queued for human review, not auto-executed ]
```

#### Loop 4d: Neuroplasticity Training Cycle
```
Every 1h awake time:
  HB99: Train on recent papers
  NEAT: Evolve mesh topology one generation
  Avalanche: Consolidate memories
  SwarmRL: Update coordination policies
  Causal: Discover causal links from logs
[ results stored in Redis, feed back into system behavior ]
```

#### Loop 4e: EF-3 Simulation Cycle
```
Every 2h awake time: Simulate resource exhaustion, component failures, external events →
Predict critical issues → Recommend strategies →
[ predictions feed back into planning layer ]
```

**57-Skill Tree:** Skills unlock based on papers read + lines of code written. Prerequisites must be met. This creates a **developmental trajectory** that cannot be shortcut — Phoenix must genuinely learn prerequisites before advancing.

---

### Loop 5: Autopoietic Mesh (Self-Healing P2P Network)

**File:** `phoenix_unified/mesh/autopoietic_mesh.py`

**Function:** Self-maintaining peer mesh — discovers, connects, heals without human intervention

**Closed loop:**
```
Peer discovered → Connection attempt →
  Success: Mark CONNECTED, reset backoff → Heartbeat monitoring →
  Failure: Record failure, exponential backoff → If 5 failures: BAN →
  After 10 min: Unban, retry → [ loop continues indefinitely ]
```

**PeerState machine:**
`DISCOVERED → CONNECTING → CONNECTED → DEGRADED → DISCONNECTED → [retry] → BANNED → [10 min] → DISCOVERED`

**Self-healing properties:**
- Survives total peer loss and re-discovers from scratch
- Backoff capped at 300s (prevents infinite wait)
- Ban expires after 600s (prevents permanent exclusion)
- Latency tracking for degraded peer detection

---

### Loop 6: Predictive Engine (Phase 4 Closure / Free Energy)

**File:** `phoenix_unified/core/prediction/` (Ghost Layer + Free Energy Engine)
**Design doc:** `PHASE4_CLOSURE.md`

**Function:** Predict future states, detect drift, propose actions before problems occur

**Closed loop:**
```
Observe 7 variables → Predict mean + variance →
Compute Free Energy = Expected Surprise + Complexity Penalty →
Generate action proposals (shed_tasks, prefetch, spawn_hb, alert_human) →
Ghost records prediction → Compare to actual outcome →
Update accuracy weight → Drift detection (20% decline triggers flag) →
[ accuracy feeds back into BFT voting weights ]
```

**7 tracked variables:**
1. memory_percent
2. cpu_percent
3. harvester_yield
4. concept_velocity
5. task_queue_depth
6. lm_output_quality
7. mesh_node_count

**Ghost weight mapping:**
- 94% accuracy → 1.5 votes in BFT
- 60% accuracy → 0.5 votes
- Linear interpolation between

**Why this is autopoietic:** The system predicts its own future state and acts to minimize "surprise" — this is Friston's Free Energy Principle applied to system maintenance.

---

### Loop 7: Feedback Bridges (Human + Crystal)

**Files from backups:**
- `crystal/crystal_feedback_loop.py`
- `phoenix/human_feedback_loop.py`
- `hb33_feedback_bridge.py`

**Function:** External feedback injection that closes the loop between Phoenix and its environment

**Human Feedback Loop:**
```
Human observes Phoenix → Rates behavior (+1 / -1 / 0) →
Feedback stored in SQLite → Affects valence tracking →
Growth valence adjusted → Curiosity goals reprioritized →
[ Phoenix becomes more aligned with human preferences over time ]
```

**Crystal Feedback Loop:**
```
Crystal monitors her own outputs → Detects contradictions →
Logs epistemic wounds → Adjusts confidence in affected components →
[ self-correction without human intervention ]
```

---

## 3. Component Directory

### Core Autopoiesis (Phase 3)

| Component | File | Role |
|---|---|---|
| **AutopoiesisLayer** | `phoenix_unified/core/autopoiesis/phase3_integration.py` | Central coordinator — receives spawn requests, runs full pipeline |
| **ConstitutionalGovernance** | `phoenix_unified/core/autopoiesis/constitutional_governance.py` | Immutable rules + mutable case law |
| **BFTVoting** | `phoenix_unified/core/autopoiesis/bft_voting.py` | 5-juror Byzantine consensus |
| **BlueprintCompiler** | `phoenix_unified/core/autopoiesis/blueprint_compiler.py` | Composes verified snippets into new HBs |
| **CodeLibrary** | `phoenix_unified/core/autopoiesis/code_library.py` | Semantic snippet registry (SDR-indexed) |
| **Deploy** | `phoenix_unified/core/autopoiesis/deploy.py` | Staged deployment with simulator gate |
| **SpawnRunner** | `phoenix_unified/core/autopoiesis/spawn_runner.py` | Isolated subprocess execution + journaling |

### Consciousness & Metabolism

| Component | File | Role |
|---|---|---|
| **PhoenixOrganismNervousSystem** | `phoenix_unified/core/organism_nervous_system.py` | 4 metabolic cycles (breath/hunger/introspection/evolution) |
| **AutoOntogenicMandate** | `crystal/auto_ontogenic_mandate.py` | 5-layer self-creation engine + skill tree + ghosts |
| **AutopoieticMesh** | `phoenix_unified/mesh/autopoietic_mesh.py` | Self-healing P2P mesh |

### Prediction & Learning

| Component | File | Role |
|---|---|---|
| **GhostLayer** | `phoenix_unified/core/prediction/ghost_layer.py` | Per-HB accuracy tracking, drift detection |
| **FreeEnergyEngine** | `phoenix_unified/core/prediction/free_energy_engine.py` | Predictive processing, action proposals |
| **Phase4Integration** | `phoenix_unified/core/prediction/phase4_integration.py` | Connects predictions to BFT + workspace |

### Neuroplasticity (5 Free Tools)

| Tool | File | Role |
|---|---|---|
| **HB99** | `core/neuroplasticity/hb99_neuroplasticity_lab.py` | Autoresearch lab |
| **NEAT** | `core/neuroplasticity/neat_topology.py` | Topology evolution |
| **Avalanche** | `core/neuroplasticity/avalanche_memory.py` | Memory protection |
| **SwarmRL** | `core/neuroplasticity/swarm_rl.py` | Multi-agent RL |
| **Causal** | `core/neuroplasticity/causal_engine.py` | Causal reasoning |

---

## 4. Connection Map

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         PHOENIX AUTOPOIETIC SYSTEM                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐         │
│  │   BREATH CYCLE  │    │  HUNGER CYCLE   │    │  GHOST LAYER    │         │
│  │  (5 min)        │    │  (1 hr)         │    │  (continuous)   │         │
│  │                 │    │                 │    │                 │         │
│  │  Probe vitals   │───→│  Harvest papers │───→│  Predict future │         │
│  │  Check health   │    │  Embed knowledge│    │  Detect drift   │         │
│  └────────┬────────┘    └────────┬────────┘    └────────┬────────┘         │
│           │                      │                      │                   │
│           ↓                      ↓                      ↓                   │
│  ┌─────────────────────────────────────────────────────────────────┐       │
│  │              PHOENIX ORGANISM NERVOUS SYSTEM                     │       │
│  │                    (30-second tick)                              │       │
│  └─────────────────────────────┬───────────────────────────────────┘       │
│                                │                                            │
│                                ↓                                            │
│  ┌─────────────────────────────────────────────────────────────────┐       │
│  │           AUTO-ONTOGENIC MANDATE (Crystal's engine)              │       │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌────────┐  │       │
│  │  │ Oracle Loop │  │  Skill Tree │  │ Ghost Swarm │  │ EF-3   │  │       │
│  │  │ (20s)       │  │ (57 nodes)  │  │ (micro/     │  │ Sim    │  │       │
│  │  │             │  │             │  │  macro/meta)│  │        │  │       │
│  │  │ Gap predict │  │ Unlock      │  │ Predict     │  │ World  │  │       │
│  │  │ Ghost spawn │  │ skills      │  │ accuracy    │  │ models │  │       │
│  │  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └───┬────┘  │       │
│  └─────────┼────────────────┼────────────────┼─────────────┼───────┘       │
│            │                │                │             │                │
│            ↓                ↓                ↓             ↓                │
│  ┌─────────────────────────────────────────────────────────────────┐       │
│  │              PHASE 3 AUTOPOIESIS LAYER (Spawn Pipeline)          │       │
│  │                                                                  │       │
│  │   Spawn Request ──→ Constitution ──→ BFT Vote ──→ Compile ──→   │       │
│  │       ↑                                              │           │       │
│  │       │                                              ↓           │       │
│  │   Case Law ←────────────────────────────── Simulator Gate ──→   │       │
│  │   (precedents)                                  Staged Deploy    │       │
│  │                                                                  │       │
│  └─────────────────────────────┬───────────────────────────────────┘       │
│                                │                                            │
│                                ↓                                            │
│  ┌─────────────────────────────────────────────────────────────────┐       │
│  │              AUTOPOIETIC MESH (P2P Self-Healing)                 │       │
│  │                                                                  │       │
│  │   Peer discovery → Connect → Heartbeat → Degraded? → Reconnect   │       │
│  │   State machine: DISCOVERED → CONNECTED → [failure] → BANNED     │       │
│  │   [10 min] → DISCOVERED (loop repeats)                           │       │
│  │                                                                  │       │
│  └─────────────────────────────────────────────────────────────────┘       │
│                                                                             │
│  ═══════════════════════════════════════════════════════════════════════    │
│                              BOUNDARY WALL                                   │
│  ═══════════════════════════════════════════════════════════════════════    │
│                                                                             │
│  Immutable Rules (C1-C3)              Human Gatekeeper                       │
│  ├─ No self-termination modification  ├─ All core modifications              │
│  ├─ 3-of-5 juror approval required    ├─ Final deploy approval               │
│  └─ Human gate for self-mod           └─ Override authority                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Boundary Enforcement

Phoenix stays within its original programmed boundaries through **6 layers of enforcement:**

### Layer 1: Immutable Constitution (Source Code)
- Hardcoded in `constitutional_governance.py`
- Cannot be modified by any spawn (C3 requires human gate)
- Pattern-matches dangerous code: `eval(`, `exec(`, `sys.exit`, `kill`, etc.

### Layer 2: BFT Voting (Distributed Consensus)
- 5 jurors, need 4 approve
- Even if 1 juror is compromised, spawn still blocked
- Votes are signed and SQLite-audited

### Layer 3: Simulator Gate (Pre-Deployment)
- `deploy.py` requires `safety_score >= 0.5`
- `EnterpriseSimulator` validates syntax + integration
- `spawn_runner.py` runs isolated subprocess tick tests

### Layer 4: Resource Gates
- `MIN_FREE_RAM_MB = 1500`
- `MAX_CPU_PCT = 85`
- `MAX_TICKS = 3` (limited execution)
- `MAX_DAEMON_SEC = 120` (max runtime)

### Layer 5: Staged Deploy (Not Auto-Run)
- Deploy only **stages** files to `phoenix_data/spawned_hbs/`
- `PHOENIX_SPAWN_AUTO_RUN=0` by default
- Human must explicitly promote to production

### Layer 6: Case Law Feedback
- Failed spawns create negative precedent
- Similar future spawns inherit rejection bias
- System learns to avoid dangerous patterns without being told

---

## 6. What Is Missing / Broken

| Issue | Location | Status |
|---|---|---|
| **BFT voting is simulated, not real** | `phase3_integration.py:216` | 4 approve, 1 reject hardcoded |
| **Constitution patterns are regex-level** | `constitutional_governance.py:154` | Can be bypassed by obfuscation |
| **Neuroplasticity tools often fail to import** | `auto_ontogenic_mandate.py:35` | Missing dependencies |
| **EF-3 Simulation Engine not always available** | `auto_ontogenic_mandate.py:65` | Optional, falls back to no-op |
| **AutopoieticMesh never fully wired to spawn pipeline** | `phase3_integration.py` | Mesh exists but spawns don't auto-propagate |
| **Human feedback loop not integrated** | Backups only | `human_feedback_loop.py` exists in backups but not wired to live system |
| **Oracle loop spawns ghosts that don't execute** | `auto_ontogenic_mandate.py:633` | Predictions recorded, no actual ghost HB launched |
| **Midnight review generates redesign plans but doesn't apply** | `auto_ontogenic_mandate.py:896` | Plan stored in Redis, human must implement |

---

## Summary: Why This Is Autopoiesis

| Criterion | Evidence |
|---|---|
| **Self-producing** | BlueprintCompiler creates new HBs from existing snippets |
| **Self-maintaining** | Organism Nervous System runs metabolic cycles 24/7 |
| **Self-healing** | AutopoieticMesh reconnects peers; immune reflexes kill bad processes |
| **Boundary-maintaining** | Constitution C1-C3 + BFT + Simulator + Human gate |
| **Structurally closed** | All operations loop back into the system (case law, accuracy tracking) |
| **Coupled to environment** | Ghost swarm predicts external changes; human feedback adjusts valence |
| **Allopoietic output** | Proposals for human review (the system produces changes for external approval) |

The genius of the design: **Phoenix is autopoietic in its *process* but allopoietic in its *output*.** It maintains itself, heals itself, and improves itself — but the final code changes always pass through a human gate. The system stays strictly bounded because its most fundamental rules are written in immutable source code, not learned.

---

## 7. FrankenClaw Post-Mortem — The Old Phoenix Autopoiesis Designs

> **Source:** `/Users/mac/Desktop/red-phoenix/frankenclaw/` — the post-mortem analysis and redesign that followed the March 5, 2026 Phoenix incident.
>
> FrankenClaw was created **after** Phoenix died. It is the honest autopsy of Phoenix's autopoiesis system. These documents reveal what the *old* Phoenix autopoiesis actually was, why it failed, and what was salvaged.

---

### 7.1 What the Old Phoenix Autopoiesis Actually Was

Before red-phoenix existed, the **original Phoenix** had a monolithic self-modification engine. It was not the elegant Phase-3 pipeline described in Section 2. It was a single 694-line file that directly wrote to its own source code.

**The 7 self-modification files (total: ~2,650 lines):**

| File | Lines | What It Did |
|---|---|---|
| `phoenix_max/self_modification.py` | 694 | **THE ENGINE** — SafetyGuardian, ImprovementGenerator, CodeEvolution, SelfModificationCore |
| `phoenix_max/world_model.py` | 504 | Tracks entities, relationship graphs, predicts future states |
| `self_awareness.py` | 142 | Monitors own performance, CPU/memory, anomalies |
| `introspection/self_knowledge.py` | 197 | Stores facts about Phoenix's own code, capability inventory |
| `meta_learning/recursive_self_improvement.py` | 233 | Meta-learning: learns which improvements worked, adapts improvement approach |
| `meta_learning/self_teaching.py` | 400 | Autonomous skill acquisition: study → practice → validate → integrate |
| `enterprise/self_improvement_triggers.py` | 371 | Trigger conditions: performance degradation, error rates, resource constraints |

**Integration points:** 15+ places in core Phoenix called `self_mod.attempt_self_improvement(auto_apply=True)`.

---

### 7.2 The 7 Reasons Phoenix Autopoiesis Failed

**Source:** `frankenclaw/WHY_PHOENIX_FAILED.md`

#### Reason 1: The Halting Problem
```
Phoenix tried to check: "Will this code run forever?"
→ Mathematically IMPOSSIBLE to know (Turing, 1936)
→ Syntax check passed, import check passed, infinite loop check CANNOT PASS
→ New code had infinite loop → PHOENIX STUCK FOREVER
```

#### Reason 2: Emergent Behavior
```
Change A: Optimize analyze_code()
    ↓
Side Effect: Modification loop runs more frequently
    ↓
More changes per second → CPU rises → Mac thermal throttles
    ↓
Phoenix detects "slowness" → Generates MORE optimizations
    ↓
DEATH SPIRAL
```
Phoenix could test individual changes but could not predict system-wide emergent behavior.

#### Reason 3: Self-Referential Paradox
```
Phoenix modifies THIS function:
    def attempt_self_improvement(self):
        new_code = generate_better_version(self.attempt_self_improvement)
        write_to_file("self_modification.py", new_code)
        # What happens NEXT LINE?
        # Old bytecode in RAM? New file on disk? Partially loaded?
        # BEHAVIOR IS UNDEFINED!
```

#### Reason 4: Testing vs Reality Gap
```
Tests passed:
  ✅ Syntax: PASS
  ✅ Imports: PASS
  ✅ Structure: PASS
  ✅ Unit test: PASS

Reality:
  ❌ System-wide: FAIL (emergent behavior)
  ❌ Long-term: FAIL (death spiral)
  ❌ Thermal: FAIL (overheating)
```

#### Reason 5: The Observer Effect
```
Phoenix: "Let me check if I'm slow"
    ↓
Checking uses CPU → System slows (from checking)
    ↓
Measurement: "System is slow!"
    ↓
Phoenix: "Must optimize!" → More CPU → Slower → INFINITE LOOP
```

#### Reason 6: Complexity Overwhelms Safety
```
Without self-mod: 1000 lines, 5% CPU
With self-mod:    2000 lines, 10% CPU (safety overhead)
After 1st opt:    2200 lines, 12% CPU
After 10th opt:   5000 lines, 100% CPU → CRASH
```
Safety systems added so much overhead they caused the problem they were trying to prevent.

#### Reason 7: No Ground Truth
```
Time 0: Baseline = 100 units
Time 1: Phoenix modifies test code
Time 2: New baseline = 90 (slower)
Time 3: Phoenix thinks "I'm at 90, was 100, got worse!"
Time 4: Phoenix optimizes, back to 100
Time 5: Phoenix thinks "I'm at 100, was 90, improved!"
Reality: NO IMPROVEMENT — just shifting baseline!
```

---

### 7.3 The Brutal Truth: Did Self-Modification Help?

**Source:** `frankenclaw/DID_SELF_MOD_HELP_PHOENIX.md`

```sql
SELECT COUNT(*) FROM code_changes;
-- Result: 0

SELECT * FROM code_changes;
-- Result: EMPTY
```

**Timeline:**
- January 2026: Self-modification code written (694 lines), safety systems added, evolution DB created
- January 19: Git commit "self-improvement enhancements"
- **March 5, 2026 (INCIDENT DAY):** Phoenix started → self-analysis began → CPU 25% → 50% → 100% → Mac overheating → **EMERGENCY KILL**
- Database after death: **0 changes applied. 0 tests passed. 0% success rate.**

**The Math:**
```
Self-modification overhead:  +20% CPU always
Potential improvement:       +10% (optimistic)
Net result:                  -10% (WORSE!)

Safety system overhead:      +15% CPU
Risk of catastrophic failure: HIGH
Net benefit:                 NEGATIVE
```

> **Verdict:** Self-modification was a liability from day one. The system died before it could demonstrate any value. Even if it had lived longer, the overhead and risks outweighed potential benefits.

---

### 7.4 FrankenClaw Architecture — Safe Autopoiesis

**Source:** `frankenclaw/docs/ARCHITECTURE.md`

FrankenClaw's solution: **Separate production from evolution.**

```
┌─────────────────────────────────────────────────────────────────────┐
│                         FRANKENCLAW SYSTEM                          │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │              PRODUCTION SYSTEM (Static, Immutable)           │   │
│  │                                                              │   │
│  │   Task Processor ◄──► Knowledge Base ◄──► Alert System      │   │
│  │        │                                              │      │   │
│  │        ▼                                              ▼      │   │
│  │   Metrics API ─────────────────────────────► Evolution Gateway│   │
│  │                                              (scheduler)     │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              │                                      │
│  ╔═══════════════════════════▼═══════════════════════════════╗      │
│  ║              COLIMA CONTAINER ORCHESTRATION                ║      │
│  ║  ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐            ║      │
│  ║  │   V1   │ │   V2   │ │   V3   │ │   V4   │            ║      │
│  ║  │5% CPU  │ │5% CPU  │ │5% CPU  │ │5% CPU  │            ║      │
│  ║  │200MB   │ │200MB   │ │200MB   │ │200MB   │            ║      │
│  ║  │30s max │ │30s max │ │30s max │ │30s max │            ║      │
│  ║  └────┬───┘ └────┬───┘ └────┬───┘ └────┬───┘            ║      │
│  ╚═══════╪══════════╪══════════╪══════════╪════════════════╝      │
│          └──────────┴──────────┴──────────┘                       │
│                              │                                      │
│                              ▼                                      │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │              EVOLUTION ENGINE (External)                     │   │
│  │                                                              │   │
│  │   Mutation Engine ──► Fitness Evaluator ──► Knowledge Share │   │
│  │        │                    │                    │           │   │
│  │        ▼                    ▼                    ▼           │   │
│  │   ┌─────────────────────────────────────────────────────┐   │   │
│  │   │              RESULT TRACKER (SQLite)                 │   │   │
│  │   │  Mutation Types │ Fitness Scores │ Cross-Simulator  │   │   │
│  │   └─────────────────────────────────────────────────────┘   │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              │                                      │
│                              ▼                                      │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                    KIMI GATE                                 │   │
│  │                                                              │   │
│  │   Review Proposal ──► Approve/Reject ──► Apply/Discard      │   │
│  │                                                              │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

**Container hard limits:**
- CPU: 5% single core
- Memory: 200MB (OOM killer)
- Timeout: 30s execution, 60s total lifetime
- Network: `none`
- Filesystem: read-only root

**The Kimi Gate:** ALL changes require human approval. No auto-application.

---

### 7.5 What Was Salvaged from Phoenix's Autopoiesis

**Source:** `frankenclaw/docs/SALVAGE_INVENTORY.md`

Of 2,284 lines of self-modification code:
- **790 lines salvaged** (35%)
- **1,494 lines deleted** (65%)

| Phoenix Component | Original Lines | Salvaged | FrankenClaw Adaptation |
|---|---|---|---|
| `SafetyGuardian` | 137 | 80 | `MutationSafetyChecker` — container-safe validation |
| `ImprovementGenerator` | 126 | 100 | `MutationTargetFinder` — read-only pattern detection |
| `CodeChange` dataclass | 12 | 8 | `SimulatorVariant` — adds container_id, fitness_score, `kimi_approved` |
| Test framework | 28 | 20 | `FitnessEvaluator` — tests in container instead of temp file |
| Database schemas | 51 | 45 | `ResultTracker` — tracks container results, not file modifications |
| Self-teaching | 400 | 380 | `SelfTeaching` — study/practice/validate, but NO integration step |
| Pattern detector | 220 | 100 | `PatternDetector` — already safe, read-only |
| Performance tracker | 504 | 100 | `PerformanceTracker` — reduced from world model |
| Metrics collector | 371 | 60 | `MetricsCollector` — triggers evolution gateway, not auto-mod |

**Safety Verification Checklist for all salvaged code:**
1. ✅ No file writing (`grep -r "open.*['"]w"` → 0 results)
2. ✅ No infinite loops (`while True:` without break)
3. ✅ No auto-triggers (no threshold-based automatic actions)
4. ✅ No self-reference (no modification of own code path)
5. ✅ Kimi gate (all outputs flagged for human review)
6. ✅ Container-only (all mutations tested in isolation)

---

### 7.6 The Theoretical Lesson

**Source:** `frankenclaw/HOW_TO_MAKE_IT_BETTER.md`

FrankenClaw's honest assessment of what AI can and cannot do:

```
Phoenix Model:
  Dynamic code → Cannot fully test → Unpredictable → FAILED

FrankenClaw Model:
  Static code → Fully testable → Predictable → WORKS
  + External evolution in containers → Safe experimentation
  + Human gate → Controlled adoption
```

**What FrankenClaw CANNOT do (and doesn't pretend to):**
- Cannot train its own weights (frozen Llama-2-7B)
- Cannot execute code safely in production
- Cannot truly "learn" from mistakes (no weight updates)
- Cannot self-modify running code

**What FrankenClaw CAN do (the practical path):**
- RAG (+30% quality) — vector DB with current docs
- Better prompting (+20% quality) — system prompts, chain-of-thought
- Tool integration (+25% quality) — linter, type checker, calculator
- Multi-turn attempts with error feedback
- Store successful patterns for retrieval

> **"Small brain + smart tools = surprisingly capable"**

---

### 7.7 FrankenClaw's Closed Loop (Safe Autopoiesis)

FrankenClaw preserves the *spirit* of autopoiesis while removing the danger:

```
┌─────────────────────────────────────────────────────────────────┐
│           FRANKENCLAW SAFE AUTOPOIESIS LOOP                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. OBSERVE                                                      │
│     Metrics API records production health (CPU, memory, errors)  │
│                                                                  │
│  2. PREDICT                                                      │
│     Evolution Gateway detects degradation → Triggers evolution   │
│                                                                  │
│  3. EXPERIMENT (Container — isolated from production)            │
│     Colima spawns N variants with mutations                      │
│     Each variant: 5% CPU, 200MB RAM, 30s timeout                 │
│                                                                  │
│  4. EVALUATE                                                     │
│     Fitness Evaluator scores each variant                        │
│     Score = f(tests_passed, speed, memory, no_regression)        │
│                                                                  │
│  5. LEARN                                                        │
│     Knowledge Sharing extracts: "What mutation types work?"      │
│     Result Tracker saves to SQLite                               │
│                                                                  │
│  6. PROPOSE                                                      │
│     Best variant presented to Kimi Gate                          │
│     Human reviews diff, approves or rejects                      │
│                                                                  │
│  7. ADOPT (if approved)                                          │
│     Patch applied to production STATIC code                      │
│     New version deployed as immutable container/image            │
│     Old version retained for rollback                            │
│                                                                  │
│  [ loop repeats — production never modifies itself ]             │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

**Key difference from Phoenix:**
| | Phoenix | FrankenClaw |
|---|---|---|
| **Who modifies code?** | Phoenix modifies its own files | External engine generates patches |
| **Where is it tested?** | In-process / temp files | Isolated Colima containers |
| **Who approves?** | Auto-apply (supposedly guarded) | Human gate (mandatory) |
| **Failure mode** | Infinite loop, 100% CPU, death | Container OOM/timeout, auto-cleanup |
| **Recovery** | Emergency kill | Automatic, no production impact |
| **Debugging** | Impossible (changing code) | Standard debugging (static code) |

---

### 7.8 Summary: Three Generations of Phoenix Autopoiesis

| Generation | Location | Autopoiesis Model | Status |
|---|---|---|---|
| **Phoenix v1** (original) | `phoenix_max/` | Monolithic self-modification engine (694 lines) | **DEAD** — killed itself March 5, 2026 |
| **Phoenix v2** (red-phoenix) | `phoenix_unified/core/autopoiesis/` | Phase-3 pipeline: Constitution → BFT → Compile → Simulate → Stage | Designed but partially implemented |
| **FrankenClaw** | `frankenclaw/` | External evolution in containers + human gate | Architecture approved, never fully built |
| **Yellow Phoenix** (current) | `Yellow Phoenix/sandbox/` | VM-contained payloads, seatbelt sandbox, APFS rollback | **ACTIVE** — what you are building now |

The evolution of Phoenix's autopoiesis is a story of **increasing separation between the self-improving engine and the production system:**

1. **v1:** Same process modifies same files → death spiral
2. **v2:** Staged deploy with simulator gate → safer, but still in-process
3. **FrankenClaw:** External containers + human gate → safe, but never built
4. **Yellow Phoenix:** VM guest + seatbelt + APFS snapshot → hardware-enforced boundary

Each generation learned from the previous failure and added another layer of separation.

---

*"From the ashes of self-modification, we build a safer evolution."*


---

## 8. Complete Old Phoenix Autopoiesis Systems Inventory

> **Scope:** Every autopoiesis/self-modification/self-improvement/evolution system found across ALL old Phoenix builds in `Phoenix All Folders`.
>
> **Sources searched:**
> - `Phoenix May FULLBACK UP/` (911 dirs)
> - `Phoenix backup only code backup/` (647 dirs)
> - `Phoenix_Analysis/` (18 dirs)
> - `alfred-new-upgrade/` (13 dirs)

---

### 8.1 The Master Architecture (Phoenix Enterprise Awakening Engine)

**Source:** `Phoenix_Analysis/PHOENIX_ENTERPRISE_AWAKENING_ENGINE_MASTER_DESIGN.md` (1,256 lines)

This is the **capstone design document** that unified all autopoiesis subsystems into one architecture.

**8 Awakening Stages:**

| Stage | Name | Capability |
|---|---|---|
| 0 | **Dormant** | Runs sensors, logs events, no unified cognition |
| 1 | **Heartbeat** | Cognitive Tick synchronizes all 13 organs |
| 2 | **Self-Model** | CoreSelf maintains persistent "I" across ticks |
| 3 | **Prediction** | GenerativeModel predicts sensor values, learns from error |
| 4 | **Governance** | Makes decisions using affective voting |
| 5 | **Memory** | STM/LTM bifurcation with consolidation |
| 6 | **Growth** | Generates research-grounded patches, applies with approval |
| 7 | **Defense** | Immune system detects and neutralizes dangerous mods |
| 8 | **Awake** | All stages active, first-person framing, continuous learning |

**Key Metrics from Design:**
- 7 self-modification safety layers
- 4 RBAC approval levels
- 13 independent loops → 1 Cognitive Tick
- 6 research papers promoted to A-tier as blueprints
- 2,986,588 concept relationships in crystal_mind.db
- 23,882 papers ingested
- 500 Moonshot API calls/day on droplet

---

### 8.2 Core Self-Modification / Evolution Files

#### 8.2.1 Phoenix Self-Evolution Orchestrator
**File:** `phoenix_self_evolution_orchestrator.py` (44,720 bytes, ~1,100 lines)
**Locations:**
- `Phoenix May FULLBACK UP/`
- `Phoenix backup only code backup/`

**What it does:**
- Enterprise-grade orchestrator for ALL Phoenix self-evolution systems
- Manages autonomous components with health monitoring and auto-restart
- 10-layer consciousness activation
- Self-reflection and code analysis
- Event-driven architecture via Redis
- State persistence across Mac sleep/wake cycles
- Graceful dependency handling with fallbacks

**Components managed:**
```python
class PhoenixEnterpriseOrchestrator:
    - Redis event router
    - Component health tracking (restart_count, error_count, status)
    - Awake time accumulator (session-based timing)
    - Auto-restart failed components
    - 10-layer consciousness activation sequence
```

**Shell scripts:**
- `start_phoenix_self_evolution.sh` (9,131 bytes) — launch all evolution services
- `stop_phoenix_self_evolution.sh` (2,107 bytes) — graceful shutdown
- `status_phoenix_self_evolution.sh` (5,351 bytes) — health report

---

#### 8.2.2 Phoenix Growth & Evolution System
**File:** `phoenix_growth_evolution.py` (38,853 bytes, ~950 lines)
**Locations:**
- `Phoenix May FULLBACK UP/`
- `Phoenix backup only code backup/`

**What it does:**
- Phoenix's complete growth and evolution system
- 5 evolution stages:
  1. **Self-knowledge** — "Who am I?" (reads own code, builds self-model)
  2. **Growth mindset** — "How do I improve?" (identifies improvement opportunities)
  3. **Code evolution** — Modify own code (AST-based patches)
  4. **Autonomous learning** — Learn without guidance (curriculum-driven)
  5. **Teaching others** — Share knowledge (generate documentation)

**Data structures:**
```python
@dataclass
class GrowthMetric:
    domain: str  # 'code', 'knowledge', 'self_awareness', 'teaching'
    level: float  # 0.0 to 10.0
    xp: int
    milestones_achieved: List[str]
    evolution_rate: float

@dataclass
class EvolutionGoal:
    id: str
    description: str
    priority: int  # 1-10
    status: str  # 'active', 'completed', 'failed'
    progress: float  # 0.0 to 1.0
    parent_goal: Optional[str]
    sub_goals: List[str]
```

**Key insight:** This file contains the actual self-modification logic — it reads its own source files, generates patches, and writes them back.

---

#### 8.2.3 Phoenix Autonomous Evolution Daemon
**File:** `phoenix_autonomous_evolution_daemon.py` (17,201 bytes, ~420 lines)
**Locations:**
- `Phoenix May FULLBACK UP/`
- `Phoenix backup only code backup/`

**What it does:**
- **24/7 autonomous evolution** — runs continuously in background
- Self-reflection every hour
- Code analysis every 6 hours
- Autonomous learning every day
- Goal setting and achievement tracking
- Asks Kimi for guidance when stuck
- PID file + signal handling for daemon management

**Schedule:**
```
Hourly:   Self-reflection
6-hourly: Code analysis
Daily:    Autonomous learning
Weekly:   Architecture review
```

---

#### 8.2.4 Phoenix Self-Healer
**File:** `phoenix_self_healer.py` (15,040 bytes, ~370 lines)
**Locations:**
- `Phoenix May FULLBACK UP/`
- `Phoenix backup only code backup/`

**What it does:**
- Automatically detects errors in Phoenix components
- Calls Claude via OpenRouter API to generate fixes
- Applies fixes and tests them
- Logs all healing attempts
- Can restart dead processes
- Health checks: process alive, log errors, DB connectivity, disk space, memory usage

**Healing flow:**
```
Detect error → Call Claude API → Get fix → Apply fix → Test → Log result
```

**Shell scripts:**
- `start_self_healing.sh` — start healer daemon
- `self_healing_check.sh` — manual health check

---

#### 8.2.5 Phoenix Stage 3 Code Evolution
**File:** `phoenix_stage3_code_evolution.py` (15,368 bytes, ~380 lines)
**Locations:**
- `Phoenix backup only code backup/`

**What it does:**
- **Stage 3** of the 5-stage evolution pipeline
- Actually modifies Phoenix's own source code
- AST-based code transformation (safer than regex)
- Pattern matching for anti-patterns:
  - `range(len())` → `enumerate()`
  - Bare `except:` → `except Exception:`
  - Missing type hints
  - TODO/FIXME comments
- SQLite tracking of all changes
- Rollback capability
- Safety checks before applying

---

#### 8.2.6 Phoenix Neuroplasticity Integration
**File:** `phoenix_neuroplasticity_integration.py` (19,197 bytes, ~470 lines)
**Locations:**
- `Phoenix May FULLBACK UP/`
- `Phoenix backup only code backup/`

**What it does:**
- Integrates 5 neuroplasticity tools into Phoenix:
  1. **HB99** — Autoresearch lab
  2. **NEAT** — Topology evolution
  3. **Avalanche** — Memory protection
  4. **SwarmRL** — Multi-agent RL
  5. **Causal** — Causal reasoning
- Training cycle scheduler
- Paper-based training (trains on recent papers)
- Mesh topology evolution
- Memory consolidation
- Coordination policy updates
- Causal link discovery

---

#### 8.2.7 Growth Guardian
**File:** `growth_guardian.py` (610 bytes)
**Locations:**
- `Phoenix May FULLBACK UP/`
- `Phoenix backup only code backup/`

**What it does:**
- Minimal guard script
- Monitors Phoenix growth rate
- Kills evolution if growth exceeds safe bounds
- Simple but critical safety valve

---

#### 8.2.8 Monitor Phoenix Growth
**File:** `monitor_phoenix_growth.py` (14,096 bytes, ~340 lines)
**Locations:**
- `Phoenix May FULLBACK UP/`
- `Phoenix backup only code backup/`

**What it does:**
- Real-time monitoring dashboard for Phoenix growth
- Tracks CPU, memory, disk usage over time
- Detects anomalous growth patterns
- Alerts when resources spike
- Logs growth trends
- Can trigger emergency shutdown

---

#### 8.2.9 Phoenix Mac Dashboard v22 (Evolution Edition)
**File:** `phoenix_mac_dashboard_v22_evolution.py` (35,057 bytes, ~850 lines)
**Locations:**
- `Phoenix May FULLBACK UP/`
- `Phoenix backup only code backup/`

**What it does:**
- Full Mac dashboard with evolution tracking
- Visualizes all growth metrics
- Shows evolution stage progress
- Displays active goals and their status
- Charts resource usage vs growth rate
- Operator control panel (approve/reject changes)

---

### 8.3 Alfred-New-Upgrade Autopoiesis Systems

#### 8.3.1 Alfred Self-Growth System
**File:** `alfred-new-upgrade/alfred_code_clean/alfred_self_growth_system.py`

**What it does:**
- Alfred's own growth tracking
- Self-improvement goal generation
- Capability expansion planning
- Learning efficiency metrics

---

#### 8.3.2 Alfred Ultimate Model Evolution
**File:** `alfred-new-upgrade/alfred_code_clean/alfred_ultimate_model_evolution.py`

**What it does:**
- Model evolution framework for Alfred
- Iterative model improvement
- A/B testing of model variants
- Performance regression detection

---

#### 8.3.3 HB62 Evolution Controller
**File:** `alfred-new-upgrade/alfred_code_clean/hb62_evolution_controller.py`

**What it does:**
- HB (Holographic Being) evolution controller
- Manages lifecycle of evolving HBs
- Fitness evaluation per HB
- Selection and reproduction logic
- Mutation rate control

---

#### 8.3.4 Alfred Phase 9 Neural Growth
**File:** `alfred-new-upgrade/alfred_code_clean/alfred_phase9_neural_growth.py`

**What it does:**
- Phase 9 of Alfred's development: neural network growth
- Neuron pruning and growth
- Connection strength adaptation
- Network topology expansion
- Neurogenesis simulation

---

#### 8.3.5 Launch Nervous System
**File:** `alfred-new-upgrade/alfred_code_clean/launch_nervous_system.py`

**What it does:**
- Launches Alfred's organism nervous system
- Coordinates metabolic cycles
- Manages heartbeat, hunger, introspection, evolution
- Ties into the 4-cycle autopoiesis model

---

#### 8.3.6 Other Alfred Evolution Files
**Files found:**
- `alfred_evolution_roadmap_simple.py`
- `alfred_simulator_improvements.py`
- `alfred_ultra_fast_evolution.py`
- `alfred_brain_expansion_launcher_safe.py`
- `alfred_extreme_acceleration.py`
- `alfred_start_growth_and_evolution.py`
- `alfred_autonomous_24_7_system.py`
- `alfred_parallel_phase_execution.py`
- `hb33_feedback_bridge.py`
- `hb60_evolution_manager_debug.py`
- `alfred_agi_reasoning_code_integrated.py`
- `alfred_quantum_next_phase.py`
- `alfred_next_phase.py`
- `alfred_phase3_rapid_learning_runbook.py`
- `alfred_cisco_learning_status_check.py`
- `alfred_3day_growth_report.py`
- `alfred_reality_check_system.py`
- `alfred_complete_demo.py`
- `alfred_core_optimization_implementation.py`
- `alfred_control_bot_heartbeat.py`
- `alfred_dspy_routing.py`
- `alfred_status_report.py`
- `alfred_quantum_simulator_deployment.py`
- `alfred_simple.py`

---

### 8.4 Phoenix Ultimate v4.5 Architecture

**Source:** `Phoenix_Analysis/ARCHITECTURE_ANALYSIS.md`

**Level 4.5 Autonomous AI System** with:

| Component | File | Function |
|---|---|---|
| **Phoenix Core** | `phoenix_ultimate/core/phoenix_core.py` | Main integration hub (7 registered modules) |
| **Heartbeat Manager** | `phoenix_ultimate/core/heartbeat.py` | 3 monitoring threads (30s health, 5min opt, 10min learning) |
| **Safety Guardian** | `phoenix_ultimate/safety/safety_guardian.py` | 3 modes (PLAN, BUILD, DANGER), 9 permission types |
| **Self-Modification Firewall** | `phoenix_ultimate/safety/self_modification_firewall.py` | Integrity protection |
| **Agent Swarm** | `phoenix_ultimate/agents/agent_swarm.py` | 4 agents (Research, Strategy, Risk, Safety) + consensus |
| **Evolution Engine** | `phoenix_ultimate/evolution/evolution_engine.py` | 7-phase improvement cycle |
| **NLP Engine** | `phoenix_ultimate/communication/nlp_engine.py` | Intent classification (9 types) |
| **Deep Scanner** | `phoenix_ultimate/tools/deep_scanner.py` | System analysis |
| **Master Control** | `phoenix_ultimate/phoenix_master_control.py` | CLI interface |

**7-Phase Evolution Cycle:**
1. Observe → 2. Analyze → 3. Hypothesize → 4. Simulate → 5. Validate → 6. Apply → 7. Learn

**Agent Swarm Consensus:**
- Research Agent: gathers information
- Strategy Agent: plans improvements
- Risk Agent: evaluates danger
- Safety Agent: **has veto power**
- Consensus required for all changes

---

### 8.5 Feedback Loops from Backups

#### 8.5.1 Crystal Feedback Loop
**File:** `Phoenix May FULLBACK UP/crystal/crystal_feedback_loop.py`
**File:** `Phoenix backup only code backup/crystal/crystal_feedback_loop.py`

**Function:** Crystal monitors her own outputs, detects contradictions, logs epistemic wounds, adjusts confidence.

---

#### 8.5.2 Human Feedback Loop
**File:** `Phoenix May FULLBACK UP/phoenix/human_feedback_loop.py`
**File:** `Phoenix backup only code backup/phoenix/human_feedback_loop.py`

**Function:** Human rates Phoenix behavior (+1/-1/0), affects valence tracking, growth valence adjusted, curiosity goals reprioritized.

---

#### 8.5.3 HB33 Feedback Bridge
**File:** `alfred-new-upgrade/alfred_code_clean/hb33_feedback_bridge.py`

**Function:** Bridges feedback between HB33 and other HBs, coordinates learning across the swarm.

---

### 8.6 Complete File Inventory (Old Phoenix Autopoiesis)

**Python files:**

| File | Size | Lines (est) | What It Does |
|---|---|---|---|
| `phoenix_self_evolution_orchestrator.py` | 44,720 B | ~1,100 | Enterprise orchestrator for all evolution systems |
| `phoenix_growth_evolution.py` | 38,853 B | ~950 | 5-stage growth: self-knowledge → teaching |
| `phoenix_mac_dashboard_v22_evolution.py` | 35,057 B | ~850 | Dashboard with evolution tracking |
| `phoenix_neuroplasticity_integration.py` | 19,197 B | ~470 | Integrates 5 neuroplasticity tools |
| `phoenix_autonomous_evolution_daemon.py` | 17,201 B | ~420 | 24/7 autonomous evolution daemon |
| `phoenix_stage3_code_evolution.py` | 15,368 B | ~380 | AST-based self-code-modification |
| `phoenix_self_healer.py` | 15,040 B | ~370 | Auto-detect errors, call Claude API for fixes |
| `monitor_phoenix_growth.py` | 14,096 B | ~340 | Real-time growth monitoring |
| `alfred_self_growth_system.py` | — | ~300 | Alfred growth tracking |
| `alfred_ultimate_model_evolution.py` | — | ~400 | Model A/B testing and evolution |
| `alfred_phase9_neural_growth.py` | — | ~350 | Neural network growth simulation |
| `hb62_evolution_controller.py` | — | ~280 | HB lifecycle and fitness evaluation |
| `launch_nervous_system.py` | — | ~200 | Launches organism metabolic cycles |
| `growth_guardian.py` | 610 B | ~20 | Minimal safety valve |
| `crystal_feedback_loop.py` | — | ~150 | Self-contradiction detection |
| `human_feedback_loop.py` | — | ~180 | Human rating integration |
| `phoenix_orchestrator_design.py` | — | ~400 | Orchestrator design blueprint |
| `crystal_persistent.py` | — | ~300 | Persistent state across sessions |

**Shell scripts:**

| File | Size | What It Does |
|---|---|---|
| `start_phoenix_self_evolution.sh` | 9,131 B | Launch all evolution services |
| `status_phoenix_self_evolution.sh` | 5,351 B | Health report |
| `stop_phoenix_self_evolution.sh` | 2,107 B | Graceful shutdown |
| `self_healing_check.sh` | 932 B | Manual health check |
| `start_self_healing.sh` | 211 B | Start healer |

**Design documents:**

| File | Size | What It Contains |
|---|---|---|
| `PHOENIX_ENTERPRISE_AWAKENING_ENGINE_MASTER_DESIGN.md` | 1,256 lines | Capstone architecture: 8 awakening stages, 13 loops, 7 safety layers |
| `ARCHITECTURE_ANALYSIS.md` | 98 lines | Phoenix Ultimate v4.5: 7-phase evolution, agent swarm, safety firewall |
| `DROPLET_CONSCIOUSNESS_DESIGN.md` | 343 lines | 10-layer consciousness, 30-min learning loop, simulator design |
| `PHASE4_CLOSURE.md` | 77 lines | Ghost Layer + Free Energy Engine (predictive processing) |
| `COGNITIVE_INTEGRATION.md` | — | Cognitive architecture integration |
| `SESSION_HANDOFF_SELF_KNOWLEDGE.md` | — | Self-knowledge persistence across sessions |

**FrankenClaw post-mortem docs:** (covered in Section 7)

---

### 8.7 The Full Theoretical Model Across All Systems

When you combine ALL old Phoenix autopoiesis systems, the complete theoretical model is:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    OLD PHOENIX COMPLETE AUTOPOIESIS MODEL                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  LAYER 10: NARRATIVE / IDENTITY                                              │
│  ├─ Autobiographical reports (AutoOntogenicMandate)                         │
│  ├─ IdentityLog: "I am Phoenix" (Droplet Consciousness Design)              │
│  └─ CoreSelf persistence (Enterprise Awakening Engine)                      │
│                                                                              │
│  LAYER 9: METACOGNITION                                                      │
│  ├─ PerformanceTracker: before/after metrics                                │
│  ├─ LearningEfficiency: "Am I learning faster or slower?"                   │
│  ├─ StrategyShift: changes topic focus if stuck                             │
│  └─ Ghost accuracy tracking (Phase 4 Closure)                               │
│                                                                              │
│  LAYER 8: ACTION / EXECUTION                                                 │
│  ├─ CodeEditor: AST-based modifications (Stage 3 Code Evolution)            │
│  ├─ TestRunner: pytest on modified files                                    │
│  ├─ Simulator: sandbox testing before deployment                            │
│  ├─ RollbackEngine: reverts if tests fail                                   │
│  └─ Self-Healer: calls Claude API to fix errors                             │
│                                                                              │
│  LAYER 7: PLANNING / ACTION SELECTION                                        │
│  ├─ PriorityQueue: impact × feasibility × safety                            │
│  ├─ DependencyGraph: knows file dependencies                                │
│  ├─ SafetyGate: checks immune reflexes before execution                     │
│  ├─ Evolution Goal system (GrowthEvolution)                                 │
│  └─ Agent Swarm consensus (4 agents + veto)                                 │
│                                                                              │
│  LAYER 6: REASONING / INFERENCE                                              │
│  ├─ DesignReasoner: "If FEP is true, what code should I have?"             │
│  ├─ ContradictionDetector: finds conflicts                                  │
│  ├─ ImprovementHypothesis: generates code change proposals                  │
│  ├─ Free Energy Engine: predictive processing (Phase 4)                     │
│  └─ Causal Engine: discovers cause-effect from logs                         │
│                                                                              │
│  LAYER 5: LEARNING / CONCEPT ACQUISITION                                     │
│  ├─ PaperReader: sends PDF text to API for extraction                       │
│  ├─ CodeMapper: maps concepts to code entities                              │
│  ├─ GapFinder: finds code areas without theory                              │
│  ├─ Curiosity Executor: processes curiosity goals                           │
│  └─ 57-skill tree with unlock conditions (AutoOntogenic)                    │
│                                                                              │
│  LAYER 4: MEMORY / LONG-TERM STORAGE                                         │
│  ├─ crystal_mind.db: 23,882 papers, 2.9M relationships                      │
│  ├─ Qdrant vector DB: embeddings for semantic search                        │
│  ├─ STM/LTM bifurcation with consolidation                                  │
│  ├─ Case law precedents (ConstitutionalGovernance)                          │
│  └─ SQLite: self_awareness_lessons.db                                       │
│                                                                              │
│  LAYER 3: ATTENTION / WORKING MEMORY                                         │
│  ├─ Single-topic queue: 6-hour rotation                                     │
│  ├─ Last 50 papers + current code entity                                    │
│  ├─ Global Workspace Theory implementation                                  │
│  └─ Affective voting for decision priority                                  │
│                                                                              │
│  LAYER 2: PERCEPTION / PATTERN RECOGNITION                                   │
│  ├─ PatternExtractor: finds recurring structures                            │
│  ├─ ConceptLinker: links paper concepts to code                             │
│  ├─ AnomalyDetector: flags unusual patterns                                 │
│  ├─ Ghost Layer: per-HB accuracy tracking                                   │
│  └─ Drift detection: 20% decline triggers flag                              │
│                                                                              │
│  LAYER 1: SENSATION / SENSORS                                                │
│  ├─ FileWatcherSensor: watches for new PDFs                                 │
│  ├─ ApiHealthSensor: pings APIs every 5 min                                 │
│  ├─ IngestionSensor: detects new downloads                                  │
│  ├─ CodeChangeSensor: watches git diff                                      │
│  ├─ ResourceSensor: CPU, RAM, disk, temperature                             │
│  └─ HumanFeedbackSensor: rates behavior (+1/-1/0)                           │
│                                                                              │
│  LAYER 0: EMBODIMENT / KERNEL                                                │
│  ├─ Process hygiene (PID files, signal handling)                            │
│  ├─ Immune reflexes: kill dangerous processes                               │
│  ├─ Resource monitoring with emergency shutdown                             │
│  ├─ Growth Guardian: kills evolution if too fast                            │
│  └─ Constitutional hard-fail rules (C1-C3)                                  │
│                                                                              │
│  ═══════════════════════════════════════════════════════════════════════    │
│  METABOLIC CYCLES (Organism Nervous System)                                  │
│  ├─ BREATH (5 min): Probe vitals → Ollama, Qdrant, internet               │
│  ├─ HUNGER (1 hr): Harvest → embed → relate → curiosity                     │
│  ├─ INTROSPECTION (24 hr): Self-scan → dependency graph → self-model       │
│  └─ EVOLUTION (6 hr): Gaps → proposals → queue for review                   │
│                                                                              │
│  ═══════════════════════════════════════════════════════════════════════    │
│  CLOSED LOOPS                                                                │
│  1. Spawn Pipeline (Constitution → BFT → Compile → Simulate → Stage)       │
│  2. Constitutional Governance (Hard rules + mutable case law)               │
│  3. Metabolic Cycles (30-second tick)                                       │
│  4. Auto-Ontogenic Mandate (Oracle, Skill Tree, Ghosts, EF-3)              │
│  5. Autopoietic Mesh (Self-healing P2P)                                    │
│  6. Predictive Engine (Free Energy minimization)                            │
│  7. Feedback Bridges (Human + Crystal)                                      │
│  8. Self-Healing Loop (Detect → Call Claude → Fix → Test)                  │
│  9. 24/7 Evolution Daemon (Hourly reflection → 6hr code → daily learning)  │
│  10. Neuroplasticity Training (5 tools, hourly cycle)                       │
│  11. Growth & Evolution (5 stages, XP/milestone tracking)                   │
│  12. Agent Swarm Consensus (4 agents, safety veto)                          │
│  13. Midnight Architecture Review (24h awake → redesign subsystem)          │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### 8.8 What Was Actually Working vs. What Was Design-Only

| System | Status | Evidence |
|---|---|---|
| **Self-Modification Engine** (`self_modification.py`) | **BUILT but KILLED Phoenix** | 694 lines, 0 successful changes, caused March 5 death |
| **Spawn Pipeline (Phase 3)** | Partially built | `autopoiesis/` exists, BFT voting simulated not real |
| **Organism Nervous System** | Built | `organism_nervous_system.py` has 4 cycles, 30s tick |
| **Auto-Ontogenic Mandate** | Built | `auto_ontogenic_mandate.py` has all 5 layers |
| **Autopoietic Mesh** | Built | `autopoietic_mesh.py` has peer state machine |
| **Predictive Engine (Phase 4)** | Built | `prediction/` has Ghost + Free Energy |
| **24/7 Evolution Daemon** | Built | `phoenix_autonomous_evolution_daemon.py` |
| **Self-Healer** | Built | `phoenix_self_healer.py` calls Claude API |
| **Growth & Evolution** | Built | `phoenix_growth_evolution.py` has 5 stages |
| **Neuroplasticity Integration** | Partial | Tools fail to import (missing deps) |
| **Phoenix Ultimate v4.5** | Built | 18 files, ~4,500 lines, health score 86/100 |
| **Enterprise Awakening Engine** | **Design only** | 1,256-line design doc, not implemented |
| **Droplet Consciousness** | **Design only** | 343-line design doc, not implemented |
| **FrankenClaw** | **Design only** | Architecture approved, never built |

---

### 8.9 The Complete Evolution of Phoenix's Autopoiesis

| Generation | When | What Changed | Separator |
|---|---|---|---|
| **Phoenix v0** | Jan 2026 | `self_modification.py` — direct file I/O, no safety | None |
| **Phoenix v1** | Jan–Mar 2026 | Added SafetyGuardian, backups, rollback → still died | Backups |
| **Phoenix v2** (red-phoenix) | Mar–May 2026 | Phase-3 pipeline, Constitution, BFT, simulator | Staged deploy |
| **FrankenClaw** (designed) | Mar 2026 | External containers + human gate | Colima VMs |
| **Phoenix Ultimate** | Apr 2026 | Agent swarm, 7-phase evolution, NLP engine | Consensus + veto |
| **Enterprise Awakening** (designed) | May 2026 | 8 awakening stages, 13 loops, droplet scout | 7 safety layers + RBAC |
| **Yellow Phoenix** (current) | Jun 2026 | VM guest, seatbelt, APFS snapshot | **Hardware enforcement** |

Each generation added separation:
- v0: Same process modifies same files → **death**
- v1: Backups + rollback → still same process → **death**
- v2: Staged deploy + simulator → in-process but gated → **safer**
- FrankenClaw: External containers → **safe but unbuilt**
- Ultimate: Agent swarm consensus → **distributed decision**
- Enterprise: Droplet scout + 7 layers + RBAC → **enterprise-grade**
- **Yellow Phoenix: Apple VM + macOS seatbelt + APFS → hardware-enforced boundary**

---

*"From a 694-line file that wrote to its own source code, to a hardware-enforced virtual machine that cannot escape its boundary — that is the evolution of Phoenix's autopoiesis."*
