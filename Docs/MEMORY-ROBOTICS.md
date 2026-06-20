Purpose & context
Yugo is a technically sophisticated developer (based in Japan, communicates in Japanese) building GYOZA — an agent system where a VLM orchestrator manages multiple specialized ACT (Action Chunking with Transformers) policies for an SO-101 robotic arm. The primary demo task is nut sorting (almond vs. ginkgo classification), with longer-term interest in cooking-related manipulation tasks. Note: entrance exams have been completed; GYOZA development is now the active focus.
The core architectural philosophy is a two-layer design: a VLM handles high-level orchestration, task routing, state verification, and context management, while ACT policies handle low-level motor execution. The VLM/ACT boundary definition — what each layer is responsible for — has been identified as a foundational design question that shapes all other decisions. The LLM orchestration loop and context management design are considered solid and do not need revision.
Hardware setup:

SO-101 leader/follower arms on MacBook Air M3 16GB (two USB-C ports, both occupied by arms)
iPhone 16 Pro via Continuity Camera (Wi-Fi) as primary task camera
MacBook built-in front camera as secondary view
Vast.ai RTX 4090 for GPU training
AMD MI300X access (192GB VRAM) via hackathon credits, expiring 2026-06-05

HuggingFace: YUGOROU

Current state
Active: AMD MI300X compute sprint — Yugo has ~50 hours of MI300X GPU access (ROCm ecosystem) and is planning to maximize it for GYOZA. The confirmed plan:

Phase 1: π0.5 zero-shot for synthetic demo generation
Phase 2: TRL GRPO fine-tuning of a ≤4B VLM (Qwen3.5-4B or LFM2.5-VL at 450M/1.6B) as the GYOZA orchestrator VLM, using visual binary reward ("Is the almond in the correct bowl?") derived from the existing GYOZA 3D environment reward logic
Phase 3 (optional): SmolVLA GRPO via custom implementation

Key confirmed facts from research:

AMD officially supports SO-101 + LeRobot + MI300X (demonstrated at AMD hackathons including Tokyo)
LeRobot VLA models max at 3B parameters (π0/π0.5 at 2.3B, GR00T N1.5 at 3B)
LeRobot has no GRPO implementation; only HIL-SERL (SAC) for RL
ManiSkill3 is CUDA-only (ROCm incompatible)
TRL GRPO confirmed working on MI300X when vLLM is disabled
AtomVLA (Qwen3-VL-4B + V-JEPA + GRPO) established as directly relevant prior work

Open question: Whether LFM2.5-VL's Liquid AI architecture (LTC/CfC) supports the VLA action-head coupling that AtomVLA-style training requires — needs verification before committing to it.
Active VLM component: mlx-community/Qwen2.5-VL-3B-Instruct-4bit (QwenVLDetector) running via mlx-vlm on MacBook. Architecture decision: VLM handles binary presence detection ("are almonds still in the tray?") rather than precise counting; ACT handles coordinate-level decisions.
Trained ACT policies:

YUGOROU/act_grasp_almond_v2 — trained from pretrained weights (optimizer state was unrecoverable)
YUGOROU/act_grasp_ginko — full 100,000-step training completed
Root limitation: 80 episodes proved insufficient; 160+ episodes recommended per task

Sim-to-real environment (ManiSkill3): 3D workspace reconstruction in progress — Blender-modeled desk, tray, bowls; TRELLIS-generated GLB assets for almonds and ginkgo nuts. Pipeline: GLB → Blender Decimate → OBJ (visual) + V-HACD (collision) → URDF → ManiSkill3 Dynamic Actors. Squint policy trained on PickCubeSO100-v1 (5M steps, 31% success) uploaded as YUGOROU/squint-pickcube-so100-v1.
Codebase state: QwenVL and MoonDream code coexist in a messy state; MoonDream is abandoned but not fully removed.

On the horizon

Complete ManiSkill3 integration: photo-bake desk texture, process nut GLB files through Blender + V-HACD, integrate into ManiSkill3 XML
Validate sim-to-real pipeline before committing to SmolVLA as ACT replacement
Resolve LFM2.5-VL architecture compatibility question for GRPO training
Consider HIL-SERL over SSH (MacBook as actor, MI300X as learner via gRPC) — noted as high-complexity but theoretically feasible
Codebase cleanup: remove MoonDream dead code, clarify VLM/ACT boundary in implementation
Design safety extension framework for future dangerous-tool tasks (e.g., cooking with small knife)
Simplify human interaction layer away from iOS app (previously planned TestFlight/APNs approach identified as overengineered for current stage)
Potential Zenn article series on GYOZA development — camera placement failure story identified as strong first article


Key learnings & principles

VLM/ACT boundary is the central design problem. Ambiguity here caused detection design mismatch, high expansion cost, and absence of a safety framework. Resolving this boundary definition first unlocks other decisions.
ACT data collection cost is the primary scaling bottleneck. ~160 episodes per new task makes capability expansion expensive; sim-to-real and π0.5-based synthetic demo generation are the primary mitigations.
VLM should do binary detection, not counting. Precise counting is unreliable; ACT policies handle coordinate-level decisions. This scoping makes VLM output reliable.
Camera placement changes require full re-collection. All 160 episodes must be re-recorded after any configuration change; validate with visual frame inspection (5–10 episodes), not abbreviated training.
80 episodes is insufficient; 160+ is the practical minimum for reliable ACT grasping on SO-101.
Quantization does not save VRAM for π0/π0.5. Runtime dequantization to BF16 means no actual memory reduction; action expert precision sensitivity makes quantization risky.
Deployable VLM must stay ≤4B parameters due to MacBook inference constraints — 72B models are explicitly out of scope.
ManiSkill3 CUDA-only — incompatible with ROCm; custom reward logic from the GYOZA 3D environment must substitute for RL training on MI300X.
π0.5 distillation to ACT is the cost-efficient training path: π0 rollouts generate demo data for ACT training (~$2.40 on Vast.ai RTX 4090 vs. hours of human teleoperation).
Overhead camera positioning is critical. High, directly overhead placement above the tray (y≈45cm) scores best analytically; practically achievable at y≈28cm via book-stack stand.


Approach & patterns

Architecture-first, implementation second. Yugo prefers resolving design questions before writing code — deliberate, structured sequencing through problems.
Iterative constraint discovery. Each GPU strategy (quantization → MLX port → ZeroGPU → distillation → AMD MI300X) was evaluated in sequence, each building on prior findings.
Targeted research before commitment. DeepWiki, HuggingFace MCP, and web search used systematically to verify assumptions before planning (e.g., confirming ROCm compatibility, actual parameter counts, RL method availability).
Communicates in casual Japanese; expects precise architectural analysis with concrete tradeoff tables.
Cost-conscious: tracks GPU compute cost per task carefully; prefers Vast.ai RTX 4090 for its cost/performance ratio.


Tools & resources

ML frameworks: LeRobot, TRL (GRPO), mlx-vlm, PyTorch (ROCm/MPS)
Models in use/evaluated: π0.5 (2.3B), SmolVLA (450M), ACT, Qwen2.5-VL-3B (mlx), Qwen3.5-4B, LFM2.5-VL; AtomVLA as prior work reference
Simulation: ManiSkill3 (CUDA), Blender (scene construction), TRELLIS (image-to-3D for small objects), Scaniverse (room scanning)
Compute: MacBook M3 16GB (inference + development), Vast.ai RTX 4090 (ACT training), AMD MI300X 192GB (ROCm, hackathon credits, expires 2026-06-05)
MCP tools: DeepWiki (repo deep-dives with repoName in owner/repo format), HuggingFace MCP (hub_repo_details with repo_ids as list), web search + web_fetch
Publishing: Zenn (Japanese developer platform, planned robotics article series)
Robot control: LeRobot Python API directly (no ROS2); robot port /dev/tty.usbmodem5B420767611, camera index 1 (30fps)