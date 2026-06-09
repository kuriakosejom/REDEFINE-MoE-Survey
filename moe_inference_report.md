# Mixture-of-Experts Inference on Hardware
### An Extensive Technical Report on Architectures, Memory Management, and Compute Optimization

*Scope: a synthesis of nine research papers (GShard, Switch Transformer, Mixtral, OLMoE, DeepSeek‑V3, MegaBlocks, the Mu & Lin MoE survey, HARMoEny, MoEpic) and six engineering toolkits/docs (Nano‑MoE‑JAX, vLLM Fused‑MoE Modular Kernel, vLLM Expert‑Parallel deployment, vLLM Quickstart, SGLang, and the SGLang MoE Align & Sort design). Methods are grouped by what they optimize, with dedicated sections for **memory‑management** methods and **edge‑deployment** methods, plus per‑method mathematics and flow charts.*

---

## Table of Contents

1. [MoE Fundamentals: the shared math and the two hardware problems](#1-moe-fundamentals)
2. [Part A — Foundational Architectures (the models)](#part-a)
   - A.1 GShard · A.2 Switch Transformer · A.3 Mixtral · A.4 OLMoE · A.5 DeepSeek‑V3
3. [Part B — Compute Optimization: kernels & sparse computation](#part-b)
   - B.1 MegaBlocks (block‑sparse / dropless) · B.2 SGLang MoE Align & Sort · B.3 vLLM Fused‑MoE Modular Kernel · B.4 Grouped‑GEMM principles
4. [Part C — Distributed Deployment & Parallelism](#part-c)
   - C.1 Expert Parallelism · C.2 vLLM EP deployment · C.3 SGLang serving runtime · C.4 DeepSeek‑V3 inference system · C.5 Communication–computation overlap
5. [Part D — Memory‑Management Methods](#part-d)  ← *requested dedicated section*
   - D.1 Why MoE inference is memory‑bound · D.2 HARMoEny · D.3 Expert offloading · D.4 MLA / KV‑cache compression · D.5 Quantization · D.6 On‑demand loading & recomputation
6. [Part E — Edge & Resource‑Constrained Deployment](#part-e)  ← *requested dedicated section*
   - E.1 The edge problem · E.2 MoEpic · E.3 Pre‑gated MoE / EdgeMoE / SE‑MoE · E.4 Speculative prefetching
7. [Part F — Educational & Reference Implementations](#part-f)
   - F.1 Nano‑MoE‑JAX · F.2 vLLM Quickstart
8. [Part G — Other methods from the survey](#part-g)
   - Gating functions · routing levels · expert types · pruning/merging/distillation
9. [Master comparison table & decision guidance](#master-table)
10. [Conclusion](#conclusion)

---

<a name="1-moe-fundamentals"></a>
## 1. MoE Fundamentals: the shared math and the two hardware problems

Every system in this report is a variation on one idea: **replace the dense feed‑forward network (FFN) of a Transformer block with a set of $N$ expert FFNs, and route each token to only $k \ll N$ of them.** This decouples *parameter count* (which grows with $N$) from *compute per token* (which grows with $k$). The benefit is "more parameters at constant FLOPs"; the cost is a set of hardware headaches that the rest of this report is about.

### 1.1 The canonical MoE layer

Given a token representation $x \in \mathbb{R}^{d}$, a router (gating network) with weights $W_g \in \mathbb{R}^{d \times N}$ produces logits, a sparse gate is taken over them, and the layer output is the gate‑weighted sum of the selected experts:

$$
h(x) = x W_g \in \mathbb{R}^{N}, \qquad
G(x) = \mathrm{Softmax}\big(\mathrm{TopK}(h(x),\,k)\big), \qquad
y = \sum_{i \in \mathcal{T}} G(x)_i \, E_i(x)
$$

where $\mathcal{T}$ is the set of top‑$k$ expert indices and each expert is itself a small FFN, most commonly $E_i(x) = W^{o}_i\,\sigma(W^{i}_i x)$ (ReLU/GELU) or the gated variant $E_i(x) = W^{o}_i\big(\sigma(W^{g}_i x)\odot (W^{u}_i x)\big)$ (SwiGLU). The `TopK` operator keeps the $k$ largest logits and sets the rest to $-\infty$ before the softmax.

### 1.2 Active vs. total parameters — the central asymmetry

Let $P_{\text{exp}}$ be the parameters of one expert and $P_{\text{rest}}$ the non‑expert parameters (embeddings, attention, norms, router). Then:

$$
P_{\text{total}} = P_{\text{rest}} + N\,P_{\text{exp}}, \qquad
P_{\text{active}} = P_{\text{rest}} + k\,P_{\text{exp}}
$$

The FLOPs per token track $P_{\text{active}}$, while the **memory you must hold** tracks $P_{\text{total}}$. Concrete examples from the papers below:

| Model | $N$ | $k$ | Total params | Active params | Ratio total/active |
|---|---|---|---|---|---|
| Switch‑Base (128e) | 128 | 1 | ~7 B | ~0.2 B class | ~35× |
| Mixtral 8×7B | 8 | 2 | 47 B | 13 B | 3.6× |
| OLMoE‑1B‑7B | 64 | 8 | 6.9 B | 1.3 B | 5.3× |
| DeepSeek‑V3 | 256 (+1 shared) | 8 (+1) | 671 B | 37 B | 18× |

This single table explains the whole field: **the more you exploit sparsity (high total/active ratio), the more your inference becomes a memory and data‑movement problem rather than a compute problem.**

### 1.3 The two hardware problems

**Problem 1 — Memory footprint.** Even though only $k$ experts fire per token, *all* $N$ experts must be reachable, because the next token may need any of them. For DeepSeek‑V3, expert parameters are ~97.5% of the model yet only ~3% are used per token. You either (a) hold everything in fast memory across many accelerators (expert parallelism), or (b) offload to CPU/SSD and stream experts on demand (offloading). Both are covered in Parts C, D, E.

**Problem 2 — Dynamic, load‑imbalanced, irregular compute.** Routing is data‑dependent and *not* known at compile time. This breaks the dense‑matmul assumptions that GPUs/TPUs are built around in three ways:
- **Variable tokens per expert** → ragged batches that don't map to a single batched GEMM (MegaBlocks, Part B).
- **Load imbalance across devices** → the slowest (most popular) expert stalls everyone at the all‑to‑all barrier (HARMoEny, GShard capacity, Part C/D).
- **Scatter/gather + all‑to‑all communication** → tokens must physically move to the device that owns their expert and back (Parts B, C).

### 1.4 Generic forward pass (flow chart)

```mermaid
flowchart TD
    X["Token x (from attention + residual)"] --> R["Router logits: h = x · W_g"]
    R --> TK{"Top-k selection<br/>over N experts"}
    TK --> SM["Softmax over selected logits → gates G_i"]
    SM --> PERM["Permute / group tokens by expert<br/>(scatter, possibly all-to-all across devices)"]
    PERM --> E1["Expert 1 FFN"]
    PERM --> E2["Expert 2 FFN"]
    PERM --> EK["… up to expert N"]
    E1 --> COMB["Un-permute + weighted sum<br/>(gather, all-to-all combine)"]
    E2 --> COMB
    EK --> COMB
    COMB --> Y["Output y = Σ G_i · E_i(x)"]
```

### 1.5 A note on the two inference phases

Auto‑regressive LLM inference has two regimes, and MoE behaves very differently in each:

- **Prefill** (process the whole prompt at once): many tokens per step → each expert sees many tokens → high arithmetic intensity → **compute‑bound**, and the irregular‑GEMM problem dominates. Favoured tooling: block‑sparse / grouped GEMM (Part B), high‑throughput all‑to‑all.
- **Decode** (generate one token at a time): one (or few) tokens per step → each activated expert is read from memory to process a handful of tokens → terrible arithmetic intensity → **memory‑bandwidth‑bound**. Favoured tooling: caching, prefetching, offloading, quantization, low‑latency all‑to‑all (Parts D, E).

This prefill/decode split is why modern serving stacks (vLLM, SGLang, DeepSeek's own system) use **prefill–decode (PD) disaggregation** and pick *different* parallelism and kernels for each phase.

---

<a name="part-a"></a>
# Part A — Foundational Architectures (the models)

These five papers define the *architectural* design space: how routing is done, how load is balanced, how experts are shaped, and what each choice costs on hardware. Later parts (B–E) are largely about making these architectures run fast.

---

## A.1 GShard — *Scaling Giant Models with Conditional Computation and Automatic Sharding* (Lepikhin et al., ICLR 2021)

**One‑line:** the paper that made expert parallelism practical at scale — top‑2 gating with a *fixed expert capacity* and *group‑local dispatch*, parallelised automatically by annotating tensors for the XLA compiler. Demonstrated a 600 B‑parameter multilingual translation model on 2048 TPU v3 cores in 4 days.

### Architecture & math
GShard replaces every *other* FFN layer with a Position‑wise MoE layer using a variant of top‑2 gating. The output is $\sum_{e=1}^{E} G_{s,e}\,\mathrm{FFN}_e(x_s)$. The contributions that matter for hardware are in the *gating function*:

- **Fixed expert capacity.** To keep all tensor shapes static (a hard TPU/XLA requirement), each expert may process at most $C$ tokens. With $N$ tokens in a batch, $G$ groups, $E$ experts, and at most 2 experts/token, the per‑group capacity is
$$ C = \frac{2N}{G \cdot E}. $$
Tokens beyond an expert's capacity **overflow** and are passed through via the residual connection (the gate degenerates to a zero vector). Larger $C$ → fewer drops but more wasted compute/memory.

- **Local dispatching for parallel gating.** The batch is split into $G$ independent groups of $S = N/G$ tokens each, processed in parallel. This removes the sequential dependency in the original Shazeer gating and yields an $O(G)$ speed‑up of the gate.

- **Auxiliary load‑balancing loss** (added with multiplier $k$): with $c_e$ tokens dispatched to expert $e$ and $m_e=\tfrac1S\sum_s g_{s,e}$ the mean gate,
$$ \ell_{\text{aux}} = \frac{1}{E}\sum_{e=1}^{E} \frac{c_e}{S}\, m_e . $$
The non‑differentiable count $c_e/S$ is multiplied by the differentiable $m_e$ so it can be optimised by gradient descent.

- **Random routing.** The 2nd‑best expert is used only with probability $\propto 2g_2$, conserving capacity and reducing overflow.

### Compute & communication optimization
The forward pass is expressed entirely as `einsum`s (Algorithm 2): `softmax → Top2Gating → dispatch (GSEC,GSM→EGCM) → expert GEMMs → combine (GSEC,GECM→GSM)`. Choosing $G,E \propto D$ (number of devices) makes per‑device FLOPs **independent of $D$** (sublinear scaling), while token dispatch/combine via **AllToAll** costs only $O(\sqrt{D})$ on the 2‑D TPU torus. `dispatch_mask`/`combine_weights` are 4‑D tensors `[G,S,E,C]`; the binary dispatch mask is derived from the combine weights.

### Memory management
Memory scales with the number of devices because experts are *sharded*: each device owns a slice of experts (weights grow with $D$, footprint per device stays bounded). The GShard module is just **sharding annotations** (`split`/`replicate`) propagated by XLA's data‑flow analysis — the developer writes single‑device code.

```mermaid
flowchart LR
    subgraph Dev0["Device 0"]
      A0["tokens (group g0)"] --> G0["local top-2 gate, capacity C"]
    end
    subgraph Dev1["Device 1"]
      A1["tokens (group g1)"] --> G1["local top-2 gate, capacity C"]
    end
    G0 --> AA["AllToAll dispatch<br/>(EGCM layout)"]
    G1 --> AA
    AA --> X0["Expert shard on Dev0"]
    AA --> X1["Expert shard on Dev1"]
    X0 --> BB["AllToAll combine"]
    X1 --> BB
    BB --> O["weighted output, overflow via residual"]
```

**Take‑away / legacy:** fixed capacity + static shapes + automatic sharding is the template every TPU/XLA MoE still follows. Its weakness — *token dropping and padding waste* — is exactly what MegaBlocks (B.1) later removes on GPUs.

---

## A.2 Switch Transformer — *Scaling to Trillion‑Parameter Models with Simple and Efficient Sparsity* (Fedus, Zoph, Shazeer, JMLR 2022)

**One‑line:** simplify routing to **top‑1** ("switch") — fewer FLOPs, half the expert capacity, simpler communication — and add the training tricks (selective precision, small init, expert dropout) that make huge sparse models trainable in bf16.

### Architecture & math
Each token goes to a single expert: $y = p_i(x)\,E_i(x)$ where $i = \arg\max_j p_j(x)$ and $p$ is the router softmax. Routing to one expert (vs. Shazeer's claim that $k\ge 2$ was needed for useful gradients) (1) halves router compute, (2) at least halves expert capacity, (3) simplifies all‑to‑all.

- **Expert capacity / capacity factor:**
$$ \text{expert capacity} = \frac{\text{tokens per batch}}{\text{number of experts}} \times \text{capacity factor}. $$
A capacity factor $>1$ buffers imbalance; Switch works well even at $1.0$–$1.25$, which is exactly the *memory‑scarce large‑model regime*.

- **Differentiable load‑balancing loss** over $N$ experts and $T$ tokens:
$$ \mathcal{L} = \alpha\,N\sum_{i=1}^{N} f_i\,P_i,\qquad
f_i = \tfrac1T\!\sum_{x\in B}\!\mathbb{1}\{\arg\max p(x)=i\},\quad
P_i = \tfrac1T\!\sum_{x\in B} p_i(x). $$
Minimised at the uniform distribution $f_i=P_i=1/N$; the authors use $\alpha=10^{-2}$.

### Compute & precision optimization
- **Selective precision.** The instability of bf16 MoE comes from the router softmax. Switch casts only the *router's local computation* to fp32 and recasts the dispatch/combine tensors back to bf16 — so no expensive fp32 tensors traverse all‑to‑all. Result: fp32‑level stability at ~bf16 speed (1390 vs 1390 ex/s, vs a diverging pure‑bf16 run).
- **Small‑scale init** (scale $s=0.1$) and **expert dropout** (0.4 in experts, 0.1 elsewhere) stabilise training and fine‑tuning.
- **Distillation.** A sparse teacher can be distilled into a dense student, keeping ~30% of the quality gain at ~1/20 the parameters — the original "shrink the MoE for deployment" recipe.

```mermaid
flowchart TD
    X["token x"] --> RF["router (cast to fp32 locally)"]
    RF --> ARG["argmax → single expert i"]
    ARG --> CAP{"expert i below<br/>capacity factor?"}
    CAP -- yes --> E["Expert_i(x)  (bf16)"]
    CAP -- "no (overflow)" --> RES["pass through residual"]
    E --> SC["scale by gate p_i(x)"]
    SC --> Y["output y"]
    RES --> Y
```

**Compute footprint:** router cost is only $O(d_{\text{model}}\times N)$, so adding experts is nearly free in FLOPs — the number of experts is "the most efficient dimension for scaling." Hardware cost shows up entirely as **memory** (store all experts) and **all‑to‑all communication**.

---

## A.3 Mixtral 8×7B — *Mixtral of Experts* (Jiang et al., Mistral AI, 2024)

**One‑line:** the open‑weights SMoE that mainstreamed MoE inference — 8 experts, **top‑2**, SwiGLU experts, 47 B total / **13 B active**, matching or beating Llama‑2‑70B at ~5× fewer active params.

### Architecture & math
Decoder‑only; every FFN sub‑block is replaced by an MoE layer (unlike GShard, which replaces every *other* one). With $G(x)=\mathrm{Softmax}(\mathrm{Top2}(x\,W_g))$ and SwiGLU experts:
$$ y = \sum_{i=0}^{7} \mathrm{Softmax}\!\big(\mathrm{Top2}(x W_g)\big)_i\;\mathrm{SwiGLU}_i(x). $$
Config: `dim=4096, n_layers=32, hidden_dim=14336, n_experts=8, top_k=2, context=32k`.

### Hardware‑relevant findings
- **Inference cost vs. memory cost are different axes.** Compute tracks the 13 B active params; **memory tracks the 47 B total** (must hold all 8 experts), still less than Llama‑2‑70B. The router adds overhead and the layer needs *batched* workloads to reach good arithmetic intensity.
- **MegaBlocks kernels for single‑GPU efficiency.** Mixtral explicitly recommends casting expert FFNs as large block‑sparse matmuls (MegaBlocks, B.1) to handle the variable tokens‑per‑expert without padding waste. Mistral upstreamed changes to **vLLM** for efficient serving.
- **Expert Parallelism (EP).** For multi‑GPU, experts are partitioned across GPUs; tokens are routed to the owning GPU and returned. Load balancing across GPUs is the key challenge.
- **Routing locality → caching.** The router is *syntactic*, not topical (no clean per‑domain experts), but it shows strong **temporal locality**: consecutive tokens reuse the same expert far above chance (e.g., 46→67% "first‑or‑second" repeats in deep layers). This locality is double‑edged: it *over‑subscribes* popular experts under EP (a load‑balancing problem, see HARMoEny D.2), but it can be *exploited for caching/offloading* (Eliseev & Mazur; MoEpic E.2).

```mermaid
flowchart TD
    X["token x"] --> GW["x · W_g"]
    GW --> T2["Top-2 experts {i, j}"]
    T2 --> S["softmax over the 2 logits → w_i, w_j"]
    S --> EI["SwiGLU_i(x)"]
    S --> EJ["SwiGLU_j(x)"]
    EI --> SUM["y = w_i·E_i + w_j·E_j"]
    EJ --> SUM
    SUM --> Y["output"]
    note["temporal locality: x_{t+1} often reuses i or j → cacheable"] -.-> T2
```

---

## A.4 OLMoE‑1B‑7B — *Open Mixture‑of‑Experts Language Models* (Muennighoff et al., AI2, 2024)

**One‑line:** a fully open MoE (weights+data+code+logs) whose value here is the **controlled ablation of MoE design choices** that determine hardware behaviour: **fine‑grained experts** (64 experts, top‑8) and **dropless token‑choice** routing.

### Architecture & math
Standard MoE module $\mathrm{MoE}(x)=\sum_{i\in\mathrm{Top}\text{-}k(r(x))}\mathrm{softmax}(r(x))_i\,E_i(x)$ with 64 small experts, 8 active, 1.3 B active / 6.9 B total. Trained with two auxiliary losses summed into the objective:
$$ \mathcal{L} = \mathcal{L}_{\text{CE}} + \alpha\,\mathcal{L}_{\text{LB}} + \beta\,\mathcal{L}_{\text{RZ}}, $$
where $\mathcal{L}_{\text{LB}}$ is the Switch load‑balancing loss ($\alpha=0.01$) and $\mathcal{L}_{\text{RZ}}$ is the **router z‑loss** ($\beta=0.001$) that penalises large router logits for numerical stability:
$$ \mathcal{L}_{\text{RZ}} = \frac{1}{T}\sum_{t=1}^{T}\Big(\log\sum_{j=1}^{N} e^{h(x_t)_j}\Big)^2 . $$

### Findings that shape hardware design
- **Fine‑grained experts (many small) beat few large ones** — more experts at fixed active‑params increases the total/active ratio (more memory, same FLOPs) and improves quality. This pushes systems toward the "256‑expert" regime where align/sort and grouped‑GEMM efficiency (Part B) become critical.
- **Dropless token‑choice routing** (MegaBlocks‑style) outperforms expert‑choice; i.e., never drop tokens. This is an explicit endorsement of the block‑sparse (B.1) approach over capacity‑based dropping.
- **Shared experts gave no benefit here** (contrast DeepSeek), and **sparse upcycling** from a dense model only helps under small compute budgets.
- **Router saturates early** and experts specialise by **vocabulary/domain** — relevant to expert‑caching and pruning (Parts D, G).

```mermaid
flowchart TD
    X["token x"] --> R["router r(x), 64 experts"]
    R --> Z["+ router z-loss (stabilise logits)"]
    R --> T8["Top-8 (dropless: no token dropped)"]
    T8 --> SM["softmax over 8"]
    SM --> EXP["8 small expert FFNs"]
    EXP --> SUM["weighted sum"]
    R --> LB["+ load-balancing loss (uniform use)"]
    SUM --> Y["output"]
```

---

## A.5 DeepSeek‑V3 — *Technical Report* (DeepSeek‑AI, 2024)

**One‑line:** the current reference design for *efficient* MoE at frontier scale — **671 B total / 37 B active** — combining **DeepSeekMoE** (fine‑grained + shared experts), **auxiliary‑loss‑free** load balancing, **MLA** (KV‑cache compression), **node‑limited routing**, **FP8** training, the **DualPipe** overlap schedule, and a fully co‑designed **prefill–decode disaggregated** inference system. Trained for only 2.788 M H800 GPU‑hours (~$5.6 M).

### A.5.1 DeepSeekMoE architecture & math
The FFN output for token $t$ adds $N_s$ always‑on **shared experts** to $N_r$ gated **routed experts**:
$$
h'_t = u_t + \sum_{i=1}^{N_s}\mathrm{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t}\,\mathrm{FFN}^{(r)}_i(u_t),
$$
$$
g_{i,t} = \frac{g'_{i,t}}{\sum_{j} g'_{j,t}},\quad
g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t}\in\mathrm{TopK}(\{s_{j,t}\},K_r)\\ 0 & \text{otherwise}\end{cases},\quad
s_{i,t} = \mathrm{Sigmoid}(u_t^\top e_i).
$$
DeepSeek‑V3 uses 256 routed experts + 1 shared, $K_r=8$ — so each token activates 8 routed + 1 shared = effectively 9 experts. Affinity uses **sigmoid** (not softmax) followed by normalisation among the selected scores.

### A.5.2 Auxiliary‑loss‑free load balancing (the key innovation)
A large balancing loss hurts quality. Instead of penalising imbalance in the loss, DeepSeek adds a per‑expert **bias** $b_i$ *only to the routing decision* (not the gate value):
$$
g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t}+b_i \in \mathrm{TopK}(\{s_{j,t}+b_j\},K_r)\\ 0 & \text{otherwise}\end{cases}
$$
After each step, $b_i \mathrel{-}= \gamma$ if expert $i$ is overloaded and $b_i \mathrel{+}= \gamma$ if underloaded ($\gamma$ = bias update speed). A tiny *sequence‑wise* balance loss $\mathcal{L}_{\text{Bal}}=\alpha\sum_i f_i P_i$ guards against within‑sequence collapse. Net effect: balanced experts **without** the quality tax — and **no token dropping** in training or inference.

### A.5.3 Multi‑head Latent Attention (MLA) — memory at the attention side
MLA is not MoE but is essential to DeepSeek's *inference* memory budget. Keys/values are jointly compressed to a low‑rank latent that is the *only* thing cached:
$$
c^{KV}_t = W^{DKV} h_t \in \mathbb{R}^{d_c},\qquad d_c \ll d_h n_h,
$$
with up‑projections $k^C_t=W^{UK}c^{KV}_t$, $v^C_t=W^{UV}c^{KV}_t$ and a small decoupled RoPE key $k^R_t$. Only $c^{KV}_t$ and $k^R_t$ are stored → a **dramatically smaller KV cache** at MHA‑level quality. (This is why serving stacks add "DP attention" specifically for MLA models — see C.2/C.3.)

### A.5.4 Node‑limited routing — communication at the MoE side
To bound cross‑node traffic, each token is dispatched to **at most $M$ nodes** (V3 uses ≤4), chosen by the sum of the top $K_r/M$ affinities per node. Combined with the NVLink/InfiniBand‑aware all‑to‑all kernels (NVLink ≈160 GB/s ≈ 3.2× IB's 50 GB/s), each token reaches ~3.2 experts/node so it can use up to 13 experts at the *communication cost of 8*. Only ~20 SMs (split into 10 channels via warp specialisation) are needed to saturate the interconnect.

### A.5.5 Training‑system memory/compute optimizations
- **FP8 mixed precision.** The three GEMMs of each linear (Fprop, Dgrad, Wgrad) run in FP8 with BF16/FP32 accumulation; embeddings, router/gating, norms, attention stay high precision. **Fine‑grained quantization** (tile‑wise $1\times N_c$ / block‑wise $N_c\times N_c$) tames activation outliers; activations are cached/dispatched in FP8. Doubles GEMM throughput and halves activation memory.
- **DualPipe.** A bidirectional pipeline schedule that splits each chunk into *attention / all‑to‑all dispatch / MLP / all‑to‑all combine* and overlaps forward & backward so almost all communication hides behind compute. Bubble cost $\approx(\tfrac{PP}{2}-1)(F\&B + B - 3W)$ vs $(PP-1)(F+B)$ for 1F1B, at the price of keeping 2 parameter copies.
- **Memory savings:** recompute RMSNorm + MLA up‑projection in backprop; keep EMA params in CPU; physically share the MTP module's embedding/output head with the main model. These let V3 train **without tensor parallelism**.

### A.5.6 Multi‑Token Prediction (MTP) → speculative decoding
$D$ sequential modules predict $D$ future tokens, each keeping the full causal chain; loss $\mathcal{L}_{\text{MTP}}=\tfrac{\lambda}{D}\sum_k \mathcal{L}^k_{\text{MTP}}$. At inference the MTP heads can be discarded *or* repurposed as a **speculative‑decoding** draft to cut latency.

### A.5.7 Inference system (prefill–decode disaggregation)
DeepSeek serves V3/R1 with **different parallelism per phase** because of the prefill/decode asymmetry (§1.5):

| Phase | Parallelism | Deployment unit | Experts per GPU | Overlap |
|---|---|---|---|---|
| **Prefill** | Routed **EP32** + MLA/shared **DP32** | 4 nodes / 32 GPUs, **32 redundant** routed experts | 9 routed + 1 shared | **dual‑microbatch**: compute of µb‑A hides dispatch/combine of µb‑B |
| **Decode** | Routed **EP144** + MLA/shared **DP144** (paper's minimal unit: 40 nodes / 320 GPUs, TP4+SP, DP80, EP320) | 18 nodes / 144 GPUs, 32 redundant experts | 2 routed + 1 shared | attention split into 2 steps, **5‑stage pipeline** |

High sparsity (8/256) forces a **very large batch** so each expert gets enough tokens; cross‑node EP is what makes that batch feasible. **Redundant experts** duplicate the hottest experts so no single GPU stalls the all‑to‑all (the production version of GShard's capacity idea). Reported throughput: ~9.2k prefill tok/s/GPU (56% cache hit) and ~1.85k decode tok/s/GPU.

```mermaid
flowchart TD
    subgraph ARCH["DeepSeek-V3 block"]
      H["hidden h_t"] --> MLA["MLA: cache only c^KV and k^R (small KV)"]
      MLA --> U["u_t"]
      U --> SH["Shared experts (always on)"]
      U --> ROUTE["sigmoid affinity + bias b_i (aux-loss-free)"]
      ROUTE --> NODE["node-limited routing (≤4 nodes)"]
      NODE --> RT["Top-8 routed experts"]
      SH --> ADD["h'_t = u + Σ shared + Σ g·routed"]
      RT --> ADD
    end
    ADD --> MTP["MTP heads → train signal / speculative decode"]
```

```mermaid
flowchart LR
    REQ["request"] --> PRE["PREFILL cluster<br/>EP32+DP32, 32 redundant experts<br/>dual-microbatch overlap"]
    PRE -->|KV / hidden| DEC["DECODE cluster<br/>EP144+DP144<br/>5-stage attention pipeline"]
    DEC --> OUT["tokens out"]
    PRE -. FP8 GEMM + DualPipe-style overlap .- PRE
```

**Why DeepSeek‑V3 is the modern template:** it attacks *both* hardware problems at once — memory (MLA + FP8 + shared‑expert reuse) and dynamic compute/communication (aux‑loss‑free balance + node‑limited routing + overlap + redundant experts) — and proves the whole co‑design at 671 B scale on commodity‑ish H800s.

---

<a name="part-b"></a>
# Part B — Compute Optimization: kernels & sparse computation

Part A left us with a hardware problem: routing produces a **ragged, load‑imbalanced batch** that does not map to a single dense GEMM. Part B is the kernel‑level answer — how to turn "variable tokens per expert" into something a GPU runs at near‑peak throughput, **without dropping tokens or padding to waste**.

The unifying primitive is **Grouped GEMM** (a.k.a. batched/segmented GEMM): instead of one big matmul, compute one matmul per expert, where expert $e$ multiplies its weight matrix by the *contiguous block of tokens routed to it*. Everything below is about (1) getting tokens into those contiguous, hardware‑friendly blocks (align & sort, permute), and (2) executing the grouped matmul efficiently (block‑sparse kernels, fused kernels).

---

## B.1 MegaBlocks — *Efficient Sparse Training with Mixture‑of‑Experts* (Gale, Narayanan, Young, Zaharia, 2022)

**One‑line:** reformulate the whole MoE layer as **block‑sparse matrix multiplication** so it handles variable tokens‑per‑expert natively → **dropless MoE (dMoE)**, never drops a token, never pads, up to **40% faster than Tutel** and **2.4× over Megatron‑LM**.

### The problem it kills
Capacity‑based MoE (GShard/Switch) forces a choice: **drop tokens** (hurts quality — dropping at capacity factor 1 cost 0.11 extra validation loss in their study) or **pad to capacity** (wastes compute/memory; some models need capacity factor up to 11). MegaBlocks removes the dilemma.

### Math / formulation
Standard implementations compute experts with **batched matmul**, which requires every expert to get the same number of tokens (Fig. 3A). MegaBlocks observes this is equivalent to a **block‑diagonal** matmul (Fig. 3B), and then *relaxes* it: allow each block to have a **variable number of rows** (= variable tokens per expert) by building the block‑diagonal matrix out of many small fixed‑size blocks and computing it with **block‑sparse** matmul (Fig. 3C).

Using Triton's S/D notation (output‑left‑right, S=sparse, D=dense), a 2‑layer expert FFN forward pass is:
$$ \underbrace{\mathrm{SDD}}_{\text{layer 1}}:\; Y_1 = (X\,W_1)\big|_{\text{block-diag}} \quad\longrightarrow\quad \underbrace{\mathrm{DSD}}_{\text{layer 2}}:\; Y_2 = Y_1\,W_2 . $$
Backward pass needs $\mathrm{SDD}^{\mathsf T}, \mathrm{DS}^{\mathsf T}\mathrm{D}, \mathrm{DSD}^{\mathsf T}, \mathrm{DD}^{\mathsf T}\mathrm{S}$ — i.e., sparse matmul in transposed and non‑transposed order.

### Kernel engineering (why it's fast)
- **128×128 block size.** Benchmarking CUTLASS tiles showed 128×128 matches or beats all others on A100; MoE blocks (rows = tokens/expert in the thousands, cols = `ffn_hidden_size` 1024–8192) are coarse enough to hit high throughput. They extended CUTLASS to block‑sparse.
- **Hybrid Blocked‑CSR‑COO** sparse format: BCSR for cheap row iteration (DSD/DDSᵀ) plus explicitly materialised **row indices** per nonzero block so SDD threadblocks can find their output coordinates without launching wasted blocks (the metadata is negligible: 1 index per 16 384 values in a 128×128 block).
- **Transpose indices.** Rather than physically transposing the sparse matrix for the backward pass, store a secondary index (like a database secondary index) giving each nonzero block's offset in transposed order — efficient transposed iteration with no data copy.
- **Routing/permutation:** pad each expert's token group to a multiple of 128 inside fused permutation kernels; build the block‑sparse topology + transpose metadata once per layer in a custom CUDA kernel.

### Memory effect
Padding‑based methods (Tutel) blew up activation memory, forcing 2×–8× smaller micro‑batches for MoE‑XS→Medium; MegaBlocks keeps the micro‑batch large → better hardware utilisation. The paper explicitly names **reducing MoE weight memory** as the next frontier (motivating Parts D/E).

```mermaid
flowchart TD
    X["tokens (num_tokens × hidden)"] --> RT["router → indices, weights"]
    RT --> TOP["make block-sparse topology<br/>(variable rows per expert)"]
    TOP --> PAD["padded_gather: group by expert,<br/>pad each group to ×128"]
    PAD --> SDD["SDD: layer-1 GEMM (block-diagonal sparse output)"]
    SDD --> ACT["activation (GELU)"]
    ACT --> DSD["DSD: layer-2 GEMM"]
    DSD --> SCAT["padded_scatter: un-permute"]
    SCAT --> MUL["× router weights"]
    MUL --> Y["output (no tokens dropped, no waste)"]
```

**Where it's used:** Mixtral cites MegaBlocks for single‑GPU efficiency; OLMoE adopts dropless routing; vLLM/SGLang fused kernels descend from the same "permute → grouped GEMM → un‑permute" lineage.

---

## B.2 SGLang Fused‑MoE — *Efficient MoE Align & Sort design* (Lei Wang / yiakwy‑xpu‑team, 2025)

**One‑line:** the **MoE Align & Sort** stage — radix‑sort tokens by expert ID into *block‑aligned* segments so Grouped GEMM can stream them — re‑engineered as a single multi‑block CUDA kernel for up to **256 experts**, giving **3× (A100/H200)**, **10× (MI100)**, **7× (MI300X/A)** over the previous implementation.

### What "Align & Sort" is and why it exists
Before the expert GEMMs, you must reorder the token‑to‑expert map so all tokens for expert $e$ sit contiguously. This is a **radix sort by expert ID**. Crucially, Grouped GEMM wants each expert's segment **aligned to the GEMM block size** (so a tile never straddles two experts). Plain `cub::DeviceRadixSort` (as in FasterTransformer) does the sort but **cannot align**; MegaBlocks‑style permute does the grouping; SGLang's contribution is making the *aligned* sort fast.

### The algorithm (D‑C‑P), and the bug it fixed
The original SGLang kernel split align & sort into **2 launches** — (1) alignment/offset computation in a *single* block, (2) placement in *multiple* blocks — and the single‑block phase 1 cost 33×10⁴ cycles vs 8×10⁴ for phase 2: a serial bottleneck at 256 experts (issue #2732). The redesigned kernel runs concurrent multi‑block execution in three sections:

1. **Distributed concurrency counting** — count tokens per expert across blocks.
2. **Computing cumsum** — parallel *unaligned* local cumsum (load‑balanced to `kElementsPerThr=16` per thread, ~30% faster) → block‑wise reduction of partial cumsums in SRAM fragments (`16×16×FRAGS_PER_BLOCK`) → **align** the global cumsum to the block size → store offsets.
3. **Parallel placement** — scatter each token to its aligned slot using the offsets.

On‑chip cost dropped from 41×10⁴ to **20×10⁴** cycles. The kernel uses ~5 kB LDS and 52 VGPR/48 SGPR with no spills, fully concurrent for `MAX_EXPERT_NUMBER=256`.

### Hardware‑specific craft
- **AMD CDNA3 (MI300X/A) is multi‑die.** Synchronisation *across XCDs* (accelerator dies) via L2 is expensive. Strategy: keep grid size a multiple of #XCDs (8 for MI300X, 6 for MI300A), exploit L2 locality, avoid cooperative‑launch L2 pressure. `warpSize=64` on CDNA3 (vs 32 on NVIDIA) changes the reduction layout (1 warp loads/1 computes on AMD vs 2/1 on NVIDIA).
- **Roofline:** the kernel is **memory‑bound** (it moves indices, not flops), so coalescing and cache behaviour dominate.
- **Fusion frontier:** CK and AITER fuse `per_group_token_quant` (online FP8) + MoE sort + Grouped GEMM into one pipeline (count → offsets → placement folded into the GEMM pipeliner). NVIDIA H100/H200 can do on‑chip **SM↔SM** shuffles that CDNA3 cannot, so the optimal data‑layout strategy differs by vendor.

### Ecosystem comparison (from the same article)
| Stack | MoE sort approach |
|---|---|
| FasterTransformer | `cub::DeviceRadixSort` + `permute`; fusion limited to topk‑gating‑softmax |
| Megatron | FasterTransformer‑style + `unpermute` for training gradients |
| **vLLM** | Fused‑MoE originally contributed by **DeepSeek**, refined by AnyScale + SGLang (see B.3) |
| **SGLang** | Triton‑first (day‑0 DeepSeek‑V3 support, Dec 2024) → optimised CUDA align&sort |
| CK / AITER (AMD) | fuse sort into Grouped GEMM; AITER's asm Grouped GEMM ≈ 3× |

```mermaid
flowchart TD
    M["token→expert map (topk gating, +bias for DeepSeek)"] --> C["1. Distributed counting: tokens per expert per block"]
    C --> L["2a. Parallel unaligned local cumsum (16 elems/thread)"]
    L --> RD["2b. Block-wise reduction in SRAM fragments"]
    RD --> AL["2c. ALIGN global cumsum to GEMM block size"]
    AL --> ST["2d. Store offsets"]
    ST --> P["3. Parallel placement → tokens sorted & block-aligned"]
    P --> GG["Grouped GEMM: per-expert FFN over its aligned segment"]
    GG --> O["combine / un-permute"]
```

---

## B.3 vLLM Fused‑MoE Modular Kernel (vLLM design doc)

**One‑line:** vLLM factors the entire fused‑MoE path into **two pluggable abstract stages** so any *dispatch/communication* strategy can be mixed with any *expert‑GEMM* strategy (Triton, DeepGEMM, CUTLASS, batched) and any quantization — a software‑engineering answer to the combinatorial explosion of MoE kernels.

### The two interfaces
- **`FusedMoEPrepareAndFinalize`** — owns the *boundary* of the MoE op:
  - `prepare()` = input‑activation **quantization** + **All2All dispatch** (route tokens to expert‑owning ranks).
  - `finalize()` = **All2All combine** + optionally the TopK **weight application & reduction**.
  - `prepare_no_receive()` (optional) returns a *receiver callback* so the engine can **interleave other work with the dispatch all‑to‑all** (overlap; cf. DeepSeek DualPipe, C.5).
- **`FusedMoEPermuteExpertsUnpermute`** — owns the *core* op: `permute → matmul → act_mul → (optional quant) → matmul → unpermute` (i.e., the Grouped GEMM, possibly doing weight application itself).

### Where does TopK weight+reduce happen?
It can live in *either* stage. To make that flexible, a `TopKWeightAndReduce` object is returned by `FusedMoEPermuteExpertsUnpermute.finalize_weight_and_reduce_impl()`:
- returns `TopKWeightAndReduceNoOp` if the experts stage already did it;
- returns `TopKWeightAndReduceContiguous / NaiveBatched / Delegate` to hand the job to `finalize()`.

`FusedMoEModularKernel` is the bridge that wires a chosen prepare/finalize with a chosen experts implementation and manages scratch buffers (`_allocate_buffers`). Activation formats (`Standard` vs `BatchedExperts = (num_experts, max_tokens_per_expert, hidden)`), quant types, and quant formats must be *compatible* across the two halves — the doc ships a table of kernel "families" that work together (e.g., a Triton/DeepGEMM dispatcher selects by shape + quant params).

```mermaid
flowchart LR
    IN["routed tokens + topk weights"] --> PF1["PrepareAndFinalize.prepare()<br/>quantize + All2All DISPATCH"]
    PF1 --> EXP["PermuteExpertsUnpermute.apply()<br/>permute → GEMM → act → GEMM → unpermute"]
    EXP --> WR{"TopKWeightAndReduce<br/>where?"}
    WR -- "in experts" --> PF2["PrepareAndFinalize.finalize()<br/>All2All COMBINE"]
    WR -- "in finalize" --> PF2b["finalize(): weight+reduce, then All2All COMBINE"]
    PF2 --> OUT["MoE output"]
    PF2b --> OUT
```

**Why it matters for hardware:** the same model can be served with PPLX kernels, DeepEP high‑throughput (prefill) or low‑latency (decode), or NCCL‑EP, simply by swapping the `PrepareAndFinalize` implementation — without touching the expert‑GEMM. This is the mechanism behind the deployment knobs in C.2.

---

## B.4 The Grouped‑GEMM principle (synthesis of B.1–B.3)

All three of the above implement the same pipeline; they differ in *which* link they optimise:

```mermaid
flowchart LR
    A["Route<br/>(topk gate)"] --> B["Align & Sort<br/>(SGLang B.2)"]
    B --> C["Permute / Dispatch<br/>(vLLM prepare, B.3)"]
    C --> D["Grouped / Block-sparse GEMM<br/>(MegaBlocks B.1, DeepGEMM)"]
    D --> E["Un-permute / Combine<br/>(vLLM finalize, B.3)"]
    E --> F["Weighted reduce"]
```

- **Arithmetic‑intensity rule:** the per‑expert GEMM must see *enough* tokens (large $M$) to be compute‑bound. Hence MoE serving maximises batch size and uses many groups — but in **decode** ($M\approx 1$) the GEMM is hopelessly memory‑bound, which is why decode optimisation shifts to Parts D/E (caching, offloading, quantization) rather than better GEMMs.
- **No‑drop, no‑pad** is the modern default (MegaBlocks, OLMoE), replacing capacity‑based dropping (GShard/Switch) on GPUs.

---

<a name="part-c"></a>
# Part C — Distributed Deployment & Parallelism

When a model is too big for one GPU (the common MoE case), you must split it. *How* you split it determines memory use, communication volume, and latency. This part covers the parallelism taxonomy, then the two production serving stacks (vLLM, SGLang) and DeepSeek's own system, and finally the overlap techniques that hide the resulting communication.

## C.1 The parallelism taxonomy for MoE

| Strategy | What is split | Communication | MoE relevance |
|---|---|---|---|
| **Data Parallel (DP)** | the *batch* (weights replicated) | grad all‑reduce (train); none (infer) | replicates experts → huge memory for MoE |
| **Tensor Parallel (TP)** | individual weight matrices (intra‑layer) | all‑reduce per layer | splits each expert; replicates KV cache |
| **Pipeline Parallel (PP)** | layers across stages | point‑to‑point activations | orthogonal to MoE; bubbles |
| **Expert Parallel (EP)** | the *experts* across devices | **all‑to‑all** dispatch + combine | the native MoE strategy |
| **DP Attention** | KV cache partitioned across DP ranks via all‑to‑all | all‑to‑all | avoids KV duplication for MLA models |

**Expert Parallelism (EP)** is DP + model‑parallel hybrid: attention and the router are *replicated* (data‑parallel), but each device holds **only a subset of experts**. Per MoE layer the flow is: `gate routing → input encode (group tokens of same expert into contiguous memory for a big GEMM) → All‑to‑All dispatch → expert GEMM → All‑to‑All combine → output decode`. The two all‑to‑alls are **synchronisation barriers** — the heart of MoE's distributed‑systems difficulty.

```mermaid
flowchart TD
    subgraph G0["GPU 0 (experts 1,2)"]
      A0["attention + router (replicated)"]
    end
    subgraph G1["GPU 1 (experts 3,4)"]
      A1["attention + router (replicated)"]
    end
    subgraph G2["GPU 2 (experts 5,6)"]
      A2["attention + router (replicated)"]
    end
    A0 --> S["All-to-All DISPATCH (barrier 1)"]
    A1 --> S
    A2 --> S
    S --> E0["GPU0 runs experts 1,2 on its tokens"]
    S --> E1["GPU1 runs experts 3,4"]
    S --> E2["GPU2 runs experts 5,6"]
    E0 --> C["All-to-All COMBINE (barrier 2)"]
    E1 --> C
    E2 --> C
    C --> O["next layer"]
```

**The EP failure mode:** if routing is skewed (and it is — see Mixtral locality, HARMoEny), the GPU holding the popular experts does all the work while the rest idle at the barrier (up to 82–86% idle in HARMoEny's measurements). The fixes are *redundant/replicated experts* (DeepSeek, vLLM EPLB), *capacity limits* (GShard/Switch), and *dynamic token rebalancing* (HARMoEny, D.2).

---

## C.2 vLLM — Expert‑Parallel deployment (vLLM docs)

**One‑line:** vLLM exposes EP as a set of serving flags layered on **Data‑Parallel Attention**, with pluggable all‑to‑all backends, a load balancer (EPLB), redundant experts, and prefill–decode disaggregation — the production realisation of B.3's modular kernel.

### Key mechanisms
- **DP Attention for MLA models.** For DeepSeek‑V2/V3/R1, Kimi etc., TP would *replicate* the (already‑compressed) KV cache. Instead **Data‑Parallel Attention partitions the KV cache across GPUs and uses all‑to‑all**, recommended at high concurrency (≥512 requests). Experts are sharded across `tensor_parallel_size × data_parallel_size` ranks.
- **All‑to‑All backends (swap the `PrepareAndFinalize`):** `naive`, `pplx` (PPLX kernels), **`deepep_high_throughput`** (prefill), **`deepep_low_latency`** (decode), `allgather_reducescatter` (e.g. ROCm), and `nccl_high_throughput / nccl_low_latency`. Paired with **`VLLM_USE_DEEP_GEMM=1`** for FP8 Grouped GEMM.
- **EPLB — Expert‑Parallelism Load Balancer.** Tracks the last *N* engine steps (`--eplb-window-size`), rebalances every *M* steps (`--eplb-step-interval`), and supports **`--num-redundant-experts`** (e.g. 32 at large scale) so the hottest experts are replicated and always available.
- **PD disaggregation.** Separate prefill instances (`deepep_high_throughput`) from decode instances (`deepep_low_latency`) for independent scaling and tight TTFT/ITL SLAs.
- **Dual Batch Overlap (DBO)** + elastic EP are in‑flight features that overlap compute with the all‑to‑all (cf. C.5).

Example (DeepSeek‑V3 across 2 nodes, low‑latency decode mode):
```
# Node 1 (primary)
VLLM_ALL2ALL_BACKEND=deepep_low_latency VLLM_USE_DEEP_GEMM=1 \
vllm serve deepseek-ai/DeepSeek-V3-0324 \
  --tensor-parallel-size 1 --enable-expert-parallel \
  --data-parallel-size 16 --data-parallel-size-local 8 \
  --data-parallel-address <node1-ip> --data-parallel-rpc-port 13345 \
  --api-server-count=8
# + EPLB: --enable-eplb --eplb-window-size 1000 --eplb-step-interval 3000 --num-redundant-experts 32
```

```mermaid
flowchart LR
    REQ["requests"] --> API["API servers (×N)"]
    API --> DP["DP ranks: attention + router replicated,<br/>KV cache partitioned (DP attention)"]
    DP --> A2A["All2All backend<br/>(deepep_high_throughput / low_latency / pplx / nccl)"]
    A2A --> EP["Expert shards across TP×DP ranks"]
    EP --> EPLB["EPLB: track load, replicate hot experts (num_redundant_experts)"]
    EPLB --> COMB["All2All combine + DeepGEMM FP8"]
    COMB --> OUT["tokens"]
```

---

## C.3 SGLang — serving runtime (sgl-project docs + MoE Align&Sort)

**One‑line:** a serving engine that co‑designs a frontend DSL with a backend runtime; for MoE its distinctive assets are **RadixAttention** (automatic KV prefix caching), **DP attention + MLA kernels** for DeepSeek, **fused‑MoE align/sort** (B.2), and large‑scale **PD‑disaggregated EP**.

### Components relevant to MoE inference
- **RadixAttention.** KV cache is stored in a **radix tree (compressed prefix tree)** with **LRU eviction**, giving automatic, fine‑grained **prefix sharing** across requests. It lowers memory (share KV → bigger batch → higher throughput) and cuts prefill compute/first‑token latency. (Contrast vLLM's PagedAttention fixed blocks.)
- **Zero‑overhead CPU scheduler, continuous batching, chunked prefill, paged (token) attention** — keep the GPU saturated; **prefill–decode disaggregation** built in.
- **DeepSeek‑specific:** MLA throughput optimisations, MLA‑optimised kernels, **data‑parallel attention**, **multi‑token prediction**, **DeepGEMM**; **day‑0 DeepSeek‑V3 support** (Dec 2024). The fused‑MoE align/sort of B.2 lives here.
- **HiCache** multi‑tier memory management; **EAGLE** speculative decoding; **structured outputs** via compressed FSM / xGrammar; **quantization** FP8/INT4/AWQ/GPTQ; parallelism across **tensor/pipeline/expert/data**.
- **Proven scale:** LMSYS reproduced near‑DeepSeek throughput (≈52.3k input / 22.3k output tok/s/node) on 12×8 H100 with PD disaggregation + large‑scale EP + EPLB + simulated MTP.

```mermaid
flowchart TD
    REQ["request"] --> FE["Frontend / API server (OpenAI-compatible)"]
    FE --> SCH["Zero-overhead scheduler (radix-tree aware)"]
    SCH --> RA["RadixAttention: prefix-shared KV cache (LRU)"]
    RA --> BAT["continuous batching + chunked prefill"]
    BAT --> MLA["MLA kernels + DP attention (DeepSeek)"]
    MLA --> FM["Fused MoE: align&sort (B.2) → Grouped GEMM (DeepGEMM)"]
    FM --> SPEC["EAGLE / MTP speculative decode"]
    SPEC --> OUT["tokens"]
```

---

## C.4 DeepSeek‑V3 inference system (cross‑reference A.5.7)

Covered in detail in **A.5.7**. In the deployment taxonomy of this part, DeepSeek's system is the canonical **PD‑disaggregated, cross‑node EP** design: **EP32+DP32** (prefill, 32 redundant experts, dual‑microbatch overlap) and **EP144+DP144 / EP320** (decode, 5‑stage attention pipeline). It is the reference that vLLM (C.2) and SGLang (C.3) reproduce with EPLB + DeepEP + DP attention.

---

## C.5 Communication–computation overlap (the cross‑cutting lever)

The all‑to‑all barriers (C.1) are pure overhead unless hidden behind compute. Every serious MoE system overlaps them:

- **DeepSeek DualPipe / dual‑microbatch** (A.5.5): while micro‑batch A does MLA/MoE compute, micro‑batch B does dispatch/combine; bubble $\approx(\tfrac{PP}{2}-1)(F\&B+B-3W)$. Online, MLA and MoE are decoupled into stages so one µb's compute overlaps the other's communication.
- **vLLM `prepare_no_receive` + Dual Batch Overlap** (B.3, C.2): the dispatch all‑to‑all returns a receiver callback so other work proceeds meanwhile.
- **ScMoE (shortcut‑connected EP)** [survey‑adjacent]: a shortcut connection decouples the communication dependency so dispatch/combine can overlap with *more* computation than a vanilla layer allows; also enables overlapping expert *migration* for offloaded inference.
- **General rule:** as long as the **compute‑to‑communication ratio** is held constant, fine‑grained experts can scale across nodes with **near‑zero added all‑to‑all overhead** — the load‑bearing assumption behind DeepSeek's scaling.

```mermaid
flowchart LR
    subgraph T["time →"]
      direction LR
      MBA1["µb-A: compute MLA/MoE"] --> MBA2["µb-A: combine"]
      MBB1["µb-B: dispatch"] --> MBB2["µb-B: compute"]
    end
    MBA1 -. overlaps .- MBB1
    MBA2 -. overlaps .- MBB2
```

---

<a name="part-d"></a>
# Part D — Memory‑Management Methods  *(requested dedicated section)*

This part collects the methods whose primary goal is **fitting and moving the model's parameters and KV cache efficiently**, given that MoE inference (especially decode) is fundamentally **memory‑bandwidth‑bound** (§1.5). Profiling of offloaded MoE confirms most inference time is **host↔device data movement**, not expert compute. The levers are: balance the load so memory traffic is even (D.2), offload/stream weights (D.3, D.5–D.6), shrink the KV cache (D.4), and shrink the weights (D.5).

## D.1 Why MoE inference is memory‑bound — the arithmetic‑intensity argument

Arithmetic intensity = FLOPs ÷ bytes moved. In **decode**, a single token activates $k$ experts; to process *one* token each expert's weight matrix ($\sim P_{\text{exp}}$ bytes) is read from memory to do $O(P_{\text{exp}})$ flops → intensity $\approx O(1)$ → the GPU's matmul units starve while the memory bus is the bottleneck. Quantising weights from 16‑bit to 3/4/2‑bit *proportionally* reduces bytes moved and *raises* intensity, pushing the kernel back toward compute‑bound — this is why quantization (D.5) is the highest‑leverage decode optimisation. The same logic makes **offloading** viable: if you must read each expert from somewhere, reading from CPU/SSD only adds latency you can try to *hide* (prefetch) rather than changing the fundamental traffic.

```mermaid
flowchart LR
    A["Roofline"] --> B["decode MoE: low intensity → MEMORY-BOUND"]
    A --> C["prefill MoE: high intensity → COMPUTE-BOUND"]
    B --> D["fix: quantize weights (D.5),<br/>balance traffic (D.2),<br/>prefetch/overlap (D.3,E)"]
    C --> E["fix: better Grouped GEMM (Part B)"]
```

---

## D.2 HARMoEny — *Efficient Multi‑GPU Inference of MoE Models* (Doucet, Sharma, de Vos, Pires, Kermarrec, Balmau, EPFL/McGill, 2025)

**One‑line:** kill EP **load imbalance** at inference with two simple, *profiling‑free*, on‑the‑fly techniques — **dynamic token redistribution** to underutilised GPUs + **asynchronous expert prefetching** — yielding **+37–70% throughput**, **−34–41% time‑to‑first‑token**, and **up to 84% less GPU idle** vs the next‑best baseline.

### The problem (quantified)
Expert popularity is **skewed and dynamic**: on QWEN layer 0 just 3 experts get ~19% of tokens; by the last layer 3 experts get ~60%, and the skew *shifts between batches* with prompt domain. Under static placement (DeepSpeed round‑robin) the GPU with the hot experts works while GPUs 1–7 idle ≥82% of the time. The authors' key empirical finding: with balanced load the all‑to‑all is only **~2% of execution time** — so **imbalance, not synchronisation, is the real cost**. Profiling‑based placement (ExFlow integer programming) can't keep up: ~8.5 min to re‑plan for Switch, 45 min for QWEN, while a batch takes ~289 ms.

### Mechanism 1 — load‑aware token scheduler (greedy rebalance)
Each MoE forward: (1) router produces `m_expert`; (2) GPUs exchange a tiny (~4 kB) **metadata** summary so every GPU computes the *same* global token→GPU→expert schedule in parallel (no extra sync); (3) build naive schedule $S_{\text{initial}}$ then **rebalance**. The greedy `REBALANCE` repeatedly moves tokens from the most‑loaded GPU $g_{\max}$ to the least‑loaded $g_{\min}$:
$$
t_{\text{avg}} = \big\lfloor \tfrac{1}{|G|}\textstyle\sum S\big\rfloor,\qquad
t_s = \min\!\big(t_{\text{move}},\; t_{\text{avg}} - t_g[g_{\min}]\big),
$$
moving $t_s$ tokens of the heaviest expert $e_{\max}$ from $g_{\text{from}}$ to $g_{\min}$, stopping when the move size falls below a threshold $q$ (sized so the transfer cost overlaps token compute). Result: near‑uniform tokens/GPU across datasets.

### Mechanism 2 — asynchronous expert prefetching
If rebalancing sends tokens for an expert to a GPU that doesn't hold it, HARMoEny **prefetches that expert's weights from system → GPU memory, overlapped with computation**; eviction is a cheap overwrite. Together the two mechanisms eliminate the idle time without any offline profiling and adapt instantly to skew changes.

```mermaid
flowchart TD
    R["router → m_expert (per GPU)"] --> MD["exchange ~4kB metadata → global view m_all"]
    MD --> S0["initial schedule S_initial (naive)"]
    S0 --> RB["REBALANCE: move t_s tokens from g_max → g_min (greedy, threshold q)"]
    RB --> SC["All-to-All scatter (balanced)"]
    SC --> PF["async PREFETCH missing expert weights (overlap with compute)"]
    PF --> EX["expert compute on balanced tokens"]
    EX --> GA["All-to-All gather + reconstruct order"]
    GA --> O["output"]
```

**Position:** HARMoEny is the *dynamic* counterpart to DeepSeek/vLLM **redundant experts** (which are static/periodic). It treats MoE serving as a **datacenter scheduling** problem (prefetch + rebalance) and is the cleanest example of "balance the memory traffic."

---

## D.3 Expert offloading (Mixtral‑offloading, MoE‑Infinity, and the cache/prefetch family)

**Idea:** keep only non‑expert params + a *cache* of hot experts in GPU VRAM; keep the rest in CPU RAM/SSD; stream activated experts over PCIe on demand. This is what lets a 671 B model "run on one A100" (with latency cost).

- **Cache policies:** Mixtral‑offloading uses **LRU** (exploits temporal locality — consecutive tokens reuse experts); MoE‑Infinity uses **LFU** (exploits the long‑tail popularity). Both suffer **low hit rates** under tight VRAM (ProMoE: <50%), so the misses dominate latency.
- **Prefetch policies:** predict next‑layer experts from the *current* layer's activations (residual streams are highly similar across adjacent layers) and load them during this layer's compute (Pre‑gated MoE, AdapMoE — see E.3/E.4). Prediction accuracy can exceed 80%, but loading often **exceeds** compute time (e.g. 165 ms load vs 57 ms compute) so only ~35–49% of transfer hides.
- **The unsolved tension:** cache size ↑ → hit rate ↑ but VRAM ↑; this is exactly what MoEpic (E.2) attacks by caching *partial* experts.

```mermaid
flowchart TD
    VRAM["VRAM: non-expert params + hot-expert CACHE (LRU/LFU)"] --> HIT{"activated expert cached?"}
    HIT -- hit --> RUN["run expert (no transfer)"]
    HIT -- miss --> LOAD["stream expert from CPU RAM/SSD over PCIe"]
    LOAD --> RUN
    PRED["predict next-layer experts from current activations"] --> PRE["prefetch (overlap with compute)"]
    PRE --> VRAM
```

---

## D.4 KV‑cache compression — MLA (DeepSeek), and why DP‑attention exists

Although KV cache is an *attention* cost, it competes with experts for the same VRAM and is a first‑order memory problem at long context. **MLA** (A.5.3) caches only a low‑rank latent $c^{KV}_t\in\mathbb{R}^{d_c}$ (+ a small RoPE key) instead of full per‑head K/V — a large KV reduction at MHA‑level quality. Because the cached object is already small, replicating it under TP is wasteful, so vLLM/SGLang add **Data‑Parallel Attention** (C.2/C.3) to *partition* the KV cache across ranks via all‑to‑all. SGLang's **RadixAttention** (C.3) is the complementary lever: **share** KV prefixes across requests so total KV memory drops and batch size rises.

---

## D.5 Quantization (FP8 / INT4 / AWQ / GPTQ; low‑bit expert compression)

The most direct memory lever — fewer bits per weight → fewer bytes to move (raising decode arithmetic intensity, D.1) and less VRAM:
- **FP8** (DeepSeek‑V3 training, A.5.5; vLLM `DeepGEMM`; SGLang): ~2× GEMM throughput, ~½ activation memory, with fine‑grained (tile/block) scaling to handle outliers.
- **INT4 / AWQ / GPTQ** (vLLM, SGLang weight quant): 4‑bit weights for deployment; standard for fitting big models on small GPUs.
- **MoE‑specific caution:** MoE is **more sensitive** to aggressive low‑bit quantization than dense models — 2/3‑bit expert quantization slashes transfer cost and pushes the op off the memory‑bound region, but the approximation error can badly hurt accuracy, motivating *low‑rank compensation* and mixed‑precision schemes (survey‑adjacent work). Net guidance: quantize experts more conservatively than dense layers, or pair low‑bit weights with a low‑rank error corrector.

---

## D.6 On‑demand loading, recomputation, and ZeRO‑style offload (training‑time memory)

From the survey's **memory** dimension and DeepSeek's training system:
- **On‑demand weight loading:** load an expert into on‑chip memory only when selected, reducing external‑DRAM bandwidth pressure (the inference version is D.3 offloading).
- **Activation recomputation** (DeepSeek recomputes RMSNorm + MLA up‑projection in backward) and **CPU‑resident EMA/optimizer state** cut peak memory enough to train V3 *without* tensor parallelism.
- **ZeRO‑Offload / DeepSpeed‑MoE** democratise large‑model training by sharding/offloading optimizer state and parameters; **DeepSpeed‑MoE** additionally compresses MoE ~3.7× via PR‑MoE + expert distillation (Part G).

### Memory‑management methods at a glance
| Method | Lever | Phase | Cost |
|---|---|---|---|
| HARMoEny (D.2) | balance memory traffic across GPUs | decode/prefill | tiny metadata exchange |
| Offloading LRU/LFU (D.3) | move experts to CPU/SSD | decode | PCIe latency (hide via prefetch) |
| MLA + DP‑attention (D.4) | shrink + partition KV cache | both | small arch change |
| RadixAttention (D.4) | share KV prefixes | prefill | radix‑tree bookkeeping |
| FP8/INT4/AWQ (D.5) | fewer bytes/weight | both | accuracy risk (esp. MoE) |
| Recompute / ZeRO‑offload (D.6) | trade compute for memory | train | extra FLOPs / transfers |

---

<a name="part-e"></a>
# Part E — Edge & Resource‑Constrained Deployment  *(requested dedicated section)*

Edge deployment (single consumer GPU, PC, workstation, on‑prem server, even smartphones) makes the memory problem acute: you *cannot* hold all experts in VRAM and you *cannot* spread them over a datacenter. The dominant paradigm is **expert offloading with prediction‑driven prefetching** (a special case of D.3 tuned for one device, where hiding PCIe latency is everything). DeepSeek‑R1 (671 B) offloaded can run on a *single* A100 — but naive offloading can be **~17× slower**, so the research is entirely about closing that gap.

## E.1 The edge problem, formalised

For a model of $L$ layers, $N$ experts/layer, $K$ active, total size $U$, non‑expert size $U_n$, the per‑expert size and load time over PCIe bandwidth $B$ are:
$$
U_e = \frac{U - U_n}{L\,N}, \qquad T^{e}_{\text{load}} = \frac{U_e}{B}.
$$
Per layer you can hide loading only within the **computation window** $T^i_{\text{wind}}$ (attention + others). If $K\cdot T^e_{\text{load}} > T^i_{\text{wind}}$ (the usual case — DeepSeek‑R1 activates 8 experts/layer), some load latency is **exposed** and adds directly to per‑token latency. Two failure modes drive every edge design:
- **cache‑based** (keep some full experts in VRAM): hit rate is low under tight VRAM (33–44% at 20/60 experts cached) → many misses → ~3.8× latency.
- **prefetch‑based** (predict + preload next layer): accuracy ≥80% but only **35–49%** of load hides → exposed remainder hurts.

```mermaid
flowchart LR
    W["computation window T_wind (attention + MoE compute)"] --> Q{"K · T_load ≤ T_wind ?"}
    Q -- yes --> H["fully hidden: edge inference ~ GPU-rich"]
    Q -- no --> E["exposed load latency adds to per-token time"]
    E --> FIX["fixes: split experts (E.2), better predictor (E.4),<br/>quantize experts (D.5), per-layer budget (E.2)"]
```

---

## E.2 MoEpic — *Accelerating MoE Inference with Adaptive Expert Split* (Yan, Liu, Xu, Huang, 2025)

**One‑line:** the strongest edge‑offloading design here — **vertically split each expert into a "top" and "bottom" segment**, *cache the top of hot experts* (so more experts fit) and *prefetch only the bottom* (so less to load), with a divide‑and‑conquer algorithm that sets per‑layer VRAM budget + split ratio. Saves ~½ the GPU cost and cuts latency **37.5–65.7%** vs baselines.

### The two ideas
1. **Expert split (ratio $\theta$).** Each expert is cut into a top fraction $\theta$ (statically cached) and a bottom fraction $1-\theta$ (dynamically prefetched). Two wins:
   - *More cacheable experts* under a fixed VRAM budget → higher **hit rate** (since you store only $\theta$ of each).
   - *Less to fetch* for hot experts (only the bottom) → shorter load → more fits in the compute window. Plus the cached **top can be computed before the bottom arrives**, extending the window. Degenerates to pure prefetch at $\theta{=}0$ and pure cache at $\theta{=}1$; the sweet spot was ~$\theta{=}0.4$ (37.97–48.67% faster than either extreme).
2. **Speculative prefetcher.** Exploiting residual‑stream similarity across adjacent layers, feed layer $i$'s activation $h^i$ into layer $i{+}1$'s router to predict its experts, then prefetch them (bottom‑only if top cached) during layer $i$'s compute; for the first layer use the previous token's last‑layer activation (AdapMoE‑style).

### Priority‑based cache (LCP)
A single metric blending LFU (long‑tail popularity, frequency $\mu$) and LRU (temporal locality, recency via interval $v$):
$$
\mathbb{P}_{i,j} = \mu_{i,j}\cdot \rho^{\,v_{i,j}/\omega},\qquad \rho\in(0,1),\ \omega=\text{window}.
$$
Evict the lowest‑priority segment on a miss. LCP beat RND/LFU/LRU at every cache size (e.g. +1.5/+5.8% over LRU/LFU at 30 cached).

### Cache configurator (per‑layer budget + split ratio)
VRAM is shared across layers; uniform allocation is sub‑optimal because head/tail layers have **low prediction accuracy** and some layers have **low hit rates**, needing more budget. MoEpic formulates this as an optimisation over per‑layer budgets and split ratios (objective: minimise exposed latency given $B$, VRAM $V$, profiled $T^{att}_{\text{comp}}, T^{moe}_{\text{comp}}$, window $T^i_{\text{wind}}$) and solves it with a **divide‑and‑conquer fixed‑point iteration**.

```mermaid
flowchart TD
    H["layer i activation h^i"] --> PRED["router_{i+1}(h^i): predict next-layer experts"]
    PRED --> PF["prefetch BOTTOM segments (or full if not cached), overlap with compute"]
    subgraph VRAM
      TOPC["cached TOP segments of hot experts (ratio θ)"]
      BUF["bottom-segment buffer"]
    end
    PF --> BUF
    TOPC --> COMPT["compute TOP early (before bottom arrives)"]
    BUF --> COMPB["concat top+bottom → expert output"]
    COMPT --> COMPB
    CFG["Cache Configurator: per-layer V budget + θ (D&C fixed-point)"] --> TOPC
    LCP["LCP priority P = μ·ρ^(v/ω): evict lowest"] --> TOPC
    COMPB --> O["layer output"]
```

**Why it's the edge state‑of‑the‑art here:** it is the only method that breaks the cache‑size/hit‑rate tension by caching *fractions* of experts, and it *jointly* tunes memory layout to the device's compute speed and PCIe bandwidth.

---

## E.3 Pre‑gated MoE, EdgeMoE, SE‑MoE (the offloading‑for‑edge lineage)

From the efficient‑training/inference surveys, the canonical edge systems keep only essential non‑expert + active‑expert params in GPU HBM and offload the rest to CPU/SSD, with prediction + prefetch to overlap transfers:
- **Pre‑gated MoE** (Hwang et al., 2024): modifies the architecture so each layer's attention output feeds the *next* layer's router (a "pre‑gate"), and fine‑tunes that router for accurate **next‑layer expert prediction** → preload before the experts are needed.
- **EdgeMoE** (Yi et al., 2023): targets smartphones/edge devices; expert‑selection forecasting + prefetching + holding only active experts in fast memory.
- **SE‑MoE** (Shen et al., 2022): retains non‑expert + active‑expert parameters in HBM, offloads inactive parameters to CPU memory/SSD, overlapping parameter access with compute.
- **EP for edge caveat:** EP distributes experts across devices, but a *single* edge device still hits storage limits — hence offloading, not EP, is the edge tool.

```mermaid
flowchart LR
    ATT["layer i attention output"] --> PG["Pre-gate: next-layer router prediction"]
    PG --> PRE["prefetch predicted experts CPU/SSD → HBM"]
    PRE --> HBM["HBM: non-expert + active experts only"]
    HBM --> RUN["run layer i+1 experts (transfer hidden behind compute)"]
    INACT["inactive experts"] --> SSD["CPU RAM / SSD"]
    SSD -. on demand .-> HBM
```

---

## E.4 Speculative prefetching & activation similarity (the common engine)

The trick shared by MoEpic, Pre‑gated MoE, AdapMoE, ProMoE: **adjacent layers' residual activations are highly similar**, so the next layer's routing can be predicted *one layer early* from the current activation, giving a full layer's worth of compute to hide the transfer. Accuracy is high (>80%) but not perfect, so designs add fallbacks (load missing experts while computing available ones) and shrink what must be loaded (MoEpic's bottom‑only; quantization, D.5). The fundamental edge equation stays $K\cdot T^e_{\text{load}}$ vs $T_{\text{wind}}$ (E.1) — every technique either lowers the left side (split, quantize, cache) or raises the right (compute‑first, larger window).

---

<a name="part-f"></a>
# Part F — Educational & Reference Implementations

These two are not performance systems; they are the **on‑ramps** — the minimal code that teaches the abstractions used by everything above, and the one‑command way to actually serve an MoE.

## F.1 Nano‑MoE‑JAX (carrycooldude/Nano‑MoE‑JAX)

**One‑line:** a from‑scratch, **nanoGPT‑style MoE in pure JAX/Flax** — the clearest reference for *what the MoE math actually is*, with no custom CUDA, portable across CPU/GPU/TPU.

### What it implements
A decoder‑only GPT where each block is `LayerNorm → causal MHA → +residual → LayerNorm → MoE layer → +residual`. The MoE layer is the canonical §1.1 construction: a **Router (top‑k gating + softmax)** over $N$ `ExpertFFN`s, output = weighted sum of the top‑k. Components: `ExpertFFN, Router, MoELayer, Attention, TransformerBlock` (`layers.py`); `NanoMoE` + `generate()` (`model.py`). Defaults: `d_model=128, n_layers=4, n_heads=4, d_ff=512, n_experts=4`.

### Hardware‑relevant features (and non‑features)
- **Switch‑style load‑balancing auxiliary loss** for uniform expert use (the A.2 loss).
- **Pure JAX/Flax, fully JIT‑compiled** training/eval steps; **no custom kernels** → relies on XLA, so it is *portable* but does **not** implement the block‑sparse / align‑sort / EP machinery that makes large MoE fast. It is the *dense‑batched* baseline that MegaBlocks (B.1) and SGLang (B.2) exist to beat.
- **Autoregressive generation** with temperature + top‑k sampling.

**Use it to:** internalise routing, gating, the load‑balancing loss, and the active‑vs‑total distinction before reading the systems papers.

```mermaid
flowchart TD
    TOK["tokens → embed + pos"] --> BLK["× N TransformerBlock"]
    subgraph BLK
      LN1["LayerNorm"] --> ATTN["causal MHA"] --> R1["+residual"]
      R1 --> LN2["LayerNorm"] --> MOE["MoE: Router top-k → Expert FFNs → weighted sum"]
      MOE --> R2["+residual"]
    end
    BLK --> HEAD["LayerNorm → Linear head → logits"]
    AUX["Switch load-balancing aux loss"] -.-> MOE
```

## F.2 vLLM Quickstart (vLLM docs)

**One‑line:** the practical entry point — `pip install vllm`, then either an offline `LLM` object or an OpenAI‑compatible server, with **PagedAttention** + **continuous batching** under the hood (and all the MoE knobs of C.2 available as flags).

- **Offline batched inference:** `from vllm import LLM, SamplingParams; llm = LLM(model="..."); llm.generate(prompts, SamplingParams(...))`.
- **Online serving:** `vllm serve <model>` exposes `/v1/completions` and `/v1/chat/completions` (OpenAI‑compatible).
- **Core runtime:** **PagedAttention** (non‑contiguous, paged KV cache → near‑zero fragmentation, large batches), continuous batching, prefix caching, chunked prefill, speculative decoding, quantization (FP8/INT4/AWQ/GPTQ), and the parallelism flags `--tensor-parallel-size`, `--data-parallel-size`, `--enable-expert-parallel` (→ Part C.2 for the full MoE EP story).

```mermaid
flowchart LR
    INSTALL["pip install vllm"] --> CHOICE{offline or server?}
    CHOICE -- offline --> OFF["LLM(model=...).generate(prompts, SamplingParams)"]
    CHOICE -- server --> SRV["vllm serve <model> → OpenAI-compatible API"]
    OFF --> RT["PagedAttention + continuous batching"]
    SRV --> RT
    RT --> MOEFLAGS["MoE flags: --enable-expert-parallel, --data-parallel-size, all2all backend (C.2)"]
```

---

<a name="part-g"></a>
# Part G — Other methods for efficient MoE inference (from the Mu & Lin survey)

The survey *A Comprehensive Survey of Mixture‑of‑Experts: Algorithms, Theory, and Applications* (Mu & Lin, 2025) organises the design space into **gating functions, expert networks, routing strategies, training strategies, and system design (computation/communication/memory)**. Below are the methods *not* already covered above that are relevant to efficient inference.

## G.1 Gating‑function variants (cheaper or better routing)
- **Linear softmax gating** (the default, A.1–A.5): $G(x)=\mathrm{softmax}(\mathrm{TopK}(g(x)+\mathcal{R}_{\text{noise}},k))$. *Order matters for cost*: **TopK‑before‑softmax** skips softmax over all $N$ (cheaper, but needs re‑normalisation); **softmax‑before‑TopK** is statistically cleaner but computes softmax over all experts.
- **Cosine gating** (GMoE): $G(x)=\mathrm{TopK}\big(\mathrm{softmax}(\tfrac{E^\top W x}{\tau\|Wx\|\|E\|})\big)$ — compares input to learned expert embeddings on a hypersphere; better cross‑domain generalisation, temperature $\tau$ controls sharpness.
- **Exponential‑family / Gaussian gating**: analytic gate updates avoiding softmax's nonlinearity and IRLS steps.
- **Soft MoE**: no discrete TopK at all — each "slot" is a *weighted combination of all tokens*, so there is **no token dropping and no non‑differentiable routing** (removes the load‑imbalance problem entirely, at the cost of full‑token mixing). A genuinely different point on the compute/quality curve for inference.

## G.2 Routing‑level strategies (what to route on)
- **Token‑level** (default; MaskMoE restricts rare tokens to a single expert; recurrent routing for long‑range deps; V‑MoE **Batch‑Priority Routing** processes only the top 15–30% most‑important image patches at dense‑level quality → big inference saving).
- **Task‑level** routing (route by task ID): at inference you **load only the experts for the current task**, not all — *less device communication and lower memory*. The most directly inference‑friendly routing scheme.
- **Modality‑level** (Uni‑MoE): per‑modality experts, fewer cross‑modal interference.

## G.3 Expert‑network variants (what the expert is)
- **FFN experts** (default — FFNs are the sparsest, most modular Transformer sublayer).
- **Mixture‑of‑Attention (MoA) / SwitchHead / MoH**: route over *attention heads* (each head an expert), computing only the TopK heads → fewer attention matrices, lower compute/memory; MoH adds shared heads + two‑stage routing and can fine‑tune existing MHA models into MoH.
- **Convolutional MoE (CMoE)**: CNN experts for vision; task‑level decomposition.

## G.4 System‑design methods (computation / communication / memory)
The survey's system section names three dimensions, all already instantiated above:
- **Computation:** uneven workload forces synchronisation (all experts wait for the slowest) → fixes are load balancing (A.1/A.2/A.5), block‑sparse no‑pad compute (B.1), and **task‑level parallelism on Multi‑Chip Modules** (assign experts to distinct compute units/cores).
- **Communication:** dynamic selection makes all‑to‑all volume fluctuate and risks congestion → fixes are node‑limited routing (A.5.4), overlap (C.5), and topology‑aware kernels (A.5.4).
- **Memory:** **on‑demand loading** (load an expert to on‑chip memory only when selected → less DRAM bandwidth pressure) → the inference form is offloading (D.3) and edge split‑caching (E.2).

## G.5 Compression for inference (pruning / merging / distillation / DeepSpeed‑MoE)
- **Expert pruning / merging:** drop or fuse rarely‑used or redundant experts (justified by OLMoE/Mixtral specialisation findings) → fewer total params to store.
- **Distillation:** Switch (A.2) distils a sparse teacher into a dense student (keep ~30% of the gain at ~1/20 params) — the classic "deploy a small dense model" path; DeepSeek‑V3 distils R1's reasoning into V3.
- **DeepSpeed‑MoE:** PR‑MoE (Pyramid‑Residual MoE) + Mixture‑of‑Students expert distillation compress an MoE ~3.7× for inference, paired with an optimised MoE inference engine.

```mermaid
flowchart TD
    SURVEY["MoE design space (Mu & Lin)"] --> GATE["Gating: linear / cosine / Gaussian / Soft-MoE"]
    SURVEY --> ROUTE["Routing level: token / task / modality"]
    SURVEY --> EXPERT["Expert type: FFN / MoA / CMoE"]
    SURVEY --> SYS["System: computation / communication / memory"]
    SURVEY --> COMP["Compression: prune / merge / distill (DeepSpeed-MoE)"]
    ROUTE --> TASKNOTE["task-level → load only current-task experts (inference win)"]
    GATE --> SOFTNOTE["Soft-MoE → no dropping, no discrete routing"]
```

---

<a name="master-table"></a>
# Master comparison table & decision guidance

## Master table — all sources, by what they optimize

| # | Source | Type | Routing | Memory management | Compute optimization | Best for |
|---|---|---|---|---|---|---|
| A.1 | **GShard** | model+system | top‑2, capacity $C{=}2N/GE$ | expert sharding across $D$ devices | einsum dispatch/combine, AllToAll $O(\sqrt D)$, parallel group gating | TPU/XLA training at scale |
| A.2 | **Switch** | model | **top‑1**, capacity factor | store all experts (router $O(d{\cdot}N)$) | selective fp32 router, bf16 elsewhere; distillation | simple, stable large MoE |
| A.3 | **Mixtral 8×7B** | model | top‑2, SwiGLU | 47 B hold / 13 B active; cache via locality | MegaBlocks kernels; EP | open‑weights GPU serving |
| A.4 | **OLMoE** | model | **dropless** top‑8 of 64 | fine‑grained (↑total/active) | no‑drop block‑sparse; z‑loss stability | reproducible fine‑grained MoE |
| A.5 | **DeepSeek‑V3** | model+system | sigmoid top‑8 **+shared**, node‑limited, **aux‑loss‑free** | **MLA** KV compression, FP8, recompute, CPU‑EMA | DualPipe overlap, topology‑aware AllToAll, PD‑disaggregated EP | frontier‑scale efficient MoE |
| B.1 | **MegaBlocks** | kernel | any (dropless) | large micro‑batch (no pad blow‑up) | **block‑sparse** SDD/DSD, BCSR‑COO, transpose idx, 128² | GPU training, no token drop |
| B.2 | **SGLang Align&Sort** | kernel | topk(+bias) | LDS/register‑frugal | multi‑block radix **align**+sort → Grouped GEMM; AMD/NVIDIA tuned | fast dispatch for ≤256 experts |
| B.3 | **vLLM Modular Kernel** | kernel API | any | scratch buffer mgmt | pluggable prepare/finalize × experts; overlap via `prepare_no_receive` | mixing dispatch×GEMM×quant |
| C.2 | **vLLM EP deploy** | serving | any | **DP attention** (partition KV), redundant experts | DeepEP/PPLX/NCCL all2all, DeepGEMM FP8, EPLB, PD‑disagg | production EP serving |
| C.3 | **SGLang runtime** | serving | any | **RadixAttention** KV sharing, HiCache, MLA, DP attn | fused MoE (B.2), DeepGEMM, EAGLE/MTP, PD‑disagg | DeepSeek/MLA serving |
| D.2 | **HARMoEny** | system | any | **async expert prefetch** | **dynamic token rebalance** (greedy, ~4 kB meta) | dynamic skew, multi‑GPU |
| D.3 | offloading (Mixtral‑off/MoE‑Inf) | system | any | **LRU/LFU expert cache** CPU/SSD | prefetch overlap | run big model on few GPUs |
| D.5 | quantization (FP8/INT4/AWQ) | technique | any | fewer bytes/weight | ↑ arithmetic intensity, ×2 FP8 GEMM | memory‑bound decode |
| E.2 | **MoEpic** | edge system | any | **split experts** (cache top, fetch bottom), LCP, per‑layer budget | speculative prefetch, compute‑top‑first | single‑GPU / on‑prem edge |
| E.3 | Pre‑gated/EdgeMoE/SE‑MoE | edge system | pre‑gate predict | offload inactive to CPU/SSD | next‑layer prediction + prefetch | smartphone/PC edge |
| F.1 | **Nano‑MoE‑JAX** | educational | top‑k | none (dense‑batched) | JIT/XLA only | learning the math |
| F.2 | **vLLM Quickstart** | tooling | any | PagedAttention | continuous batching | first deployment |
| G | survey extras | taxonomy | cosine/Soft‑MoE; task‑level | on‑demand load | MoA/MoH; prune/distill (DeepSpeed‑MoE) | design choices |

## Decision guidance — pick by your constraint

```mermaid
flowchart TD
    Q0["What is your bottleneck?"] --> M{memory or compute?}
    M -- "won't fit in VRAM" --> M1{how many devices?}
    M1 -- "one GPU / edge" --> E2["MoEpic / EdgeMoE: split + offload + prefetch (Part E); quantize experts (D.5)"]
    M1 -- "a few GPUs" --> D3["offloading LRU/LFU + prefetch (D.3); quantize (D.5)"]
    M1 -- "a cluster" --> EP["Expert Parallelism + DP attention; EPLB + redundant experts (C.2/C.3)"]
    M -- "fits, but slow" --> P{prefill or decode?}
    P -- "prefill (compute-bound)" --> B1["block-sparse / Grouped GEMM (B.1), high-throughput all2all, align&sort (B.2)"]
    P -- "decode (memory-bound)" --> D5["quantize (D.5), low-latency all2all, MLA/RadixAttention KV (D.4), MTP speculative (A.5.6)"]
    Q0 --> SKEW{load imbalance across GPUs?}
    SKEW -- "static/slow skew" --> RED["redundant/replicated experts (DeepSeek, EPLB)"]
    SKEW -- "dynamic skew" --> HARM["HARMoEny dynamic token rebalancing (D.2)"]
    Q0 --> TRAIN{training a new MoE?}
    TRAIN -- yes --> ARCH["fine-grained + shared experts, aux-loss-free balance (A.5); dropless (A.4/B.1); FP8 + DualPipe (A.5)"]
```

**Rules of thumb distilled from all sources**
1. **Decode is memory‑bound, prefill is compute‑bound** → use *different* kernels/parallelism per phase; PD‑disaggregate (A.5.7, C.2, C.3).
2. **Don't drop tokens** on GPUs — block‑sparse/dropless (B.1, A.4) beats capacity dropping (A.1/A.2).
3. **Balance is worth more than faster all‑to‑all** at inference (HARMoEny: all‑to‑all is ~2% when balanced) → invest in EPLB / redundant experts / dynamic rebalancing.
4. **Shrink the KV cache** (MLA, D.4) and **share it** (RadixAttention) before adding GPUs.
5. **Quantize experts conservatively** — MoE is more low‑bit‑sensitive than dense (D.5).
6. **Fine‑grained + shared experts + aux‑loss‑free balancing** (DeepSeek/OLMoE) is the current best architecture recipe.
7. **For edge, the whole game is hiding PCIe latency** — split experts (MoEpic), predict next‑layer routing, quantize.

---

<a name="conclusion"></a>
# Conclusion

MoE inference is the management of a single deliberate imbalance: **parameters scale with $N$, compute scales with $k$.** Everything in this report follows from that.

- **The architectures (Part A)** progressively tamed the routing/balance problem: GShard's static capacity + automatic sharding → Switch's top‑1 simplicity and selective precision → Mixtral's open SwiGLU SMoE → OLMoE's dropless fine‑grained recipe → **DeepSeek‑V3's co‑designed apex** (fine‑grained + shared experts, *auxiliary‑loss‑free* balancing, MLA, node‑limited routing, FP8, DualPipe, PD‑disaggregated EP).
- **The kernels (Part B)** removed the "ragged batch" tax: MegaBlocks' **block‑sparse dropless** computation, SGLang's **aligned radix sort**, and vLLM's **modular prepare/finalize × experts** abstraction all serve the same **permute → Grouped GEMM → combine** pipeline.
- **The deployment stacks (Part C)** turned **Expert Parallelism** into a product, hiding the all‑to‑all barriers with **redundant experts, DP attention, and compute–communication overlap**.
- **Memory management (Part D)** is the dominant concern for decode and scale: **balance the traffic** (HARMoEny), **offload and prefetch** (LRU/LFU), **compress the KV cache** (MLA + RadixAttention), and **quantize** (FP8/INT4) — all justified by the arithmetic‑intensity roofline.
- **Edge (Part E)** is memory management under a single‑device budget, where **MoEpic's partial‑expert caching** and **prediction‑driven prefetching** (Pre‑gated MoE, EdgeMoE) close the ~17× offloading gap.
- **The survey (Part G)** frames the rest: alternative gates (cosine, **Soft‑MoE** with no dropping), **task‑level routing** (load only current‑task experts), attention‑experts (MoA/MoH), and compression (pruning, distillation, DeepSpeed‑MoE).

The trajectory is clear: **algorithm–kernel–system co‑design**. The biggest wins (DeepSeek‑V3) came not from any single trick but from attacking memory *and* dynamic compute simultaneously, and the open ecosystem (vLLM, SGLang, MegaBlocks) is rapidly turning those research ideas into one‑flag deployment options. The remaining frontiers named across these works — **MoE weight memory** (MegaBlocks), **low‑bit MoE robustness** (D.5), **dynamic‑skew balancing** (HARMoEny), and **edge latency hiding** (MoEpic) — are where the next round of efficiency gains will come from.

---

### Source map
- **GShard** — Lepikhin et al., *Scaling Giant Models with Conditional Computation and Automatic Sharding*, ICLR 2021.
- **Switch Transformer** — Fedus, Zoph, Shazeer, JMLR 2022 (arXiv:2101.03961).
- **Mixtral of Experts** — Jiang et al., 2024 (arXiv:2401.04088).
- **OLMoE** — Muennighoff et al., 2024 (arXiv:2409.02060).
- **DeepSeek‑V3 Technical Report** — DeepSeek‑AI, 2024 (arXiv:2412.19437) + Open‑Source‑Week inference‑system notes.
- **MegaBlocks** — Gale, Narayanan, Young, Zaharia, 2022 (arXiv:2211.15841).
- **MoE survey** — Mu & Lin, *A Comprehensive Survey of Mixture‑of‑Experts*, 2025 (arXiv:2503.07137).
- **HARMoEny** — Doucet et al., 2025 (arXiv:2506.12417).
- **MoEpic** — Yan et al., 2025 (arXiv:2509.08342).
- **Toolkits** — Nano‑MoE‑JAX (github.com/carrycooldude/Nano‑MoE‑JAX); vLLM Fused‑MoE Modular Kernel, Expert‑Parallel deployment, Quickstart (docs.vllm.ai); SGLang (sgl‑project.github.io) + *Efficient MoE Align & Sort* (HuggingFace blog, yiakwy‑xpu‑team).
