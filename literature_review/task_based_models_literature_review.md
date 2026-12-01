# Task-Based Models of the AI Transition: A Literature Review

Dec 1, 2026 · Martin

## Introduction and common notation

The task-based approach has become the workhorse for modelling the macroeconomics of AI. Its central idea: technology does not augment factors uniformly; it reallocates *tasks* between labour and machines. This review traces how that idea evolved, in five strands:

1. the static and dynamic foundations (Zeira; Acemoglu and Restrepo);
2. its embedding in growth theory, where the Baumol bottleneck becomes the central force;
3. models of the transition to AGI, where (almost) all tasks become automatable;
4. compute-based integrated models that tie the automation frontier to AI inputs;
5. distribution, demand and policy.

A final section collects the open questions.

To make the extensions comparable, every model is written in one notation. Where an original paper uses different symbols, the mapping is noted in the text. Time subscripts are dropped when they are not needed.

**Tasks and aggregation.** A unit measure of tasks i ∈ \[0, 1\] (or a shifting interval \[N − 1, N\] when new tasks are created) is combined with constant elasticity σ:

```math
Y = A \left( \int_0^1 y(i)^{\frac{\sigma-1}{\sigma}} \, di \right)^{\frac{\sigma}{\sigma-1}}, \qquad \rho \equiv \frac{\sigma-1}{\sigma} \tag{1}
```

σ < 1 (ρ < 0) means tasks are gross complements ("weak links"); σ → 1 gives the Cobb-Douglas case.

**Task technology.** Each task can be produced by labour and, if it is technically automatable, by capital or AI:

```math
y(i) = \begin{cases} \gamma_K(i)\, k(i) + \gamma_L(i)\, \ell(i) & \text{if } i \le I \quad \text{(automatable)} \\ \gamma_L(i)\, \ell(i) & \text{if } i > I \end{cases} \tag{2}
```

I is the **automation frontier**, and β ≡ I − (N − 1) is the share of tasks that are automatable (β = I on \[0, 1\]).

**Allocation.** Cost minimisation assigns an automatable task to capital if and only if capital is the cheaper way to produce it:

```math
\frac{R}{\gamma_K(i)} < \frac{w}{\gamma_L(i)} \tag{3}
```

**Ideas.** Where technology is endogenous, ideas follow a semi-endogenous law of motion with research input X\_A:

```math
\dot A = \theta\, A^{\phi} X_A^{\lambda}, \qquad \psi \equiv \frac{\lambda}{1-\phi} \tag{4}
```

ψ, the **returns to research**, is the key parameter for whether automating research can produce explosive growth.

| Symbol | Meaning |
| --- | --- |
| Y, A | Output; productivity (TFP) or stock of ideas |
| i, y(i) | Task index; output of task i |
| σ, ρ | Elasticity of substitution between tasks; ρ = (σ − 1)/σ |
| K, L | Capital (incl. AI capital where not separated); labour |
| k(i), ℓ(i) | Capital and labour used in task i |
| γ\_K(i), γ\_L(i) | Task-specific productivity of capital and labour |
| I, N | Automation frontier; frontier of task creation (newest task) |
| β | Share of tasks automatable (or automated) |
| w, R, r | Wage; rental rate of capital; real interest rate |
| s\_L, s\_K | Labour and capital share of income |
| Q, p\_Q | Compute (AI input); price of compute |
| C\_eff = H · S | Effective compute: hardware times software efficiency |
| θ, φ, λ, ψ | Research productivity; knowledge spillover; duplication; returns to research ψ = λ/(1 − φ) |
| Φ(i) | Distribution of tasks over complexity (Korinek and Suh) |
| g\_x | Growth rate of x |
| ϱ, ν | Rate of time preference; inverse elasticity of intertemporal substitution (CRRA) |

## 1. Foundations: tasks as the unit of production

The foundational result is that automation acts through the *extensive* margin of tasks. It raises the capital share and can lower wages, which a factor-augmenting production function cannot produce with σ < 1.

### 1.1 Zeira (1998): automation in a Cobb-Douglas task economy

Zeira's economy is the σ = 1 special case of the common framework. With equal task weights, a share β of tasks produced by capital and capital and labour spread evenly over their tasks (k(i) = K/β, ℓ(i) = L/(1 − β)), output is

```math
\ln Y = \ln A + \int_0^1 \ln y(i)\, di \quad \Rightarrow \quad Y = A \left(\frac{K}{\beta}\right)^{\beta} \left(\frac{L}{1-\beta}\right)^{1-\beta} \tag{5}
```

The automation share β *is* the capital share: s\_K = β. Two implications carry through the later literature:

- **Automation is capital deepening in disguise.** A rise in β raises output per worker by increasing the exponent on capital, not by raising A.
- **Growth requires either β to keep rising or A to grow.** With β constant, the model collapses to a neoclassical growth model.

### 1.2 Autor, Levy and Murnane (2003); Acemoglu and Autor (2011): tasks, skills and comparative advantage

The labour-economics literature split labour by skill and assigned tasks by comparative advantage. With skill groups g ∈ {Low, Medium, High} whose productivities γ\_g(i) satisfy log-supermodularity, the task space is partitioned by thresholds I\_L < I\_H, at which adjacent groups are indifferent:

```math
\frac{w_L}{\gamma_L(I_L)} = \frac{w_M}{\gamma_M(I_L)}, \qquad \frac{w_M}{\gamma_M(I_H)} = \frac{w_H}{\gamma_H(I_H)} \tag{6}
```

Routine-biased technical change automates tasks in the middle of the range, *within* a skill group's interval. That group is displaced to tasks where its comparative advantage is weaker, and its relative wage falls. This explains job polarisation and real-wage declines, which canonical skill-biased technical change cannot. The relevant object for wages is not a factor-augmenting parameter but **which tasks** a technology takes over.

### 1.3 Acemoglu and Restrepo (2018): automation versus new tasks

Acemoglu and Restrepo turn this into a macro framework with general σ, capital accumulation and endogenous technology. Tasks lie on \[N − 1, N\]. Tasks below I are automatable; labour's productivity γ\_L(i) rises in i (labour has a comparative advantage in newer tasks), and γ\_K(i) = 1. When automatable tasks are produced by capital, the common framework gives the reduced form

```math
Y = \left[ (I - N + 1)^{\frac{1}{\sigma}} K^{\frac{\sigma-1}{\sigma}} + \Gamma(N,I)^{\frac{1}{\sigma}} L^{\frac{\sigma-1}{\sigma}} \right]^{\frac{\sigma}{\sigma-1}}, \qquad \Gamma(N,I) \equiv \int_I^N \gamma_L(i)^{\sigma-1} \, di \tag{7}
```

This is a CES whose **share parameters are endogenous**: they are set by the task frontiers I and N, not by fixed technology. The labour share is

```math
s_L = \frac{\Gamma(N,I)\, w^{1-\sigma}}{(I-N+1)\, R^{1-\sigma} + \Gamma(N,I)\, w^{1-\sigma}} \tag{8}
```

The comparative statics define the vocabulary of the field:

- **Displacement effect.** A rise in I removes tasks from labour. It lowers s\_L for any σ, and it can lower w.
- **Productivity effect.** Automation lowers costs on the tasks it takes over, which raises the demand for labour in the remaining tasks. The effect is large only if capital is much cheaper than labour on the marginal task, R/γ\_K(I) ≪ w/γ\_L(I). "So-so" automation (costs barely below the wage) displaces without raising productivity much.
- **Reinstatement effect.** A rise in N creates new labour-intensive tasks and raises s\_L.

In the dynamic version, research is directed either to automation (raising I) or to new tasks (raising N). Writing n ≡ N − I for the measure of tasks left to labour, the stabilising force is that automation lowers the effective cost of labour, which makes further automation less profitable and new tasks more profitable. A **balanced growth path** with constant n and constant factor shares then exists and is stable. If capital becomes cheap enough relative to labour, however, the stable outcome is full automation, n → 0. This boundary case is where the AI literature of Sections 2–4 begins.

## 2. AI as automation in growth models: the Baumol bottleneck

Once automation is embedded in growth theory, the central result is that with σ < 1, growth is governed by the tasks that are *hard* to improve, not by those AI does well. This "weak links" logic explains both the historical constancy of growth and factor shares, and why even rapid AI progress may raise growth only slowly.

### 2.1 Aghion, Jones and Jones (2019): automation of goods production

Aghion, Jones and Jones model AI as the latest stage of a long automation process. With σ < 1, a share β of tasks done by capital and inputs spread evenly, the common framework gives

```math
Y = A\left[\beta^{1-\rho} K^{\rho} + (1-\beta)^{1-\rho} L^{\rho}\right]^{1/\rho} = A\left[(B K)^{\rho} + (C L)^{\rho}\right]^{1/\rho}, \qquad B \equiv \beta^{\frac{1-\rho}{\rho}},\; C \equiv (1-\beta)^{\frac{1-\rho}{\rho}} \tag{9}
```

This is the Zeira economy of Section 1.1 for general σ. The rewriting yields the paper's key insight. Because ρ < 0, a rise in β *lowers* B and *raises* C. Automation is therefore observationally equivalent to **labour-augmenting** technical change, with growth rate

```math
g_C = -\frac{1-\rho}{\rho}\, g_{1-\beta} > 0 \quad \text{when } 1-\beta \text{ shrinks} \tag{10}
```

If the non-automated share 1 − β shrinks at a constant rate, the economy has an asymptotic balanced growth path with a constant capital share. The capital share

```math
s_K = \frac{(BK)^{\rho}}{(BK)^{\rho} + (CL)^{\rho}} \tag{11}
```

need not rise: tasks that are automated become cheap and lose their share of expenditure (Baumol's cost disease). Continuous automation can thus be reconciled with the Kaldor facts. The flip side is the Baumol bottleneck: for fixed β < 1, letting K → ∞ gives Y → A·C·L. Output is bounded by the labour-performed tasks, and growth requires automating an ever-larger share of them. The term goes back to Baumol's (1967) analysis of unbalanced growth, the "cost disease"; the label "Baumol bottleneck" is a later usage in the literature on AI and growth.[^baumol]

### 2.2 Aghion, Jones and Jones (2019): automation of idea production

The same structure applied to research gives the conditions for growth explosions. Let research combine automated and non-automated research tasks in Cobb-Douglas fashion, with a share β\_A automated, and let goods be Y = A K^α L^(1−α):

```math
\dot A = \theta\, A^{\phi} \left(K^{\beta_A} L_A^{1-\beta_A}\right)^{\lambda} \tag{12}
```

On a balanced growth path, g\_K = g\_Y = g\_A/(1 − α) + n. Solving the idea equation for a constant g\_A gives

```math
g_A = \frac{\lambda n}{1 - \phi - \lambda \beta_A / (1-\alpha)} \tag{13}
```

Three regimes follow:

- **β\_A = 0** gives the Jones (1995) result g\_A = ψ·n, with ψ = λ/(1 − φ) as defined in the introduction.
- **Partial automation** raises growth by reducing the denominator, but growth is still pinned down by population growth.
- **When the denominator reaches zero**, i.e. φ + λβ\_A/(1 − α) ≥ 1, there is no balanced growth path. Growth accelerates without bound, and with full automation (β\_A = 1) and φ + λ/(1 − α) > 1 output becomes infinite in finite time, a "Type II" singularity.

The singularity can be stopped by a remaining weak link. If even one essential research task cannot be automated, research is again bounded by labour, as in Section 2.1.

### 2.3 Jones and Tonetti (2026): weak links and growth accounting

Jones and Tonetti calibrate this logic and produce the most detailed quantitative estimate to date. Their key modelling change concerns *where* the gains from automation come from. In each task, human productivity γ\_L(i) grows slowly while machine productivity γ\_K(i) grows fast. A task is switched to machines exactly when the unit costs are equal, so the switch itself produces no level gain. The gain comes from the faster productivity growth of the machine afterwards.

With task prices p(i) = min{w/γ\_L(i), R/γ\_K(i)}, cost shares and aggregate TFP growth follow from the common framework (a Hulten-type identity):

```math
s(i) = \frac{p(i)^{1-\sigma}}{\int_0^1 p(j)^{1-\sigma}\, dj}, \qquad g_{\text{TFP}} = -\int_0^1 s(i)\, g_{p(i)} \, di \tag{14}
```

With σ < 1, tasks whose prices fall quickly (automated tasks) lose cost share. The expenditure share of the automated set,

```math
s_{\text{auto}} = \frac{\int_0^{\beta} p(i)^{1-\sigma}\, di}{\int_0^1 p(i)^{1-\sigma}\, di} \tag{15}
```

shrinks as machine productivity improves. Aggregate growth stays close to the growth of the slowly improving (human) tasks unless β rises fast enough to offset the shrinking share.

Their US growth accounting attributes about half of past growth to automation. Projecting forward with an endogenous automation process, growth accelerates over the next 75 years, but slowly. In their simulation GDP in 2060 is only about 19% above the no-acceleration path, mainly because of weak links. Large gains require the vast majority of weak links to be automated away; Jones (2026, JEP) adds that weak links may slow the benefits while speeding up the risks.

### 2.4 Acemoglu (2025): the Hulten benchmark for near-term effects

Acemoglu applies the same accounting to the near term. If AI's microeconomic effect is a cost saving π(i) on a set of tasks, Hulten's theorem gives, to first order,

```math
\Delta \ln \text{TFP} \approx \int_0^1 s(i)\, \pi(i)\, di \approx s_{\text{exp}} \times \kappa \times \bar{\pi} \tag{16}
```

The three factors are the GDP share of AI-exposed tasks s\_exp, the fraction of those that are profitably automated or augmented within the horizon κ, and the average cost saving π̄. Appendix A derives (16) from Hulten's theorem and gives the exact CES result with its second-order correction.

With existing task-level evidence he obtains TFP gains of at most 0.71% over ten years. Adjusting for "hard" tasks without objective success measures, the gain falls below 0.53%. Within this literature, the paper is the benchmark for *marginal* changes. Its limits are equally clear: the first-order approximation ignores the shifts in cost shares of Section 2.3 (which reduce gains further when σ < 1), and it excludes new tasks and automated research (Section 2.2), which drive the large-effect scenarios.

## 3. The transition to AGI: when (almost) all tasks are automatable

The AGI literature asks what happens as the automation frontier approaches the whole task space. The answer hinges on whether a set of tasks remains that machines cannot do, or cannot do cheaply. If it does, labour stays scarce and wages can keep rising. If it does not, wages are capped by the cost of compute and growth is driven by compute itself.

### 3.1 Korinek and Suh (2024): the race between automation and capital accumulation

Korinek and Suh order tasks by complexity, naturally measured as the compute a machine needs to perform them. Let Φ(i) be the measure of tasks of complexity at most i. An automation index I\_t, growing exogenously in line with Moore's-law-type regularities,[^moore] makes all tasks with i ≤ I\_t automatable, so the automatable share is

```math
\beta_t = \Phi(I_t) \tag{17}
```

The mechanism is transparent in the σ = 1 (Zeira) version of the common framework. With k(i) = K/β and ℓ(i) = L/(1 − β) as in Section 1.1, the wage is

```math
w = \frac{\partial Y}{\partial L} = (1-\beta)\frac{Y}{L} = A\left[\frac{k(i)}{\ell(i)}\right]^{\beta} = A\left[\frac{K/\beta}{L/(1-\beta)}\right]^{\beta} \tag{18}
```

Wages depend on capital per automated task relative to labour per human task. Automation crowds labour into a shrinking set of tasks (ℓ(i) rises), while capital accumulation spreads capital over a growing set. Wages rise if capital accumulation wins this race and fall if automation outpaces it, which can happen even before full automation.

The long-run outcome depends on the shape of Φ:

- **Unbounded complexity with a thick tail.** 1 − Φ(I\_t) shrinks slowly enough that capital accumulation keeps k(i)/ℓ(i) rising. There is always enough work for humans, and wages can rise forever.
- **Bounded human complexity** (Φ(ī) = 1 for some ī). Once I\_t ≥ ī, β = 1 and labour becomes a perfect substitute for capital in every task. Wages collapse to the machine-cost level, as in Section 3.2.

The paper's contribution is to turn the AGI question into a question about the *distribution* of task complexity and the *speed* of the frontier relative to capital accumulation.

### 3.2 Restrepo (2025): bottleneck work and compute-driven growth

Restrepo defines AGI economically. Every type of work ω ∈ Ω can be produced by compute, with a requirement α(ω) < ∞ of compute per unit of work. In the common notation, compute Q plays the role of K, α(ω) = 1/γ\_K(ω), and the automation frontier covers the whole task space (I = 1). Within each work type, humans and compute are perfect substitutes:

```math
X(\omega) = \ell(\omega) + \frac{Q(\omega)}{\alpha(\omega)}, \qquad Y = F\big(\{X(\omega)\}_{\omega \in \Omega}\big), \; F \text{ CRS} \tag{19}
```

Work ω is a **bottleneck** if output cannot grow without bound unless X(ω) grows without bound. Work that is non-essential for unhindered growth is **accessory** (supplementary). Bottleneck tasks are the weak links of Section 2 in a general form.

As compute grows:

- every bottleneck task is eventually produced by compute;
- some accessory work may be left to humans indefinitely;
- output becomes linear in compute and labour, and its growth rate is pinned down by compute.

```math
Y_t \approx a_Q\, Q_t + a_L\, L \quad \Rightarrow \quad g_Y \to g_Q \tag{20}
```

Wages are capped by the compute cost of replicating human work: in any work type where compute is used,

```math
w(\omega) \le \alpha(\omega)\, p_Q \tag{21}
```

Wages therefore decouple from GDP: they no longer rise with output, only with the cost of the compute that could replace a worker. Restrepo shows nonetheless that, under his assumptions, mean wages in the post-AGI economy exceed pre-AGI wages. Bara (2025) adds Moravec's paradox[^moravec]: if physical bottleneck tasks have high enough compute requirements relative to available compute, they stay with humans over long horizons, which reintroduces the Korinek–Suh race for physical work.

### 3.3 Trammell and Korinek (2023): a taxonomy of growth under transformative AI

Trammell and Korinek organise the literature by *where* AI substitutes for labour. A stylised version shows the three cases in the common notation.

**(a) AI as a perfect substitute for labour in production.** If AI labour X is produced from capital at a constant rate, X = κ\_X K\_X:

```math
Y = A\,K^{\alpha}\,(L + X)^{1-\alpha} \;\xrightarrow{X \gg L}\; Y \propto A\,K \tag{22}
```

The economy becomes an AK model. Growth jumps to a permanently higher rate set by the saving rate and the productivity of capital (a "Type I" growth increase), and the labour share tends to zero.

**(b) AI as a substitute for researchers.** This is the idea-automation case of Section 2.2: explosive growth if φ + λ/(1 − α) > 1 with full automation of research.

**(c) Task replacement.** This is the σ < 1 case of Sections 2.1 and 2.3. Whether growth explodes depends on whether the share of non-automated tasks goes to zero, and how fast.

The taxonomy makes explicit that the same AI capability produces very different macro outcomes depending on σ, on whether research is automated, and on ψ. These are exactly the parameters on which the quantitative models of Section 4 disagree.

## 4. Compute-based integrated models

The models in this section endogenise the automation frontier by tying it to measurable AI inputs: compute, hardware and software efficiency. They replace the exogenous index I\_t of Sections 1–3 with an accumulation process. The key outcome parameters become returns to research (ψ) in hardware and software, physical limits, and how much compute is needed to automate a task.

### 4.1 Davidson (2021): accumulable researchers and the return of the ideas feedback

Davidson's argument starts from the observation that pre-modern growth was driven by an ideas–population feedback: more ideas allowed more people, who produced more ideas. The demographic transition broke this loop. AI that substitutes for researchers restores it, because AI researchers can be accumulated like capital. In the common notation, with AI research labour X\_A = κ\_X K\_A:

```math
\dot A = \theta\, A^{\phi}\, (L_A + X_A)^{\lambda}, \qquad X_A = \kappa_X K_A, \qquad K_A \propto Y \propto A^{\frac{1}{1-\alpha}} \tag{23}
```

When X\_A ≫ L\_A this is the full-automation case of Section 2.2. Growth is explosive if and only if

```math
\phi + \frac{\lambda}{1-\alpha} > 1 \quad \Longleftrightarrow \quad \psi > 1-\alpha \tag{24}
```

So when AI researchers are financed out of output, explosive growth requires only that returns to research exceed one minus the capital share, a much weaker condition than ψ > 1. Davidson concludes that explosive growth is plausible if AI becomes a close enough substitute for human labour in both goods and research, and that the main counter-arguments are bottleneck tasks (σ < 1) and physical limits.

### 4.2 Effective compute and the software intelligence explosion

The compute-based literature splits AI capability into hardware H (FLOP per dollar or per second) and software efficiency S (effective FLOP per physical FLOP), with effective compute

```math
C_{\text{eff}} = H \cdot S \tag{25}
```

If AI research is itself performed by AI, the research input for software scales with effective compute. With hardware held fixed:

```math
\dot S = \theta_S\, S^{\phi_S}\, \big(H S\big)^{\lambda_S} \quad \Rightarrow \quad \frac{\dot S}{S} \propto S^{\phi_S + \lambda_S - 1}, \qquad \psi_S \equiv \frac{\lambda_S}{1-\phi_S} \tag{26}
```

Software progress accelerates (a "software intelligence explosion") if and only if φ\_S + λ\_S > 1, i.e. ψ\_S > 1. Unlike Section 4.1, this condition needs no capital accumulation: the loop runs within the existing hardware stock. It can be stopped by two forces:

- **Compute for experiments**, which scales with H rather than H · S, and so acts as a weak link inside the research process;
- **Diminishing returns** as software approaches physical or algorithmic limits.

Erdil and Besiroglu (2023) review the arguments for and against explosive growth from AI automation in this framework. Direct evidence on ψ\_S is scarce, and plausible values straddle the threshold of one, so the question cannot be settled from current data.

### 4.3 GATE (Epoch AI, 2025): an integrated assessment model

GATE brings together three ingredients for the first time: a compute-based model of AI development, an AI automation framework, and a semi-endogenous growth model with endogenous investment. In the common notation, the main blocks are as follows.

**AI development.** The cost of one effective FLOP is 1/(H · S). Hardware and software evolve by semi-endogenous R&D, with ceilings:

```math
\frac{\dot H}{H} = \theta_H\, H^{\phi_H - 1}\, \big(I_H^{RD}\big)^{\lambda_H}\, \Lambda_H(H), \qquad \frac{\dot S}{S} = \theta_S\, S^{\phi_S - 1}\, \big(I_S^{RD}\big)^{\lambda_S}\, \Lambda_S(S) \tag{27}
```

```math
\Lambda_H(H) = \frac{\log H^{\max} - \log H}{\log H^{\max} - \log H_0} \tag{28}
```

GATE's own spillover parameter corresponds to 1 − φ in our notation; Λ\_S is defined analogously to Λ\_H. Software gains apply to the whole existing compute stock, while hardware gains only apply to new compute.

**Training and the automation frontier.** The largest training run C\_T accumulates training compute D, dC\_T/dt = D. The automated share of tasks rises log-linearly in effective training compute between two thresholds: the compute T needed for full automation, and a "FLOP gap" Δ of orders of magnitude below it:

```math
\beta(C) = \begin{cases} \beta_0 & C \le T/10^{\Delta} \\ \beta_0 + (1-\beta_0)\, \dfrac{\log C - \log(T/10^{\Delta})}{\Delta \log 10} & T/10^{\Delta} < C \le T \\ 1 & C > T \end{cases} \tag{29}
```

This is the Korinek–Suh distribution Φ of Section 3.1, made concrete: task complexity is uniform in log compute over a range of Δ orders of magnitude.

**Macroeconomy.** A Ramsey planner maximises the present value of consumption. It chooses saving, investment in non-AI capital, investment in compute, and hardware and software R&D. Production has constant returns over a gradually automated labour composite, accumulable capital and a non-accumulable factor. Compute investment faces convex adjustment costs, and compute depreciates at about 30% per year.

GATE is the closest the literature comes to a full integrated assessment model. Its limits are those of a planner solution: no market structure for AI labs, no distinction between private and social returns to AI R&D, and no expectations-driven investment dynamics under uncertainty.

## 5. Distribution, demand and policy

The models of Sections 2–4 are supply-side and mostly representative-agent. This strand adds three things: who owns the gains (the return to wealth), whether the direction of innovation is chosen privately, and whether demand can keep up with automated supply. Each of these can slow or redistribute the transition, even when the technology is available.

### 5.1 Moll, Rachel and Restrepo (2022): automation and the return to wealth

Moll, Rachel and Restrepo show that automation raises inequality through capital income, not only through wages. The mechanism lies in the supply of capital. In a Ramsey economy with infinitely lived households, capital supply is perfectly elastic at r = ϱ + νg, so automation cannot raise the long-run return. With finite lives (perpetual youth) or idiosyncratic risk, household wealth supply W^s(r) slopes upward. Equilibrium is then

```math
W^{s}(r) = K^{d}(r;\, \beta), \qquad \frac{\partial K^{d}}{\partial \beta} > 0 \;\Rightarrow\; \frac{d r^{*}}{d \beta} > 0 \tag{30}
```

The unit-cost (factor-price frontier) condition of the common framework shows what this means for wages:

```math
s_L\, d\ln w + s_K\, d\ln R = d\ln \text{TFP}_{\text{auto}} \tag{31}
```

Any rise in the return to capital R absorbs part of the productivity gain from automation, so wages rise less, or stagnate, even though output grows. Returns to wealth rise, which widens the income and wealth distribution at the top. Automation accounts for part of the observed trends in US income and wealth inequality.

### 5.2 Hémous and Olsen (2022): directed automation

Hémous and Olsen endogenise the *direction* of innovation between automation (raising I) and horizontal innovation (new products that use labour). The incentive to automate rises with the wage of the labour it replaces:

```math
V_I \propto \left(\frac{w}{\gamma_L} - \frac{R}{\gamma_K}\right) \times \text{(market size)}, \qquad \frac{\partial V_I}{\partial w} > 0 \tag{32}
```

As an economy grows and low-skill wages rise, innovation shifts towards automation. The labour share falls and the skill premium rises after a delay, which matches the post-1980 pattern. This mechanism is the private-sector counterpart of the stabilising force in Acemoglu and Restrepo (Section 1.3). It cuts both ways for AI: high wages pull AI R&D towards labour-replacing applications.

### 5.3 Demand bottlenecks: Rungcharoenkitkul (2026); Fornaro and Wolf (2026)

Two recent papers argue that automated supply may outrun demand.

**Rungcharoenkitkul (2026, BIS)** models innovators who earn temporary markups on consumer products. Research is therefore financed out of consumer spending, while its cost scales with output. With μ the consumption rate (consumption per unit of GDP), ε the demand elasticity, η\_x the research cost and d\_x the rate at which rents become obsolete, the arrival rate of innovations in sector x ∈ {A (AI), H (human)} is

```math
\iota_x(\mu) = \max\left\{0,\; \frac{\mu}{\varepsilon\, \eta_x} - (\varrho + d_x)\right\}, \qquad \hat\mu_x = \varepsilon\, \eta_x\, (\varrho + d_x) \tag{33}
```

Automation raises the investment share and lowers μ. Once μ falls to the AI entry threshold μ̂\_A, AI innovation stops: transformative AI may carry the seed of its own slowdown. With an automated task share β (ϕ in the paper), trend growth is

```math
g = \frac{\beta}{1-\beta}\, g_A + g_H, \qquad r^{*} = \varrho + g \;\text{ (log utility)} \tag{34}
```

In the central scenario, the labour task share stalls at about 48% (from 60%), and the natural rate ends about half a percentage point below its pre-AI level. Because the consumption *rate* drives entry, redistribution between households does not restore growth, whereas research subsidies can.

**Fornaro and Wolf (2026)** add nominal rigidities. Automation lowers the labour share. Because workers spend most of their income, aggregate demand can fall, producing a slump with higher unemployment even as potential output rises. Over the medium run the natural rate falls, possibly into a liquidity trap. Expansionary monetary policy can turn an "AI slump" into an "AI boom", but it faces a worse employment–inflation trade-off: real wages must fall, and with sticky nominal wages that happens through higher prices. Employment subsidies or labour-tax cuts complement monetary policy by lowering labour costs and supporting workers' income.

The two papers reach opposite conclusions on redistribution. In Rungcharoenkitkul it is ineffective because only the aggregate consumption rate matters for innovation; in Fornaro and Wolf, supporting workers' income is part of the policy response because demand depends on who receives income. An earlier version of the demand-side argument is Gries and Naudé (2018).

### 5.4 Farboodi, Koh and Xia (2026): data and the automation frontier

Farboodi, Koh and Xia endogenise the frontier through **data**. Data is task-specific, accumulates as a by-product of production, and spills over across tasks. It plays a dual role: it raises the productivity of tasks that are already automated, γ\_K(i) for i ≤ I, and it pushes out the frontier I itself. In the common notation, schematically:

```math
\dot I = f\big(\mathcal{D}\big), \qquad \gamma_K(i) = g\big(\mathcal{D}_i\big), \qquad \dot{\mathcal{D}} \propto \text{activity in automated tasks} \tag{35}
```

Automation remains slow in the long run, with labour's task share declining gradually. Because data is a by-product with spillovers, the equilibrium is inefficient, and a planner would steer data accumulation. The paper is one of the few to give the automation frontier its own accumulation equation, outside the compute-based literature.

## 6. Open questions

The models in Sections 1–5 differ less in structure than in a handful of parameters and modelling choices, and these are exactly the points where evidence is thinnest. The table summarises where each model stands; the subsections discuss the open questions.

| Model | σ between tasks | Automation frontier | Research automated | Physical limits | Closure |
| --- | --- | --- | --- | --- | --- |
| Zeira (1998) | 1 | Exogenous β | No | None | Static / growth |
| Acemoglu & Restrepo (2018) | General | Directed R&D on I and N | No | None | Competitive, BGP |
| Aghion, Jones & Jones (2019) | < 1 | Exogenous β\_t | Yes (β\_A) | None | Growth model |
| Jones & Tonetti (2026) | < 1 | Endogenous, calibrated | Yes | None | Calibrated growth accounting |
| Acemoglu (2025) | General (first order) | Evidence on exposure | No | None | Hulten approximation |
| Korinek & Suh (2024) | General | Exogenous I\_t over Φ | No | None | Competitive |
| Restrepo (2025) | Bottleneck vs accessory | All work (AGI) | Implicit | Compute supply | Long-run limit |
| Davidson (2021) | Close to 1 or > 1 | Implicit | Yes | Discussed | Semi-endogenous growth |
| GATE (2025) | < 1 | Effective training compute | Via H, S R&D | Ceilings, adjustment costs | Ramsey planner |
| Moll, Rachel & Restrepo (2022) | General | Exogenous | No | None | Heterogeneous agents |
| Rungcharoenkitkul (2026) | Product-level ε | Innovation entry | Yes | None | Demand-constrained growth |
| Fornaro & Wolf (2026) | General | Exogenous | No | None | New Keynesian |

### 6.1 How large is σ?

Almost every quantitative conclusion depends on the elasticity of substitution between tasks. The Baumol bound of Section 2.1 makes this explicit. With a share 1 − β of tasks left to labour and unlimited capital,

```math
\lim_{K \to \infty} Y = A\, (1-\beta)^{\frac{1}{\sigma-1}}\, L \tag{36}
```

With 1% of tasks left to labour, this bound is 10^4 times the output of labour alone for σ = 0.5, but 10^10 times for σ = 0.8. Slow, weak-link transitions (Jones and Tonetti) and explosive ones (Davidson) can thus come from the same model with different σ. Aggregate capital–labour elasticities are mostly estimated below one, but the relevant object is the elasticity between *tasks*, possibly varying over the task space and over time. It is not identified by existing aggregate data.

### 6.2 What moves the automation frontier?

The frontier I is exogenous in most papers (Zeira, Aghion–Jones–Jones, Korinek–Suh, Moll–Rachel–Restrepo). Four endogenisations now compete:

- directed R&D (Acemoglu and Restrepo; Hémous and Olsen);
- effective training compute (GATE);
- data accumulation (Farboodi, Koh and Xia);
- innovation entry under demand constraints (Rungcharoenkitkul).

The central unknown is the mapping from AI inputs to tasks, i.e. the distribution Φ over compute or complexity. In GATE this is two parameters (the compute T for full automation and the FLOP gap Δ), but little evidence disciplines them, and benchmarks of model capability do not translate directly into task shares.

### 6.3 Will new tasks keep coming?

Acemoglu and Restrepo's stabilising force is new labour-intensive tasks. Labour's task range evolves as

```math
\dot n = \dot N - \dot I \tag{37}
```

The AGI models of Section 3 mostly hold the task space fixed and let I approach its upper bound, so ṅ < 0 by construction. Whether AI also raises Ṅ is largely unmodelled. Restrepo's "accessory work" is a partial answer: humans keep tasks that are non-essential for growth, at wages capped by compute costs. A model in which AI both automates existing tasks and creates new human tasks, with endogenous rates for both, is still missing.

### 6.4 Physical versus cognitive tasks, and the new scarce factors

Most models treat all tasks alike, but automation of cognitive tasks is far ahead of physical ones (Moravec's paradox). If physical bottleneck tasks need much more compute, or need robotics capital with its own cost dynamics, they become the long-lived weak links (Bara, 2025). In the AGI limit, growth is pinned down by the growth of compute, g\_Y → g\_Q (Restrepo). This shifts the question to the supply of compute: chips, energy and the physical capital that produces them. Only GATE has physical ceilings and adjustment costs, and their parameters are speculative.

### 6.5 Returns to research, ψ and ψ\_S

Whether automated research produces explosive growth depends on φ + λ/(1 − α) > 1 for general ideas, and ψ\_S > 1 for AI software. Plausible values of both straddle the threshold. Two mechanisms are rarely modelled explicitly:

- **Experimental compute as a weak link.** Research progress may require compute that scales with H rather than H · S.
- **Ideas getting harder to find** at a rate that itself depends on AI.

### 6.6 Expectations, finance and market structure

Most transition models are solved as planner problems (GATE) or under perfect foresight. Four features of the actual transition are largely missing:

- **Uncertainty** about whether and when capabilities arrive, with option value and risk premia;
- **Private versus social returns** to AI R&D under imperfect appropriability and concentrated market structure;
- **Financial frictions** in a capital-intensive investment boom;
- **The real interest rate as a signal.** In Euler-equation models, expected AI growth raises r\* before growth itself accelerates; in demand-constrained models (Section 5.3), it may lower it.

The sign of the effect on r\* is thus model-dependent, and it is one of the few predictions that can be tested before the transition is complete.

### 6.7 Measurement

Acemoglu's Hulten approximation is exact only for marginal changes. For large, non-marginal changes with σ < 1, second-order terms reduce measured gains (Section 2.3). New goods and quality change, on the other hand, may be missed by GDP altogether. As a result, task-based predictions for the near term (small) and the long run (potentially very large) are not easily compared with the same national-accounts data.

## 7. A proposal: ENDO\_AI

This section proposes a model that combines the main strands of the review: ENDO\_AI ("endogenous growth with AI"). It takes the task structure of Sections 1–2, makes the automation frontier depend on effective compute as in Section 4, lets AI do research including research on AI itself, and closes the model with forward-looking households, investors and AI labs. Two versions have been built and simulated; code, documentation and all results are in the [ENDO\_AI repository](https://github.com/krkszz/ENDO_AI). Sections 7.1–7.2 describe the model and its results so far; Section 7.3 proposes extensions that address the open questions of Section 6.

### 7.1 Model structure in the common notation

Time is annual from 2025. Symbols follow the introduction; ENDO\_AI's own names are given where they differ.

**Production.** Output combines capital with a CES aggregate over tasks, as in (9), with an automated share β̃\_t and AI input X measured in worker-equivalents:

```math
Y_t = A_t K_t^{\alpha} Z_t^{1-\alpha}, \qquad Z_t = \left[\tilde\beta_t^{\frac{1}{\sigma}} X_t^{\rho} + (1-\tilde\beta_t)^{\frac{1}{\sigma}} L_{Y,t}^{\rho}\right]^{\frac{1}{\rho}}, \qquad X_t = \frac{S_t\,(1-u_A-h_t)\,H_t}{c} \tag{38}
```

H is the stock of AI hardware, S software efficiency (so S·H is effective compute, as in (25)), c the compute needed per worker-equivalent, u\_A the share of compute used for general research and h\_t the share that AI labs devote to their own R&D.

**Capability and automation.** Capability ζ\_t is the log of cumulative effective training compute 𝒞\_t. As in GATE (29), it determines the share of tasks AI *can* do; here the mapping is logistic. Deployment β̃\_t follows with an adoption lag τ, and only where AI is cheaper than labour (a gate G\_t comparing the wage with the price of an AI worker-equivalent):

```math
\mathcal{C}_{t+1} = \mathcal{C}_t + \frac{f_T\, h_t\, S_t H_t}{\bar C}, \qquad \beta(\zeta) = \frac{\beta_{\max}}{1+e^{-(\zeta-\bar\zeta)/v}}, \qquad \tilde\beta_{t+1} = \tilde\beta_t + \frac{\beta(\zeta_{t+1})\, G_t - \tilde\beta_t}{\tau} \tag{39}
```

ζ̄ measures capability difficulty: how much effective compute beyond today is needed to automate half of the automatable tasks. Research tasks are automated by the same mechanism, with a separate share β̃\_R.

**Ideas and AI software.** General ideas and AI software follow semi-endogenous laws of motion as in (4) and (26). Research inputs R\_A and R\_S are CES aggregates of human researchers and AI researchers, with automated share β̃\_R. Software progress also needs experimental compute and faces a ceiling S\_max:

```math
\frac{\dot a}{a} = \theta_A\, a^{\phi_A - 1}\left(\frac{R_A}{R_{A,0}}\right)^{\lambda_A}, \qquad \frac{\dot S}{S} = \theta_S\, S^{\phi_S - 1}\left(\frac{R_S}{R_{S,0}}\right)^{\lambda_S} \left(\frac{H_{\exp}}{H_{\exp,0}}\right)^{\gamma}\left(1 - \frac{\ln S}{\ln S_{\max}}\right) \tag{40}
```

The returns to software research ψ\_S = λ\_S/(1 − φ\_S) (ENDO\_AI's r\_S) decide whether AI-automated AI research accelerates (Section 4.2). Experimental compute scales with raw hardware, not H·S, so it is a weak link inside research (Section 6.5).

**Physical limits.** Hardware can only run if it is powered, and power capacity E can expand only at a limited rate. Physical capital faces a construction limit:

```math
H_t \le \eta_t E_t, \qquad E_{t+1} \le (1-\delta_E)\, E_t\, e^{g_E}, \qquad K_{t+1} \le K_t\, e^{g_K^{\max}} \tag{41}
```

**Households.** A representative household with CRRA utility chooses consumption; the interest rate satisfies the Euler equation:

```math
1 + r_{t+1} = (1+\varrho)\left(\frac{c_{t+1}}{c_t}\right)^{\nu} \tag{42}
```

**Compute investment.** Competitive owners of chips and power invest until the rental rate of compute R\_H covers its user cost. With c\_H the hardware cost and c\_E the power cost per unit of compute, the user cost includes the expected capital loss from falling chip prices:

```math
R_{H,t+1} = (1+r_{t+1})\,(c_{H,t} + c_{E,t}) - (1-\delta_H)\, c_{H,t+1} - (1-\delta_E)\, c_{E,t} \tag{43}
```

If the power limit (41) binds, R\_H exceeds the user cost, and the difference is a scarcity rent on power.

**AI labs.** Labs own the software, rent compute and sell AI services at a markup μ over the compute cost. They choose the R&D share of compute h\_t to maximise the present value of their profits, given the equilibrium price paths:

```math
MP_{X,t}\,\frac{S_t}{c} = \mu\, R_{H,t}, \qquad \max_{\{h_t\}} \sum_t \left(\prod_{s \le t} \frac{1}{1+r_s}\right) R_{H,t} H_t \left[\mu\,(1-u_A-h_t) - (1-u_A)\right] \tag{44}
```

The equilibrium is solved under perfect foresight: Newton's method on the interest-rate path for (42), nested in an iteration on the labs' R&D policy for (44). Labs capture only the markup, not the gains to workers, capital owners or general TFP, so private R&D differs from the planner's choice (the gap that GATE, as a planner model, cannot show; Section 4.3).

### 7.2 Simulation results

Two versions have been simulated for 2025–2075. **v1.0** closes the model with rules: a fixed saving rate, an exogenous path for AI-lab spending and an investment split based on current returns. **v2.0** is the perfect-foresight equilibrium of Section 7.1. Comparing them isolates what forward-looking behaviour adds. Three scenarios span the parameters that the review identifies as decisive:

| Parameter | Bottleneck | Transformative | Explosive |
| --- | --- | --- | --- |
| Elasticity between tasks σ | 0.4 | 0.6 | 0.8 |
| Returns to software research ψ\_S | 0.7 | 1.0 | 1.4 |
| Maximum automatable share β\_max | 0.70 | 0.95 | 0.995 |
| Capability difficulty ζ̄ (log-units of compute) | 16 | 12 | 9 |
| Adoption lag τ (years) | 12 | 7 | 4 |
| Maximum power build-out g\_E (per year) | 0.08 | 0.15 | 0.30 |

**Scenario results.** Values are from v2.0; the last row compares average growth with v1.0.

| Result | Bottleneck | Transformative | Explosive |
| --- | --- | --- | --- |
| GDP growth 2030 / 2040 / 2050 | 2.5 / 2.3 / 2.2% | 2.4 / 2.2 / 4.3% | 1.6 / 58 / 146% |
| Real interest rate 2030 / 2050 | 6.4 / 5.8% | 6.6 / 9.7% | 8.9 / 820% |
| Saving rate 2025 / 2050 | 24.9 / 23.8% | 23.8 / 14.7% | 14.8 / 0.0% |
| Peak AI investment (% of GDP, year) | 0.02% (2030) | 0.12% (2051) | 4.3% (2035) |
| Labs' R&D share of compute 2025 / 2035 / 2050 | 2 / 2 / 2% | 2 / 29 / 33% | 70 / 32 / 10% |
| Tasks automated 2050 | 0% | 9% | 97% |
| Labour share 2050 | 66% | 66% | 29% |
| Average growth 2025–50: v2.0 (v1.0) | 2.3% (2.6%) | 2.6% (5.5%) | 51% (57%) |

**Monte Carlo.** Both versions were run over random draws of σ, ψ\_S, β\_max, ζ̄, τ and g\_E (v2.0 also ν and μ).

| Result | v1.0 (6,000 draws) | v2.0 (98 converged draws) |
| --- | --- | --- |
| Median average growth 2025–50 | 4.2% | 2.5% |
| 95th percentile, 2025–50 | 14.6% | 6.2% |
| Share of draws above 10% growth, 2025–50 | 11% | 3% |
| Median average growth 2050–75 | 11.8% | 5.5% |
| Strongest drivers of growth to 2050 (rank correlation) | ζ̄ (−0.68), σ (+0.49), ψ\_S (+0.32) | σ (+0.57), ν (−0.47), ζ̄ (−0.27) |
| Strongest driver of growth 2050–75 | σ (+0.71) | σ (+0.80) |

**Main findings.**

1. **σ is the decisive parameter**, as Section 6.1 predicts. It is the strongest driver of long-run growth in both versions, and the labour share falls materially only when σ is high *and* almost all tasks are automated. This is the Baumol and weak-links result of Section 2 in a quantitative model.
2. **Forward-looking behaviour lowers and delays growth.** Median growth to 2050 falls from 4.2% (rules) to 2.5% (equilibrium). Falling chip prices make it worthwhile to wait, and labs, which capture only the markup, invest in capability only when the payoff is near. In the Transformative scenario, takeoff comes about a decade later than in v1.0.
3. **AI investment is driven by expectations and is close to all-or-nothing.** When labs expect large payoffs they devote up to 85% of compute to R&D, and AI investment reaches 4% of GDP; when they do not, it nearly disappears. Early AI investment is a strong predictor of later growth (rank correlation 0.67).
4. **Interest rates rise before growth does.** In the Explosive scenario the real rate is 9% in 2030 while growth is still 1.6%, and the saving rate falls to 15% already in 2025. This is the Euler-equation signal of Section 6.6.
5. **Preferences matter for the timing of AI.** ν, the inverse elasticity of intertemporal substitution, is the second-strongest driver of growth to 2050. A higher ν raises interest rates when growth is expected, which lowers the present value of AI R&D.
6. **Physical limits shape the peak.** In explosive paths, growth peaks when software reaches its ceiling S\_max and then falls towards a rate set by power build-out and diminishing returns to research. The levels in explosive scenarios are therefore driven by assumed ceilings and should be read as timing, not as forecasts.

Figure 1 compares GDP growth and AI investment under v1.0 and v2.0; Figure 2 summarises the v2.0 Monte Carlo.

![Figure 1: GDP growth and AI investment, ENDO_AI v2.0 versus v1.0](../v2.0/output/fig2_v1_vs_v2.png)

*Figure 1. GDP growth (top) and AI investment in chips and power as a share of GDP (bottom) by scenario; solid lines v2.0, dashed lines v1.0. Growth is shown capped at 100% per year.*

![Figure 2: ENDO_AI v2.0 Monte Carlo](../v2.0/output/fig4_monte_carlo.png)

*Figure 2. ENDO\_AI v2.0 Monte Carlo (98 converged draws): distribution of average growth (left), early AI investment against later growth (centre), and rank correlations of parameters with growth (right). The figure uses ENDO\_AI's original symbols: ε = σ, r\_S = ψ\_S, θ = ν and κ\_mid = ζ̄; the power build-out rate g\_P corresponds to g\_E.*

### 7.3 Proposed extensions

The next version of ENDO\_AI should address the open questions of Section 6 directly. Each extension below is tied to one of them and builds on a model from the review.

| Extension | Open question | Building on | Modelling change |
| --- | --- | --- | --- |
| Endogenous new tasks | 6.3 | Acemoglu & Restrepo (2018) | Directed R&D raises both I and N; labour's task range n = N − I becomes endogenous |
| Physical and cognitive tasks | 6.4 | Restrepo (2025); Bara (2025) | Two task blocks with different compute requirements; physical tasks also need robotics capital with its own cost path |
| Forward-looking adoption | 6.2 | Comin & Gertler (2006); Anzoategui et al. (2019) | Firms spend resources to adopt automation; the adoption rate rises with spending and responds to interest rates |
| Uncertainty about capability | 6.6 | — | Stochastic arrival of capability (regime switching); option value of waiting and risk premia |
| Planner benchmark | 6.6 | GATE (2025) | Solve the planner problem with the same technology; measure the gap to the market equilibrium |
| Separate elasticities | 6.1 | Jones & Tonetti (2026) | Different σ in goods and research; calibrate σ to past automation |
| Distribution | 5.1 | Moll, Rachel & Restrepo (2022) | Workers and capital owners with different saving behaviour; returns to wealth |
| Measurement check | 6.7, Appendix A | Acemoglu (2025); Baqaee & Farhi (2019) | Compare model TFP with the Hulten approximation (16) along simulated paths |

Two of these change the economics most.

**Endogenous new tasks.** Following Acemoglu and Restrepo, research can be directed either to automation or to creating new labour-intensive tasks, with value functions V\_I and V\_N. Labour's task range then evolves as

```math
\dot n_t = \dot N_t - \dot I_t, \qquad \dot N_t = \theta_N\, X_{N,t}^{\lambda_N}, \qquad X_{N,t} \text{ chosen where } V_{N,t} = V_{I,t} \tag{45}
```

This would test whether AI also creates new tasks for humans, or whether the AGI case n → 0 is reached in finite time, the key difference between Sections 1.3 and 3.

**Uncertainty about capability arrival.** Perfect foresight overstates how precisely investors and households can anticipate AI. A two-state version, in which the economy switches from a slow-capability to a fast-capability regime at a stochastic date, would generate an option value of waiting and a risk premium on AI investment. It would also allow a test of the interest-rate signal of Section 6.6 under realistic uncertainty, the one prediction of these models that can be checked before the transition is complete.

## References

- Acemoglu, D. (2025). [The simple macroeconomics of AI](https://www.nber.org/papers/w32487). *Economic Policy* 40(121), 13–58.
- Acemoglu, D. and Autor, D. (2011). Skills, tasks and technologies: implications for employment and earnings. *Handbook of Labor Economics* 4B, 1043–1171.
- Acemoglu, D. and Restrepo, P. (2018). [The race between man and machine: implications of technology for growth, factor shares, and employment](https://www.aeaweb.org/doi/10.1257/aer.20160696). *American Economic Review* 108(6), 1488–1542.
- Aghion, P., Jones, B. F. and Jones, C. I. (2019). [Artificial intelligence and economic growth](https://www.nber.org/papers/w23928). In Agrawal, Gans and Goldfarb (eds.), *The Economics of Artificial Intelligence: An Agenda*, University of Chicago Press.
- Anzoategui, D., Comin, D., Gertler, M. and Martinez, J. (2019). [Endogenous technology adoption and R&D as sources of business cycle persistence](https://www.aeaweb.org/doi/10.1257/mac.20170269). *American Economic Journal: Macroeconomics* 11(3), 67–110.
- Autor, D., Levy, F. and Murnane, R. (2003). The skill content of recent technological change: an empirical exploration. *Quarterly Journal of Economics* 118(4), 1279–1333.
- Baqaee, D. R. and Farhi, E. (2019). The macroeconomic impact of microeconomic shocks: beyond Hulten's theorem. *Econometrica* 87(4), 1155–1203.
- Bara, M. (2025). [Moravec's paradox and Restrepo's model: limits of AGI automation in growth](https://arxiv.org/html/2509.24466v1). arXiv 2509.24466.
- Baumol, W. J. (1967). Macroeconomics of unbalanced growth: the anatomy of urban crisis. *American Economic Review* 57(3), 415–426.
- Baumol, W. J. and Bowen, W. G. (1966). *Performing Arts: The Economic Dilemma*. New York: Twentieth Century Fund.
- Comin, D. and Gertler, M. (2006). [Medium-term business cycles](https://nber.org/papers/w10003). *American Economic Review* 96(3), 523–551.
- Davidson, T. (2021). Could advanced AI drive explosive economic growth? Open Philanthropy report.
- ENDO\_AI (2026). [ENDO\_AI: endogenous growth models for simulating AI scenarios](https://github.com/krkszz/ENDO_AI). GitHub repository, versions 1.0 and 2.0.
- Erdil, E. and Besiroglu, T. (2023). Explosive growth from AI automation: a review of the arguments. Epoch AI working paper.
- Epoch AI (2025). [GATE: an integrated assessment model for AI automation](https://arxiv.org/html/2503.04941v2). arXiv 2503.04941.
- Farboodi, M., Koh, A. J. and Xia, A. (2026). [Data-driven automation](https://www.nber.org/papers/w35320). NBER Working Paper 35320.
- Fornaro, L. and Wolf, M. (2026). [Macroeconomic policies for AI](https://econ-papers.upf.edu/papers/1943.pdf). UPF Economics Working Paper 1943.
- Gries, T. and Naudé, W. (2018). [Artificial intelligence, jobs, inequality and productivity: does aggregate demand matter?](https://www.iza.org/publications/dp/12005) IZA Discussion Paper 12005.
- Hémous, D. and Olsen, M. (2022). The rise of the machines: automation, horizontal innovation, and income inequality. *American Economic Journal: Macroeconomics* 14(1), 179–223.
- Hulten, C. R. (1978). Growth accounting with intermediate inputs. *Review of Economic Studies* 45(3), 511–518.
- Jones, C. I. (1995). R&D-based models of economic growth. *Journal of Political Economy* 103(4), 759–784.
- Jones, C. I. (2026). [AI and our economic future](https://www.nber.org/papers/w34779). *Journal of Economic Perspectives* 40(3), 3–22.
- Jones, C. I. and Tonetti, C. (2026). [Past automation and future A.I.: how weak links tame the growth explosion](https://web.stanford.edu/~chadj/JonesTonetti_Automation.pdf). Working paper, Stanford GSB.
- Korinek, A. and Suh, D. (2024). [Scenarios for the transition to AGI](https://www.nber.org/papers/w32255). NBER Working Paper 32255.
- Moll, B., Rachel, L. and Restrepo, P. (2022). [Uneven growth: automation's impact on income and wealth inequality](https://nber.org/papers/w28440). *Econometrica* 90(6), 2645–2683.
- Moore, G. E. (1965). Cramming more components onto integrated circuits. *Electronics* 38(8), 114–117.
- Moore, G. E. (1975). Progress in digital integrated electronics. *IEEE International Electron Devices Meeting, Technical Digest*, 11–13.
- Moravec, H. (1988). *Mind Children: The Future of Robot and Human Intelligence*. Cambridge, MA: Harvard University Press.
- Nagy, B., Farmer, J. D., Bui, Q. M. and Trancik, J. E. (2013). Statistical basis for predicting technological progress. *PLOS ONE* 8(2), e52669.
- Nordhaus, W. D. (2008). Baumol's diseases: a macroeconomic perspective. *B.E. Journal of Macroeconomics* 8(1) (Contributions), Article 9.
- Pinker, S. (1994). *The Language Instinct*. New York: William Morrow.
- Restrepo, P. (2025). [We won't be missed: work and growth in the AGI world](https://www.nber.org/papers/w34423). NBER Working Paper 34423; in Agrawal, Brynjolfsson and Korinek (eds.), *The Economics of Transformative AI*.
- Rungcharoenkitkul, P. (2026). [Transformative AI and demand bottlenecks](https://www.bis.org/publications/working-paper-1381-transformative-ai-and-demand-bottlenecks.pdf). BIS Working Paper 1381.
- Trammell, P. and Korinek, A. (2023). [Economic growth under transformative AI](https://www.nber.org/papers/w31815). NBER Working Paper 31815.
- Wright, T. P. (1936). Factors affecting the cost of airplanes. *Journal of the Aeronautical Sciences* 3(4), 122–128.
- Zeira, J. (1998). Workers, machines, and economic growth. *Quarterly Journal of Economics* 113(4), 1091–1117.

## Appendix A. Deriving the Hulten approximation of Section 2.4

This appendix derives equation (16) from Hulten's theorem in the task framework of the introduction, states the conditions under which it holds, and gives the exact CES expression with its second-order correction.

### A.1 Setup

Markets are competitive, all technologies have constant returns, and there are no distortions. The final good is the numeraire. Task i is produced from labour and capital with unit cost c_i(w, R)/z(i), where z(i) is the productivity of task i; AI acts on the economy by raising z(i). With the CES aggregator (1) and A held fixed, cost minimisation gives the price of the final good and the cost (sales) shares of tasks:

```math
1 = P = \frac{1}{A}\left( \int_0^1 p(i)^{1-\sigma}\, di \right)^{\frac{1}{1-\sigma}}, \qquad p(i) = \frac{c_i(w,R)}{z(i)} \tag{A.1}
```

```math
s(i) \equiv \frac{p(i)\, y(i)}{Y} = \frac{\partial \ln P}{\partial \ln p(i)} = \frac{p(i)^{1-\sigma}}{\int_0^1 p(j)^{1-\sigma}\, dj} \tag{A.2}
```

The second equality is Shephard's lemma. Within task i, let s_L(i) and s_K(i) = 1 − s_L(i) be the cost shares of labour and capital. Because all labour income is earned in some task, aggregate labour income wL is the integral of s_L(i) p(i) y(i) over tasks, so the aggregate factor shares are share-weighted averages of the task-level shares:

```math
s_L = \int_0^1 s(i)\, s_L(i)\, di, \qquad s_K = \int_0^1 s(i)\, s_K(i)\, di \tag{A.3}
```

### A.2 First order: Hulten's theorem

Totally differentiate (A.1) with P fixed at one. By Shephard's lemma at the task level, the log change in a task's unit cost is the cost-share-weighted log change in factor prices, with weights s_L(i) and s_K(i):

```math
0 = \int_0^1 s(i)\, d\ln p(i)\, di = \int_0^1 s(i)\left[ s_L(i)\, d\ln w + s_K(i)\, d\ln R - d\ln z(i) \right] di \tag{A.4}
```

With (A.3), this becomes the dual (factor-price) measure of TFP growth:

```math
s_L\, d\ln w + s_K\, d\ln R = \int_0^1 s(i)\, d\ln z(i)\, di \;\equiv\; d\ln \text{TFP} \tag{A.5}
```

The primal measure follows from constant returns: output equals factor income, Y = wL + RK, so the log change in output is the share-weighted sum of the log changes in factor prices and factor quantities. Holding factor supplies fixed,

```math
d\ln Y \big|_{K, L} = \int_0^1 s(i)\, d\ln z(i)\, di \tag{A.6}
```

This is Hulten's (1978) theorem in the task economy. To first order, the aggregate effect of task-level productivity changes is their sales-share-weighted sum. Nothing else about the production structure matters at this order: not σ, not how tasks are allocated between capital and labour, and not the shape of the task-level cost functions. With intermediate inputs the weights become Domar weights (sales over GDP), which can sum to more than one; in the task economy without intermediates they sum to one.

### A.3 Acemoglu's decomposition

Let AI reduce the unit cost of task i, at given factor prices, by the proportion π(i) ≥ 0, so that z(i) rises by π(i) log points. Let 𝒯 be the set of tasks exposed to AI and 𝒜 ⊆ 𝒯 the subset in which AI is adopted within the horizon, so that π(i) = 0 outside 𝒜. Define the GDP share of exposed tasks, the adopted fraction (by cost share) and the share-weighted average cost saving:

```math
s_{\text{exp}} = \int_{\mathcal{T}} s(i)\, di, \qquad \kappa = \frac{\int_{\mathcal{A}} s(i)\, di}{s_{\text{exp}}}, \qquad \bar\pi = \frac{\int_{\mathcal{A}} s(i)\, \pi(i)\, di}{\int_{\mathcal{A}} s(i)\, di} \tag{A.7}
```

Substituting into (A.6) gives equation (16):

```math
\Delta \ln \text{TFP} \approx \int_0^1 s(i)\, \pi(i)\, di = s_{\text{exp}} \times \kappa \times \bar\pi \tag{A.8}
```

Given the definitions in (A.7), the product form is an identity; the only approximation is the first-order step in (A.6). Each factor maps into something that can be measured: s_exp from occupational AI-exposure indices combined with wage-bill shares, κ from evidence on the fraction of exposed tasks for which adoption is profitable, and π̄ from experimental estimates of task-level cost savings. In Acemoglu's application, the average cost saving is in turn built from estimated labour-cost savings in affected tasks and the labour share of those tasks' costs.

### A.4 Beyond first order

For the CES aggregator the effect of non-marginal cost savings at given factor prices can be computed exactly. With task prices falling by the proportions π(i), (A.1) and (A.2), using the shares s(i) measured before the change, give

```math
\Delta \ln \text{TFP} = -\Delta \ln P = \frac{1}{\sigma-1} \ln \int_0^1 s(i)\, e^{(\sigma-1)\pi(i)}\, di \tag{A.9}
```

A second-order expansion of the logarithm of the share-weighted mean of exp((σ − 1)π(i)) around π = 0 gives

```math
\Delta \ln \text{TFP} \approx \underbrace{\mathbb{E}_s[\pi]}_{\text{Hulten}} + \tfrac{1}{2}\,(\sigma-1)\, \text{Var}_s[\pi] \tag{A.10}
```

where the mean and variance are taken with weights s(i) over all tasks, including the unaffected tasks with π(i) = 0. The first term is (A.8). The second term is the reallocation of expenditure shares that drives the weak-link results of Section 2.3:

- With σ < 1 the correction is negative. Tasks that become cheaper lose expenditure share, so Hulten's formula *overstates* the gain. The overstatement is larger the more concentrated the cost savings are, i.e. the larger their share-weighted variance.
- With σ > 1 the correction is positive, because cheaper tasks gain share.
- With σ = 1 (Cobb-Douglas, Zeira) shares are constant and Hulten's formula is exact.

Baqaee and Farhi (2019) derive the general version of this result for arbitrary production networks: second-order terms depend on elasticities of substitution and on the network structure, and can be large for big shocks.

### A.5 From TFP to output: capital deepening

Equations (A.6) and (A.8) hold factor supplies fixed. If capital adjusts so that its rental rate R stays constant, as in the long run with a fixed interest rate, the output effect is larger. In the Cobb-Douglas case Y = TFP · K^α L^(1−α) with α = s_K, constant R implies constant K/Y, and

```math
d\ln Y \big|_{R,\, L} = \frac{d\ln \text{TFP}}{1 - s_K} = \frac{d\ln \text{TFP}}{s_L} \tag{A.11}
```

With s_L ≈ 0.6, induced investment raises the output effect by roughly two-thirds relative to the TFP effect. Acemoglu (2025) likewise adds the induced response of capital when translating his TFP estimates into GDP effects.


[^baumol]: Baumol and Bowen (1966) observed that a string quartet needs as many musicians and as much time as two centuries ago: productivity in live performance barely grows, while musicians' wages rise with wages elsewhere, so the relative cost of performances rises without limit. Baumol (1967) generalised this into a two-sector model with a "progressive" sector (fast productivity growth, e.g. manufacturing) and a "stagnant" sector (little productivity growth, e.g. education, health, the arts). If the two outputs are complements, so that demand for the stagnant sector's output does not collapse as its relative price rises, employment and expenditure shift towards the stagnant sector, and aggregate productivity growth converges to that of the stagnant sector. Nordhaus (2008) finds strong support for this pattern in US industry data. Aghion, Jones and Jones (2019) transferred the argument from sectors to tasks: with σ < 1, automated tasks become cheap and shrink as a share of expenditure, so growth is governed by the tasks that remain hard to automate. Baumol's two-sector model is the special case of Section 2.1 with one automated and one non-automated "task". The label "Baumol bottleneck" is an informal term used in later work on transformative AI and explosive growth (e.g. Trammell and Korinek, 2023; Erdil and Besiroglu, 2023); Jones and Tonetti (2026) use the equivalent term "weak links".

[^moore]: "Moore's-law-type regularities" are empirical patterns of steady exponential improvement in a technology: a performance or cost measure improves by a roughly constant percentage per year, so it doubles (or halves) at regular intervals. The name comes from Moore (1965), who observed that the number of transistors that could economically be placed on a chip had doubled every year; Moore (1975) revised this to roughly every two years. It is an empirical regularity rather than a law of nature, sustained for decades partly because the industry planned its roadmaps around it, and it has slowed since the 2010s. Related regularities include the price-performance of computing (computations per dollar, doubling roughly every two to three years for recent AI hardware), algorithmic efficiency in AI (the compute needed for a given performance level falls exponentially), and Wright's law (Wright, 1936): unit costs fall by a constant percentage with each doubling of cumulative production, first observed for aircraft and later for solar modules, batteries and chips. Wright's law ties improvement to production experience rather than to time, but with exponentially growing output it is also exponential in time, and Nagy et al. (2013) find that the two laws forecast about equally well. Korinek and Suh's exogenous exponential growth of the automation index I\_t treats automation as following such a trend; the compute-based models of Section 4 instead derive hardware and software improvement from R&D and investment, so the trend becomes an outcome that can speed up, slow down or hit physical ceilings.

[^moravec]: Moravec's paradox is the observation that what is hard for humans is often easy for computers, and vice versa. Abstract reasoning, chess or algebra takes humans years to learn but was mastered by machines relatively early, whereas perception and mobility, which a toddler masters effortlessly, have proved extremely hard to automate. The roboticist Hans Moravec stated it in *Mind Children* (Moravec, 1988); Marvin Minsky and Rodney Brooks made similar points, and Pinker (1994) called it the main lesson of 35 years of AI research. The standard explanation is evolutionary: sensorimotor skills have been optimised by natural selection over hundreds of millions of years and run unconsciously, whereas abstract reasoning is evolutionarily recent; the difficulty of reverse-engineering a skill is roughly proportional to how long evolution has worked on it. For task-based models this has three implications. First, cognitive tasks are automated before physical ones, as with large language models, reversing the earlier pattern in which routine manual work was automated first. Second, if physical tasks are the hardest to automate, they become the long-lived weak links that limit growth when σ < 1. Third, in Korinek and Suh's ordering of tasks by the compute needed to automate them, tasks that are easy for humans can lie far out in the compute distribution. The paradox is an empirical regularity rather than a law; whether physical tasks remain a lasting bottleneck as robotics advances is one of the open questions in Section 6.4.
