# GA-SSA: Hybrid Genetic–Sparrow Search Optimizer for Goaf Geometry Inversion

MATLAB implementation of **GA-SSA**, a hybrid of the Genetic Algorithm (GA) and the Sparrow Search Algorithm (SSA). The repository also contains the benchmarking framework that compares GA-SSA with deterministic, stochastic-sampling, physics-inspired and swarm-intelligence optimizers.

The code accompanies the manuscript *Spatially Constrained Nonlinear Inversion of Underground Goaf Geometry using InSAR-Derived Deformation* (under review).

## Background

Underground coal mining leaves goaves (mined-out voids) that cause surface subsidence. With InSAR-derived surface deformation and the probability integral method, the goaf geometry can be recovered by fitting the modelled deformation field to the observed one. The parameters are mining depth *H*, mining thickness *m*, strike length *L* and dip length *W*.

This inversion is hard for local optimizers. The objective is nonlinear and multimodal, the parameters are strongly coupled, and the observations contain atmospheric, topographic and random noise. The study therefore compares optimizers from four families:

| Family | Representatives |
| --- | --- |
| Deterministic | Sequential Quadratic Programming (SQP) |
| Stochastic sampling | Monte Carlo (MC) |
| Physics-inspired | Simulated Annealing (SA) |
| Swarm intelligence, primary | PSO, BA, GA |
| Swarm intelligence, advanced | SSA, GWO, GOA |

GA-SSA combines the two swarm methods with complementary strengths. GA maintains population diversity through recombination, and SSA provides fast exploitation through role-based position updates.

## The GA-SSA algorithm

Each iteration passes the population through three stages.

```mermaid
flowchart TD
    A[Initialize population] --> B[Evaluate fitness and sort]
    B --> C{t < T_max?}
    C -- No --> Z[Return best solution]
    C -- Yes --> D["Steps 1-2: SSA position update<br/>sine-based discoverers, DE / Levy followers"]
    D --> E["Step 3: random immigration<br/>re-initialize the worst 10%"]
    E --> F["Step 4: tournament selection, uniform crossover,<br/>greedy retention"]
    F --> G{"Stagnation count"}
    G -- "< 5" --> H[Precision micro-mining around X_best]
    G -- "> 12" --> I["Stagnation breakout<br/>re-initialize 20%"]
    G -- otherwise --> J[Update X_best, t = t + 1]
    H --> J
    I --> J
    J --> C
```

### Stage 1: sparrow search and stochastic exploration

**Step 1. Discoverer update.** The best 20% of the population (discoverers) switch between a sine-based search and a Gaussian search with shrinking step, depending on the safety threshold *ST*:

$$
X_i^{t+1} =
\begin{cases}
X_i^{t}\,\lvert\sin\theta\rvert + r_1 \sin\theta \,\left(0.618\,X_{best} - 0.382\,X_i^{t}\right), & r_2 < ST \\
X_i^{t} + L \cdot \exp\!\left(-\dfrac{t}{0.1\,T_{max}}\right), & r_2 \ge ST
\end{cases}
$$

where $\theta = 2\pi \cdot \mathrm{rand}$, $r_1, r_2 \sim U(0,1)$ and $L \sim N(0,1)$.

**Step 2. Follower update.** Better-ranked followers use a differential operator to accelerate convergence. Lower-ranked followers use Levy flights to explore wider regions:

$$
X_i^{t+1} =
\begin{cases}
X_i^{t} + w \cdot \mathrm{rand} \cdot (X_{best} - X_i^{t}) + F\,(X_{r1} - X_{r2}), & i \le n/2 \\
X_{best} + \mathrm{Levy}(\beta) \otimes (X_i^{t} - X_{best}), & i > n/2
\end{cases}
$$

where $w = 0.9\,(1 - t/T_{max})$ is the dynamic diversity weight.

**Step 3. Random immigration.** To prevent premature convergence, the worst 10% of the individuals are re-initialized uniformly over the search space:

$$
X_{worst} = lb + \mathrm{rand} \cdot (ub - lb)
$$

### Stage 2: genetic layer

**Step 4. Selection and uniform crossover.** Parents are chosen by binary tournament selection. Offspring are produced by uniform crossover with a random binary mask $M$:

$$
O_1 = P_1 \circ M + P_2 \circ (1 - M), \qquad O_2 = P_1 \circ (1 - M) + P_2 \circ M
$$

A greedy rule keeps an offspring only if it improves on the current individual: $X_i^{t+1} = \arg\min\{f(X_i^{t}), f(O_i)\}$.

### Stage 3: stagnation control

**Step 5. Adaptive stagnation control.** The algorithm counts consecutive iterations without improvement of the global best.

- **Precision micro-mining** (count < 5): one Gaussian sample is drawn very close to $X_{best}$, with step $10^{-6}(ub - lb)\,e^{-t/(0.05\,T_{max})}$, to refine the solution.
- **Stagnation breakout** (count > 12): 20% of the population is re-initialized at random to escape the local optimum.

### Default parameters

| Parameter | Value |
| --- | --- |
| Population size $n$ | 50 |
| Maximum iterations $T_{max}$ | 500 |
| Safety threshold $ST$ | 0.8 |
| Discoverer ratio $PD$ | 0.2 |
| Differential scaling factor $F$ | 0.5 |
| Levy exponent $\beta$ | 1.5 |
| Crossover probability $P_c$ | 0.85 |
| Immigration ratio | 10% |
| Micro-mining / breakout thresholds | 5 / 12 iterations |
| Breakout ratio | 20% |

## Repository structure

```
GA-SSA/
├── run_benchmark.m              # experiment presets, metrics and outputs
├── algorithms/
│   ├── GA_SSA_Algorithm.m       # proposed hybrid algorithm
│   ├── SSA_Algorithm.m          # baselines (same interface)
│   ├── GA_Algorithm.m
│   ├── PSO_Algorithm.m
│   ├── BA_Algorithm.m
│   ├── GWO_Algorithm.m
│   ├── GOA_Algorithm.m
│   ├── SA_Algorithm.m
│   ├── MonteCarlo_Algorithm.m
│   └── SQP_Algorithm.m
├── benchmarks/
│   ├── classic23/               # 23 classical benchmark functions (F1-F23)
│   └── cec2022/                 # CEC 2022 suite: C++ source + official input data
└── utils/
    └── plot_convergence.m
```

Every algorithm shares the interface

```matlab
[best_value, convergence_curve] = <Name>_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
```

so all methods start from the same initial population in each run.

## Requirements

- MATLAB (developed with R2024a; R2020a or later is needed for `exportgraphics`)
- Optimization Toolbox, for the SQP baseline (`fmincon`)
- Statistics and Machine Learning Toolbox, for `tiedrank` and `ranksum`
- A C/C++ compiler configured for `mex`, for the CEC 2022 functions

## Quick start

```matlab
% 1. Compile the CEC 2022 test functions (once)
cd benchmarks/cec2022
mex cec22_func.cpp
cd ../..

% 2. Run an experiment preset
run_benchmark('proposed')
```

| Preset | Suite | Algorithms (the first is the reference of the Wilcoxon test) |
| --- | --- | --- |
| `primary` | classical 23 | GA, PSO, BA |
| `advanced` | classical 23 | SSA, GWO, GOA |
| `comprehensive` | CEC 2022 | SSA, GA, MC, SQP, SA |
| `proposed` | CEC 2022 | GA-SSA, SSA, GA, MC, SQP, SA |

The settings are at the top of `run_benchmark.m`: population 50, 500 iterations, 50 independent runs, CEC 2022 dimension 10, significance level 0.05. Run *r* uses random seed 100·*r*, and every algorithm in that run starts from the same initial population.

### Using GA-SSA on your own problem

```matlab
addpath('algorithms');
fobj = @(x) sum(x.^2);          % objective; x is a 1-by-dim row vector
dim = 4; n = 50; iter = 500;
lb = -10; ub = 10;
init_pop = lb + (ub - lb) .* rand(n, dim);
[best_value, curve, best_x] = GA_SSA_Algorithm(init_pop, fobj, lb, ub, dim, n, iter);
```

## Evaluation metrics

- **Average rank.** On each function, the algorithms are ranked by their mean final value over all runs (rank 1 is best). The ranks are then averaged over all functions.
- **Comprehensive Performance Score (CPS).** It measures each algorithm's position between the best and worst results of the group, averaged over the $m$ functions. A value of 1 means best in the group on every function.

$$
S_{i,j} = \frac{E_{max,j} - E_{i,j}}{E_{max,j} - E_{min,j} + \epsilon}, \qquad CPS_i = \frac{1}{m}\sum_{j=1}^{m} S_{i,j}
$$

- **Average time.** Mean wall-clock time per run.
- **Wilcoxon rank-sum test.** Each competitor is tested against the reference algorithm at $p = 0.05$ on every function. W/T/L counts the functions on which the competitor is significantly better, not significantly different, or significantly worse.

## Notes on the experimental protocol

- All algorithms get the same number of **iterations**. Because they evaluate the objective a different number of times per iteration, they get different numbers of **function evaluations (FEs)**. With $n = 50$ the approximate counts per iteration are: GA-SSA ≈ 106; SSA ≈ 61; GA, PSO, BA, GWO, GOA and MC ≈ 50; SA = 1. SQP runs `fmincon` with its default stopping criteria, which allow at most 100·*dim* evaluations. A comparison under an equal FE budget would complement these results.
- The SSA baseline includes elite opposition-based learning and a Cauchy–Gaussian mutation. PSO is the original 1995 form ($w = 1$, $c_1 = c_2 = 2$).
- `benchmarks/cec2022` contains the official CEC 2022 single-objective bound-constrained test suite: 12 functions, defined for D = 2, 10 and 20.

## Results

GA-SSA ranks first on the CEC 2022 suite, with an average rank of 1.17 and a CPS of 1.0000. On synthetic goaf inversion, its maximum mean relative error is 3.5%. Its running time is about twice that of GA or SSA.

The results below are those reported in the manuscript: MATLAB R2024a on Windows 11, population 50, 500 iterations and 50 independent runs. The CEC 2022 suite is called the enhanced CEC (ECEC) set in the manuscript. W/T/L is counted from each competitor's point of view against the reference algorithm. Best values are in bold.

### Primary swarm algorithms (classical 23 functions)

| Algorithm | Avg. rank | CPS | Avg. time (s) | W/T/L |
| --- | --- | --- | --- | --- |
| **GA** | **1.17** | **0.9760** | 0.0564 | Reference |
| PSO | 1.83 | 0.9028 | 0.0571 | 3/1/19 |
| BA | 3.00 | 0.0000 | **0.0501** | 0/0/23 |

![Mean convergence curves of GA, PSO and BA on the classical 23 functions](docs/figures/primary_classic23.png)

### Advanced swarm algorithms (classical 23 functions)

| Algorithm | Avg. rank | CPS | Avg. time (s) | W/T/L |
| --- | --- | --- | --- | --- |
| **SSA** | **1.57** | **0.8487** | **0.0723** | Reference |
| GWO | 2.04 | 0.6830 | 0.0910 | 3/4/16 |
| GOA | 2.39 | 0.3404 | 0.3101 | 6/4/13 |

![Mean convergence curves of SSA, GWO and GOA on the classical 23 functions](docs/figures/advanced_classic23.png)

### Comprehensive comparison (CEC 2022)

| Algorithm | Avg. rank | CPS | Avg. time (s) | W/T/L |
| --- | --- | --- | --- | --- |
| **SSA** | **1.67** | **0.9336** | 0.0713 | Reference |
| GA | 2.75 | 0.8992 | 0.0543 | 3/4/5 |
| Monte Carlo | 3.00 | 0.7250 | 0.0436 | 0/1/11 |
| SQP | 3.92 | 0.4168 | 0.0031 | 0/0/12 |
| SA | 4.67 | 0.1112 | **0.0011** | 0/0/12 |

![Mean convergence curves of SSA, GA, MC, SQP and SA on CEC 2022](docs/figures/comprehensive_cec2022.png)

### GA-SSA against the baselines (CEC 2022)

| Algorithm | Avg. rank | CPS | Avg. time (s) | W/T/L |
| --- | --- | --- | --- | --- |
| **GA-SSA** | **1.17** | **1.0000** | 0.1480 | Reference |
| SSA | 2.58 | 0.8605 | 0.0668 | 0/3/9 |
| GA | 2.67 | 0.8907 | 0.0511 | 1/2/9 |
| Monte Carlo | 4.00 | 0.6935 | 0.0405 | 0/0/12 |
| SQP | 4.92 | 0.4029 | 0.0031 | 0/0/12 |
| SA | 5.67 | 0.1069 | **0.0010** | 0/1/11 |

![Mean convergence curves of GA-SSA and the baselines on CEC 2022](docs/figures/proposed_cec2022.png)

### Synthetic goaf inversion

Nine synthetic deformation fields were generated with the probability integral method. They were contaminated with long-wavelength atmospheric delay, terrain-dependent residuals and Gaussian noise. Each optimizer estimated *H*, *m*, *L* and *W* within 200 iterations.

| Method | Max. mean relative error over the 9 samples |
| --- | --- |
| **GA-SSA** | **3.5%** |
| GA-PSO | 5.7% |
| PSO, GA, MC | up to 11.9% |

For GA-SSA, the relative error is at most 3.1% for mining depth, below 4.1% for mining thickness and below 4.3% for strike and dip lengths. The inversion code is not part of this repository.

### Reproducing the benchmarks

Each run of `run_benchmark` writes the following files to `results/<preset>/`:

| File | Content |
| --- | --- |
| `summary.csv` | Average rank, CPS, average time and W/T/L for each algorithm |
| `per_function.csv` | Mean and standard deviation of the final value on each function |
| `raw_results.mat` | Final values and run times of all runs, and the mean convergence curves |
| `convergence.pdf` | Mean convergence curves |

The SQP baseline in this repository uses MATLAB's default `fmincon` settings, so re-running it can give SQP values that differ from the tables above.

## Acknowledgements

`benchmarks/cec2022/cec22_func.cpp` and `input_data/` are the official code and data of the CEC 2022 Special Session and Competition on Single Objective Bound Constrained Numerical Optimization. The only change is `#include <malloc.h>` → `#include <stdlib.h>`, so the code also compiles on macOS and Linux.

## Citation

The manuscript is under review. Citation information will be added after publication.
