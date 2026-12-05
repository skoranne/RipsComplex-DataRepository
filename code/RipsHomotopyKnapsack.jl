module RipsHomotopyKnapsack

using LinearAlgebra
using SparseArrays
using Random
using Statistics
using Printf

export KnapsackInstance, GateSizingInstance, StdCellPlacementInstance, GlobalPlacementGrid,
       generate_knapsack, generate_gate_sizing, gate_sizing_to_knapsack,
       generate_stdcell_placement, placement_to_knapsack,
       generate_global_placement_grid, solve_global_placement_grid,
       solve_dantzig_greedy, solve_dantzig_3body, solve_multistart_dantzig_3body, solve_core_dp, solve_exact_dp, solve_exact_dp_val,
       RipsComplex2D, build_rips_complex, compute_persistence_1d, normalize_rkhs_features,
       chebyshev_spectral_solve, compute_harmonic_centrality,
       RipsOrthogonalNet, train_rips_ann!, verify_rips_hvp_gradient,
       train_0d_coreset_ann!, generate_orthogonal_instances,
       solve_rips_homotopy, solve_rips_homotopy_pure_tensor, solve_oneshot_ann, run_benchmark

_fmt_bytes(b::Real) = b < 1024 ? @sprintf("%dB", b) :
    b < 1024^2 ? @sprintf("%.1fKiB", b / 1024) :
    b < 1024^3 ? @sprintf("%.1fMiB", b / 1024^2) : @sprintf("%.2fGiB", b / 1024^3)

function _log_step(name::AbstractString, t::Real, bytes::Integer = 0; extra::AbstractString = "")
    mem = bytes > 0 ? " | alloc=$(_fmt_bytes(bytes))" : ""
    ex = isempty(extra) ? "" : " | $extra"
    @printf("[progress] %-42s %8.3fs%s%s\n", name, t, mem, ex)
    flush(stdout)
end

# ==============================================================================
# 1. COMBINATORIAL & VLSI CAD INSTANCES (GATE SIZING, GLOBAL PLACEMENT, KNAPSACK)
# ==============================================================================

struct KnapsackInstance
    p::Vector{Float64}   # profits / slack recovery / HPWL wirelength gain
    w::Vector{Float64}   # weights / power cost / cell site width
    C::Float64           # capacity / power / row-site budget
    regime::Symbol       # :uncorrelated, :weakly_corr, :strongly_corr, :subset_sum, :vlsi_gate_sizing, :stdcell_placement
end

"""
VLSI Timing-Constrained Gate Sizing / Dual-Vth Assignment Instance:
Given n gates on a critical timing cone, selecting upsized/low-Vth variant z_i in {0,1}
recovers slack delta_s[i] (ps) at quantized incremental dynamic+leakage power cost
delta_p[i] (uW), subject to cone power budget P_budget.
"""
struct GateSizingInstance
    delta_s::Vector{Float64}   # slack recovery (ps)
    delta_p::Vector{Float64}   # incremental power cost (integer uW ticks)
    P_budget::Float64          # power budget (uW)
    fanout::Vector{Int}        # gate fanout load
end

function generate_gate_sizing(rng::AbstractRNG, n::Int)
    fanout = rand(rng, 1:8, n)
    delta_p = round.(Float64.(rand(rng, 10:120, n)) .* (1.0 .+ 0.15 .* fanout))
    delta_s = delta_p .+ 18.0 .+ Float64.(rand(rng, -4:4, n))
    P_budget = floor(0.50 * sum(delta_p))
    return GateSizingInstance(delta_s, delta_p, P_budget, fanout)
end

gate_sizing_to_knapsack(gs::GateSizingInstance) =
    KnapsackInstance(gs.delta_s, gs.delta_p, gs.P_budget, :vlsi_gate_sizing)

"""
VLSI Standard Cell Global Placement (GCell / Row Congestion Window Legalization):
Given n candidate standard cells (INV, NAND2, NOR2, AOI22, MUX2, DFF) competing for
an over-congested GCell bin or placement row of discrete site capacity `row_cap`,
retaining cell i in its minimum-wirelength target bin/row (z_i = 1) vs displacing it
to an adjacent row/bin (z_i = 0) saves timing-weighted HPWL displacement cost `delta_hpwl[i]`.
"""
struct StdCellPlacementInstance
    delta_hpwl::Vector{Float64}  # timing-weighted HPWL displacement gain
    site_width::Vector{Float64}  # discrete cell width in placement sub-sites
    row_cap::Float64             # legal placement site capacity of row/GCell window
    pin_count::Vector{Int}       # cell pin count (2..8)
end

function generate_stdcell_placement(rng::AbstractRNG, n::Int; target_util::Float64 = 0.50)
    # Discrete standard-cell widths (2x..20x unit placement sites, scaled x10 for fine pitch)
    lib_widths = (20, 30, 40, 60, 80, 120, 160, 200)
    site_width = Float64[lib_widths[rand(rng, 1:length(lib_widths))] for _ in 1:n]
    pin_count = [w <= 30 ? rand(rng, 2:3) : (w <= 80 ? rand(rng, 3:5) : rand(rng, 5:8)) for w in site_width]
    delta_hpwl = site_width .+ 14.0 .+ 1.5 .* Float64.(pin_count) .+ Float64.(rand(rng, -2:2, n))
    row_cap = floor(target_util * sum(site_width))
    return StdCellPlacementInstance(delta_hpwl, site_width, row_cap, pin_count)
end

placement_to_knapsack(pl::StdCellPlacementInstance) =
    KnapsackInstance(pl.delta_hpwl, pl.site_width, pl.row_cap, :stdcell_placement)

"""
2D Multi-Window Standard Cell Global Placement Grid:
Models G congested placement windows/rows across a die (total cells = G * n_per_window),
resolved simultaneously without row-capacity overflow.
"""
struct GlobalPlacementGrid
    windows::Vector{StdCellPlacementInstance}
    grid_rows::Int
    grid_cols::Int
end

function generate_global_placement_grid(rng::AbstractRNG, grid_rows::Int, grid_cols::Int,
                                        n_per_window::Int; target_util::Float64 = 0.50)
    G = grid_rows * grid_cols
    windows = [generate_stdcell_placement(rng, n_per_window; target_util = target_util) for _ in 1:G]
    return GlobalPlacementGrid(windows, grid_rows, grid_cols)
end

"""
Generate synthetic Knapsack instances across Pisinger regimes, VLSI gate sizing,
and VLSI standard cell global placement windows.
"""
function generate_knapsack(rng::AbstractRNG, n::Int; regime::Symbol = :strongly_corr, R::Int = 1000)
    regime == :vlsi_gate_sizing && return gate_sizing_to_knapsack(generate_gate_sizing(rng, n))
    regime == :stdcell_placement && return placement_to_knapsack(generate_stdcell_placement(rng, n))
    w = Float64.(rand(rng, 1:R, n))
    if regime == :uncorrelated
        p = Float64.(rand(rng, 1:R, n))
    elseif regime == :weakly_corr
        p = [max(1.0, w[i] + rand(rng, -div(R, 10):div(R, 10))) for i in 1:n]
    elseif regime == :strongly_corr
        p = w .+ (R / 10.0)
    elseif regime == :subset_sum
        p = copy(w)
    else
        error("Unknown regime: $regime")
    end
    C = floor(0.5 * sum(w))
    return KnapsackInstance(p, w, C, regime)
end

# ==============================================================================
# 2. CLASSICAL BASELINES (DANTZIG GREEDY + EXPANDING-CORE & 1D EXACT BELLMAN DP)
# ==============================================================================

function solve_dantzig_greedy(inst::KnapsackInstance)
    n = length(inst.p)
    order = sortperm(1:n; by = i -> inst.p[i] / inst.w[i], rev = true)
    x = zeros(Int, n)
    rem_C = inst.C
    b = n
    for (rank, idx) in enumerate(order)
        if inst.w[idx] <= rem_C + 1e-9
            x[idx] = 1
            rem_C -= inst.w[idx]
        else
            b = rank
            break
        end
    end
    rho_star = inst.p[order[b]] / inst.w[order[b]]

    # 1-swap local polish
    best_val = dot(inst.p, x)
    for idx_in in order
        x[idx_in] == 0 && continue
        for idx_out in order
            x[idx_out] == 1 && continue
            new_w = (inst.C - rem_C) - inst.w[idx_in] + inst.w[idx_out]
            if new_w <= inst.C + 1e-9
                new_val = best_val - inst.p[idx_in] + inst.p[idx_out]
                if new_val > best_val + 1e-9
                    x[idx_in] = 0
                    x[idx_out] = 1
                    rem_C = inst.C - new_w
                    best_val = new_val
                    break
                end
            end
        end
    end
    return best_val, x, order, b, rho_star
end

function solve_core_dp(inst::KnapsackInstance; core_radius::Int = 8)
    n = length(inst.p)
    _, _, order, b, _ = solve_dantzig_greedy(inst)
    lo = max(1, b - core_radius)
    hi = min(n, b + core_radius)

    x = zeros(Int, n)
    fixed_w = 0.0
    fixed_p = 0.0
    for rank in 1:(lo - 1)
        idx = order[rank]
        if fixed_w + inst.w[idx] <= inst.C + 1e-9
            x[idx] = 1
            fixed_w += inst.w[idx]
            fixed_p += inst.p[idx]
        end
    end

    cap = max(0, round(Int, inst.C - fixed_w))
    core_indices = order[lo:hi]
    m = length(core_indices)
    dp = fill(-Inf, m + 1, cap + 1)
    dp[1, 1] = 0.0
    take = falses(m, cap + 1)

    @inbounds for i in 1:m
        idx = core_indices[i]
        wi = round(Int, inst.w[idx])
        pi = inst.p[idx]
        for c in 0:cap
            v = dp[i, c + 1]
            if c >= wi && dp[i, c - wi + 1] + pi > v
                v = dp[i, c - wi + 1] + pi
                take[i, c + 1] = true
            end
            dp[i + 1, c + 1] = v
        end
    end

    best_c = argmax(@view(dp[m + 1, :])) - 1
    best_core_p = dp[m + 1, best_c + 1]
    c_curr = best_c
    for i in m:-1:1
        if take[i, c_curr + 1]
            idx = core_indices[i]
            x[idx] = 1
            c_curr -= round(Int, inst.w[idx])
        end
    end
    return fixed_p + best_core_p, x
end

solve_exact_dp(inst::KnapsackInstance) = solve_core_dp(inst; core_radius = length(inst.p))

"""
Memory-optimal O(C)-space exact 1D Bellman DP value solver for large-scale
optimality gap verification (n = 200..2000+).
"""
function solve_exact_dp_val(inst::KnapsackInstance)
    cap = round(Int, inst.C)
    dp = zeros(Float64, cap + 1)
    @inbounds for i in eachindex(inst.p)
        wi = round(Int, inst.w[i])
        pi = inst.p[i]
        for c in cap:-1:wi
            v = dp[c - wi + 1] + pi
            if v > dp[c + 1]
                dp[c + 1] = v
            end
        end
    end
    return dp[cap + 1]
end

# ==============================================================================
# 3. BREAK-ITEM INVARIANT S^1 FEATURES & 2-SKELETON VIETORIS-RIPS COMPLEX
# ==============================================================================

function extract_item_features(inst::KnapsackInstance)
    n = length(inst.p)
    _, _, order, b, rho_star = solve_dantzig_greedy(inst)
    rank_of = invperm(order)

    mean_w = mean(inst.w)
    std_w = std(inst.w) + 1e-8
    mean_p = mean(inst.p) + 1e-8

    F = zeros(Float64, 8, n)
    @inbounds for i in 1:n
        rho_i = inst.p[i] / inst.w[i]
        rel_rho = (rho_i - rho_star) / (abs(rho_star) + 1e-8)
        w_norm = inst.w[i] / inst.C
        z_w = (inst.w[i] - mean_w) / std_w
        rank_dist = (rank_of[i] - b) / max(1.0, n / 2.0)
        reduced_cost = (inst.p[i] - rho_star * inst.w[i]) / mean_p
        # S^1 modular residue embedding preserves periodic weight-tie 1-cycles (H1)
        theta_mod = 2π * (inst.w[i] / max(1.0, mean_w))
        sin_mod = sin(theta_mod)
        cos_mod = cos(theta_mod)
        slack_fit = tanh((inst.C * 0.5 - inst.w[i]) / std_w)

        F[:, i] .= (rel_rho, w_norm, z_w, rank_dist, reduced_cost, sin_mod, cos_mod, slack_fit)
    end
    return F, order, b, rho_star
end

"""
Center empirical NTK tangent vectors (removing constant bias cone collapse) and
project onto the unit sphere S^(p-1).
"""
function normalize_rkhs_features(Phi::AbstractMatrix{Float64})
    M = size(Phi, 2)
    Out = M > 1 ? (Phi .- mean(Phi; dims = 2)) : copy(Phi)
    @inbounds for j in 1:M
        nrm = norm(@views(Out[:, j]))
        nrm > 1e-12 && (Out[:, j] ./= nrm)
    end
    return Out
end

struct RipsComplex2D
    vertices::Matrix{Float64}               # p x M normalized RKHS features
    edges::Vector{Tuple{Int, Int}}          # 1-simplices
    triangles::Vector{Tuple{Int, Int, Int}} # 2-simplices
    epsilon::Float64
    beta0::Int                              # H0 connected components
    beta1::Int                              # H1 non-bounding 1-cycles
    B1::SparseMatrixCSC{Float64, Int}       # vertex-edge incidence
    B2::SparseMatrixCSC{Float64, Int}       # edge-triangle incidence
    L1::SparseMatrixCSC{Float64, Int}       # Hodge 1-Laplacian B1'*B1 + B2*B2'
end

function build_rips_complex(V::Matrix{Float64}, epsilon::Float64; compute_homology::Bool = true)
    _, M = size(V)
    G = V' * V
    nrms2 = vec(sum(abs2, V; dims = 1))
    eps2 = epsilon^2 + 1e-12

    edges = Tuple{Int, Int}[]
    adj = [falses(M) for _ in 1:M]
    @inbounds for i in 1:M, j in (i+1):M
        if max(0.0, nrms2[i] + nrms2[j] - 2.0 * G[i, j]) <= eps2
            push!(edges, (i, j))
            adj[i][j] = true
            adj[j][i] = true
        end
    end

    triangles = Tuple{Int, Int, Int}[]
    @inbounds for (i, j) in edges
        for k in (j+1):M
            if adj[i][k] && adj[j][k]
                push!(triangles, (i, j, k))
            end
        end
    end

    parent = collect(1:M)
    find_root(x) = (parent[x] == x ? x : (parent[x] = find_root(parent[x])))
    for (i, j) in edges
        ri, rj = find_root(i), find_root(j)
        ri != rj && (parent[ri] = rj)
    end
    beta0 = count(i -> find_root(i) == i, 1:M)

    if !compute_homology
        return RipsComplex2D(V, edges, triangles, epsilon, beta0, 0,
                             spzeros(Float64, 0, 0), spzeros(Float64, 0, 0), spzeros(Float64, 0, 0))
    end

    E = length(edges)
    T = length(triangles)
    edge_idx = Dict{Tuple{Int, Int}, Int}(e => idx for (idx, e) in enumerate(edges))

    I1 = Vector{Int}(undef, 2 * E)
    J1 = Vector{Int}(undef, 2 * E)
    V1 = Vector{Float64}(undef, 2 * E)
    for (e_id, (u, v)) in enumerate(edges)
        I1[2*e_id - 1] = u; J1[2*e_id - 1] = e_id; V1[2*e_id - 1] = -1.0
        I1[2*e_id]     = v; J1[2*e_id]     = e_id; V1[2*e_id]     =  1.0
    end
    B1 = sparse(I1, J1, V1, M, E)

    I2 = Vector{Int}(undef, 3 * T)
    J2 = Vector{Int}(undef, 3 * T)
    V2 = Vector{Float64}(undef, 3 * T)
    for (t_id, (u, v, w)) in enumerate(triangles)
        I2[3*t_id - 2] = edge_idx[(u, v)]; J2[3*t_id - 2] = t_id; V2[3*t_id - 2] =  1.0
        I2[3*t_id - 1] = edge_idx[(u, w)]; J2[3*t_id - 1] = t_id; V2[3*t_id - 1] = -1.0
        I2[3*t_id]     = edge_idx[(v, w)]; J2[3*t_id]     = t_id; V2[3*t_id]     =  1.0
    end
    B2 = sparse(I2, J2, V2, E, T)

    B2B2t = B2 * B2'
    L1 = B1' * B1 + B2B2t
    # Compute rank(B2) via E x E symmetric Gram matrix B2*B2' (avoids dense E x T allocation)
    rank_B2 = T == 0 ? 0 : rank(Symmetric(Matrix(B2B2t)); rtol = 1e-9)
    beta1 = max(0, E - M + beta0 - rank_B2)

    return RipsComplex2D(V, edges, triangles, epsilon, beta0, beta1, B1, B2, L1)
end

"""
Multi-scale 1-dimensional topological persistence Pers_1 across a filtration grid.
"""
function compute_persistence_1d(V::Matrix{Float64}; eps_grid = [0.55, 0.70, 0.85, 1.00])
    pers1 = 0.0
    for k in 1:(length(eps_grid) - 1)
        rc = build_rips_complex(V, eps_grid[k]; compute_homology = true)
        pers1 += rc.beta1 * (eps_grid[k + 1] - eps_grid[k])
    end
    return pers1
end

# ==============================================================================
# 4. CHEBYSHEV SPECTRAL LINEAR SOLVER & HARMONIC 1-COCHAIN PROJECTION
# ==============================================================================

"""
Chebyshev Polynomial Spectral Linear System Solver (Golub-Varga semi-iteration /
Clenshaw matrix polynomial filtering) with power-iteration spectral bound and batched RHS.
"""
function chebyshev_spectral_solve(A::AbstractMatrix{Float64}, B::AbstractVecOrMat{Float64};
                                  degree::Int = 35, tau_min::Float64 = 1e-2)
    n = size(A, 1)
    n == 0 && return copy(B)
    v = fill(1.0 / sqrt(n), n)
    lmax_est = 1.0
    for _ in 1:8
        w = A * v
        lmax_est = norm(w)
        lmax_est > 1e-12 && (v = w ./ lmax_est)
    end
    lambda_max = max(1.05 * lmax_est, 2.0 * tau_min)
    lmin = min(tau_min, 0.5 * lambda_max)
    eff_deg = max(degree, min(160, ceil(Int, 3.5 * sqrt(lambda_max / max(lmin, 1e-6)))))

    alpha = (lambda_max - lmin) / 2.0
    beta  = (lambda_max + lmin) / 2.0
    apply_Atilde(X) = (A * X .- beta .* X) ./ alpha

    N_quad = max(128, 4 * eff_deg)
    c = zeros(Float64, eff_deg + 1)
    for k in 0:eff_deg
        s = 0.0
        for j in 0:(N_quad - 1)
            theta = π * (j + 0.5) / N_quad
            s += (1.0 / (alpha * cos(theta) + beta)) * cos(k * theta)
        end
        c[k + 1] = (k == 0 ? 1.0 : 2.0) * s / N_quad
    end

    T_prev = copy(B)
    X = c[1] .* T_prev
    if eff_deg >= 1
        T_curr = apply_Atilde(B)
        X .+= c[2] .* T_curr
        for k in 2:eff_deg
            T_next = 2.0 .* apply_Atilde(T_curr) .- T_prev
            X .+= c[k + 1] .* T_next
            T_prev, T_curr = T_curr, T_next
        end
    end
    return X
end

function compute_harmonic_centrality(rips::RipsComplex2D, psi::Vector{Float64},
                                     w_core::Vector{Float64}, rem_cap::Float64;
                                     skeleton_order::Int = 2, tau_H::Float64 = 0.05)
    M = size(rips.vertices, 2)
    E = length(rips.edges)
    centrality = zeros(Float64, M)
    div_pot = zeros(Float64, M)
    (skeleton_order == 0 || E == 0) && return centrality, div_pot

    w_scale = std(w_core) + 0.25 * mean(w_core) + 1e-8
    target_pair = clamp(rem_cap / max(1.0, 0.25 * M), minimum(w_core), 2.0 * maximum(w_core))
    omega = zeros(Float64, E)
    for (e_id, (u, v)) in enumerate(rips.edges)
        unc = sqrt(max(0.0, (1.0 - 0.5 * abs(psi[u])) * (1.0 - 0.5 * abs(psi[v]))))
        omega[e_id] = (psi[v] - psi[u]) * tanh((w_core[u] + w_core[v] - target_pair) / w_scale) * unc
    end

    L_op = skeleton_order == 1 ? (rips.B1' * rips.B1 + tau_H * sparse(I, E, E)) :
                                 (rips.L1 + tau_H * sparse(I, E, E))
    omega_harm = tau_H .* chebyshev_spectral_solve(L_op, omega; degree = 35, tau_min = tau_H)

    for (e_id, (u, v)) in enumerate(rips.edges)
        w_abs = abs(omega_harm[e_id])
        centrality[u] += w_abs
        centrality[v] += w_abs
    end
    div_pot .= rips.B1 * omega_harm
    maximum(abs, centrality) > 1e-12 && (centrality ./= maximum(abs, centrality))
    maximum(abs, div_pot) > 1e-12 && (div_pot ./= maximum(abs, div_pot))
    return centrality, div_pot
end

function compute_harmonic_centrality(rips::RipsComplex2D, psi::Vector{Float64};
                                     skeleton_order::Int = 2, tau_H::Float64 = 0.05)
    M = size(rips.vertices, 2)
    c, _ = compute_harmonic_centrality(rips, psi, ones(Float64, M), 0.5 * M;
                                       skeleton_order = skeleton_order, tau_H = tau_H)
    return c
end

# ==============================================================================
# 5. ANN WITH 1-SIMPLEX & 2-SIMPLEX RIPS-ORTHOGONAL BACKPROPAGATION
# ==============================================================================

mutable struct RipsOrthogonalNet
    W1::Matrix{Float64}
    b1::Vector{Float64}
    W2::Matrix{Float64}
    b2::Vector{Float64}
end

function RipsOrthogonalNet(rng::AbstractRNG, d::Int, hidden::Int = 24)
    return RipsOrthogonalNet(
        randn(rng, hidden, d) .* sqrt(2.0 / d),
        zeros(Float64, hidden),
        randn(rng, 1, hidden) .* sqrt(1.0 / hidden),
        zeros(Float64, 1)
    )
end

silu(z) = z / (1.0 + exp(-z))
dsilu(z) = (s = 1.0 / (1.0 + exp(-z)); s * (1.0 + z * (1.0 - s)))
d2silu(z) = (s = 1.0 / (1.0 + exp(-z)); s * (1.0 - s) * (2.0 + z * (1.0 - 2.0 * s)))

function forward_and_tangent(net::RipsOrthogonalNet, X::Matrix{Float64})
    d, N = size(X)
    H_dim = size(net.W1, 1)
    Z1 = net.W1 * X .+ net.b1
    A1 = silu.(Z1)
    logits = vec(net.W2 * A1 .+ net.b2)

    p_dim = H_dim * d + 2 * H_dim + 1
    Phi = zeros(Float64, p_dim, N)
    @inbounds for i in 1:N
        idx = 1
        for c in 1:d, r in 1:H_dim
            Phi[idx, i] = net.W2[1, r] * dsilu(Z1[r, i]) * X[c, i]
            idx += 1
        end
        for r in 1:H_dim
            Phi[idx, i] = net.W2[1, r] * dsilu(Z1[r, i])
            idx += 1
        end
        for r in 1:H_dim
            Phi[idx, i] = A1[r, i]
            idx += 1
        end
        Phi[idx, i] = 1.0
    end
    return logits, Z1, A1, Phi
end

"""
Compute exact analytical loss and parameter gradients (BCE + second-order Hessian-vector
product pullback through centered spherical NTK features `Phi_hat(theta)`) on a Rips subcomplex.
Edge penalty uses a C^1 smooth squared cutoff in filtration distance to avoid jump/chatter at ε.
"""
function _rips_subcomplex_hvp!(gW1::Matrix{Float64}, gb1::Vector{Float64}, gW2::Matrix{Float64},
                               net::RipsOrthogonalNet, X_sub::AbstractMatrix{Float64},
                               Z1_sub::AbstractMatrix{Float64}, Phi_raw::AbstractMatrix{Float64},
                               y_sub::AbstractVector{Float64}, edges::Vector{Tuple{Int,Int}},
                               triangles::Vector{Tuple{Int,Int,Int}};
                               mu_1::Float64 = 0.25, mu_2::Float64 = 0.05, gamma_G::Float64 = 0.25,
                               rips_eps::Float64 = 0.75)
    d, M = size(X_sub)
    H_dim = size(net.W1, 1)
    phi_mean = mean(Phi_raw; dims = 2)
    Phi_c = Phi_raw .- phi_mean
    r_norms = [sqrt(sum(abs2, @views(Phi_c[:, j])) + 1e-12) for j in 1:M]
    Phi_hat = Phi_c ./ reshape(r_norms, 1, M)

    y_sign = 2.0 .* y_sub .- 1.0
    dPhi_hat = zeros(Float64, size(Phi_raw))
    loss_r = 0.0

    if mu_1 > 0.0 && !isempty(edges)
        opp_edges = [(u, v) for (u, v) in edges if y_sign[u] * y_sign[v] < 0]
        n_opp = max(1, length(opp_edges))
        eps2 = rips_eps^2
        for (u, v) in opp_edges
            c_uv = dot(@views(Phi_hat[:, u]), @views(Phi_hat[:, v]))
            if c_uv > 0.0
                d2 = max(0.0, 2.0 - 2.0 * c_uv)   # ||phi_u-phi_v||^2
                w = max(0.0, eps2 - d2)            # smooth C^1 cutoff at filtration boundary
                if w > 0.0
                    w2 = w * w
                    loss_r += 0.5 * mu_1 * (c_uv^2) * w2 / n_opp
                    # d/dc_uv [c_uv^2 * (eps2 - 2 + 2c_uv)^2] = 2*c_uv*w2 + 4*c_uv^2*w
                    g = mu_1 * (c_uv * w2 + 2.0 * c_uv^2 * w) / n_opp
                    dPhi_hat[:, u] .+= g .* @views(Phi_hat[:, v])
                    dPhi_hat[:, v] .+= g .* @views(Phi_hat[:, u])
                end
            end
        end
    end

    if mu_2 > 0.0 && !isempty(triangles)
        mix_tris = [(u, v, w) for (u, v, w) in triangles if !(y_sub[u] == y_sub[v] == y_sub[w])]
        n_mt = max(1, length(mix_tris))
        for (u, v, w) in mix_tris
            c_uv = dot(@views(Phi_hat[:, u]), @views(Phi_hat[:, v]))
            c_uw = dot(@views(Phi_hat[:, u]), @views(Phi_hat[:, w]))
            c_vw = dot(@views(Phi_hat[:, v]), @views(Phi_hat[:, w]))
            detG = 1.0 + 2.0 * c_uv * c_uw * c_vw - c_uv^2 - c_uw^2 - c_vw^2
            gap = gamma_G - detG
            if gap > 0.0
                loss_r += mu_2 * (gap^2) / n_mt
                s = 2.0 * mu_2 * gap / n_mt
                dc_uv = 2.0 * s * (c_uv - c_uw * c_vw)
                dc_uw = 2.0 * s * (c_uw - c_uv * c_vw)
                dc_vw = 2.0 * s * (c_vw - c_uv * c_uw)
                dPhi_hat[:, u] .+= dc_uv .* @views(Phi_hat[:, v]) .+ dc_uw .* @views(Phi_hat[:, w])
                dPhi_hat[:, v] .+= dc_uv .* @views(Phi_hat[:, u]) .+ dc_vw .* @views(Phi_hat[:, w])
                dPhi_hat[:, w] .+= dc_uw .* @views(Phi_hat[:, u]) .+ dc_vw .* @views(Phi_hat[:, v])
            end
        end
    end

    # Pull back through spherical projection & centering
    dPhi_c = zeros(Float64, size(Phi_raw))
    @inbounds for j in 1:M
        proj = dot(@views(Phi_hat[:, j]), @views(dPhi_hat[:, j]))
        dPhi_c[:, j] .= (@views(dPhi_hat[:, j]) .- proj .* @views(Phi_hat[:, j])) ./ r_norms[j]
    end
    dPhi = dPhi_c .- mean(dPhi_c; dims = 2)

    # Exact Hessian-vector product pullback through Phi(theta) = grad_theta f_theta(X)
    @inbounds for j in 1:M
        dP_W1 = reshape(@views(dPhi[1:(H_dim * d), j]), H_dim, d)
        dP_b1 = @views(dPhi[(H_dim * d + 1):(H_dim * d + H_dim), j])
        dP_W2 = @views(dPhi[(H_dim * d + H_dim + 1):(H_dim * d + 2 * H_dim), j])
        q = dP_W1 * @views(X_sub[:, j]) .+ dP_b1
        for r in 1:H_dim
            s1 = dsilu(Z1_sub[r, j])
            s2 = d2silu(Z1_sub[r, j])
            gW2[1, r] += s1 * q[r]
            dz_r = net.W2[1, r] * s2 * q[r] + dP_W2[r] * s1
            gb1[r] += dz_r
            for c in 1:d
                gW1[r, c] += dz_r * X_sub[c, j]
            end
        end
    end
    return loss_r
end

"""
Verify analytical HVP gradient of the coupled 1-/2-simplex Rips loss against central finite differences.
"""
function verify_rips_hvp_gradient(; seed::Int = 42)
    rng = MersenneTwister(seed)
    d = 8; H = 8; M = 14
    net = RipsOrthogonalNet(rng, d, H)
    X = randn(rng, d, M)
    y = Float64.(rand(rng, Bool, M))
    _, _, _, Phi0 = forward_and_tangent(net, X)
    rips0 = build_rips_complex(normalize_rkhs_features(Phi0), 1.15; compute_homology = false)

    eval_loss_grad(n_try) = begin
        logits, Z1, A1, Phi = forward_and_tangent(n_try, X)
        probs = 1.0 ./ (1.0 .+ exp.(-logits))
        l_bce = mean(max.(logits, 0.0) .- logits .* y .+ log1p.(exp.(-abs.(logits))))
        dlogit = (probs .- y) ./ M
        gW2 = reshape(dlogit, 1, M) * A1'
        gb2 = [sum(dlogit)]
        dZ1 = (n_try.W2' * reshape(dlogit, 1, M)) .* dsilu.(Z1)
        gW1 = dZ1 * X'
        gb1 = vec(sum(dZ1; dims = 2))
        l_rips = _rips_subcomplex_hvp!(gW1, gb1, gW2, n_try, X, Z1, Phi, y, rips0.edges, rips0.triangles;
                                       mu_1 = 0.30, mu_2 = 0.06, rips_eps = 1.15)
        (l_bce + l_rips, gW1, gb1, gW2, gb2)
    end

    _, gW1, _, gW2, _ = eval_loss_grad(net)
    eps = 1e-6
    fd_W1 = similar(gW1)
    for k in eachindex(net.W1)
        np = deepcopy(net); np.W1[k] += eps; lp, _ = eval_loss_grad(np)
        nm = deepcopy(net); nm.W1[k] -= eps; lm, _ = eval_loss_grad(nm)
        fd_W1[k] = (lp - lm) / (2 * eps)
    end
    fd_W2 = similar(gW2)
    for k in eachindex(net.W2)
        np = deepcopy(net); np.W2[k] += eps; lp, _ = eval_loss_grad(np)
        nm = deepcopy(net); nm.W2[k] -= eps; lm, _ = eval_loss_grad(nm)
        fd_W2[k] = (lp - lm) / (2 * eps)
    end
    return (rel_err_W1 = norm(gW1 .- fd_W1) / max(1e-12, norm(fd_W1)),
            rel_err_W2 = norm(gW2 .- fd_W2) / max(1e-12, norm(fd_W2)))
end

function train_rips_ann!(net::RipsOrthogonalNet, X::Matrix{Float64}, y::Vector{Float64};
                         epochs::Int = 80, lr::Float64 = 0.03,
                         rips_eps::Float64 = 0.75, mu_1::Float64 = 0.25, mu_2::Float64 = 0.05)
    d, N = size(X)
    boundary_order = sortperm(1:N; by = i -> abs(X[4, i]))

    for ep in 1:epochs
        logits, Z1, A1, Phi = forward_and_tangent(net, X)
        probs = 1.0 ./ (1.0 .+ exp.(-clamp.(logits, -20.0, 20.0)))
        dlogit = (probs .- y) ./ N

        gW2 = reshape(dlogit, 1, N) * A1' .+ 1e-4 .* net.W2
        gb2 = [sum(dlogit)]
        dA1 = net.W2' * reshape(dlogit, 1, N)
        dZ1 = dA1 .* dsilu.(Z1)
        gW1 = dZ1 * X' .+ 1e-4 .* net.W1
        gb1 = vec(sum(dZ1; dims = 2))

        if mu_1 > 0.0 || mu_2 > 0.0
            m_sub = min(N, 96)
            offset = mod((ep - 1) * 32, max(1, N - m_sub + 1))
            sub_idx = boundary_order[(1 + offset):(offset + m_sub)]
            Phi_sub = normalize_rkhs_features(@views(Phi[:, sub_idx]))
            rips = build_rips_complex(Phi_sub, rips_eps; compute_homology = false)
            _rips_subcomplex_hvp!(gW1, gb1, gW2, net,
                                  @views(X[:, sub_idx]), @views(Z1[:, sub_idx]),
                                  @views(Phi[:, sub_idx]), @views(y[sub_idx]),
                                  rips.edges, rips.triangles;
                                  mu_1 = mu_1, mu_2 = mu_2, rips_eps = rips_eps)
        end

        net.W2 .-= lr .* gW2
        net.b2 .-= lr .* gb2
        net.W1 .-= lr .* gW1
        net.b1 .-= lr .* gb1
    end
end

"""
0D Sener-Savarese Farthest-Point Core-Set Baseline Trainer:
Selects unshifted instances via 0-dimensional Euclidean farthest-point vertex traversal
without Dual-RKHS Schur leverage or 1-/2-simplex Rips regularization.
"""
function train_0d_coreset_ann!(rng::AbstractRNG, net::RipsOrthogonalNet,
                               X_seed::Matrix{Float64}, y_seed::Vector{Float64}, n_items::Int;
                               rounds::Int = 4, pool_size::Int = 24, select_k::Int = 4)
    X_cs = copy(X_seed)
    y_cs = copy(y_seed)
    selected_means = [vec(mean(X_cs[:, (50*(i-1)+1):min(end, 50*i)]; dims = 2)) for i in 1:max(1, div(size(X_cs, 2), n_items))]
    for _ in 1:rounds
        cand_X = Matrix{Float64}[]
        cand_y = Vector{Float64}[]
        cand_m = Vector{Float64}[]
        for _ in 1:pool_size
            inst = generate_knapsack(rng, n_items; regime = :uncorrelated)
            _, x_opt = solve_exact_dp(inst)
            F, _, _, _ = extract_item_features(inst)
            push!(cand_X, F); push!(cand_y, Float64.(x_opt)); push!(cand_m, vec(mean(F; dims = 2)))
        end
        for _ in 1:select_k
            dists = [minimum(norm(cm .- sm) for sm in selected_means) for cm in cand_m]
            best_i = argmax(dists)
            X_cs = hcat(X_cs, cand_X[best_i])
            append!(y_cs, cand_y[best_i])
            push!(selected_means, cand_m[best_i])
            cand_m[best_i] .= selected_means[1]
        end
        train_rips_ann!(net, X_cs, y_cs; epochs = 50, mu_1 = 0.0, mu_2 = 0.0)
    end
    return X_cs, y_cs
end

# ==============================================================================
# 6. ACTIVE DUAL-RKHS ORTHOGONAL SYNTHESIS (SCHUR-COMPLEMENT LEVERAGE)
# ==============================================================================

function generate_orthogonal_instances(rng::AbstractRNG, net::RipsOrthogonalNet,
                                       X_existing::Matrix{Float64}, n_items::Int;
                                       pool_size::Int = 24, select_k::Int = 4, tau::Float64 = 0.25)
    candidates = KnapsackInstance[]
    cand_X = Matrix{Float64}[]
    cand_y = Vector{Float64}[]

    regimes = (:subset_sum, :strongly_corr, :vlsi_gate_sizing, :stdcell_placement)
    for idx in 1:pool_size
        reg = regimes[mod1(idx, length(regimes))]
        inst = generate_knapsack(rng, n_items; regime = reg)
        _, x_opt = solve_exact_dp(inst)
        F, _, _, _ = extract_item_features(inst)
        push!(candidates, inst)
        push!(cand_X, F)
        push!(cand_y, Float64.(x_opt))
    end

    n_anchor = min(size(X_existing, 2), 120)
    anchor_cols = X_existing[:, round.(Int, range(1, size(X_existing, 2); length = n_anchor))]
    _, _, _, Phi_anc_raw = forward_and_tangent(net, anchor_cols)
    anc_mean = mean(Phi_anc_raw; dims = 2)
    Phi_anc = Phi_anc_raw .- anc_mean
    for c in 1:size(Phi_anc, 2)
        Phi_anc[:, c] ./= (norm(@views(Phi_anc[:, c])) + 1e-8)
    end
    K_reg = Symmetric(Phi_anc' * Phi_anc) + tau * I

    scores = zeros(Float64, pool_size)
    for idx in 1:pool_size
        _, _, _, Phi_c_raw = forward_and_tangent(net, cand_X[idx])
        Phi_c = Phi_c_raw .- anc_mean
        for c in 1:size(Phi_c, 2)
            Phi_c[:, c] ./= (norm(@views(Phi_c[:, c])) + 1e-8)
        end
        K_rhs = Phi_anc' * Phi_c
        Alpha = chebyshev_spectral_solve(K_reg, K_rhs; degree = 35, tau_min = tau)
        perp_sum = 0.0
        for c in 1:n_items
            norm_v_sq = dot(@views(Phi_c[:, c]), @views(Phi_c[:, c]))
            perp_sum += clamp(norm_v_sq - dot(@views(K_rhs[:, c]), @views(Alpha[:, c])), 0.0, 1.0)
        end
        scores[idx] = perp_sum / n_items
    end

    chosen = sortperm(scores; rev = true)[1:select_k]
    return candidates[chosen], cand_X[chosen], cand_y[chosen], mean(scores[chosen])
end

# ==============================================================================
# 7. CORE-WINDOWED HOMOTOPY CONTINUATION SOLVER (NO EXTERNAL DP FALLBACK)
# ==============================================================================

function solve_oneshot_ann(inst::KnapsackInstance, net::RipsOrthogonalNet)
    n = length(inst.p)
    F, _, _, _ = extract_item_features(inst)
    logits, _, _, _ = forward_and_tangent(net, F)
    probs = 1.0 ./ (1.0 .+ exp.(-clamp.(logits, -15.0, 15.0)))
    order = sortperm(1:n; by = i -> probs[i] * (inst.p[i] / inst.w[i]), rev = true)
    x = zeros(Int, n)
    used_w = 0.0
    for i in order
        if used_w + inst.w[i] <= inst.C + 1e-9
            x[i] = 1
            used_w += inst.w[i]
        end
    end
    return dot(inst.p, x), x
end

"""
Branchless Fixed-Shape Pure-Tensor Homotopy Solver (zero iterative local search, zero DP):
Evaluates 2^B perturbations around the homotopy rounding baseline (`mask = 0` preserves
the unforced homotopy ordering) over the m = 2*r_core + 1 core window.
"""
function solve_rips_homotopy_pure_tensor(inst::KnapsackInstance, net::RipsOrthogonalNet;
                                         core_window_radius::Int = 12, n_steps::Int = 12,
                                         branch_budget::Int = 5, skeleton_order::Int = 2)
    n = length(inst.p)
    F, _, _, rho_star = extract_item_features(inst)
    logits, _, _, Phi = forward_and_tangent(net, F)
    nn_prior = 1.0 ./ (1.0 .+ exp.(-clamp.(logits, -15.0, 15.0)))
    psi = 2.0 .* nn_prior .- 1.0
    eff = inst.p ./ inst.w

    order = sortperm(1:n; by = i -> (round(eff[i]; digits = 9), nn_prior[i]), rev = true)
    rem_b = inst.C; b = n
    for (r, idx) in enumerate(order)
        if inst.w[idx] <= rem_b + 1e-9; rem_b -= inst.w[idx]; else; b = r; break; end
    end

    lo = max(1, b - core_window_radius)
    hi = min(n, b + core_window_radius)
    core_items = order[lo:hi]
    m = length(core_items)

    prefix_w = 0.0; prefix_p = 0.0
    for r in 1:(lo - 1)
        idx = order[r]
        if prefix_w + inst.w[idx] <= inst.C + 1e-9
            prefix_w += inst.w[idx]; prefix_p += inst.p[idx]
        end
    end
    rem_cap = max(0.0, inst.C - prefix_w)

    Phi_core = normalize_rkhs_features(@views(Phi[:, core_items]))
    rips = build_rips_complex(Phi_core, 0.75; compute_homology = (skeleton_order >= 1))
    w_core = inst.w[core_items]; p_core = inst.p[core_items]
    harm_c, div_pot = compute_harmonic_centrality(rips, psi[core_items], w_core, rem_cap; skeleton_order = skeleton_order)

    reduced_eff = (p_core .- rho_star .* w_core) ./ (maximum(p_core) + 1e-8)
    xi = clamp.(0.5 .+ 0.25 .* reduced_eff, 0.0, 1.0)
    for step in 1:n_steps
        lam = step / n_steps
        # Antisymmetric capacity-clash separation potential (-div_pot) splits tied clashing items
        td = skeleton_order == 2 ? (-0.18 * lam) .* div_pot :
             skeleton_order == 1 ? (-0.08 * lam) .* div_pot : zeros(Float64, m)
        grad = (1.0 - 0.5 * lam) .* reduced_eff .+ (0.5 * lam) .* psi[core_items] .+ td .+ (0.35 * lam) .* (2.0 .* xi .- 1.0)
        xi .= clamp.(xi .+ 0.25 .* grad, 0.0, 1.0)
        if dot(w_core, xi) > rem_cap
            lo_mu, hi_mu = 0.0, maximum(abs.(grad) ./ (w_core .+ 1e-8)) + 10.0
            for _ in 1:20
                mid = 0.5 * (lo_mu + hi_mu)
                dot(w_core, clamp.(xi .- mid .* w_core, 0.0, 1.0)) > rem_cap ? (lo_mu = mid) : (hi_mu = mid)
            end
            xi .= clamp.(xi .- hi_mu .* w_core, 0.0, 1.0)
        end
    end

    uncertainty = 1.0 .- abs.(2.0 .* xi .- 1.0)
    bif_score = uncertainty .* (1.0 .+ 0.75 .* harm_c) .+ 0.25 .* harm_c
    B_eff = min(branch_budget, m)
    if skeleton_order == 2 && !isempty(rips.triangles)
        tri_peers = [Set{Int}() for _ in 1:m]
        for (u, v, w) in rips.triangles; push!(tri_peers[u], v, w); push!(tri_peers[v], u, w); push!(tri_peers[w], u, v); end
        sc_w = copy(bif_score); loc_b = Int[]
        for _ in 1:B_eff
            bj = argmax(sc_w); push!(loc_b, bj); sc_w[bj] = -Inf
            for peer in tri_peers[bj]; sc_w[peer] *= 0.55; end
        end
    else
        loc_b = sortperm(bif_score; rev = true)[1:B_eff]
    end

    cand_end = min(n, hi + 16)
    cand_pool = vcat(core_items, order[(hi + 1):cand_end])
    tail_items = sort(order[(cand_end + 1):n]; by = i -> (inst.w[i], -inst.p[i]))
    tail_w = inst.w[tail_items]

    xi_map = Dict{Int,Float64}(core_items[j] => xi[j] for j in 1:m)
    rollout_order = sort(cand_pool; by = i -> eff[i] + 0.08 * abs(rho_star) * (0.65 * (2.0 * get(xi_map, i, nn_prior[i]) - 1.0) + 0.35 * psi[i]), rev = true)
    branch_global = core_items[loc_b]
    # Baseline preference bits from continuous homotopy (so mask=0 is the unperturbed homotopy rounding!)
    base_bits = [xi[j] >= 0.5 ? 1 : 0 for j in loc_b]
    bset = Set{Int}(branch_global)
    free_sorted = [i for i in rollout_order if !(i in bset)]

    # Nested simplicial filtration K^(0) <= K^(1) <= K^(2): seed primal bound from K^(k-1)
    best_val = if skeleton_order >= 1
        solve_rips_homotopy_pure_tensor(inst, net; core_window_radius = core_window_radius,
                                        n_steps = n_steps, branch_budget = branch_budget,
                                        skeleton_order = skeleton_order - 1)
    else
        v0 = prefix_p; uw0 = prefix_w
        for it in order[lo:n]
            if uw0 + inst.w[it] <= inst.C + 1e-9; uw0 += inst.w[it]; v0 += inst.p[it]; end
        end
        v0
    end

    for mask in 0:((1 << B_eff) - 1)
        uw = prefix_w; up = prefix_p; feas = true
        sel_core = falses(m)
        core_pos = Dict{Int,Int}(core_items[j] => j for j in 1:m)
        for (bp, it) in enumerate(branch_global)
            bit_val = xor(base_bits[bp], (mask >> (bp - 1)) & 1)
            if bit_val == 1
                if uw + inst.w[it] <= inst.C + 1e-9
                    uw += inst.w[it]; up += inst.p[it]
                    sel_core[core_pos[it]] = true
                else
                    feas = false; break
                end
            end
        end
        !feas && continue
        for it in free_sorted
            if uw + inst.w[it] <= inst.C + 1e-9
                uw += inst.w[it]; up += inst.p[it]
                haskey(core_pos, it) && (sel_core[core_pos[it]] = true)
            end
        end
        # Fixed O(log n) binary-search residual slack completion on unpacked tail
        rem_s = inst.C - uw
        if rem_s > 0.0 && !isempty(tail_w)
            pos = searchsortedlast(tail_w, rem_s + 1e-9)
            for k in pos:-1:max(1, pos - 7)
                ti = tail_items[k]
                if uw + inst.w[ti] <= inst.C + 1e-9
                    uw += inst.w[ti]; up += inst.p[ti]
                end
            end
        end
        # Pure Rips k-simplex boundary transitions (strictly restricted to active Rips edges E_eps and triangles T_eps!)
        if skeleton_order >= 1 && !isempty(rips.edges)
            for (u, v) in rips.edges
                if sel_core[u] != sel_core[v]
                    u_out, u_in = sel_core[u] ? (u, v) : (v, u)
                    nw = uw - w_core[u_out] + w_core[u_in]
                    gain = p_core[u_in] - p_core[u_out]
                    if nw <= inst.C + 1e-9 && gain > 1e-9
                        sel_core[u_out] = false; sel_core[u_in] = true
                        uw = nw; up += gain
                    end
                end
            end
        end
        if skeleton_order == 2 && !isempty(rips.triangles)
            for (u, v, w) in rips.triangles
                cnt = Int(sel_core[u]) + Int(sel_core[v]) + Int(sel_core[w])
                if cnt == 1
                    u_out = sel_core[u] ? u : (sel_core[v] ? v : w)
                    i1, i2 = u_out == u ? (v, w) : (u_out == v ? (u, w) : (u, v))
                    nw = uw - w_core[u_out] + w_core[i1] + w_core[i2]
                    gain = p_core[i1] + p_core[i2] - p_core[u_out]
                    if nw <= inst.C + 1e-9 && gain > 1e-9
                        sel_core[u_out] = false; sel_core[i1] = true; sel_core[i2] = true
                        uw = nw; up += gain
                    end
                elseif cnt == 2
                    u_in = !sel_core[u] ? u : (!sel_core[v] ? v : w)
                    o1, o2 = u_in == u ? (v, w) : (u_in == v ? (u, w) : (u, v))
                    nw = uw - w_core[o1] - w_core[o2] + w_core[u_in]
                    gain = p_core[u_in] - p_core[o1] - p_core[o2]
                    if nw <= inst.C + 1e-9 && gain > 1e-9
                        sel_core[o1] = false; sel_core[o2] = false; sel_core[u_in] = true
                        uw = nw; up += gain
                    end
                end
            end
        end
        up > best_val && (best_val = up)
    end
    return best_val
end

"""
Classical Dantzig + 3-Body Core Local Search Baseline (no ANN, no NTK, no Rips, no Homotopy):
Applies the exact same 1-simplex + 2-simplex 3-body (`mode = 2`) exchange neighborhood around
the Dantzig break item to isolate the value of learned Rips-Hodge homotopy bifurcations.
"""
function solve_dantzig_3body(inst::KnapsackInstance; core_window_radius::Int = 12)
    n = length(inst.p)
    _, x_init, order, b, _ = solve_dantzig_greedy(inst)
    lo = max(1, b - core_window_radius)
    hi = min(n, b + core_window_radius)
    core_items = order[lo:hi]
    ext_set = Set{Int}(core_items)
    packed_cand = sort(order[1:max(0, lo - 1)]; by = i -> (inst.w[i], inst.p[i]))
    packed_w = inst.w[packed_cand]
    if !isempty(packed_cand)
        for q in round.(Int, range(1, length(packed_cand); length = min(14, length(packed_cand))))
            push!(ext_set, packed_cand[q])
        end
    end
    unpacked_cand = sort(order[(hi + 1):n]; by = i -> (inst.w[i], -inst.p[i]))
    unpacked_w = inst.w[unpacked_cand]
    if !isempty(unpacked_cand)
        for q in round.(Int, range(1, length(unpacked_cand); length = min(18, length(unpacked_cand))))
            push!(ext_set, unpacked_cand[q])
        end
    end
    x = copy(x_init)
    val = _rollout_polish!(x, inst, collect(ext_set), packed_cand, packed_w, unpacked_cand, unpacked_w; mode = 2)
    return val, x
end

"""
Budget-Matched 16-Trajectory Classical Dantzig + 3-Body Control (`2^B = 16` rollouts + 3-body polish):
Branches over the B items immediately straddling the Dantzig break item `b` without ANN/NTK/Hodge
guidance, applying the identical `_rollout_polish!(mode = 2)` to all 2^B trajectories.
"""
function solve_multistart_dantzig_3body(inst::KnapsackInstance; core_window_radius::Int = 12, branch_budget::Int = 4)
    n = length(inst.p)
    _, x_init, order, b, _ = solve_dantzig_greedy(inst)
    lo = max(1, b - core_window_radius)
    hi = min(n, b + core_window_radius)
    core_items = order[lo:hi]
    m = length(core_items)

    ext_set = Set{Int}(core_items)
    packed_cand = sort(order[1:max(0, lo - 1)]; by = i -> (inst.w[i], inst.p[i]))
    packed_w = inst.w[packed_cand]
    if !isempty(packed_cand)
        for q in round.(Int, range(1, length(packed_cand); length = min(14, length(packed_cand))))
            push!(ext_set, packed_cand[q])
        end
    end
    unpacked_cand = sort(order[(hi + 1):n]; by = i -> (inst.w[i], -inst.p[i]))
    unpacked_w = inst.w[unpacked_cand]
    if !isempty(unpacked_cand)
        for q in round.(Int, range(1, length(unpacked_cand); length = min(18, length(unpacked_cand))))
            push!(ext_set, unpacked_cand[q])
        end
    end
    core_ext = collect(ext_set)

    x_prefix = zeros(Int, n); prefix_w = 0.0
    for r in 1:(lo - 1)
        idx = order[r]
        if prefix_w + inst.w[idx] <= inst.C + 1e-9
            x_prefix[idx] = 1; prefix_w += inst.w[idx]
        end
    end

    B_eff = min(branch_budget, m)
    b_lo = clamp(b - (B_eff >> 1), lo, max(lo, hi - B_eff + 1))
    branch_items = order[b_lo:(b_lo + B_eff - 1)]

    best_x = copy(x_init)
    best_val = _rollout_polish!(best_x, inst, core_ext, packed_cand, packed_w, unpacked_cand, unpacked_w; mode = 2)

    for mask in 0:((1 << B_eff) - 1)
        x_cand = copy(x_prefix); uw = prefix_w; feas = true
        fmask = falses(n)
        for it in branch_items; fmask[it] = true; end
        for (bp, it) in enumerate(branch_items)
            if ((mask >> (bp - 1)) & 1) == 1
                if uw + inst.w[it] <= inst.C + 1e-9
                    x_cand[it] = 1; uw += inst.w[it]
                else
                    feas = false; break
                end
            end
        end
        !feas && continue
        for it in core_items
            fmask[it] && continue
            if uw + inst.w[it] <= inst.C + 1e-9
                x_cand[it] = 1; uw += inst.w[it]
            end
        end
        v = _rollout_polish!(x_cand, inst, core_ext, packed_cand, packed_w, unpacked_cand, unpacked_w; mode = 2)
        if v > best_val
            best_val = v; best_x .= x_cand
        end
    end
    return best_val, best_x
end

function _rollout_polish!(x::Vector{Int}, inst::KnapsackInstance, core_ext::Vector{Int},
                          packed_by_w::Vector{Int}, packed_w::Vector{Float64},
                          unpacked_by_w::Vector{Int}, unpacked_w::Vector{Float64}; mode::Int = 2)
    used_w = dot(inst.w, x)
    best_val = dot(inst.p, x)
    rem_s = inst.C - used_w
    if rem_s > 0.0 && !isempty(unpacked_w)
        pos = searchsortedlast(unpacked_w, rem_s + 1e-9)
        for k in pos:-1:max(1, pos - 11)
            idx = unpacked_by_w[k]
            if x[idx] == 0 && used_w + inst.w[idx] <= inst.C + 1e-9
                x[idx] = 1; used_w += inst.w[idx]; best_val += inst.p[idx]
            end
        end
    end
    mode == 0 && return best_val

    # 1-simplex residual-matched binary-search exchange (fixed O(m log n) depth, no DP)
    for _ in 1:2
        improved = false
        rem_s = inst.C - used_w
        for u in core_ext
            x[u] == 1 && continue
            min_evict_w = inst.w[u] - rem_s - 1e-9
            if min_evict_w <= 0.0
                x[u] = 1; used_w += inst.w[u]; best_val += inst.p[u]; rem_s = inst.C - used_w; improved = true; continue
            end
            if !isempty(packed_w)
                pos = searchsortedfirst(packed_w, min_evict_w)
                best_gain = 1e-9; best_v = 0
                for k in pos:min(length(packed_w), pos + 15)
                    v = packed_by_w[k]
                    x[v] == 0 && continue
                    nw = used_w - inst.w[v] + inst.w[u]
                    if nw <= inst.C + 1e-9 && (inst.p[u] - inst.p[v]) > best_gain
                        best_gain = inst.p[u] - inst.p[v]; best_v = v
                    end
                end
                if best_v > 0
                    x[best_v] = 0; x[u] = 1
                    used_w = used_w - inst.w[best_v] + inst.w[u]
                    best_val += best_gain; rem_s = inst.C - used_w; improved = true
                end
            end
        end
        if !isempty(unpacked_w)
            for v in core_ext
                x[v] == 0 && continue
                max_in_w = inst.w[v] + rem_s + 1e-9
                pos = searchsortedlast(unpacked_w, max_in_w)
                best_gain = 1e-9; best_u = 0
                for k in pos:-1:max(1, pos - 15)
                    u = unpacked_by_w[k]
                    x[u] == 1 && continue
                    nw = used_w - inst.w[v] + inst.w[u]
                    if nw <= inst.C + 1e-9 && (inst.p[u] - inst.p[v]) > best_gain
                        best_gain = inst.p[u] - inst.p[v]; best_u = u
                    end
                end
                if best_u > 0
                    x[v] = 0; x[best_u] = 1
                    used_w = used_w - inst.w[v] + inst.w[best_u]
                    best_val += best_gain; rem_s = inst.C - used_w; improved = true
                end
            end
        end
        for u_out in core_ext
            x[u_out] == 0 && continue
            for u_in in core_ext
                x[u_in] == 1 && continue
                nw = used_w - inst.w[u_out] + inst.w[u_in]
                if nw <= inst.C + 1e-9 && (inst.p[u_in] - inst.p[u_out]) > 1e-9
                    x[u_out] = 0; x[u_in] = 1
                    best_val += inst.p[u_in] - inst.p[u_out]; used_w = nw; improved = true; break
                end
            end
        end
        !improved && break
    end
    mode < 2 && return best_val

    # 2-simplex 3-body cycle exchange (1-out/2-in and 2-out/1-in) strictly on bounded core_ext
    m = length(core_ext)
    @inbounds for a in 1:m
        u = core_ext[a]; x[u] == 0 && continue
        for b1 in 1:m
            v = core_ext[b1]; x[v] == 1 && continue
            for b2 in (b1+1):m
                w = core_ext[b2]; x[w] == 1 && continue
                nw = used_w - inst.w[u] + inst.w[v] + inst.w[w]
                if nw <= inst.C + 1e-9
                    nv = best_val - inst.p[u] + inst.p[v] + inst.p[w]
                    if nv > best_val + 1e-9
                        x[u] = 0; x[v] = 1; x[w] = 1; used_w = nw; best_val = nv; break
                    end
                end
            end
            x[u] == 0 && break
        end
    end
    @inbounds for a1 in 1:m
        u1 = core_ext[a1]; x[u1] == 0 && continue
        for a2 in (a1+1):m
            u2 = core_ext[a2]; x[u2] == 0 && continue
            for b1 in 1:m
                v = core_ext[b1]; x[v] == 1 && continue
                nw = used_w - inst.w[u1] - inst.w[u2] + inst.w[v]
                if nw <= inst.C + 1e-9
                    rem_s = inst.C - nw; extra_i = 0; extra_p = 0.0; extra_w = 0.0
                    if !isempty(unpacked_w)
                        pos = searchsortedlast(unpacked_w, rem_s + 1e-9)
                        for k in pos:-1:max(1, pos - 7)
                            idx = unpacked_by_w[k]
                            if idx != v && idx != u1 && idx != u2 && x[idx] == 0 && inst.w[idx] <= rem_s + 1e-9 && inst.p[idx] > extra_p
                                extra_p = inst.p[idx]; extra_w = inst.w[idx]; extra_i = idx
                            end
                        end
                    end
                    for idx in core_ext
                        if idx != v && idx != u1 && idx != u2 && x[idx] == 0 && inst.w[idx] <= rem_s + 1e-9 && inst.p[idx] > extra_p
                            extra_p = inst.p[idx]; extra_w = inst.w[idx]; extra_i = idx
                        end
                    end
                    nv = best_val - inst.p[u1] - inst.p[u2] + inst.p[v] + extra_p
                    if nv > best_val + 1e-9
                        x[u1] = 0; x[u2] = 0; x[v] = 1; extra_i > 0 && (x[extra_i] = 1)
                        used_w = nw + extra_w; best_val = nv; break
                    end
                end
            end
            x[u1] == 0 && break
        end
    end
    return best_val
end

function solve_rips_homotopy(inst::KnapsackInstance, net::RipsOrthogonalNet;
                             core_window_radius::Int = 12, n_steps::Int = 12,
                             branch_budget::Int = 4, skeleton_order::Int = 2)
    n = length(inst.p)
    F, _, _, rho_star = extract_item_features(inst)
    logits, _, _, Phi = forward_and_tangent(net, F)
    nn_prior = 1.0 ./ (1.0 .+ exp.(-clamp.(logits, -15.0, 15.0)))
    psi = 2.0 .* nn_prior .- 1.0

    order = sortperm(1:n; by = i -> (round(inst.p[i] / inst.w[i]; digits = 9), nn_prior[i]), rev = true)
    rem_break = inst.C; b = n
    for (r, idx) in enumerate(order)
        if inst.w[idx] <= rem_break + 1e-9
            rem_break -= inst.w[idx]
        else
            b = r
            break
        end
    end

    lo = max(1, b - core_window_radius)
    hi = min(n, b + core_window_radius)
    core_items = order[lo:hi]
    m = length(core_items)

    ext_set = Set{Int}(core_items)
    packed_cand = order[1:max(0, lo - 1)]
    sort!(packed_cand; by = i -> (inst.w[i], inst.p[i]))
    packed_w = inst.w[packed_cand]
    if !isempty(packed_cand)
        for q in round.(Int, range(1, length(packed_cand); length = min(14, length(packed_cand))))
            push!(ext_set, packed_cand[q])
        end
    end

    unpacked_cand = order[(hi + 1):n]
    sort!(unpacked_cand; by = i -> (inst.w[i], -inst.p[i]))
    unpacked_w = inst.w[unpacked_cand]
    if !isempty(unpacked_cand)
        for q in round.(Int, range(1, length(unpacked_cand); length = min(18, length(unpacked_cand))))
            push!(ext_set, unpacked_cand[q])
        end
    end
    core_ext = collect(ext_set)

    Phi_core = normalize_rkhs_features(@views(Phi[:, core_items]))
    rips = build_rips_complex(Phi_core, 0.75; compute_homology = (skeleton_order >= 1))

    x_prefix = zeros(Int, n)
    prefix_w = 0.0
    for r in 1:(lo - 1)
        idx = order[r]
        if prefix_w + inst.w[idx] <= inst.C + 1e-9
            x_prefix[idx] = 1
            prefix_w += inst.w[idx]
        end
    end
    rem_cap = max(0.0, inst.C - prefix_w)

    w_core = inst.w[core_items]
    p_core = inst.p[core_items]
    harm_centrality, div_pot = compute_harmonic_centrality(
        rips, psi[core_items], w_core, rem_cap; skeleton_order = skeleton_order
    )

    reduced_eff = (p_core .- rho_star .* w_core) ./ (maximum(p_core) + 1e-8)
    xi = clamp.(0.5 .+ 0.25 .* reduced_eff, 0.0, 1.0)
    for step in 1:n_steps
        lam = step / n_steps
        topo_drive = skeleton_order == 2 ? (-0.18 * lam) .* div_pot :
                     skeleton_order == 1 ? (-0.08 * lam) .* div_pot : zeros(Float64, m)
        grad = (1.0 - 0.5 * lam) .* reduced_eff .+
               (0.5 * lam) .* psi[core_items] .+
               topo_drive .+
               (0.35 * lam) .* (2.0 .* xi .- 1.0)
        xi .= clamp.(xi .+ 0.25 .* grad, 0.0, 1.0)

        if dot(w_core, xi) > rem_cap
            lo_mu, hi_mu = 0.0, maximum(abs.(grad) ./ (w_core .+ 1e-8)) + 10.0
            for _ in 1:25
                mid = 0.5 * (lo_mu + hi_mu)
                if dot(w_core, clamp.(xi .- mid .* w_core, 0.0, 1.0)) > rem_cap
                    lo_mu = mid
                else
                    hi_mu = mid
                end
            end
            xi .= clamp.(xi .- hi_mu .* w_core, 0.0, 1.0)
        end
    end

    uncertainty = 1.0 .- abs.(2.0 .* xi .- 1.0)
    bifurcation_score = uncertainty .* (1.0 .+ 0.65 .* harm_centrality) .+ 0.20 .* harm_centrality
    B_eff = min(branch_budget, m)
    b_loc = clamp(b - lo + 1, 1, m)
    if skeleton_order == 2 && !isempty(rips.triangles)
        tri_peers = [Set{Int}() for _ in 1:m]
        for (u, v, w) in rips.triangles
            push!(tri_peers[u], v, w); push!(tri_peers[v], u, w); push!(tri_peers[w], u, v)
        end
        sc_work = copy(bifurcation_score)
        local_branch_idx = Int[]
        # Anchor primary LP break split pair (b_loc - 1, b_loc) + top triangle-deduplicated H_1 cycle items
        for anc in unique((max(1, b_loc - 1), b_loc))
            length(local_branch_idx) >= B_eff && break
            push!(local_branch_idx, anc)
            sc_work[anc] = -Inf
            for peer in tri_peers[anc]; sc_work[peer] *= 0.45; end
        end
        while length(local_branch_idx) < B_eff
            best_j = argmax(sc_work)
            push!(local_branch_idx, best_j)
            sc_work[best_j] = -Inf
            for peer in tri_peers[best_j]
                sc_work[peer] *= 0.45
            end
        end
    else
        local_branch_idx = sortperm(bifurcation_score; rev = true)[1:B_eff]
    end
    branch_items = core_items[local_branch_idx]

    xi_full = copy(nn_prior)
    for (loc_j, orig_i) in enumerate(core_items)
        xi_full[orig_i] = xi[loc_j]
    end

    _, x_da, _, _, _ = solve_dantzig_greedy(inst)
    best_val = _rollout_polish!(x_da, inst, core_ext, packed_cand, packed_w, unpacked_cand, unpacked_w; mode = skeleton_order)
    best_x = copy(x_da)

    for mask in 0:((1 << length(branch_items)) - 1)
        x_cand = copy(x_prefix)
        used_w = prefix_w
        feasible = true
        fixed_mask = falses(n)
        for item in branch_items
            fixed_mask[item] = true
        end
        for (bit_pos, item) in enumerate(branch_items)
            if ((mask >> (bit_pos - 1)) & 1) == 1
                if used_w + inst.w[item] <= inst.C + 1e-9
                    x_cand[item] = 1
                    used_w += inst.w[item]
                else
                    feasible = false
                    break
                end
            else
                x_cand[item] = 0
            end
        end
        !feasible && continue

        free_items = [i for i in core_items if !fixed_mask[i]]
        sort!(free_items; by = i -> (inst.p[i] / inst.w[i]) + 0.08 * abs(rho_star) * (0.65 * (2.0 * xi_full[i] - 1.0) + 0.35 * psi[i]), rev = true)
        for i in free_items
            if used_w + inst.w[i] <= inst.C + 1e-9
                x_cand[i] = 1
                used_w += inst.w[i]
            end
        end

        val = _rollout_polish!(x_cand, inst, core_ext, packed_cand, packed_w, unpacked_cand, unpacked_w;
                               mode = skeleton_order)
        if val > best_val
            best_val = val
            best_x .= x_cand
        end
    end

    return best_val, best_x, rips
end

"""
Solve all G windows of a 2D Standard Cell Global Placement Grid, verifying zero
row-capacity overflow and reporting total HPWL wirelength gain vs exact DP.
"""
function solve_global_placement_grid(grid::GlobalPlacementGrid, net::RipsOrthogonalNet;
                                     skeleton_order::Int = 2, verify_exact::Bool = false)
    G = length(grid.windows)
    total_hpwl = 0.0
    total_opt  = 0.0
    overflow_windows = 0
    selections = Vector{Vector{Int}}(undef, G)

    for g in 1:G
        inst = placement_to_knapsack(grid.windows[g])
        val, x, _ = solve_rips_homotopy(inst, net; skeleton_order = skeleton_order)
        used_sites = dot(inst.w, x)
        used_sites > inst.C + 1e-6 && (overflow_windows += 1)
        total_hpwl += val
        selections[g] = x
        if verify_exact
            total_opt += solve_exact_dp_val(inst)
        end
    end
    gap_pct = verify_exact && total_opt > 0 ? 100.0 * (total_opt - total_hpwl) / total_opt : 0.0
    return (total_hpwl = total_hpwl, total_opt = total_opt, mean_gap_pct = gap_pct,
            overflow_windows = overflow_windows, selections = selections)
end

# ==============================================================================
# 8. MULTI-REGIME BENCHMARK & SKELETON ABLATION HARNESS (k = 0, 1, 2)
# ==============================================================================

function run_benchmark(; n_items::Int = 50, seed::Int = 2026)
    t_start = time_ns()
    rng = MersenneTwister(seed)
    d = 8
    net = RipsOrthogonalNet(rng, d, 24)
    net_0d = deepcopy(net)

    X_train = zeros(Float64, d, 0)
    y_train = Float64[]
    for _ in 1:6
        inst = generate_knapsack(rng, n_items; regime = :uncorrelated)
        _, x_opt = solve_exact_dp(inst)
        F, _, _, _ = extract_item_features(inst)
        X_train = hcat(X_train, F)
        append!(y_train, Float64.(x_opt))
    end
    t_init = @timed train_rips_ann!(net, X_train, y_train; epochs = 60, mu_1 = 0.25, mu_2 = 0.05)
    _log_step("seed Rips-ANN training (60 ep)", t_init.time, t_init.bytes; extra = "N=$(size(X_train,2))")

    println("=== Phase 1: Dual-RKHS Active Orthogonal Synthesis ===")
    flush(stdout)
    for round_idx in 1:4
        t_r = @timed begin
            _, new_Xs, new_ys, mean_perp = generate_orthogonal_instances(
                rng, net, X_train, n_items; pool_size = 24, select_k = 4, tau = 0.25
            )
            for (F_new, y_new) in zip(new_Xs, new_ys)
                X_train = hcat(X_train, F_new)
                append!(y_train, y_new)
            end
            train_rips_ann!(net, X_train, y_train; epochs = 50, mu_1 = 0.30, mu_2 = 0.06)
            anc_idx = round.(Int, range(1, size(X_train, 2); length = min(100, size(X_train, 2))))
            _, _, _, Phi_raw = forward_and_tangent(net, X_train[:, anc_idx])
            Phi_anc = normalize_rkhs_features(Phi_raw)
            rips = build_rips_complex(Phi_anc, 0.75; compute_homology = true)
            pers1 = compute_persistence_1d(Phi_anc)
            (mean_perp, rips, pers1)
        end
        mean_perp, rips, pers1 = t_r.value
        @printf("Round %d | Items: %4d | Mean d_perp^2: %.4f | beta_0=%d, beta_1=%d, Pers_1=%.4f (%.2fs, live=%s)\n",
                round_idx, size(X_train, 2), mean_perp, rips.beta0, rips.beta1, pers1,
                t_r.time, _fmt_bytes(Base.gc_live_bytes()))
        flush(stdout)
    end

    train_0d_coreset_ann!(MersenneTwister(seed + 100), net_0d, X_train[:, 1:(6*n_items)], y_train[1:(6*n_items)], n_items)

    println("\n=== Phase 2: Head-to-Head & Skeleton Ablation (Gate Sizing + StdCell Placement + Hard Knapsack) ===")
    flush(stdout)
    for reg in (:vlsi_gate_sizing, :stdcell_placement, :strongly_corr, :subset_sum)
        gaps_greedy = Float64[]
        gaps_core2  = Float64[]
        gaps_0d     = Float64[]
        gaps_k0     = Float64[]
        gaps_k1     = Float64[]
        gaps_k2     = Float64[]

        for _ in 1:30
            inst = generate_knapsack(rng, n_items; regime = reg)
            opt_val = solve_exact_dp_val(inst)
            g_val, _     = solve_dantzig_greedy(inst)
            c2_val, _    = solve_core_dp(inst; core_radius = 2)
            os_val, _    = solve_oneshot_ann(inst, net_0d)
            k0_val, _, _ = solve_rips_homotopy(inst, net; skeleton_order = 0)
            k1_val, _, _ = solve_rips_homotopy(inst, net; skeleton_order = 1)
            k2_val, _, _ = solve_rips_homotopy(inst, net; skeleton_order = 2)

            push!(gaps_greedy, (opt_val - g_val) / opt_val)
            push!(gaps_core2,  (opt_val - c2_val) / opt_val)
            push!(gaps_0d,     (opt_val - os_val) / opt_val)
            push!(gaps_k0,     (opt_val - k0_val) / opt_val)
            push!(gaps_k1,     (opt_val - k1_val) / opt_val)
            push!(gaps_k2,     (opt_val - k2_val) / opt_val)
        end
        @printf("Regime: %-18s | Greedy: %.3f%% | Core(r=2): %.3f%% | 0D-ANN: %.3f%% | k=0: %.3f%% | k=1: %.3f%% | k=2 (Hodge): %.3f%%\n",
                string(reg), 100*mean(gaps_greedy), 100*mean(gaps_core2), 100*mean(gaps_0d),
                100*mean(gaps_k0), 100*mean(gaps_k1), 100*mean(gaps_k2))
        flush(stdout)
    end

    println("\n=== Phase 3: 2D Standard Cell Global Placement Grid (8x8 = 64 GCell windows x 200 cells = 12,800 stdcells) ===")
    grid = generate_global_placement_grid(rng, 8, 8, 200; target_util = 0.50)
    t_gp = @timed solve_global_placement_grid(grid, net; skeleton_order = 2, verify_exact = true)
    gp = t_gp.value
    @printf("Global Placement 8x8 Grid (12,800 cells) | Total HPWL Gain: %.1f / %.1f | Gap: %.4f%% | Overflows: %d/64 | Time: %.3fs\n",
            gp.total_hpwl, gp.total_opt, gp.mean_gap_pct, gp.overflow_windows, t_gp.time)
    _log_step("benchmark complete", (time_ns() - t_start) / 1e9; extra = "live=$(_fmt_bytes(Base.gc_live_bytes()))")
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    using .RipsHomotopyKnapsack
    RipsHomotopyKnapsack.run_benchmark(n_items = 50, seed = 2026)
end
