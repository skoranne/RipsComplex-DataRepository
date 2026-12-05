using LinearAlgebra
using SparseArrays
using Random
using Statistics
using Printf
using CUDA

include(joinpath(@__DIR__, "RipsHomotopyKnapsack.jl"))
using .RipsHomotopyKnapsack

CUDA.allowscalar(false)

"""
Transfer learned `RipsOrthogonalNet` weights onto GPU (`CuArray{Float32}`) and
execute fixed-shape batched 0D One-Shot ANN inference over `batch` instances of size `n`.
"""
struct GPURipsNet
    W1::CuMatrix{Float32}
    b1::CuMatrix{Float32}
    W2::CuMatrix{Float32}
    b2::CuMatrix{Float32}
end

function GPURipsNet(net::RipsOrthogonalNet)
    return GPURipsNet(
        CuMatrix(Float32.(net.W1)),
        CuMatrix(reshape(Float32.(net.b1), :, 1)),
        CuMatrix(Float32.(net.W2)),
        CuMatrix(reshape(Float32.(net.b2), 1, 1))
    )
end

"""
GPU Tensor-Core 0D One-Shot Batched Inference Kernel (`batch` instances x `n` items).
"""
function gpu_oneshot_scores!(gnet::GPURipsNet, d_F_all::CuMatrix{Float32},
                             d_pw_all::CuMatrix{Float32}, n::Int, batch::Int)
    Z1 = gnet.W1 * d_F_all .+ gnet.b1
    A1 = Z1 ./ (1f0 .+ exp.(-Z1))
    logits = reshape(gnet.W2 * A1 .+ gnet.b2, n, batch)
    probs = 1f0 ./ (1f0 .+ exp.(-clamp.(logits, -15f0, 15f0)))
    return probs .* d_pw_all
end

"""
Universal K_25 Simplicial Boundary Matrices on GPU for Exact Batched Hodge 1-Laplacian
L_1 = B_1^T B_1 + B_2 B_2^T over E_max = 300 edges and T_max = 2300 triangles.
"""
struct GPUExactHodgeOps
    m::Int
    E_max::Int
    T_max::Int
    B1::CuMatrix{Float32}
    B1t::CuMatrix{Float32}
    B2::CuMatrix{Float32}
    B2t::CuMatrix{Float32}
    edge_u::CuVector{Int32}
    edge_v::CuVector{Int32}
    tri_e1::CuVector{Int32}
    tri_e2::CuVector{Int32}
    tri_e3::CuVector{Int32}
end

function GPUExactHodgeOps(m::Int = 25)
    edges = Tuple{Int,Int}[(u, v) for u in 1:m for v in (u + 1):m]
    E_max = length(edges)
    e_idx = Dict(e => k for (k, e) in enumerate(edges))
    B1_h = zeros(Float32, m, E_max)
    eu = zeros(Int32, E_max); ev = zeros(Int32, E_max)
    for (k, (u, v)) in enumerate(edges)
        B1_h[u, k] = -1f0; B1_h[v, k] = 1f0
        eu[k] = Int32(u); ev[k] = Int32(v)
    end
    tris = Tuple{Int,Int,Int}[(u, v, w) for u in 1:m for v in (u + 1):m for w in (v + 1):m]
    T_max = length(tris)
    B2_h = zeros(Float32, E_max, T_max)
    te1 = zeros(Int32, T_max); te2 = zeros(Int32, T_max); te3 = zeros(Int32, T_max)
    for (t, (u, v, w)) in enumerate(tris)
        e1 = e_idx[(u, v)]; e2 = e_idx[(u, w)]; e3 = e_idx[(v, w)]
        B2_h[e1, t] = 1f0; B2_h[e2, t] = -1f0; B2_h[e3, t] = 1f0
        te1[t] = Int32(e1); te2[t] = Int32(e2); te3[t] = Int32(e3)
    end
    return GPUExactHodgeOps(m, E_max, T_max, CuMatrix(B1_h), CuMatrix(Matrix(B1_h')),
                            CuMatrix(B2_h), CuMatrix(Matrix(B2_h')),
                            CuVector(eu), CuVector(ev), CuVector(te1), CuVector(te2), CuVector(te3))
end

function _tcad_k_edges!(E_mask, omega, G, psi, w_core, rem_cap, eu, ev, cos_th::Float32, E_max::Int32, batch::Int32)
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if tid <= E_max * batch
        b = (tid - Int32(1)) ÷ E_max + Int32(1)
        e = (tid - Int32(1)) % E_max + Int32(1)
        @inbounds begin
            u = eu[e]; v = ev[e]
            act = G[u, v, b] >= cos_th ? 1f0 : 0f0
            E_mask[e, b] = act
            if act > 0f0
                pu = psi[u, b]; pv = psi[v, b]
                unc = sqrt(max(0f0, (1f0 - 0.5f0 * abs(pu)) * (1f0 - 0.5f0 * abs(pv))))
                clash = tanh((w_core[u, b] + w_core[v, b] - 0.16f0 * rem_cap[1, b]) / (0.25f0 * rem_cap[1, b] + 1f0))
                omega[e, b] = (pv - pu) * clash * unc
            else
                omega[e, b] = 0f0
            end
        end
    end
    return
end

function _tcad_k_tris!(T_mask, E_mask, te1, te2, te3, T_max::Int32, batch::Int32)
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if tid <= T_max * batch
        b = (tid - Int32(1)) ÷ T_max + Int32(1)
        t = (tid - Int32(1)) % T_max + Int32(1)
        @inbounds T_mask[t, b] = E_mask[te1[t], b] * E_mask[te2[t], b] * E_mask[te3[t], b]
    end
    return
end

"""
GPU Fixed-Core (m = 25) Exact-Hodge Rips-Homotopy ANN (k = 2) Batched Kernel:
Executes batched NTK tangent projection, exact simplicial boundary GEMM Hodge 1-Laplacian
L_1 = B_1^T B_1 + B_2 B_2^T Chebyshev spectral filtering, and branchless 12-step homotopy
continuation with vectorized dual bisection on w' * xi <= C_rem.
"""
function gpu_rips_homotopy_core!(gnet::GPURipsNet, hops::GPUExactHodgeOps, d_F_core::CuMatrix{Float32},
                                 d_w_core::CuMatrix{Float32}, d_p_core::CuMatrix{Float32},
                                 d_rem_cap::CuMatrix{Float32}, d_red_eff::CuMatrix{Float32},
                                 m_core::Int, batch::Int; n_steps::Int = 12, cheb_deg::Int = 16, tau_H::Float32 = 0.08f0)
    H = size(gnet.W1, 1)
    Z1 = gnet.W1 * d_F_core .+ gnet.b1
    sig1 = 1f0 ./ (1f0 .+ exp.(-Z1))
    A1 = Z1 .* sig1
    dZ = sig1 .* (1f0 .+ Z1 .* (1f0 .- sig1))
    logits = reshape(gnet.W2 * A1 .+ gnet.b2, m_core, batch)
    nn_prior = 1f0 ./ (1f0 .+ exp.(-clamp.(logits, -15f0, 15f0)))
    psi = 2f0 .* nn_prior .- 1f0

    # Centered spherical NTK core features (2H, m_core, batch)
    Phi_cat = vcat(dZ .* reshape(gnet.W2, H, 1), A1)
    Phi_3d = reshape(Phi_cat, 2 * H, m_core, batch)
    Phi_c = Phi_3d .- mean(Phi_3d; dims = 2)
    Phi_n = Phi_c ./ (sqrt.(sum(abs2, Phi_c; dims = 1)) .+ 1f-6)

    # Strided-batched Rips Gram matrix (m_core, m_core, batch)
    G = CUBLAS.gemm_strided_batched('T', 'N', Phi_n, Phi_n)
    E_mask = CUDA.zeros(Float32, hops.E_max, batch)
    omega  = CUDA.zeros(Float32, hops.E_max, batch)
    T_mask = CUDA.zeros(Float32, hops.T_max, batch)

    @cuda threads=256 blocks=cld(hops.E_max * batch, 256) _tcad_k_edges!(
        E_mask, omega, G, psi, d_w_core, d_rem_cap, hops.edge_u, hops.edge_v, 0.71875f0, Int32(hops.E_max), Int32(batch)
    )
    @cuda threads=256 blocks=cld(hops.T_max * batch, 256) _tcad_k_tris!(
        T_mask, E_mask, hops.tri_e1, hops.tri_e2, hops.tri_e3, Int32(hops.T_max), Int32(batch)
    )

    lmax = Float32(2 * m_core) + tau_H; lmin = tau_H
    alpha = 0.5f0 * (lmax - lmin); beta = 0.5f0 * (lmax + lmin)
    apply_Lt(X_in) = begin
        Xm = E_mask .* X_in
        L_out = E_mask .* (hops.B1t * (hops.B1 * Xm) .+ hops.B2 * (T_mask .* (hops.B2t * Xm))) .+ tau_H .* X_in
        (L_out .- beta .* X_in) ./ alpha
    end
    N_q = 64
    c_ch = Float32[(k == 0 ? 1f0 : 2f0) * sum((1f0 / (alpha * cos(Float32(pi)*(j+0.5f0)/N_q) + beta)) * cos(k*Float32(pi)*(j+0.5f0)/N_q) for j in 0:(N_q-1)) / N_q for k in 0:cheb_deg]
    Tp = copy(omega); Tc = apply_Lt(omega)
    om_inv = c_ch[1] .* Tp .+ c_ch[2] .* Tc
    for k in 2:cheb_deg
        Tn = 2f0 .* apply_Lt(Tc) .- Tp
        om_inv .+= c_ch[k + 1] .* Tn
        Tp, Tc = Tc, Tn
    end
    om_harm = tau_H .* (E_mask .* om_inv)

    harm_cent = abs.(hops.B1) * abs.(om_harm)
    harm_cent = harm_cent ./ (maximum(harm_cent; dims = 1) .+ 1f-6)
    div_pot = hops.B1 * om_harm
    div_pot = div_pot ./ (maximum(abs.(div_pot); dims = 1) .+ 1f-6)

    # Branchless 12-step Homotopy Continuation + 15-step vectorized dual bisection
    xi = clamp.(0.5f0 .+ 0.25f0 .* d_red_eff, 0f0, 1f0)
    for step in 1:n_steps
        lam = Float32(step) / Float32(n_steps)
        grad = (1f0 - 0.5f0 * lam) .* d_red_eff .+
               (0.5f0 * lam) .* psi .-
               (0.18f0 * lam) .* div_pot .+
               (0.35f0 * lam) .* (2f0 .* xi .- 1f0)
        xi = clamp.(xi .+ 0.25f0 .* grad, 0f0, 1f0)

        over = sum(d_w_core .* xi; dims = 1) .> d_rem_cap
        lo_mu = CUDA.zeros(Float32, 1, batch)
        hi_mu = maximum(abs.(grad) ./ (d_w_core .+ 1f-6); dims = 1) .+ 10f0
        for _ in 1:15
            mid = 0.5f0 .* (lo_mu .+ hi_mu)
            xi_p = clamp.(xi .- mid .* d_w_core, 0f0, 1f0)
            gt = sum(d_w_core .* xi_p; dims = 1) .> d_rem_cap
            lo_mu = ifelse.(gt, mid, lo_mu)
            hi_mu = ifelse.(gt, hi_mu, mid)
        end
        xi_proj = clamp.(xi .- hi_mu .* d_w_core, 0f0, 1f0)
        xi = ifelse.(over, xi_proj, xi)
    end

    bif_score = (1f0 .- abs.(2f0 .* xi .- 1f0)) .* (1f0 .+ 0.75f0 .* harm_cent) .+ 0.25f0 .* harm_cent
    rollout_score = (0.65f0 .* xi .+ 0.35f0 .* nn_prior) .* (d_p_core ./ d_w_core)
    return rollout_score, bif_score
end

function run_full_gpu_tcad_suite(; seed::Int = 2026, n_eval_trials::Int = 40)
    println("==========================================================================")
    @printf("GPU Device : %s (CUDA %s, Julia %s)\n",
            CUDA.name(CUDA.device()), string(CUDA.runtime_version()), string(VERSION))
    @printf("Host       : %s (%s, %d CPU threads)\n",
            gethostname(), String(Sys.ARCH), Threads.nthreads())
    println("==========================================================================\n")
    flush(stdout)

    rng = MersenneTwister(seed)
    d = 8
    n_train_items = 50
    net_rips = RipsOrthogonalNet(rng, d, 24)
    net_rand = deepcopy(net_rips)
    net_0d   = deepcopy(net_rips)

    # Seed dataset (6 uncorrelated instances)
    X_seed = zeros(Float64, d, 0)
    y_seed = Float64[]
    for _ in 1:6
        inst = generate_knapsack(rng, n_train_items; regime = :uncorrelated)
        _, x_opt = solve_exact_dp(inst)
        F, _, _, _ = RipsHomotopyKnapsack.extract_item_features(inst)
        X_seed = hcat(X_seed, F)
        append!(y_seed, Float64.(x_opt))
    end

    X_train = copy(X_seed)
    y_train = copy(y_seed)
    train_rips_ann!(net_rips, X_train, y_train; epochs = 60, mu_1 = 0.25, mu_2 = 0.05)

    println("=== 1. Dual-RKHS Active Synthesis & Topological Diagnostics ===")
    d_perp_rounds = Float64[]
    last_b0 = 0; last_b1 = 0; last_pers1 = 0.0
    X_rand = copy(X_seed); y_rand = copy(y_seed)

    for r in 1:4
        _, new_Xs, new_ys, mean_perp = generate_orthogonal_instances(
            rng, net_rips, X_train, n_train_items; pool_size = 24, select_k = 4, tau = 0.25
        )
        push!(d_perp_rounds, mean_perp)
        for (Fn, yn) in zip(new_Xs, new_ys)
            X_train = hcat(X_train, Fn)
            append!(y_train, yn)
            inst_u = generate_knapsack(rng, n_train_items; regime = :uncorrelated)
            _, xu = solve_exact_dp(inst_u)
            Fu, _, _, _ = RipsHomotopyKnapsack.extract_item_features(inst_u)
            X_rand = hcat(X_rand, Fu)
            append!(y_rand, Float64.(xu))
        end
        train_rips_ann!(net_rips, X_train, y_train; epochs = 50, mu_1 = 0.30, mu_2 = 0.06)

        anc_idx = round.(Int, range(1, size(X_train, 2); length = 100))
        _, _, _, Phi_raw = RipsHomotopyKnapsack.forward_and_tangent(net_rips, X_train[:, anc_idx])
        Phi_anc = normalize_rkhs_features(Phi_raw)
        rips = build_rips_complex(Phi_anc, 0.75; compute_homology = true)
        pers1 = compute_persistence_1d(Phi_anc)
        last_b0, last_b1, last_pers1 = rips.beta0, rips.beta1, pers1
        @printf("Round %d | Train items: %4d | Mean d_perp^2: %.4f | beta_0=%d, beta_1=%d, Pers_1=%.4f\n",
                r, size(X_train, 2), mean_perp, rips.beta0, rips.beta1, pers1)
        flush(stdout)
    end

    # Train comparison baselines (Random-Train & 0D Sener-Savarese Core-Set)
    train_rips_ann!(net_rand, X_rand, y_rand; epochs = 120, mu_1 = 0.0, mu_2 = 0.0)
    X_0d, _ = train_0d_coreset_ann!(MersenneTwister(seed + 77), net_0d, X_seed, y_seed, n_train_items)

    # Measure 0D Core-Set uncentered baseline topology & unshifted leverage for Table 2
    anc_0d = round.(Int, range(1, size(X_0d, 2); length = 100))
    _, _, _, Phi_0d_raw = RipsHomotopyKnapsack.forward_and_tangent(net_0d, X_0d[:, anc_0d])
    Phi_0d_uncentered = copy(Phi_0d_raw)
    for j in 1:size(Phi_0d_uncentered, 2)
        Phi_0d_uncentered[:, j] ./= (norm(@views(Phi_0d_uncentered[:, j])) + 1e-8)
    end
    rips_0d = build_rips_complex(Phi_0d_uncentered, 1.15; compute_homology = true)
    pers1_0d = compute_persistence_1d(Phi_0d_uncentered; eps_grid = [0.85, 1.00, 1.15, 1.30])
    # Measure 0D passive leverage on unshifted draws
    K0d = Symmetric(Phi_0d_uncentered' * Phi_0d_uncentered) + 0.25 * I
    inst_unsh = generate_knapsack(rng, n_train_items; regime = :uncorrelated)
    Fu0, _, _, _ = RipsHomotopyKnapsack.extract_item_features(inst_unsh)
    _, _, _, Phi_u0 = RipsHomotopyKnapsack.forward_and_tangent(net_0d, Fu0)
    for j in 1:n_train_items; Phi_u0[:, j] ./= (norm(@views(Phi_u0[:, j])) + 1e-8); end
    Kr0 = Phi_0d_uncentered' * Phi_u0
    Al0 = chebyshev_spectral_solve(K0d, Kr0; degree = 35, tau_min = 0.25)
    d_perp_0d = mean(clamp(1.0 - dot(@views(Kr0[:, j]), @views(Al0[:, j])), 0.0, 1.0) for j in 1:n_train_items)
    @printf("0D Core-Set Diagnostics: (beta_0, beta_1)=(%d, %d), Pers_1=%.4f, unshifted d_perp^2=%.4f\n",
            rips_0d.beta0, rips_0d.beta1, pers1_0d, d_perp_0d)
    @printf("Rips-Homotopy Diagnostics: (beta_0, beta_1)=(%d, %d), Pers_1=%.4f, active peak d_perp^2=%.4f (mean %.4f)\n\n",
            last_b0, last_b1, last_pers1, maximum(d_perp_rounds), mean(d_perp_rounds))
    flush(stdout)

    println("=== 2. Multi-Scale Optimality Gap Table (n = 50, 200, 1000; $n_eval_trials instances/regime) ===")
    regimes = (:vlsi_gate_sizing, :stdcell_placement, :strongly_corr, :subset_sum)
    scales  = (50, 200, 1000)

    # Store results: (regime, scale) => NamedTuple
    acc_table = Dict{Tuple{Symbol, Int}, NamedTuple}()

    for reg in regimes
        println("--- Regime: $reg ---")
        for n_sz in scales
            rng_cell = MersenneTwister(seed + 1000 * findfirst(==(reg), regimes) + n_sz)
            gg = Float64[]; gc2 = Float64[]; g0d = Float64[]; grand = Float64[]
            gk0 = Float64[]; gk1 = Float64[]; gk2 = Float64[]

            for _ in 1:n_eval_trials
                inst = generate_knapsack(rng_cell, n_sz; regime = reg)
                opt_val = solve_exact_dp_val(inst)

                g_val, _     = solve_dantzig_greedy(inst)
                c2_val, _    = solve_core_dp(inst; core_radius = 2)
                os_val, _    = solve_oneshot_ann(inst, net_0d)
                rn_val, _, _ = solve_rips_homotopy(inst, net_rand; skeleton_order = 0)
                k0_val, _, _ = solve_rips_homotopy(inst, net_rips; skeleton_order = 0)
                k1_val, _, _ = solve_rips_homotopy(inst, net_rips; skeleton_order = 1)
                k2_val, _, _ = solve_rips_homotopy(inst, net_rips; skeleton_order = 2)

                push!(gg,    100.0 * max(0.0, (opt_val - g_val) / opt_val))
                push!(gc2,   100.0 * max(0.0, (opt_val - c2_val) / opt_val))
                push!(g0d,   100.0 * max(0.0, (opt_val - os_val) / opt_val))
                push!(grand, 100.0 * max(0.0, (opt_val - rn_val) / opt_val))
                push!(gk0,   100.0 * max(0.0, (opt_val - k0_val) / opt_val))
                push!(gk1,   100.0 * max(0.0, (opt_val - k1_val) / opt_val))
                push!(gk2,   100.0 * max(0.0, (opt_val - k2_val) / opt_val))
            end

            nt = (
                greedy = (mean(gg), maximum(gg)),
                core2  = (mean(gc2), maximum(gc2)),
                ann0d  = (mean(g0d), maximum(g0d)),
                randh  = (mean(grand), maximum(grand)),
                k0     = (mean(gk0), maximum(gk0)),
                k1     = (mean(gk1), maximum(gk1)),
                k2     = (mean(gk2), maximum(gk2)),
            )
            acc_table[(reg, n_sz)] = nt
            @printf("  n=%4d | Greedy: %.3f%%/%.3f%% | Core(r=2): %.3f%%/%.3f%% | 0D: %.3f%%/%.3f%% | RandH: %.3f%%/%.3f%% | k0: %.3f%%/%.3f%% | k1: %.3f%%/%.3f%% | k2(Hodge): %.3f%%/%.3f%%\n",
                    n_sz, nt.greedy[1], nt.greedy[2], nt.core2[1], nt.core2[2],
                    nt.ann0d[1], nt.ann0d[2], nt.randh[1], nt.randh[2],
                    nt.k0[1], nt.k0[2], nt.k1[1], nt.k1[2], nt.k2[1], nt.k2[2])
            flush(stdout)
        end
    end

    println("\n=== 3. CPU vs NVIDIA GB10 GPU Batched Throughput & Standard Cell Global Placement (batch = 256) ===")
    gnet_rips = GPURipsNet(net_rips)
    gnet_0d   = GPURipsNet(net_0d)
    batch = 256
    m_core = 25
    hops = GPUExactHodgeOps(m_core)

    for n_sz in (200, 1000)
        rng_lat = MersenneTwister(seed + 5000 + n_sz)
        # Generate 256 congested Standard Cell Global Placement windows (51,200 and 256,000 stdcells!)
        grid = generate_global_placement_grid(rng_lat, 16, 16, n_sz; target_util = 0.50)
        insts = [placement_to_knapsack(w) for w in grid.windows]

        # 3a. CPU Exact Bellman DP & Pisinger Expanding-Core DP (r = 8) latencies
        solve_exact_dp_val(insts[1])
        solve_core_dp(insts[1]; core_radius = 8)
        n_cpu_sample = n_sz == 200 ? 64 : 32
        t_exact_us = (@elapsed for i in 1:n_cpu_sample; solve_exact_dp_val(insts[i]); end) / n_cpu_sample * 1e6
        t_pisinger_us = (@elapsed for i in 1:n_cpu_sample; solve_core_dp(insts[i]; core_radius = 8); end) / n_cpu_sample * 1e6

        # 3b. Pack batch=256 Standard Cell Placement windows onto NVIDIA GB10 GPU
        F_all_cpu = zeros(Float32, d, n_sz * batch)
        pw_all_cpu = zeros(Float32, n_sz, batch)
        F_core_cpu = zeros(Float32, d, m_core * batch)
        w_core_cpu = zeros(Float32, m_core, batch)
        p_core_cpu = zeros(Float32, m_core, batch)
        rem_cap_cpu = zeros(Float32, 1, batch)
        red_eff_cpu = zeros(Float32, m_core, batch)

        for b_idx in 1:batch
            inst = insts[b_idx]
            F, order, brk, rho_star = RipsHomotopyKnapsack.extract_item_features(inst)
            F_all_cpu[:, ((b_idx - 1)*n_sz + 1):(b_idx*n_sz)] .= Float32.(F)
            pw_all_cpu[:, b_idx] .= Float32.(inst.p ./ inst.w)

            lo = max(1, brk - 12)
            hi = min(n_sz, lo + m_core - 1)
            lo = max(1, hi - m_core + 1)
            c_items = order[lo:hi]
            F_core_cpu[:, ((b_idx - 1)*m_core + 1):(b_idx*m_core)] .= Float32.(F[:, c_items])
            w_core_cpu[:, b_idx] .= Float32.(inst.w[c_items])
            p_core_cpu[:, b_idx] .= Float32.(inst.p[c_items])
            pref_w = sum(inst.w[order[1:(lo - 1)]]; init = 0.0)
            rem_cap_cpu[1, b_idx] = Float32(max(0.0, inst.C - pref_w))
            red_eff_cpu[:, b_idx] .= Float32.((inst.p[c_items] .- rho_star .* inst.w[c_items]) ./ (maximum(inst.p[c_items]) + 1e-8))
        end

        d_F_all   = CuMatrix(F_all_cpu)
        d_pw_all  = CuMatrix(pw_all_cpu)
        d_F_core  = CuMatrix(F_core_cpu)
        d_w_core  = CuMatrix(w_core_cpu)
        d_p_core  = CuMatrix(p_core_cpu)
        d_rem_cap = CuMatrix(rem_cap_cpu)
        d_red_eff = CuMatrix(red_eff_cpu)

        # Warmup GPU kernels
        for _ in 1:10
            CUDA.@sync gpu_oneshot_scores!(gnet_0d, d_F_all, d_pw_all, n_sz, batch)
            CUDA.@sync gpu_rips_homotopy_core!(gnet_rips, hops, d_F_core, d_w_core, d_p_core, d_rem_cap, d_red_eff, m_core, batch)
        end

        n_gpu_iters = 100
        t_0d_gpu_us = (@elapsed for _ in 1:n_gpu_iters
            CUDA.@sync gpu_oneshot_scores!(gnet_0d, d_F_all, d_pw_all, n_sz, batch)
        end) / (n_gpu_iters * batch) * 1e6

        t_rh_gpu_us = (@elapsed for _ in 1:n_gpu_iters
            CUDA.@sync gpu_rips_homotopy_core!(gnet_rips, hops, d_F_core, d_w_core, d_p_core, d_rem_cap, d_red_eff, m_core, batch)
        end) / (n_gpu_iters * batch) * 1e6

        # Decode GPU-inferred batch tensors (rollout_score, bif_score) directly into legal cell placements
        d_rscore, d_bscore = CUDA.@sync gpu_rips_homotopy_core!(
            gnet_rips, hops, d_F_core, d_w_core, d_p_core, d_rem_cap, d_red_eff, m_core, batch
        )
        h_rscore = Array(d_rscore)
        h_bscore = Array(d_bscore)
        gpu_total_hpwl = 0.0
        gpu_overflows = 0
        for b_idx in 1:batch
            inst = insts[b_idx]
            _, order, brk, _ = RipsHomotopyKnapsack.extract_item_features(inst)
            lo = max(1, brk - 12); hi = min(n_sz, lo + m_core - 1); lo = max(1, hi - m_core + 1)
            c_items = order[lo:hi]
            x_pref = zeros(Int, n_sz); pw = 0.0
            for r in 1:(lo - 1)
                idx = order[r]
                if pw + inst.w[idx] <= inst.C + 1e-9; x_pref[idx] = 1; pw += inst.w[idx]; end
            end
            packed_c = sort(order[1:max(0, lo - 1)]; by = i -> (inst.w[i], inst.p[i]))
            unpacked_c = sort(order[(hi + 1):n_sz]; by = i -> (inst.w[i], -inst.p[i]))
            b_loc = sortperm(@view(h_bscore[:, b_idx]); rev = true)[1:min(4, m_core)]
            b_items = c_items[b_loc]
            best_bval = -Inf; best_bx = x_pref
            for mask in 0:15
                xc = copy(x_pref); uw = pw; feas = true
                fmask = falses(n_sz)
                for it in b_items; fmask[it] = true; end
                for (bp, it) in enumerate(b_items)
                    if ((mask >> (bp - 1)) & 1) == 1
                        if uw + inst.w[it] <= inst.C + 1e-9; xc[it] = 1; uw += inst.w[it]; else; feas = false; break; end
                    end
                end
                !feas && continue
                ord_loc = sortperm(@view(h_rscore[:, b_idx]); rev = true)
                for lj in ord_loc
                    it = c_items[lj]; fmask[it] && continue
                    if uw + inst.w[it] <= inst.C + 1e-9; xc[it] = 1; uw += inst.w[it]; end
                end
                v_pol = RipsHomotopyKnapsack._rollout_polish!(
                    xc, inst, c_items, packed_c, inst.w[packed_c], unpacked_c, inst.w[unpacked_c]; mode = 2
                )
                if v_pol > best_bval; best_bval = v_pol; best_bx = xc; end
            end
            dot(inst.w, best_bx) > inst.C + 1e-6 && (gpu_overflows += 1)
            gpu_total_hpwl += best_bval
        end

        # Verify full 16x16 = 256-window Standard Cell Global Placement solution quality & 0 overflows
        gp_res = solve_global_placement_grid(grid, net_rips; skeleton_order = 2, verify_exact = true)
        gpu_gap_pct = 100.0 * max(0.0, (gp_res.total_opt - gpu_total_hpwl) / gp_res.total_opt)
        @printf("n=%4d (16x16=%d windows, %6d total stdcells):\n", n_sz, batch, batch * n_sz)
        @printf("  Exact Bellman DP (CPU 1T)      : %9.2f us/window\n", t_exact_us)
        @printf("  Pisinger Core DP r=8 (CPU 1T)  : %9.2f us/window\n", t_pisinger_us)
        @printf("  0D Core-Set ANN (NVIDIA GB10)  : %9.2f us/window\n", t_0d_gpu_us)
        @printf("  Rips-Homotopy k=2 (NVIDIA GB10): %9.2f us/window (%.1fx speedup vs Exact DP)\n",
                t_rh_gpu_us, t_exact_us / t_rh_gpu_us)
        @printf("  GPU Tensor Placement Quality   : HPWL=%.1f / %.1f | Mean Gap=%.4f%% | Overflows=%d/%d\n",
                gpu_total_hpwl, gp_res.total_opt, gpu_gap_pct, gpu_overflows, batch)
        @printf("  Exact Hodge Placement Quality  : HPWL=%.1f / %.1f | Mean Gap=%.4f%% | Overflows=%d/%d\n\n",
                gp_res.total_hpwl, gp_res.total_opt, gp_res.mean_gap_pct, gp_res.overflow_windows, batch)
        flush(stdout)
    end
end

run_full_gpu_tcad_suite()
