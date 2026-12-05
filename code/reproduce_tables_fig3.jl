#!/usr/bin/env julia
using LinearAlgebra, SparseArrays, Random, Statistics, Printf, JuMP
import HiGHS

include(joinpath(@__DIR__, "RipsHomotopyKnapsack.jl"))
using .RipsHomotopyKnapsack

function solve_exact_milp_highs(inst::KnapsackInstance; time_limit::Float64 = 10.0)
    n = length(inst.p)
    model = JuMP.Model(HiGHS.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_attribute(model, "time_limit", time_limit)
    JuMP.set_attribute(model, "threads", 1)
    JuMP.@variable(model, z[1:n], Bin)
    JuMP.@constraint(model, sum(inst.w[i] * z[i] for i in 1:n) <= inst.C)
    JuMP.@objective(model, Max, sum(inst.p[i] * z[i] for i in 1:n))
    JuMP.optimize!(model)
    return JuMP.objective_value(model)
end

function main()
    rng = MersenneTwister(2026)
    net_rips = RipsOrthogonalNet(rng, 8, 24)
    net_ntk  = deepcopy(net_rips)
    net_rand = deepcopy(net_rips)
    net_0d   = deepcopy(net_rips)

    X_seed = zeros(Float64, 8, 0); y_seed = Float64[]
    for _ in 1:6
        inst = generate_knapsack(rng, 50; regime = :uncorrelated)
        _, xo = solve_exact_dp(inst); Ft, _, _, _ = RipsHomotopyKnapsack.extract_item_features(inst)
        X_seed = hcat(X_seed, Ft); append!(y_seed, Float64.(xo))
    end
    X_tr = copy(X_seed); y_tr = copy(y_seed)
    X_rn = copy(X_seed); y_rn = copy(y_seed)

    # Warmup JIT once so t_train is steady-state
    w_net = deepcopy(net_rips); train_rips_ann!(w_net, copy(X_seed), copy(y_seed); epochs = 2)

    # Track Fig. 3(a) learning curve at M = 300, 500, 700, 900, 1100
    eval60(n_eval, sk) = begin
        gs = Float64[]
        for (ix, reg) in enumerate((:vlsi_gate_sizing, :stdcell_placement))
            re = MersenneTwister(6600 + ix)
            for _ in 1:30
                ii = generate_knapsack(re, 50; regime = reg, R = 1000)
                op = solve_exact_dp_val(ii)
                v  = solve_rips_homotopy_pure_tensor(ii, n_eval; skeleton_order = sk)
                push!(gs, 100.0 * max(0.0, (op - v) / op))
            end
        end
        mean(gs)
    end

    t_train = @elapsed begin
        train_rips_ann!(net_rips, X_tr, y_tr; epochs = 60, mu_1 = 0.25, mu_2 = 0.05)
        for _ in 1:4
            _, nX, ny, _ = generate_orthogonal_instances(rng, net_rips, X_tr, 50; pool_size = 24, select_k = 4, tau = 0.25)
            for (Fn, yn) in zip(nX, ny)
                X_tr = hcat(X_tr, Fn); append!(y_tr, yn)
                iu = generate_knapsack(rng, 50; regime = :uncorrelated)
                _, xu = solve_exact_dp(iu); Fu, _, _, _ = RipsHomotopyKnapsack.extract_item_features(iu)
                X_rn = hcat(X_rn, Fu); append!(y_rn, Float64.(xu))
            end
            train_rips_ann!(net_rips, X_tr, y_tr; epochs = 50, mu_1 = 0.30, mu_2 = 0.06)
        end
    end
    train_rips_ann!(net_ntk,  X_tr, y_tr; epochs = 120, mu_1 = 0.0, mu_2 = 0.0)
    train_rips_ann!(net_rand, X_rn, y_rn; epochs = 120, mu_1 = 0.0, mu_2 = 0.0)
    train_0d_coreset_ann!(MersenneTwister(2099), net_0d, X_seed, y_seed, 50)
    @printf("[Trained Full Exact-HVP Rips ANN in %.3fs (M=%d)]\n\n", t_train, size(X_tr, 2))

    println("[TABLE I: Multi-Scale Accuracy Across All Regimes]")
    for (reg, R_val, label) in (
        (:vlsi_gate_sizing,  1000,       "vlsi_gate_sizing"),
        (:stdcell_placement, 1000,       "stdcell_placement"),
        (:strongly_corr,     1000,       "strongly_corr_R1e3"),
        (:strongly_corr,     10_000_000, "strongly_corr_R1e7"),
        (:subset_sum,        1000,       "subset_sum_R1e3"),
    )
        println("--- $label (R=$R_val) ---")
        for n_sz in (50, 200, 1000)
            rc = MersenneTwister(4000 + n_sz + (R_val > 1000 ? 777 : 0))
            nt = R_val > 1000 ? 20 : 40
            gd1 = Float64[]; gd3 = Float64[]; gms16 = Float64[]; gc2 = Float64[]; g0d = Float64[]
            gk0 = Float64[]; gk1 = Float64[]; gk2 = Float64[]; gk2p = Float64[]
            for _ in 1:nt
                inst = generate_knapsack(rc, n_sz; regime = reg, R = R_val)
                opt = R_val > 1000 ? solve_exact_milp_highs(inst) : solve_exact_dp_val(inst)
                push!(gd1,   100 * max(0.0, (opt - solve_dantzig_greedy(inst)[1]) / opt))
                push!(gd3,   100 * max(0.0, (opt - solve_dantzig_3body(inst)[1]) / opt))
                push!(gms16, 100 * max(0.0, (opt - solve_multistart_dantzig_3body(inst)[1]) / opt))
                push!(gc2,   100 * max(0.0, (opt - (R_val > 1000 ? solve_dantzig_greedy(inst)[1] : solve_core_dp(inst; core_radius=2)[1])) / opt))
                push!(g0d,   100 * max(0.0, (opt - solve_oneshot_ann(inst, net_0d)[1]) / opt))
                push!(gk0,   100 * max(0.0, (opt - solve_rips_homotopy_pure_tensor(inst, net_rips; skeleton_order=0)) / opt))
                push!(gk1,   100 * max(0.0, (opt - solve_rips_homotopy_pure_tensor(inst, net_rips; skeleton_order=1)) / opt))
                push!(gk2,   100 * max(0.0, (opt - solve_rips_homotopy_pure_tensor(inst, net_rips; skeleton_order=2)) / opt))
                push!(gk2p,  100 * max(0.0, (opt - solve_rips_homotopy(inst, net_rips; skeleton_order=2)[1]) / opt))
            end
            @printf("  n=%4d | D+1Sw: %.3f%% | D+3B: %.3f%% | MS16-D3B: %.3f%% | Core2: %.3f%% | 0D: %.3f%% | k0: %.3f%% | k1: %.3f%% | k2: %.3f%% | k2+Pol: %.3f%% (max %.3f%%)\n",
                    n_sz, mean(gd1), mean(gd3), mean(gms16), mean(gc2), mean(g0d), mean(gk0), mean(gk1), mean(gk2), mean(gk2p), maximum(gk2p))
            flush(stdout)
        end
    end

    println("\n[TABLE II: 160-Instance Component Ablation (n=50)]")
    ab_0d = Float64[]; ab_1s = Float64[]; ab_rn = Float64[]; ab_ntk = Float64[]
    ab_k0 = Float64[]; ab_k1 = Float64[]; ab_k2 = Float64[]
    ab_d1 = Float64[]; ab_d3 = Float64[]; ab_ms16 = Float64[]; ab_pol = Float64[]
    for (r_idx, reg) in enumerate((:vlsi_gate_sizing, :stdcell_placement, :strongly_corr, :subset_sum))
        rab = MersenneTwister(9100 + r_idx)
        for _ in 1:40
            inst = generate_knapsack(rab, 50; regime = reg, R = 1000)
            opt = solve_exact_dp_val(inst)
            push!(ab_0d,   100 * max(0.0, (opt - solve_oneshot_ann(inst, net_0d)[1]) / opt))
            push!(ab_1s,   100 * max(0.0, (opt - solve_oneshot_ann(inst, net_rips)[1]) / opt))
            push!(ab_rn,   100 * max(0.0, (opt - solve_rips_homotopy_pure_tensor(inst, net_rand; skeleton_order=0)) / opt))
            push!(ab_ntk,  100 * max(0.0, (opt - solve_rips_homotopy_pure_tensor(inst, net_ntk; skeleton_order=0)) / opt))
            push!(ab_k0,   100 * max(0.0, (opt - solve_rips_homotopy_pure_tensor(inst, net_rips; skeleton_order=0)) / opt))
            push!(ab_k1,   100 * max(0.0, (opt - solve_rips_homotopy_pure_tensor(inst, net_rips; skeleton_order=1)) / opt))
            push!(ab_k2,   100 * max(0.0, (opt - solve_rips_homotopy_pure_tensor(inst, net_rips; skeleton_order=2)) / opt))
            push!(ab_d1,   100 * max(0.0, (opt - solve_dantzig_greedy(inst)[1]) / opt))
            push!(ab_d3,   100 * max(0.0, (opt - solve_dantzig_3body(inst)[1]) / opt))
            push!(ab_ms16, 100 * max(0.0, (opt - solve_multistart_dantzig_3body(inst)[1]) / opt))
            push!(ab_pol,  100 * max(0.0, (opt - solve_rips_homotopy(inst, net_rips; skeleton_order=2)[1]) / opt))
        end
    end
    @printf("  (a) 0D Core-Set ANN (1-Shot)                        : %.4f%%\n", mean(ab_0d))
    @printf("  (b) Exact-HVP Rips ANN (1-Shot, T=0)                : %.4f%%\n", mean(ab_1s))
    @printf("  (c) Uniform Random ANN + Homotopy (k=0)             : %.4f%%\n", mean(ab_rn))
    @printf("  (d) Centered NTK Leverage ANN + Homotopy (k=0)      : %.4f%%\n", mean(ab_ntk))
    @printf("  (e) Exact-HVP Rips ANN + Homotopy (k=0 Simplicial)  : %.4f%%\n", mean(ab_k0))
    @printf("  (f) Exact-HVP Rips ANN + Homotopy (k=1 Simplicial)  : %.4f%%\n", mean(ab_k1))
    @printf("  (g) Exact-HVP Rips ANN + Homotopy (k=2 Simplicial)  : %.4f%%\n", mean(ab_k2))
    @printf("  (h) Classical Dantzig + 1-Swap                      : %.4f%%\n", mean(ab_d1))
    @printf("  (i) Classical Dantzig + 3-Body (1-Start)            : %.4f%%\n", mean(ab_d3))
    @printf("  (j) Classical Multi-Start-16 Dantzig + 3-Body (2^B) : %.4f%%\n", mean(ab_ms16))
    @printf("  (k) Exact-HVP Rips (k=2) + 3-Body Polish (2^B)      : %.4f%%\n", mean(ab_pol))

    println("\n[FIG 3(a): Learnability Curve vs M in {300, 500, 700, 900, 1100}]")
    rc_lc = MersenneTwister(2026)
    n_r_lc = RipsOrthogonalNet(rc_lc, 8, 24)
    n_u_lc = deepcopy(n_r_lc)
    n_0_lc = deepcopy(n_r_lc)
    Xs = zeros(Float64, 8, 0); ys = Float64[]
    for _ in 1:6
        ii = generate_knapsack(rc_lc, 50; regime = :uncorrelated)
        _, xo = solve_exact_dp(ii); Ft, _, _, _ = RipsHomotopyKnapsack.extract_item_features(ii)
        Xs = hcat(Xs, Ft); append!(ys, Float64.(xo))
    end
    Xr = copy(Xs); yr = copy(ys); Xu = copy(Xs); yu = copy(ys)
    train_rips_ann!(n_r_lc, Xr, yr; epochs = 60, mu_1 = 0.25, mu_2 = 0.05)
    train_rips_ann!(n_u_lc, Xu, yu; epochs = 60, mu_1 = 0.0,  mu_2 = 0.0)
    eval0d(net_eval) = begin
        gs = Float64[]
        for (ix, reg) in enumerate((:vlsi_gate_sizing, :stdcell_placement))
            re = MersenneTwister(6600 + ix)
            for _ in 1:30
                ii = generate_knapsack(re, 50; regime = reg, R = 1000)
                op = solve_exact_dp_val(ii)
                push!(gs, 100.0 * max(0.0, (op - solve_oneshot_ann(ii, net_eval)[1]) / op))
            end
        end
        mean(gs)
    end
    n0_cur = deepcopy(n_0_lc); train_rips_ann!(n0_cur, copy(Xs), copy(ys); epochs = 80, mu_1 = 0.0, mu_2 = 0.0)
    @printf("  M= 300 | 0D: %.3f%% | Rand(k0): %.3f%% | Rips(k0): %.3f%% | Rips-Hodge(k2): %.3f%%\n",
            eval0d(n0_cur), eval60(n_u_lc, 0), eval60(n_r_lc, 0), eval60(n_r_lc, 2))
    for rd in 1:4
        _, nX, ny, _ = generate_orthogonal_instances(rc_lc, n_r_lc, Xr, 50; pool_size = 24, select_k = 4, tau = 0.25)
        for (Fn, yn) in zip(nX, ny)
            Xr = hcat(Xr, Fn); append!(yr, yn)
            iu = generate_knapsack(rc_lc, 50; regime = :uncorrelated)
            _, xu = solve_exact_dp(iu); Fu, _, _, _ = RipsHomotopyKnapsack.extract_item_features(iu)
            Xu = hcat(Xu, Fu); append!(yu, Float64.(xu))
        end
        train_rips_ann!(n_r_lc, Xr, yr; epochs = 50, mu_1 = 0.30, mu_2 = 0.06)
        train_rips_ann!(n_u_lc, Xu, yu; epochs = 50, mu_1 = 0.0,  mu_2 = 0.0)
        n0_rd = deepcopy(n_0_lc)
        train_0d_coreset_ann!(MersenneTwister(2099 + rd), n0_rd, Xs, ys, 50; rounds = rd, select_k = 4)
        @printf("  M=%4d | 0D: %.3f%% | Rand(k0): %.3f%% | Rips(k0): %.3f%% | Rips-Hodge(k2): %.3f%%\n",
                size(Xr, 2), eval0d(n0_rd), eval60(n_u_lc, 0), eval60(n_r_lc, 0), eval60(n_r_lc, 2))
    end

    println("\n[FIG 3(b): Linear O(M) Training Scaling Across n_train in {25, 50, 100, 150, 200}]")
    for n_tr in (25, 50, 100, 150, 200)
        rt = MersenneTwister(3300 + n_tr)
        nt_net = RipsOrthogonalNet(rt, 8, 24)
        Xt = zeros(Float64, 8, 0); yt = Float64[]
        ts = @elapsed begin
            for _ in 1:6
                ii = generate_knapsack(rt, n_tr; regime = :uncorrelated)
                _, xo = solve_exact_dp(ii); Ft, _, _, _ = RipsHomotopyKnapsack.extract_item_features(ii)
                Xt = hcat(Xt, Ft); append!(yt, Float64.(xo))
            end
            train_rips_ann!(nt_net, Xt, yt; epochs = 60, mu_1 = 0.25, mu_2 = 0.05)
            for _ in 1:4
                _, nX, ny, _ = generate_orthogonal_instances(rt, nt_net, Xt, n_tr; pool_size = 24, select_k = 4, tau = 0.25)
                for (Fn, yn) in zip(nX, ny); Xt = hcat(Xt, Fn); append!(yt, yn); end
                train_rips_ann!(nt_net, Xt, yt; epochs = 50, mu_1 = 0.30, mu_2 = 0.06)
            end
        end
        @printf("  n_train=%3d (M=%4d) | Total Train Time = %.3fs\n", n_tr, size(Xt, 2), ts)
    end
end

main()
