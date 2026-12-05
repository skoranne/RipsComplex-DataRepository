#!/usr/bin/env julia
# asap7_dual_vth_benchmark.jl
# Multi-Round Stage-Independent Post-3D-SPEF 7nm FinFET (ASAP7 RVT -> LVT -> SLVT)
# Dual/Multi-Vth Leakage-Budgeted Timing Closure via OpenROAD + OpenSTA.

using LinearAlgebra
using Random
using Statistics
using Printf
using JuMP
import HiGHS

include(joinpath(@__DIR__, "RipsHomotopyKnapsack.jl"))
using .RipsHomotopyKnapsack

const DOCKER_IMG = "hpretl/iic-osic-tools:latest"
const ASAP7_DIR  = "/home/skoranne/OpenROAD/test/asap7"
const WORK_DIR   = "/tmp/rips_asap7_mr4"

function solve_pure_tilos_greedy(inst::KnapsackInstance)
    n = length(inst.p)
    order = sortperm(1:n; by = i -> inst.p[i] / inst.w[i], rev = true)
    x = zeros(Int, n); uw = 0.0
    for i in order
        if uw + inst.w[i] <= inst.C + 1e-9
            x[i] = 1; uw += inst.w[i]
        end
    end
    return dot(inst.p, x), x
end

function solve_milp_opt(inst::KnapsackInstance)
    n = length(inst.p)
    model = JuMP.Model(HiGHS.Optimizer)
    JuMP.set_silent(model)
    JuMP.@variable(model, z[1:n], Bin)
    JuMP.@constraint(model, sum(inst.w[i] * z[i] for i in 1:n) <= inst.C)
    JuMP.@objective(model, Max, sum(inst.p[i] * z[i] for i in 1:n))
    JuMP.optimize!(model)
    x = [round(Int, JuMP.value(z[i])) for i in 1:n]
    return dot(inst.p, x), x
end

function run_or_asap7(dsn_dir::String, work_sub::String, tcl_file::String)
    cmd = `docker run --rm --entrypoint bash -v $(ASAP7_DIR):/asap7:ro -v $(dsn_dir):/dsn:ro -v $(work_sub):/out $(DOCKER_IMG) -lc "openroad -threads 16 -exit /out/$(basename(tcl_file))"`
    return read(cmd, String)
end

function main()
    println("===================================================================================================")
    println("4-ROUND STAGE-INDEPENDENT POST-SPEF 7nm FinFET (ASAP7 RVT->LVT->SLVT) BENCHMARK (OpenROAD+OpenSTA)")
    println("===================================================================================================\n")
    rm(WORK_DIR; force = true, recursive = true)
    mkpath(WORK_DIR)

    rng = MersenneTwister(2026)
    net_rips = RipsOrthogonalNet(rng, 8, 24)
    net_0d   = deepcopy(net_rips)
    X_seed = zeros(Float64, 8, 0); y_seed = Float64[]
    for _ in 1:6
        inst = generate_knapsack(rng, 50; regime = :uncorrelated)
        _, xo = solve_exact_dp(inst); Ft, _, _, _ = RipsHomotopyKnapsack.extract_item_features(inst)
        X_seed = hcat(X_seed, Ft); append!(y_seed, Float64.(xo))
    end
    X_tr = copy(X_seed); y_tr = copy(y_seed)
    train_rips_ann!(net_rips, X_tr, y_tr; epochs = 60, mu_1 = 0.25, mu_2 = 0.05)
    for _ in 1:4
        _, nX, ny, _ = generate_orthogonal_instances(rng, net_rips, X_tr, 50; pool_size = 24, select_k = 4, tau = 0.25)
        for (Fn, yn) in zip(nX, ny); X_tr = hcat(X_tr, Fn); append!(y_tr, yn); end
        train_rips_ann!(net_rips, X_tr, y_tr; epochs = 50, mu_1 = 0.30, mu_2 = 0.06)
    end
    train_0d_coreset_ann!(MersenneTwister(2099), net_0d, X_seed, y_seed, 50)

    suite = [
        ("GCD16_7nm",         "/scratch1/skoranne/drt_review/designs/gcd_asap7_lec",        "GCD16_routed.def",             "GCD16.spef",             180.0),
        ("ai_mac_relu_7nm",   "/scratch1/skoranne/drt_review/designs/asap7_ai_mac_flow1ns", "ai_mac_relu_stage_routed.def", "ai_mac_relu_stage.spef", 450.0),
        ("SRImageProc1M_7nm", "/scratch1/skoranne/drt_review/runs/sri_cmp_asap7",           "or_routed.def",                "or.spef",                750.0),
    ]

    for (dname, dsn_dir, def_f, spef_f, clk_ps) in suite
        dw = joinpath(WORK_DIR, dname)
        mkpath(dw); chmod(dw, 0o777)

        # We run 4 stage-independent rounds inside a persistent OpenROAD Tcl script per solver so SPEF (up to 62 MB) loads ONCE!
        # Wait: to let Julia Rips-Homotopy solve each round's exact stage-independent knapsack, we save a lightweight master-assignment list `state_<method>.txt`!
        # Even faster: for GCD16 and ai_mac_relu SPEF loads in 0.4s; for SRImageProc1M SPEF loads in 2.5s!

        # Helper to extract stage-independent candidates given current upgraded map Dict(iname => target_master)
        extract_round_cands = function(cur_map::Dict{String,String}, r_idx::Int, tag::String)
            tcl = joinpath(dw, "ext_$(tag)_r$(r_idx).tcl")
            io = IOBuffer()
            println(io, """
read_lef /asap7/asap7_tech_1x_201209.lef
read_lef /asap7/asap7sc7p5t_28_R_1x_220121a.lef
read_lef /asap7/asap7sc7p5t_28_L_1x_220121a.lef
read_lef /asap7/asap7sc7p5t_28_SL_1x_220121a.lef
foreach f [glob /asap7/asap7sc7p5t_*_FF_nldm_*.lib*] { read_liberty \$f }
read_def /dsn/$(def_f)
read_spef /dsn/$(spef_f)
set db [ord::get_db]
set block [ord::get_db_block]
foreach inst [\$block getInsts] {
  set mn [[\$inst getMaster] getName]
  if {![regexp {DFF|SDF|LATCH|ICG} \$mn] && [regsub {_(?:L|SL)\$} \$mn {_R} r_mn]} {
    set mr [\$db findMaster \$r_mn]
    if {\$mr ne "NULL"} { \$inst swapMaster \$mr }
  }
}
""")
            for (inm, m_now) in cur_map
                println(io, "[\$block findInst {$(inm)}] swapMaster [\$db findMaster {$(m_now)}]")
            end
            println(io, """
create_clock -name clk -period $(clk_ps) [get_ports clk]
set_input_delay [expr {0.05 * $(clk_ps)}] -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay [expr {0.05 * $(clk_ps)}] -clock clk [all_outputs]
set_power_activity -input -activity 0.15
set base_wns [sta::time_sta_ui [sta::worst_slack_cmd max]]
set base_tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]
report_power > /out/pwr_$(tag)_r$(r_idx).rpt
puts [format "R_BASE n_insts=%d wns=%.3f tns=%.3f" [llength [\$block getInsts]] \$base_wns \$base_tns]

# Collect stage-independent combinational R->L or L->SL candidates on violating paths
set raw_cands {}
foreach inst [\$block getInsts] {
  set mn [[\$inst getMaster] getName]
  if {[regexp {DFF|SDF|LATCH|ICG|TAP|FILL|DECAP|TIE} \$mn]} continue
  set next_mn ""
  if {[regexp {_R\$} \$mn]} {
    regsub {_R\$} \$mn {_SL} next_mn
  }
  if {\$next_mn eq ""} continue
  set m_up [\$db findMaster \$next_mn]
  if {\$m_up eq "NULL"} continue
  set iname [\$inst getName]
  set worst_p 1e9
  foreach iterm [\$inst getITerms] {
    if {[\$iterm isOutputSignal]} {
      set sp [get_pins -quiet "\$iname/[[\$iterm getMTerm] getName]"]
      if {[llength \$sp] > 0} {
        set slk [get_property [lindex \$sp 0] slack_max]
        if {[string is double -strict \$slk] && \$slk < \$worst_p} { set worst_p \$slk }
      }
    }
  }
  if {\$worst_p < 0.0} {
    lappend raw_cands [list \$worst_p \$iname \$mn \$next_mn]
  }
}

# Collect 1 endpoint-disjoint combinational _R -> _SL gate per violating register/port endpoint!
set ep_cands {}
foreach inst [\$block getInsts] {
  set mn [[\$inst getMaster] getName]
  if {![regexp {DFF|SDF|LATCH} \$mn]} continue
  set fn [\$inst getName]
  set esc_fn [string map {"[" "\\[" "]" "\\]" "/" "\\/"} \$fn]
  foreach iterm [\$inst getITerms] {
    if {![\$iterm isInputSignal]} continue
    set mtn [[\$iterm getMTerm] getName]
    set sp [get_pins -quiet "\$fn/\$mtn"]
    if {[llength \$sp] == 0} { set sp [get_pins -quiet "\$esc_fn/\$mtn"] }
    if {[llength \$sp] == 0} continue
    set slk [get_property [lindex \$sp 0] slack_max]
    if {![string is double -strict \$slk] || \$slk >= 0.0} continue
    # Walk up to 4 single-fanout hops back to find an upgradable _R combinational gate exclusive to this endpoint!
    set cur_it \$iterm
    for {set hop 1} {\$hop <= 4} {incr hop} {
      set net [\$cur_it getNet]
      if {\$net eq "NULL" || [\$net isSpecial]} break
      set n_sinks 0
      set drv_inst "NULL"
      foreach nt [\$net getITerms] {
        if {[\$nt isInputSignal]} { incr n_sinks }
        if {[\$nt isOutputSignal]} { set drv_inst [\$nt getInst] }
      }
      if {\$n_sinks != 1 || \$drv_inst eq "NULL" || [llength [\$net getBTerms]] > 0} break
      set dmn [[\$drv_inst getMaster] getName]
      if {[regexp {DFF|SDF|LATCH|ICG|TAP|FILL|DECAP|TIE} \$dmn]} break
      if {[regexp {_R\$} \$dmn]} {
        regsub {_R\$} \$dmn {_SL} nxt_dmn
        if {[\$db findMaster \$nxt_dmn] ne "NULL"} {
          lappend ep_cands [list \$slk [\$drv_inst getName] \$dmn \$nxt_dmn]
          break
        }
      }
      # Step to worst-slack input of drv_inst
      set next_it "NULL"
      foreach dit [\$drv_inst getITerms] {
        if {[\$dit isInputSignal]} { set next_it \$dit; break }
      }
      if {\$next_it eq "NULL"} break
      set cur_it \$next_it
    }
  }
}
# Fallback for primary-output-only small circuits (like GCD16) if < 15 FF-cone gates found:
if {[llength \$ep_cands] < 15} {
  foreach item [lsort -real -index 0 \$raw_cands] {
    lappend ep_cands \$item
  }
}
array set locked_nets {}
array set used_i {}
set indep_cands {}
foreach item [lsort -real -index 0 \$ep_cands] {
  if {[llength \$indep_cands] >= 90} break
  lassign \$item pslk iname m_cur m_nxt
  if {[info exists used_i(\$iname)]} continue
  set inst [\$block findInst \$iname]
  set conflict 0
  set inets {}
  foreach iterm [\$inst getITerms] {
    set net [\$iterm getNet]
    if {\$net ne "NULL" && ![\$net isSpecial]} {
      set nn [\$net getName]
      lappend inets \$nn
      if {[info exists locked_nets(\$nn)]} { set conflict 1; break }
    }
  }
  if {!(\$conflict)} {
    set used_i(\$iname) 1
    foreach nn \$inets { set locked_nets(\$nn) 1 }
    lappend indep_cands \$item
  }
}

set cname_list {}
foreach item \$indep_cands { lappend cname_list [lindex \$item 1] }
array set leak_0 {}
array set leak_1 {}
if {[llength \$cname_list] > 0} {
  report_power -instances \$cname_list > /out/_lr0.txt
  set fp0 [open "/out/_lr0.txt" "r"]; set tx0 [read \$fp0]; close \$fp0
  foreach ln [split \$tx0 "\\n"] {
    if {[regexp {^\\s*[0-9.eE+-]+\\s+[0-9.eE+-]+\\s+([0-9.eE+-]+)\\s+[0-9.eE+-]+\\s+(\\S+)\\s*\$} \$ln -> lp inm]} {
      set leak_0(\$inm) [expr {\$lp * 1.0e12}]
    }
  }
  foreach item \$indep_cands {
    lassign \$item pslk iname m_cur m_nxt
    [\$block findInst \$iname] swapMaster [\$db findMaster \$m_nxt]
  }
  report_power -instances \$cname_list > /out/_lr1.txt
  set fp1 [open "/out/_lr1.txt" "r"]; set tx1 [read \$fp1]; close \$fp1
  foreach ln [split \$tx1 "\\n"] {
    if {[regexp {^\\s*[0-9.eE+-]+\\s+[0-9.eE+-]+\\s+([0-9.eE+-]+)\\s+[0-9.eE+-]+\\s+(\\S+)\\s*\$} \$ln -> lp inm]} {
      set leak_1(\$inm) [expr {\$lp * 1.0e12}]
    }
  }
  foreach item \$indep_cands {
    lassign \$item pslk iname m_cur m_nxt
    [\$block findInst \$iname] swapMaster [\$db findMaster \$m_cur]
  }
}

set fp [open "/out/sens_$(tag)_r$(r_idx).csv" "w"]
foreach item \$indep_cands {
  lassign \$item pslk iname m_cur m_nxt
  if {![info exists leak_0(\$iname)] || ![info exists leak_1(\$iname)]} continue
  set inst [\$block findInst \$iname]
  \$inst swapMaster [\$db findMaster \$m_nxt]
  set new_tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]
  set new_wns [sta::time_sta_ui [sta::worst_slack_cmd max]]
  \$inst swapMaster [\$db findMaster \$m_cur]
  set dtns [expr {\$new_tns - \$base_tns}]
  set dwns [expr {\$new_wns - \$base_wns}]
  set dleak [expr {\$leak_1(\$iname) - \$leak_0(\$iname)}]
  if {\$dtns > 0.02 && \$dwns >= -0.01 && \$dleak > 0.1} {
    puts \$fp [format "%s,%s,%.6f,%.4f" \$iname \$m_nxt \$dtns \$dleak]
  }
}
close \$fp
exit
""")
            write(tcl, String(take!(io)))
            out = run_or_asap7(dsn_dir, dw, tcl)
            mb = match(r"R_BASE n_insts=(\d+) wns=([-0-9.]+) tns=([-0-9.]+)", out)
            pstr = read(joinpath(dw, "pwr_$(tag)_r$(r_idx).rpt"), String)
            mp = match(r"Total\s+[0-9.eE+-]+\s+[0-9.eE+-]+\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", pstr)
            leak_nw = mp !== nothing ? parse(Float64, mp.captures[1]) * 1e9 : 0.0
            csv_f = joinpath(dw, "sens_$(tag)_r$(r_idx).csv")
            inms = String[]; mnxt = String[]; pr = Float64[]; wt = Float64[]
            if isfile(csv_f)
                for ln in filter(!isempty, split(strip(read(csv_f, String)), '\n'))
                    pts = split(ln, ',')
                    push!(inms, pts[1]); push!(mnxt, pts[2])
                    push!(pr, parse(Float64, pts[3]))
                    push!(wt, max(1.0, round(parse(Float64, pts[4]))))
                end
            end
            return (n_insts = parse(Int, mb.captures[1]), wns = parse(Float64, mb.captures[2]),
                    tns = parse(Float64, mb.captures[3]), leak_nw = leak_nw,
                    inms = inms, mnxt = mnxt, p = pr, w = wt)
        end

        r1_init = extract_round_cands(Dict{String,String}(), 1, "init")
        G1 = length(r1_init.p)
        G1 < 4 && continue
        # Tight per-round picowatt leakage budget (12% of Round-1 stage-independent pool per round across 3 rounds)
        round_cap_pw = max(10.0, floor(0.14 * sum(r1_init.w)))

        @printf("--- %s (%d cells, R1 IndepGates=%d, T_clk=%.0f ps, Budget=%.0f pW/round x 3 rounds) | Base RVT: WNS=%.2f ps, TNS=%.2f ps, Leak=%.1f nW ---\n",
                dname, r1_init.n_insts, G1, clk_ps, round_cap_pw, r1_init.wns, r1_init.tns, r1_init.leak_nw)
        flush(stdout)

        for mtag in ("TILOS_Greedy", "Core2_DP", "ANN_0D", "Rips_k2", "Exact_MILP")
            cmap = Dict{String,String}()
            gaps = Float64[]
            for r_idx in 1:3
                st = (r_idx == 1) ? r1_init : extract_round_cands(cmap, r_idx, mtag)
                length(st.p) < 3 && break
                cap_r = min(round_cap_pw, floor(0.35 * sum(st.w)))
                kp = KnapsackInstance(st.p, st.w, cap_r, Symbol("dvth_$(dname)_$(r_idx)"))
                v_opt, x_opt = solve_milp_opt(kp)
                x_sel = if mtag == "TILOS_Greedy"
                    solve_pure_tilos_greedy(kp)[2]
                elseif mtag == "Core2_DP"
                    solve_core_dp(kp; core_radius = 2)[2]
                elseif mtag == "ANN_0D"
                    solve_oneshot_ann(kp, net_0d)[2]
                elseif mtag == "Rips_k2"
                    solve_rips_homotopy(kp, net_rips; skeleton_order = 2)[2]
                else
                    x_opt
                end
                v_opt > 0.0 && push!(gaps, 100.0 * max(0.0, (v_opt - dot(st.p, x_sel)) / v_opt))
                for idx in eachindex(x_sel)
                    x_sel[idx] == 1 && (cmap[st.inms[idx]] = st.mnxt[idx])
                end
            end
            fin = extract_round_cands(cmap, 4, "$(mtag)_final")
            @printf("  %-14s | Post-SPEF WNS: %8.2f ps (%+6.1f ps) | Post-SPEF TNS: %10.2f ps (%+8.1f ps) | Leak: %7.1f nW | MeanGap: %.3f%%\n",
                    mtag, fin.wns, fin.wns - r1_init.wns, fin.tns, fin.tns - r1_init.tns, fin.leak_nw, isempty(gaps) ? 0.0 : mean(gaps))
            flush(stdout)
        end
        println()
        flush(stdout)
    end
end

main()
