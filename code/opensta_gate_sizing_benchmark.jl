#!/usr/bin/env julia
# opensta_gate_sizing_benchmark.jl
# Real SkyWater-130 Liberty NLDM (sky130_fd_sc_hd__tt_025C_1v80.lib) Stage-Independent
# Multi-Round Trust-Region Discrete Gate Sizing Benchmark via OpenROAD + OpenSTA (Hu et al., ICCAD'12).

using LinearAlgebra
using Random
using Statistics
using Printf
using JuMP
import HiGHS

include(joinpath(@__DIR__, "RipsHomotopyKnapsack.jl"))
using .RipsHomotopyKnapsack

const DOCKER_IMG = "hpretl/iic-osic-tools:latest"
const INPUTS_DIR = "/home/skoranne/CAD_TOOLS/dreamplace_inputs"
const WORK_DIR   = "/tmp/rips_opensta_gs_v3"

function solve_pure_tilos_greedy(inst::KnapsackInstance)
    n = length(inst.p)
    order = sortperm(1:n; by = i -> inst.p[i] / inst.w[i], rev = true)
    x = zeros(Int, n)
    uw = 0.0
    for i in order
        if uw + inst.w[i] <= inst.C + 1e-9
            x[i] = 1
            uw += inst.w[i]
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

function strip_def_specials(src_def::String, dst_def::String)
    s = read(src_def, String)
    s = replace(s, r"VIAS \d+ ;.*?END VIAS\r?\n"s => "")
    s = replace(s, r"SPECIALNETS \d+ ;.*?END SPECIALNETS\r?\n"s => "")
    write(dst_def, s)
end

function run_openroad_tcl(work_sub::String, tcl_file::String)
    cmd = `docker run --rm --entrypoint bash -v $(INPUTS_DIR):/inputs:ro -v $(work_sub):/out $(DOCKER_IMG) -lc "openroad -threads 16 -exit /out/$(basename(tcl_file))"`
    return read(cmd, String)
end

function extract_sens_from_odb(d_work::String, odb_name::String, csv_name::String, target_p::AbstractString)
    tcl = joinpath(d_work, "sens_$(csv_name).tcl")
    write(tcl, """
set LIB \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
read_liberty \$LIB
read_db /out/$(odb_name)
create_clock -name clk -period $(target_p) [get_ports clk]
set_input_delay [expr {0.05 * $(target_p)}] -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay [expr {0.05 * $(target_p)}] -clock clk [all_outputs]
set_wire_rc -signal -layer met2
set_wire_rc -clock  -layer met4
estimate_parasitics -placement
set_power_activity -input -activity 0.15

set db [ord::get_db]
set block [ord::get_db_block]
set base_wns [sta::time_sta_ui [sta::worst_slack_cmd max]]
set base_tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]

set cands {}
foreach inst [\$block getInsts] {
  set mname [[\$inst getMaster] getName]
  if {[regexp {^(sky130_fd_sc_hd__(?:inv|buf|nand2|nand3|nor2|nor3|and2|and3|or2|or3|xor2|xnor2|mux2|a21o|a21oi|o21a|o21ai|a22o|o22a))_([12])\$} \$mname -> pref drv]} {
    set next_drv [expr {\$drv == 1 ? 2 : 4}]
    set m_up [\$db findMaster "\${pref}_\${next_drv}"]
    if {\$m_up ne "NULL"} {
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
        lappend cands [list \$worst_p \$iname \$mname [\$m_up getName] [[\$inst getMaster] getWidth] [\$m_up getWidth]]
      }
    }
  }
}

proc inst_total_pwr_nw {iname} {
  report_power -instances \$iname > /out/_tmp_ipwr.txt
  set fp_p [open "/out/_tmp_ipwr.txt" "r"]
  set txt [read \$fp_p]
  close \$fp_p
  foreach ln [split \$txt "\\n"] {
    if {[regexp {^\\s*([0-9.eE+-]+)\\s+([0-9.eE+-]+)\\s+([0-9.eE+-]+)\\s+([0-9.eE+-]+)\\s+} \$ln -> ip sp lp tp]} {
      return [expr {\$tp * 1.0e9}]
    }
  }
  return 0.0
}

# Stage-independent candidate selection (Hu et al., ICCAD'12): no two candidates in the same round share a signal net,
# eliminating simultaneous driver-load NLDM cross-talk within each knapsack trust-region step!
array set locked_nets {}
set cands_sorted [lsort -real -index 0 \$cands]
set max_g 90
set fp [open "/out/$(csv_name)" "w"]
set cnt 0
foreach item \$cands_sorted {
  if {\$cnt >= \$max_g} break
  lassign \$item pslk iname m_orig m_targ w_orig w_targ
  set inst [\$block findInst \$iname]
  set conflict 0
  set inc_nets {}
  foreach iterm [\$inst getITerms] {
    set net [\$iterm getNet]
    if {\$net ne "NULL" && ![\$net isSpecial]} {
      set nname [\$net getName]
      lappend inc_nets \$nname
      if {[info exists locked_nets(\$nname)]} { set conflict 1; break }
    }
  }
  if {\$conflict} continue

  set p0_nw [inst_total_pwr_nw \$iname]
  \$inst swapMaster [\$db findMaster \$m_targ]
  set new_tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]
  set new_wns [sta::time_sta_ui [sta::worst_slack_cmd max]]
  set p1_nw [inst_total_pwr_nw \$iname]
  \$inst swapMaster [\$db findMaster \$m_orig]

  set dwns_ps [expr {(\$new_wns - \$base_wns) * 1000.0}]
  set dtns_ps [expr {(\$new_tns - \$base_tns) * 1000.0}]
  set dpwr_nw [expr {max(2.0, \$p1_nw - \$p0_nw) + 0.08 * (\$w_targ - \$w_orig)}]
  if {\$dwns_ps >= -0.01 && \$dtns_ps > 0.10} {
    foreach nn \$inc_nets { set locked_nets(\$nn) 1 }
    puts \$fp [format "%s,%s,%s,%.6f,%.4f" \$iname \$m_orig \$m_targ \$dtns_ps \$dpwr_nw]
    incr cnt
  }
}
close \$fp
exit
""")
    run_openroad_tcl(d_work, tcl)
    csv_path = joinpath(d_work, csv_name)
    !isfile(csv_path) && return String[], String[], Float64[], Float64[]
    lines = filter(!isempty, split(strip(read(csv_path, String)), '\n'))
    inames = String[]; mtargs = String[]; p = Float64[]; w = Float64[]
    for ln in lines
        pts = split(ln, ',')
        push!(inames, pts[1]); push!(mtargs, pts[3])
        push!(p, parse(Float64, pts[4]))
        push!(w, max(1.0, round(parse(Float64, pts[5]))))
    end
    return inames, mtargs, p, w
end

function commit_and_eval_odb(d_work::String, in_odb::String, out_odb::String, pwr_rpt::String,
                             target_p::AbstractString, inames::Vector{String}, mtargs::Vector{String}, xvec::Vector{Int})
    tcl = joinpath(d_work, "commit_$(out_odb).tcl")
    io = IOBuffer()
    println(io, """
set LIB \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
read_liberty \$LIB
read_db /out/$(in_odb)
create_clock -name clk -period $(target_p) [get_ports clk]
set_input_delay [expr {0.05 * $(target_p)}] -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay [expr {0.05 * $(target_p)}] -clock clk [all_outputs]
set_wire_rc -signal -layer met2
set_wire_rc -clock  -layer met4
set_power_activity -input -activity 0.15
set db [ord::get_db]
set block [ord::get_db_block]
""")
    for idx in eachindex(xvec)
        if xvec[idx] == 1
            println(io, "[\$block findInst {$(inames[idx])}] swapMaster [\$db findMaster {$(mtargs[idx])}]")
        end
    end
    # Only invoke local ECO legalization if any swapMaster caused a site overlap!
    println(io, """
if {[catch {check_placement}]} {
  if {[catch {detailed_placement -max_displacement {20 2}}]} {
    detailed_placement
  }
  check_placement
}
estimate_parasitics -placement
set wns [sta::time_sta_ui [sta::worst_slack_cmd max]]
set tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]
report_power > /out/$(pwr_rpt)
write_db /out/$(out_odb)
puts [format "EVAL_RES wns=%.4f tns=%.4f" \$wns \$tns]
exit
""")
    write(tcl, String(take!(io)))
    out = run_openroad_tcl(d_work, tcl)
    mm = match(r"EVAL_RES wns=([-0-9.]+) tns=([-0-9.]+)", out)
    pstr = read(joinpath(d_work, pwr_rpt), String)
    mp = match(r"Total\s+[0-9.eE+-]+\s+[0-9.eE+-]+\s+[0-9.eE+-]+\s+([0-9.eE+-]+)", pstr)
    pmw = mp !== nothing ? parse(Float64, mp.captures[1]) * 1e3 : 0.0
    return (wns = parse(Float64, mm.captures[1]), tns = parse(Float64, mm.captures[2]), pwr = pmw)
end

function main()
    println("==========================================================================================")
    println("REAL SKYWATER-130 STAGE-INDEPENDENT 3-ROUND TRUST-REGION GATE SIZING (OpenROAD + OpenSTA)")
    println("==========================================================================================\n")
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

    designs = ["GCD16", "BitonicSort4", "FIR4Tap", "sad_sr_fused_pixel", "FFTButterflyCh3", "ai_mac_relu_stage"]

    for dname in designs
        d_work = joinpath(WORK_DIR, dname)
        mkpath(d_work); chmod(d_work, 0o777)
        strip_def_specials(joinpath(INPUTS_DIR, "designs", dname, "preplace.def"), joinpath(d_work, "clean.def"))

        init_tcl = joinpath(d_work, "init_base.tcl")
        write(init_tcl, """
set LIB      \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
set LEF_TECH \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/techlef/sky130_fd_sc_hd__nom.tlef
set LEF_CELL \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lef/sky130_fd_sc_hd.lef
read_lef \$LEF_TECH
read_lef \$LEF_CELL
read_liberty \$LIB
read_def /out/clean.def
add_global_connection -net VDD -pin_pattern {^VPWR\$} -power
add_global_connection -net VDD -pin_pattern {^VPB\$}  -power
add_global_connection -net VSS -pin_pattern {^VGND\$} -ground
add_global_connection -net VSS -pin_pattern {^VNB\$}  -ground
global_connect
set_wire_rc -signal -layer met2
set_wire_rc -clock  -layer met4
set_placement_padding -global -left 2 -right 2
global_placement -density 0.50
detailed_placement
set db [ord::get_db]
set block [ord::get_db_block]
foreach inst [\$block getInsts] {
  set mname [[\$inst getMaster] getName]
  if {[regexp {^(sky130_fd_sc_hd__(?:inv|buf|nand2|nand3|nor2|nor3|and2|and3|or2|or3|xor2|xnor2|mux2|a21o|a21oi|o21a|o21ai|a22o|o22a|fa|ha))_[0-9]+\$} \$mname -> pref]} {
    set m1 [\$db findMaster "\${pref}_1"]
    if {\$m1 ne "NULL" && \$mname ne "\${pref}_1"} { \$inst swapMaster \$m1 }
  }
}
detailed_placement
set_placement_padding -global -left 0 -right 0
create_clock -name clk -period 20.0 [get_ports clk]
set_input_delay 0.2 -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay 0.2 -clock clk [all_outputs]
estimate_parasitics -placement
set wns20 [sta::time_sta_ui [sta::worst_slack_cmd max]]
set crit_delay [expr {20.0 - \$wns20}]
set target_p [expr {max(0.80, 0.78 * \$crit_delay)}]
create_clock -name clk -period \$target_p [get_ports clk]
set_input_delay [expr {0.05 * \$target_p}] -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay [expr {0.05 * \$target_p}] -clock clk [all_outputs]
estimate_parasitics -placement
set_power_activity -input -activity 0.15
set base_wns [sta::time_sta_ui [sta::worst_slack_cmd max]]
set base_tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]
report_power > /out/base_pwr.rpt
write_db /out/base.odb
puts [format "BASE_METRIC period=%.4f wns=%.4f tns=%.4f" \$target_p \$base_wns \$base_tns]
exit
""")
        out0 = run_openroad_tcl(d_work, init_tcl)
        mb = match(r"BASE_METRIC period=([0-9.]+) wns=([-0-9.]+) tns=([-0-9.]+)", out0)
        tp = mb.captures[1]
        base_res = commit_and_eval_odb(d_work, "base.odb", "base_chk.odb", "pwr_base.rpt", tp, String[], String[], Int[])

        in1, mt1, p1, w1 = extract_sens_from_odb(d_work, "base.odb", "sens_r1_init.csv", tp)
        G1 = length(p1)
        if G1 < 3
            println("Skipping $dname (G1=$G1)")
            continue
        end
        round_budget_nw = max(10.0, floor(0.22 * sum(w1)))

        @printf("--- Design: %s | IndepGates G1=%d | T_clk=%s ns | Budget=%.0f nW/round | Base WNS=%.4f ns, TNS=%.4f ns, Pwr=%.3f mW ---\n",
                dname, G1, tp, round_budget_nw, base_res.wns, base_res.tns, base_res.pwr)

        for mtag in ("TILOS_Greedy", "Core2_DP", "ANN_0D", "Rips_k2", "Exact_MILP")
            cp(joinpath(d_work, "base.odb"), joinpath(d_work, "cur_$(mtag).odb"); force = true)
            gaps = Float64[]
            last_res = base_res
            for tr_round in 1:3
                in_r, mt_r, p_r, w_r = (tr_round == 1) ? (in1, mt1, p1, w1) :
                    extract_sens_from_odb(d_work, "cur_$(mtag).odb", "sens_$(mtag)_r$(tr_round).csv", tp)
                length(p_r) < 3 && break
                cap_r = min(round_budget_nw, floor(0.30 * sum(w_r)))
                kp_r = KnapsackInstance(p_r, w_r, cap_r, Symbol("tr_$(dname)_$(tr_round)"))
                v_opt, x_opt = solve_milp_opt(kp_r)
                x_sel = if mtag == "TILOS_Greedy"
                    solve_pure_tilos_greedy(kp_r)[2]
                elseif mtag == "Core2_DP"
                    solve_core_dp(kp_r; core_radius = 2)[2]
                elseif mtag == "ANN_0D"
                    solve_oneshot_ann(kp_r, net_0d)[2]
                elseif mtag == "Rips_k2"
                    solve_rips_homotopy(kp_r, net_rips; skeleton_order = 2)[2]
                else
                    x_opt
                end
                v_opt > 0.0 && push!(gaps, 100.0 * max(0.0, (v_opt - dot(p_r, x_sel)) / v_opt))
                cand_res = commit_and_eval_odb(d_work, "cur_$(mtag).odb", "next_$(mtag).odb", "pwr_$(mtag).rpt", tp, in_r, mt_r, x_sel)
                if cand_res.tns > last_res.tns
                    cp(joinpath(d_work, "next_$(mtag).odb"), joinpath(d_work, "cur_$(mtag).odb"); force = true)
                    last_res = cand_res
                end
            end
            mgap = isempty(gaps) ? 0.0 : mean(gaps)
            @printf("  %-14s | OpenSTA WNS: %8.4f ns (%+6.1f ps) | OpenSTA TNS: %9.4f ns (%+7.2f ns) | Power: %.3f mW | MeanTRGap: %.3f%%\n",
                    mtag, last_res.wns, (last_res.wns - base_res.wns)*1e3,
                    last_res.tns, (last_res.tns - base_res.tns), last_res.pwr, mgap)
            flush(stdout)
        end
        println()
        flush(stdout)
    end
end

main()
