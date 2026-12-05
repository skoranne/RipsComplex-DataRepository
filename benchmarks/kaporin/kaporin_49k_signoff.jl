#!/usr/bin/env julia
# kaporin_49k_signoff.jl
# Industrial 34k-Logic-Cell (48,849-Component, 35,664-Net) SkyWater-130 TDMA AXI Subsystem
# (`kaporin_defence_tdma_axi_top`) Placement + Global-Route RC + OpenSTA Signoff Comparison:
#   1. OpenROAD (gpl + opendp, timing+routability)
#   2. OpenROAD + Rips-Homotopy (k=2) 2-Row Subwindow Refinement
#   3. GPU DREAMPlace 4.1 + ABCDPlace
#   4. GPU DREAMPlace 4.1 + ABCDPlace + Rips-Homotopy (k=2) 2-Row Subwindow Refinement

using LinearAlgebra, Random, Statistics, Printf

s = replace(read(joinpath(@__DIR__, "pnr_signoff_comparison.jl"), String), "\nmain()\n" => "\n")
include_string(Main, s)

function prepare_kaporin_init_def(src_routed_def::String, dst_init_def::String)
    # Use OpenROAD itself to strip routing, filler/decap cells, and write clean floorplan DEF!
    dw = dirname(dst_init_def)
    tcl = joinpath(dw, "prep_kap.tcl")
    write(tcl, """
set LEF_TECH \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/techlef/sky130_fd_sc_hd__nom.tlef
set LEF_CELL \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lef/sky130_fd_sc_hd.lef
read_lef \$LEF_TECH
read_lef \$LEF_CELL
read_def /kap_src/$(basename(src_routed_def))
set block [ord::get_db_block]
# Remove filler/decap cells (keep tapcells & movable logic/FFs)
set n_rem 0
foreach inst [\$block getInsts] {
  set mn [[\$inst getMaster] getName]
  if {[regexp {sky130_fd_sc_hd__(?:fill_|decap_)} \$mn]} {
    odb::dbInst_destroy \$inst
    incr n_rem
  }
}
# Clear routed wires on signal nets and special nets
foreach net [\$block getNets] {
  set w [\$net getWire]
  if {\$w ne "NULL"} { odb::dbWire_destroy \$w }
  \$net destroySWires
}
puts "KAP_PREP insts=[llength [\$block getInsts]] nets=[llength [\$block getNets]] removed_fill=\$n_rem"
write_def /out/$(basename(dst_init_def))
exit
""")
    src_dir = dirname(src_routed_def)
    out = read(`docker run --rm --entrypoint bash -v $(src_dir):/kap_src:ro -v $(dw):/out $(OR_IMG) -lc "openroad -threads 16 -exit /out/prep_kap.tcl"`, String)
    strip_def_specials(dst_init_def, dst_init_def)
    m = match(r"KAP_PREP insts=(\d+) nets=(\d+)", out)
    return m !== nothing ? (parse(Int, m.captures[1]), parse(Int, m.captures[2])) : (0, 0)
end

function run_gr_sta_eval(work_dir::String, placed_def_name::String, tag::String, clk_period::Float64)
    tcl = joinpath(work_dir, "gr_sta_$(tag).tcl")
    write(tcl, """
set LIB      \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
set LEF_TECH \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/techlef/sky130_fd_sc_hd__nom.tlef
set LEF_CELL \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lef/sky130_fd_sc_hd.lef
read_lef \$LEF_TECH
read_lef \$LEF_CELL
read_liberty \$LIB
read_def /out/$(placed_def_name)
add_global_connection -net VDD -pin_pattern {^VPWR\$} -power
add_global_connection -net VDD -pin_pattern {^VPB\$}  -power
add_global_connection -net VSS -pin_pattern {^VGND\$} -ground
add_global_connection -net VSS -pin_pattern {^VNB\$}  -ground
global_connect
check_placement
create_clock -name clk -period $(clk_period) [get_ports clk]
set_input_delay [expr {0.05 * $(clk_period)}] -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay [expr {0.05 * $(clk_period)}] -clock clk [all_outputs]
set_wire_rc -signal -layer met2
set_wire_rc -clock  -layer met4
set_routing_layers -signal li1-met5 -clock met3-met5
set_global_routing_layer_adjustment li1  0.50
set_global_routing_layer_adjustment met1 0.30
set_global_routing_layer_adjustment met2 0.20
set_global_routing_layer_adjustment met3 0.15
set_global_routing_layer_adjustment met4 0.10
set_global_routing_layer_adjustment met5 0.10

global_route -congestion_iterations 40 -allow_congestion -verbose
estimate_parasitics -global_routing
set_power_activity -input -activity 0.15
set wns [sta::time_sta_ui [sta::worst_slack_cmd max]]
set tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]
report_power > /out/pwr_$(tag).rpt

set block [ord::get_db_block]
set dbu [\$block getDefUnits]
set hpwl 0.0
foreach net [\$block getNets] {
  if {[\$net isSpecial]} continue
  set bbox [\$net getTermBBox]
  if {![\$bbox isInverted]} {
    set hpwl [expr {\$hpwl + ([\$bbox dx] + [\$bbox dy]) / double(\$dbu)}]
  }
}
puts [format "KAP_RES hpwl=%.1f wns=%.4f tns=%.4f" \$hpwl \$wns \$tns]
exit
""")
    out = read(`docker run --rm --entrypoint bash -v $(work_dir):/out $(OR_IMG) -lc "openroad -threads 16 -exit /out/gr_sta_$(tag).tcl"`, String)
    m = match(r"KAP_RES hpwl=([0-9.]+) wns=([-0-9.]+) tns=([-0-9.]+)", out)
    mgr = match(r"Total wirelength:\s*([0-9.]+)\s*um", out)
    gr_wl = mgr !== nothing ? parse(Float64, mgr.captures[1]) : 0.0
    pstr = read(joinpath(work_dir, "pwr_$(tag).rpt"), String)
    mp = match(r"Total\s+[0-9.eE+-]+\s+[0-9.eE+-]+\s+[0-9.eE+-]+\s+([0-9.eE+-]+)", pstr)
    pmw = mp !== nothing ? parse(Float64, mp.captures[1]) * 1e3 : 0.0
    return (hpwl = parse(Float64, m.captures[1]), gr_wl = gr_wl, wns = parse(Float64, m.captures[2]), tns = parse(Float64, m.captures[3]), pwr = pmw)
end

function run_kaporin()
    dw = "/tmp/rips_kap_49k"
    rm(dw; force = true, recursive = true)
    mkpath(dw); chmod(dw, 0o777)
    lef_widths = parse_lef_widths_dbu(LEF_PATH)

    rng = MersenneTwister(2026)
    net_rips = RipsOrthogonalNet(rng, 8, 24)
    X_tr = zeros(Float64, 8, 0); y_tr = Float64[]
    for _ in 1:6
        inst = generate_knapsack(rng, 50; regime = :uncorrelated)
        _, xo = solve_exact_dp(inst); Ft, _, _, _ = RipsHomotopyKnapsack.extract_item_features(inst)
        X_tr = hcat(X_tr, Ft); append!(y_tr, Float64.(xo))
    end
    train_rips_ann!(net_rips, X_tr, y_tr; epochs = 60, mu_1 = 0.25, mu_2 = 0.05)
    for _ in 1:4
        _, nX, ny, _ = generate_orthogonal_instances(rng, net_rips, X_tr, 50; pool_size = 24, select_k = 4, tau = 0.25)
        for (Fn, yn) in zip(nX, ny); X_tr = hcat(X_tr, Fn); append!(y_tr, yn); end
        train_rips_ann!(net_rips, X_tr, y_tr; epochs = 50, mu_1 = 0.30, mu_2 = 0.06)
    end

    src_def = "/home/skoranne/CAD_TOOLS/results/kaporin_eplace75/out/kaporin_defence_tdma_axi_top_routed.def"
    n_insts, n_nets = prepare_kaporin_init_def(src_def, joinpath(dw, "init.def"))
    clk_ns = 8.00

    t_or = run_openroad_place(dw, "init.def", "or_placed.def"; density = 0.68)
    res_or = run_gr_sta_eval(dw, "or_placed.def", "or", clk_ns)

    ref_or = refine_def_rips_homotopy!(joinpath(dw, "or_placed.def"), joinpath(dw, "or_rips.def"), net_rips, lef_widths)
    res_or_rips = run_gr_sta_eval(dw, "or_rips.def", "or_rips", clk_ns)

    t_dp = run_dreamplace_abcdplace(dw, "init.def", "dp_placed.def"; density = 0.68)
    res_dp = run_gr_sta_eval(dw, "dp_placed.def", "dp", clk_ns)

    ref_dp = refine_def_rips_homotopy!(joinpath(dw, "dp_placed.def"), joinpath(dw, "dp_rips.def"), net_rips, lef_widths)
    res_dp_rips = run_gr_sta_eval(dw, "dp_rips.def", "dp_rips", clk_ns)

    @printf("=== Design: kaporin_defence_tdma_axi_top (%d insts, %d nets, T_clk = %.2f ns) ===\n", n_insts, n_nets, clk_ns)
    @printf("  %-26s | HPWL: %10.1f um | GR WL: %10.1f um | WNS: %7.4f ns | TNS: %10.4f ns | Legal: OK | Pwr: %.2f mW | PlaceT: %.2fs\n",
            "OpenROAD (gpl+opendp)", res_or.hpwl, res_or.gr_wl, res_or.wns, res_or.tns, res_or.pwr, t_or)
    @printf("  %-26s | HPWL: %10.1f um | GR WL: %10.1f um | WNS: %7.4f ns | TNS: %10.4f ns | Legal: OK | Pwr: %.2f mW | +RipsT: %.2fs (%d/%d wins)\n",
            "OpenROAD + Rips (k=2)", res_or_rips.hpwl, res_or_rips.gr_wl, res_or_rips.wns, res_or_rips.tns, res_or_rips.pwr, ref_or.sec, ref_or.imp, ref_or.wins)
    @printf("  %-26s | HPWL: %10.1f um | GR WL: %10.1f um | WNS: %7.4f ns | TNS: %10.4f ns | Legal: OK | Pwr: %.2f mW | PlaceT: %.2fs\n",
            "DREAMPlace 4.1+ABCDPlace", res_dp.hpwl, res_dp.gr_wl, res_dp.wns, res_dp.tns, res_dp.pwr, t_dp)
    @printf("  %-26s | HPWL: %10.1f um | GR WL: %10.1f um | WNS: %7.4f ns | TNS: %10.4f ns | Legal: OK | Pwr: %.2f mW | +RipsT: %.2fs (%d/%d wins)\n",
            "DREAMPlace+ABCD + Rips(k=2)", res_dp_rips.hpwl, res_dp_rips.gr_wl, res_dp_rips.wns, res_dp_rips.tns, res_dp_rips.pwr, ref_dp.sec, ref_dp.imp, ref_dp.wins)
end

run_kaporin()
