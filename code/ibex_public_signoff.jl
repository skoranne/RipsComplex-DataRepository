#!/usr/bin/env julia
# ibex_public_signoff.jl
# Standard Public OpenROAD Benchmark (`ibex_sky130hd` RISC-V Core, T_clk = 15.155 ns):
# Unconfounded Congested-Only 2-Row Subwindow Knapsack Ablation comparing:
#   - OpenROAD (gpl + opendp) vs + 2-Row Greedy vs + 2-Row Rips-Homotopy (k=2)
#   - GPU DREAMPlace 4.1 + ABCDPlace vs + 2-Row Greedy vs + 2-Row Rips-Homotopy (k=2)
# with full FastRoute Global Routing RC Extraction + OpenSTA Signoff Timing!

using LinearAlgebra, Random, Statistics, Printf

s = replace(read(joinpath(@__DIR__, "unconfounded_pnr_ablation.jl"), String), "\nmain_ablation()\n" => "\n")
include_string(Main, s)

function run_ibex_public()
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

    dw = "/tmp/rips_ibex_pub2"
    rm(dw; force = true, recursive = true)
    mkpath(dw); chmod(dw, 0o777)
    ortest = "/home/skoranne/OpenROAD/test"

    # Floorplan + tapcell + IO placement on public OpenROAD `ibex_sky130hd.v` (72% core utilization so rows are realistic & congested!)
    prep_tcl = joinpath(dw, "prep_ibex.tcl")
    write(prep_tcl, """
set LIB      \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
set LEF_TECH \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/techlef/sky130_fd_sc_hd__nom.tlef
set LEF_CELL \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lef/sky130_fd_sc_hd.lef
read_lef \$LEF_TECH
read_lef \$LEF_CELL
read_liberty \$LIB
read_verilog /ortest/ibex_sky130hd.v
link_design ibex_core
create_clock -name core_clock -period 15.155 [get_ports clk_i]
set_input_delay 2.0 -clock core_clock [delete_from_list [all_inputs] [get_ports clk_i]]
set_output_delay 2.0 -clock core_clock [all_outputs]
initialize_floorplan -utilization 72 -aspect_ratio 1.0 -core_space 12 -site unithd
make_tracks
place_pins -hor_layers met3 -ver_layers met2
tapcell -distance 45 -tapcell_master sky130_fd_sc_hd__tapvpwrvgnd_1 -endcap_master sky130_fd_sc_hd__decap_4
global_placement -density 0.76
set_wire_rc -signal -layer met2
set_wire_rc -clock  -layer met4
estimate_parasitics -placement
repair_design
detailed_placement
check_placement
set block [ord::get_db_block]
puts "IBEX_PREP insts=[llength [\$block getInsts]] nets=[llength [\$block getNets]]"
write_def /out/init_ibex.def
exit
""")
    out_p = read(`docker run --rm --entrypoint bash -v $(ortest):/ortest:ro -v $(dw):/out $(OR_IMG) -lc "openroad -threads 16 -exit /out/prep_ibex.tcl"`, String)
    strip_def_specials(joinpath(dw, "init_ibex.def"), joinpath(dw, "init_ibex.def"))
    mp = match(r"IBEX_PREP insts=(\d+) nets=(\d+)", out_p)
    n_insts = mp !== nothing ? parse(Int, mp.captures[1]) : 0
    n_nets  = mp !== nothing ? parse(Int, mp.captures[2]) : 0

    clk_ns = 13.00
    or_tcl = joinpath(dw, "or_ibex.tcl")
    write(or_tcl, """
set LIB      \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
set LEF_TECH \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/techlef/sky130_fd_sc_hd__nom.tlef
set LEF_CELL \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lef/sky130_fd_sc_hd.lef
read_lef \$LEF_TECH
read_lef \$LEF_CELL
read_liberty \$LIB
read_def /out/init_ibex.def
add_global_connection -net VDD -pin_pattern {^VPWR\$} -power
add_global_connection -net VDD -pin_pattern {^VPB\$}  -power
add_global_connection -net VSS -pin_pattern {^VGND\$} -ground
add_global_connection -net VSS -pin_pattern {^VNB\$}  -ground
global_connect
create_clock -name core_clock -period $(clk_ns) [get_ports clk_i]
set_wire_rc -signal -layer met2
set_wire_rc -clock  -layer met4
set_routing_layers -signal li1-met5 -clock met3-met5
set t0 [clock milliseconds]
global_placement -density 0.76 -timing_driven -routability_driven
detailed_placement
optimize_mirroring
detailed_placement
check_placement
set t1 [clock milliseconds]
puts "OR_PLACE_MS [expr {\$t1 - \$t0}]"
write_def /out/or_placed.def
exit
""")
    o_or = read(`docker run --rm --entrypoint bash -v $(dw):/out $(OR_IMG) -lc "openroad -threads 16 -exit /out/or_ibex.tcl"`, String)
    m_or = match(r"OR_PLACE_MS (\d+)", o_or)
    t_or = m_or !== nothing ? parse(Float64, m_or.captures[1]) / 1000.0 : 0.0
    t_dp = run_dreamplace_abcdplace(dw, "init_ibex.def", "dp_placed.def"; density = 0.76)

    greedy_fn = solve_pure_greedy_kp
    rips_fn   = kp -> solve_rips_homotopy(kp, net_rips; skeleton_order = 2, branch_budget = 4)[2]

    ref_or_gr = refine_congested_only!(joinpath(dw, "or_placed.def"), joinpath(dw, "or_greedy.def"), greedy_fn, lef_widths; win_sites = 56)
    ref_or_rk = refine_congested_only!(joinpath(dw, "or_placed.def"), joinpath(dw, "or_rips.def"),   rips_fn,   lef_widths; win_sites = 56)
    ref_dp_gr = refine_congested_only!(joinpath(dw, "dp_placed.def"), joinpath(dw, "dp_greedy.def"), greedy_fn, lef_widths; win_sites = 56)
    ref_dp_rk = refine_congested_only!(joinpath(dw, "dp_placed.def"), joinpath(dw, "dp_rips.def"),   rips_fn,   lef_widths; win_sites = 56)

    eval_ibex = function(def_name::String, tag::String)
        tcl = joinpath(dw, "gr_$(tag).tcl")
        write(tcl, """
set LIB      \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
set LEF_TECH \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/techlef/sky130_fd_sc_hd__nom.tlef
set LEF_CELL \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lef/sky130_fd_sc_hd.lef
read_lef \$LEF_TECH
read_lef \$LEF_CELL
read_liberty \$LIB
read_def /out/$(def_name)
add_global_connection -net VDD -pin_pattern {^VPWR\$} -power
add_global_connection -net VDD -pin_pattern {^VPB\$}  -power
add_global_connection -net VSS -pin_pattern {^VGND\$} -ground
add_global_connection -net VSS -pin_pattern {^VNB\$}  -ground
global_connect
check_placement
create_clock -name core_clock -period $(clk_ns) [get_ports clk_i]
set_input_delay 2.0 -clock core_clock [delete_from_list [all_inputs] [get_ports clk_i]]
set_output_delay 2.0 -clock core_clock [all_outputs]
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
set wns [sta::time_sta_ui [sta::worst_slack_cmd max]]
set tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]
set block [ord::get_db_block]
set dbu [\$block getDefUnits]
set hpwl 0.0
foreach net [\$block getNets] {
  if {[\$net isSpecial]} continue
  set bbox [\$net getTermBBox]
  if {![\$bbox isInverted]} { set hpwl [expr {\$hpwl + ([\$bbox dx] + [\$bbox dy]) / double(\$dbu)}] }
}
puts [format "IBRES hpwl=%.1f wns=%.4f tns=%.4f" \$hpwl \$wns \$tns]
exit
""")
        o = read(`docker run --rm --entrypoint bash -v $(dw):/out $(OR_IMG) -lc "openroad -threads 16 -exit /out/gr_$(tag).tcl"`, String)
        mk = match(r"IBRES hpwl=([0-9.]+) wns=([-0-9.]+) tns=([-0-9.]+)", o)
        mw = match(r"Total wirelength:\s*([0-9.]+)\s*um", o)
        return (hpwl = parse(Float64, mk.captures[1]), grwl = mw !== nothing ? parse(Float64, mw.captures[1]) : 0.0,
                wns = parse(Float64, mk.captures[2]), tns = parse(Float64, mk.captures[3]))
    end

    r_or    = eval_ibex("or_placed.def", "or")
    r_or_gr = eval_ibex("or_greedy.def", "or_gr")
    r_or_rk = eval_ibex("or_rips.def",   "or_rk")
    r_dp    = eval_ibex("dp_placed.def", "dp")
    r_dp_gr = eval_ibex("dp_greedy.def", "dp_gr")
    r_dp_rk = eval_ibex("dp_rips.def",   "dp_rk")

    @printf("=== Public OpenROAD RISC-V ibex_sky130hd (%d cells, %d nets, T_clk=%.3f ns, Congested-Only 2-Row Ablation) ===\n",
            n_insts, n_nets, clk_ns)
    @printf("  %-30s | HPWL: %9.1f um | GR WL: %9.1f um | WNS: %8.4f ns | TNS: %9.4f ns | PlaceT: %.2fs\n",
            "OpenROAD (gpl+opendp)", r_or.hpwl, r_or.grwl, r_or.wns, r_or.tns, t_or)
    @printf("  %-30s | HPWL: %9.1f um | GR WL: %9.1f um | WNS: %8.4f ns | TNS: %9.4f ns | +2R-Greedy: %.2fs (%d/%d wins)\n",
            "OpenROAD + 2-Row Greedy", r_or_gr.hpwl, r_or_gr.grwl, r_or_gr.wns, r_or_gr.tns, ref_or_gr.sec, ref_or_gr.wins, ref_or_gr.calls)
    @printf("  %-30s | HPWL: %9.1f um | GR WL: %9.1f um | WNS: %8.4f ns | TNS: %9.4f ns | +2R-Rips:   %.2fs (%d/%d wins)\n",
            "OpenROAD + 2-Row Rips (k=2)", r_or_rk.hpwl, r_or_rk.grwl, r_or_rk.wns, r_or_rk.tns, ref_or_rk.sec, ref_or_rk.wins, ref_or_rk.calls)
    @printf("  %-30s | HPWL: %9.1f um | GR WL: %9.1f um | WNS: %8.4f ns | TNS: %9.4f ns | PlaceT: %.2fs\n",
            "DREAMPlace 4.1+ABCDPlace", r_dp.hpwl, r_dp.grwl, r_dp.wns, r_dp.tns, t_dp)
    @printf("  %-30s | HPWL: %9.1f um | GR WL: %9.1f um | WNS: %8.4f ns | TNS: %9.4f ns | +2R-Greedy: %.2fs (%d/%d wins)\n",
            "DREAMPlace+ABCD + 2-Row Greedy", r_dp_gr.hpwl, r_dp_gr.grwl, r_dp_gr.wns, r_dp_gr.tns, ref_dp_gr.sec, ref_dp_gr.wins, ref_dp_gr.calls)
    @printf("  %-30s | HPWL: %9.1f um | GR WL: %9.1f um | WNS: %8.4f ns | TNS: %9.4f ns | +2R-Rips:   %.2fs (%d/%d wins)\n",
            "DREAMPlace+ABCD + 2-Row Rips", r_dp_rk.hpwl, r_dp_rk.grwl, r_dp_rk.wns, r_dp_rk.tns, ref_dp_rk.sec, ref_dp_rk.wins, ref_dp_rk.calls)
    flush(stdout)
end

run_ibex_public()
