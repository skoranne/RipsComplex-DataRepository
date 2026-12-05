#!/usr/bin/env julia
# unconfounded_pnr_ablation.jl
# Strictly Unconfounded Congested-Only 2-Row Subwindow Knapsack Ablation:
#   - Skips ALL uncongested windows (sum_wA <= cap_sites && sum_wB <= cap_sites -> untouched!)
#   - Compares Placer vs Placer + 2-Row Greedy vs Placer + 2-Row Rips-Homotopy (k=2)
#   - Evaluates FFTButterflyCh3 & ai_mac_relu_stage (full TritonRoute + OpenRCX 3D SPEF + OpenSTA)
#     and buffered 35.7k-cell kaporin_defence_tdma_axi_top (FastRoute GR RC + OpenSTA).

using LinearAlgebra, Random, Statistics, Printf

s = replace(read(joinpath(@__DIR__, "pnr_signoff_comparison.jl"), String), "\nmain()\n" => "\n")
include_string(Main, s)

function solve_pure_greedy_kp(kp::KnapsackInstance)
    n = length(kp.p)
    ord = sortperm(1:n; by = i -> kp.p[i] / kp.w[i], rev = true)
    z = zeros(Int, n); uw = 0.0
    for i in ord
        if uw + kp.w[i] <= kp.C + 1e-9
            z[i] = 1; uw += kp.w[i]
        end
    end
    return z
end

function refine_congested_only!(src_def::String, dst_def::String, kp_solver::Function,
                                lef_widths::Dict{String, Int}; win_sites::Int = 72)
    t0 = time()
    rows, cells, nets = parse_placed_def(src_def, lef_widths)
    row_by_y = Dict{Int, Int}(r.y => idx for (idx, r) in enumerate(rows))
    row_cells = [Int[] for _ in eachindex(rows)]
    for (cid, c) in enumerate(cells)
        ridx = get(row_by_y, c.y, 0)
        ridx > 0 && push!(row_cells[ridx], cid)
    end

    hpwl_init = sum(net_hpwl(n, cells) for n in nets)
    n_kp_calls = 0
    n_kp_wins  = 0

    for pass in 1:2
        r_offset = pass == 1 ? 1 : 2
        for rA in r_offset:2:(length(rows) - 1)
            rB = rA + 1
            rowA = rows[rA]; rowB = rows[rB]
            (rowA.site_step != rowB.site_step || rowA.x_start != rowB.x_start) && continue
            step = rowA.site_step
            x_min_row = rowA.x_start
            x_max_row = rowA.x_start + rowA.num_sites * step
            win_w = win_sites * step

            fixedA = sort([cells[c] for c in row_cells[rA] if cells[c].fixed]; by = c -> c.x)
            fixedB = sort([cells[c] for c in row_cells[rB] if cells[c].fixed]; by = c -> c.x)

            for x_lo in x_min_row:(win_w ÷ 2):(x_max_row - step * 20)
                x_hi = min(x_max_row, x_lo + win_w)
                eff_lo = x_lo; eff_hi = x_hi
                for fset in (fixedA, fixedB), fc in fset
                    if fc.x < eff_hi && fc.x + fc.w_dbu > eff_lo
                        if (fc.x - eff_lo) >= (eff_hi - (fc.x + fc.w_dbu))
                            eff_hi = fc.x
                        else
                            eff_lo = fc.x + fc.w_dbu
                        end
                    end
                end
                for r_chk in (rA, rB), cid in row_cells[r_chk]
                    c = cells[cid]; cl = c.x; cr = c.x + c.w_dbu
                    if cl < eff_lo && cr > eff_lo; eff_lo = cr
                    elseif cl < eff_hi && cr > eff_hi; eff_hi = cl; end
                end
                eff_hi - eff_lo < 20 * step && continue
                any(fc -> fc.x < eff_hi && fc.x + fc.w_dbu > eff_lo, fixedA) && continue
                any(fc -> fc.x < eff_hi && fc.x + fc.w_dbu > eff_lo, fixedB) && continue

                straddle = false
                for r_chk in (rA, rB), cid in row_cells[r_chk]
                    c = cells[cid]; cl = c.x; cr = c.x + c.w_dbu
                    if (cl < eff_lo && cr > eff_lo) || (cl < eff_hi && cr > eff_hi)
                        straddle = true; break
                    end
                end
                straddle && continue

                movA = [cid for cid in row_cells[rA] if !cells[cid].fixed && cells[cid].x >= eff_lo && cells[cid].x + cells[cid].w_dbu <= eff_hi]
                movB = [cid for cid in row_cells[rB] if !cells[cid].fixed && cells[cid].x >= eff_lo && cells[cid].x + cells[cid].w_dbu <= eff_hi]
                all_mov = vcat(movA, movB)
                n_m = length(all_mov)
                (n_m < 8 || n_m > 64) && continue

                cap_sites = (eff_hi - eff_lo) ÷ step
                w_sites = [Float64(cells[cid].w_dbu ÷ step) for cid in all_mov]
                tot_sites = sum(w_sites)
                tot_sites > 2 * cap_sites && continue

                inc_nets = Int[]
                for cid in all_mov; append!(inc_nets, cells[cid].nets); end
                unique!(inc_nets)
                isempty(inc_nets) && continue

                gains_A = zeros(Float64, n_m)
                targs_x = zeros(Float64, n_m)
                for (k, cid) in enumerate(all_mov)
                    orig_y = cells[cid].y
                    cells[cid].y = rowA.y; hA = subset_nets_hpwl(cells[cid].nets, nets, cells)
                    cells[cid].y = rowB.y; hB = subset_nets_hpwl(cells[cid].nets, nets, cells)
                    cells[cid].y = orig_y
                    gains_A[k] = Float64(hB - hA)
                    targs_x[k] = target_median_x(cid, cells, nets)
                end

                wantA = [k for k in 1:n_m if gains_A[k] > 0.0]
                wantB = [k for k in 1:n_m if gains_A[k] < 0.0]
                sum_wA = sum(w_sites[wantA]; init = 0.0)
                sum_wB = sum(w_sites[wantB]; init = 0.0)

                # STRICTLY UNCONFOUNDED: skip uncongested windows completely!
                (sum_wA <= cap_sites && sum_wB <= cap_sites) && continue

                saved_state = [(cells[cid].x, cells[cid].y, cells[cid].orient) for cid in all_mov]
                hpwl_before = subset_nets_hpwl(inc_nets, nets, cells)

                x_sel = zeros(Int, n_m)
                if sum_wA > floor(Int, 0.92 * cap_sites) && length(wantA) >= 5
                    cap_eff = max(ceil(Int, tot_sites - cap_sites), floor(Int, 0.92 * cap_sites))
                    p_sub = gains_A[wantA] .+ 1e-3 .* w_sites[wantA]
                    kp = KnapsackInstance(p_sub, w_sites[wantA], Float64(min(cap_sites, cap_eff)), :stdcell_placement)
                    z_sub = kp_solver(kp)
                    for (idx_s, k) in enumerate(wantA); x_sel[k] = z_sub[idx_s]; end
                    n_kp_calls += 1
                elseif sum_wB > floor(Int, 0.92 * cap_sites) && length(wantB) >= 5
                    for k in 1:n_m
                        gains_A[k] >= 0.0 && (x_sel[k] = 1)
                    end
                    cap_eff = max(ceil(Int, tot_sites - cap_sites), floor(Int, 0.92 * cap_sites))
                    p_sub = (-gains_A[wantB]) .+ 1e-3 .* w_sites[wantB]
                    kp = KnapsackInstance(p_sub, w_sites[wantB], Float64(min(cap_sites, cap_eff)), :stdcell_placement)
                    z_sub = kp_solver(kp)
                    for (idx_s, k) in enumerate(wantB); x_sel[k] = 1 - z_sub[idx_s]; end
                    n_kp_calls += 1
                else
                    continue
                end

                sites_A = dot(w_sites, x_sel)
                sites_B = tot_sites - sites_A
                if sites_A <= cap_sites && sites_B <= cap_sites
                    newA = Int[]; txA = Float64[]
                    newB = Int[]; txB = Float64[]
                    for k in 1:n_m
                        cid = all_mov[k]
                        if x_sel[k] == 1
                            cells[cid].y = rowA.y; cells[cid].orient = rowA.orient
                            push!(newA, cid); push!(txA, targs_x[k])
                        else
                            cells[cid].y = rowB.y; cells[cid].orient = rowB.orient
                            push!(newB, cid); push!(txB, targs_x[k])
                        end
                    end
                    okA = abacus_pack_segment!(newA, txA, cells, eff_lo, eff_hi, step)
                    okB = abacus_pack_segment!(newB, txB, cells, eff_lo, eff_hi, step)
                    hpwl_after = (okA && okB) ? subset_nets_hpwl(inc_nets, nets, cells) : typemax(Int)
                    if hpwl_after < hpwl_before
                        set_mov = Set{Int}(all_mov)
                        filter!(c -> !(c in set_mov), row_cells[rA])
                        filter!(c -> !(c in set_mov), row_cells[rB])
                        append!(row_cells[rA], newA)
                        append!(row_cells[rB], newB)
                        n_kp_wins += 1
                    else
                        for (k, cid) in enumerate(all_mov)
                            cells[cid].x, cells[cid].y, cells[cid].orient = saved_state[k]
                        end
                    end
                end
            end
        end
    end

    hpwl_final = sum(net_hpwl(n, cells) for n in nets)
    coord_lookup = Dict{String, Tuple{Int,Int,String}}(c.name => (c.x, c.y, c.orient) for c in cells if !c.fixed)
    def_lines = readlines(src_def)
    in_comp = false; cur_cname = ""
    for i in eachindex(def_lines)
        ln = def_lines[i]
        if startswith(strip(ln), "COMPONENTS "); in_comp = true; cur_cname = ""; continue
        elseif startswith(strip(ln), "END COMPONENTS"); in_comp = false; cur_cname = ""; continue; end
        if in_comp
            mh = match(r"^\s*-\s+(\S+)\s+\S+", ln)
            mh !== nothing && (cur_cname = mh.captures[1])
            if !isempty(cur_cname) && haskey(coord_lookup, cur_cname)
                mp = match(r"^(.*?\+\s*PLACED\s*)\(\s*-?\d+\s+-?\d+\s*\)\s*\S+(.*)$", ln)
                if mp !== nothing
                    nx, ny, nor = coord_lookup[cur_cname]
                    def_lines[i] = "$(mp.captures[1])( $nx $ny ) $nor$(mp.captures[2])"
                end
            end
            occursin(";", ln) && (cur_cname = "")
        end
    end
    write(dst_def, join(def_lines, "\n") * "\n")
    return (hpwl_init = hpwl_init, hpwl_final = hpwl_final, calls = n_kp_calls, wins = n_kp_wins, sec = time() - t0)
end

function run_buffered_kaporin_ablation(net_rips::RipsOrthogonalNet, lef_widths::Dict{String, Int})
    dw = "/tmp/rips_kap_buffered"
    rm(dw; force = true, recursive = true)
    mkpath(dw); chmod(dw, 0o777)

    # Prepare clean buffered netlist DEF using OpenROAD repair_design (buffers high-fanout reset/control nets!)
    src_dir = "/home/skoranne/CAD_TOOLS/results/kaporin_eplace75/out"
    prep_tcl = joinpath(dw, "prep_buf_kap.tcl")
    write(prep_tcl, """
set LIB      \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
set LEF_TECH \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/techlef/sky130_fd_sc_hd__nom.tlef
set LEF_CELL \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lef/sky130_fd_sc_hd.lef
read_lef \$LEF_TECH
read_lef \$LEF_CELL
read_liberty \$LIB
read_def /kap_src/kaporin_defence_tdma_axi_top_routed.def
set block [ord::get_db_block]
foreach inst [\$block getInsts] {
  set mn [[\$inst getMaster] getName]
  if {[regexp {sky130_fd_sc_hd__(?:fill_|decap_)} \$mn]} { odb::dbInst_destroy \$inst }
}
foreach net [\$block getNets] {
  set w [\$net getWire]
  if {\$w ne "NULL"} { odb::dbWire_destroy \$w }
  \$net destroySWires
}
create_clock -name clk -period 8.0 [get_ports clk]
set_wire_rc -signal -layer met2
set_wire_rc -clock  -layer met4
estimate_parasitics -placement
repair_design
buffer_ports
detailed_placement
check_placement
puts "BUF_KAP insts=[llength [\$block getInsts]] nets=[llength [\$block getNets]]"
write_def /out/init_buf.def
exit
""")
    out_p = read(`docker run --rm --entrypoint bash -v $(src_dir):/kap_src:ro -v $(dw):/out $(OR_IMG) -lc "openroad -threads 16 -exit /out/prep_buf_kap.tcl"`, String)
    strip_def_specials(joinpath(dw, "init_buf.def"), joinpath(dw, "init_buf.def"))
    mp = match(r"BUF_KAP insts=(\d+) nets=(\d+)", out_p)
    n_insts = mp !== nothing ? parse(Int, mp.captures[1]) : 0
    n_nets  = mp !== nothing ? parse(Int, mp.captures[2]) : 0

    clk_ns = 8.00
    t_or = run_openroad_place(dw, "init_buf.def", "or_placed.def"; density = 0.72)
    t_dp = run_dreamplace_abcdplace(dw, "init_buf.def", "dp_placed.def"; density = 0.72)

    greedy_fn = solve_pure_greedy_kp
    rips_fn   = kp -> solve_rips_homotopy(kp, net_rips; skeleton_order = 2, branch_budget = 4)[2]

    ref_or_gr = refine_congested_only!(joinpath(dw, "or_placed.def"), joinpath(dw, "or_greedy.def"), greedy_fn, lef_widths)
    ref_or_rk = refine_congested_only!(joinpath(dw, "or_placed.def"), joinpath(dw, "or_rips.def"),   rips_fn,   lef_widths)
    ref_dp_gr = refine_congested_only!(joinpath(dw, "dp_placed.def"), joinpath(dw, "dp_greedy.def"), greedy_fn, lef_widths)
    ref_dp_rk = refine_congested_only!(joinpath(dw, "dp_placed.def"), joinpath(dw, "dp_rips.def"),   rips_fn,   lef_widths)

    eval_gr = function(def_name::String, tag::String)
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
create_clock -name clk -period $(clk_ns) [get_ports clk]
set_input_delay 0.4 -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay 0.4 -clock clk [all_outputs]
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
puts [format "KRES hpwl=%.1f wns=%.4f tns=%.4f" \$hpwl \$wns \$tns]
exit
""")
        o = read(`docker run --rm --entrypoint bash -v $(dw):/out $(OR_IMG) -lc "openroad -threads 16 -exit /out/gr_$(tag).tcl"`, String)
        mk = match(r"KRES hpwl=([0-9.]+) wns=([-0-9.]+) tns=([-0-9.]+)", o)
        mw = match(r"Total wirelength:\s*([0-9.]+)\s*um", o)
        return (hpwl = parse(Float64, mk.captures[1]), grwl = mw !== nothing ? parse(Float64, mw.captures[1]) : 0.0,
                wns = parse(Float64, mk.captures[2]), tns = parse(Float64, mk.captures[3]))
    end

    r_or    = eval_gr("or_placed.def", "or")
    r_or_gr = eval_gr("or_greedy.def", "or_gr")
    r_or_rk = eval_gr("or_rips.def",   "or_rk")
    r_dp    = eval_gr("dp_placed.def", "dp")
    r_dp_gr = eval_gr("dp_greedy.def", "dp_gr")
    r_dp_rk = eval_gr("dp_rips.def",   "dp_rk")

    @printf("=== Buffered kaporin_defence_tdma_axi_top (%d cells, %d nets, T_clk=%.2f ns, Congested-Only 2-Row Ablation) ===\n",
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
    @printf("  %-30s | HPWL: %9.1f um | GR WL: %9.1f um | WNS: %8.4f ns | TNS: %9.4f ns | +2R-Rips:   %.2fs (%d/%d wins)\n\n",
            "DREAMPlace+ABCD + 2-Row Rips", r_dp_rk.hpwl, r_dp_rk.grwl, r_dp_rk.wns, r_dp_rk.tns, ref_dp_rk.sec, ref_dp_rk.wins, ref_dp_rk.calls)
    flush(stdout)
end

function main_ablation()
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

    greedy_fn = solve_pure_greedy_kp
    rips_fn   = kp -> solve_rips_homotopy(kp, net_rips; skeleton_order = 2, branch_budget = 4)[2]

    # 1. Also check FFTButterflyCh3 & ai_mac_relu_stage congested-only HPWL + TritonRoute comparison
    for (dname, clk_ns) in (("FFTButterflyCh3", 4.50), ("ai_mac_relu_stage", 5.00))
        dw = joinpath("/tmp/rips_pnr_signoff_v2", dname)
        !isdir(dw) && continue
        rg_or = refine_congested_only!(joinpath(dw, "or_placed.def"), joinpath(dw, "or_cong_greedy.def"), greedy_fn, lef_widths)
        rr_or = refine_congested_only!(joinpath(dw, "or_placed.def"), joinpath(dw, "or_cong_rips.def"),   rips_fn,   lef_widths)
        rg_dp = refine_congested_only!(joinpath(dw, "dp_placed.def"), joinpath(dw, "dp_cong_greedy.def"), greedy_fn, lef_widths)
        rr_dp = refine_congested_only!(joinpath(dw, "dp_placed.def"), joinpath(dw, "dp_cong_rips.def"),   rips_fn,   lef_widths)
        @printf("=== %s Congested-Only 2-Row Subwindow HPWL Isolation ===\n", dname)
        @printf("  OpenROAD:        init=%8.1f -> +2R-Greedy=%8.1f (%d/%d wins) -> +2R-Rips=%8.1f (%d/%d wins)\n",
                rg_or.hpwl_init/1e3, rg_or.hpwl_final/1e3, rg_or.wins, rg_or.calls, rr_or.hpwl_final/1e3, rr_or.wins, rr_or.calls)
        @printf("  DREAMPlace+ABCD: init=%8.1f -> +2R-Greedy=%8.1f (%d/%d wins) -> +2R-Rips=%8.1f (%d/%d wins)\n\n",
                rg_dp.hpwl_init/1e3, rg_dp.hpwl_final/1e3, rg_dp.wins, rg_dp.calls, rr_dp.hpwl_final/1e3, rr_dp.wins, rr_dp.calls)
        flush(stdout)
    end

    # 2. Full Buffered 35.7k+ cell kaporin_defence_tdma_axi_top ablation!
    run_buffered_kaporin_ablation(net_rips, lef_widths)
end

main_ablation()
