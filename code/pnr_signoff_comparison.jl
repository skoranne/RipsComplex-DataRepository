#!/usr/bin/env julia
# pnr_signoff_comparison.jl
# Head-to-Head Placement + TritonRoute Detailed Routing + OpenRCX 3D SPEF + OpenSTA Signoff:
#   1. OpenROAD (gpl + opendp)
#   2. GPU DREAMPlace 4.1 + ABCDPlace (NVIDIA GB10)
#   3. GPU DREAMPlace 4.1 + ABCDPlace + Rips-Homotopy (k=2) 2-Row Subwindow Knapsack Refinement
#
# Across real SkyWater-130 (sky130_fd_sc_hd) designs from 503 to 33,987 standard cells.

using LinearAlgebra
using Random
using Statistics
using Printf

include(joinpath(@__DIR__, "RipsHomotopyKnapsack.jl"))
using .RipsHomotopyKnapsack

const OR_IMG     = "hpretl/iic-osic-tools:latest"
const DP_IMG     = "placers_ext/dreamplace-base:arm64"
const DP_REPO    = "/home/skoranne/placers_ext/DREAMPlace"
const INPUTS_DIR = "/home/skoranne/CAD_TOOLS/dreamplace_inputs"
const LEF_PATH   = "/home/skoranne/CAD_TOOLS/dreamplace_inputs/tech/sky130_fd_sc_hd.lef"
const WORK_ROOT  = "/tmp/rips_pnr_signoff_v2"

# ==============================================================================
# 1. LEF WIDTH PARSER & EXACT MULTI-PIN DEF HPWL + 2-ROW RIPS-HOMOTOPY REFINER
# ==============================================================================

function parse_lef_widths_dbu(lef_file::String; dbu::Int = 1000)
    widths = Dict{String, Int}()
    cur_macro = ""
    for ln in eachline(lef_file)
        m_mac = match(r"^\s*MACRO\s+(\S+)", ln)
        if m_mac !== nothing
            cur_macro = m_mac.captures[1]
        elseif !isempty(cur_macro)
            m_sz = match(r"^\s*SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", ln)
            if m_sz !== nothing
                widths[cur_macro] = round(Int, parse(Float64, m_sz.captures[1]) * dbu)
            elseif occursin("END $cur_macro", ln)
                cur_macro = ""
            end
        end
    end
    return widths
end

mutable struct CellInst
    name::String
    master::String
    x::Int
    y::Int
    orient::String
    fixed::Bool
    w_dbu::Int
    nets::Vector{Int}
end

struct PinFixed
    x::Int
    y::Int
end

struct NetConn
    cells::Vector{Int}
    pins::Vector{PinFixed}
end

struct RowDef
    y::Int
    orient::String
    x_start::Int
    num_sites::Int
    site_step::Int
end

function parse_placed_def(def_file::String, lef_widths::Dict{String, Int})
    lines = readlines(def_file)
    rows = RowDef[]
    cells = CellInst[]
    cell_map = Dict{String, Int}()
    pin_locs = Dict{String, PinFixed}()
    nets = NetConn[]

    i = 1; nL = length(lines)
    while i <= nL
        ln = lines[i]
        m_row = match(r"^\s*ROW\s+\S+\s+\S+\s+(-?\d+)\s+(-?\d+)\s+(\S+)\s+DO\s+(\d+)\s+BY\s+1\s+STEP\s+(\d+)", ln)
        if m_row !== nothing
            push!(rows, RowDef(
                parse(Int, m_row.captures[2]),
                m_row.captures[3],
                parse(Int, m_row.captures[1]),
                parse(Int, m_row.captures[4]),
                parse(Int, m_row.captures[5]),
            ))
            i += 1; continue
        end

        if startswith(strip(ln), "PINS ")
            i += 1
            cur_pin = ""; px = 0; py = 0
            while i <= nL && !startswith(strip(lines[i]), "END PINS")
                pl = lines[i]
                mp = match(r"^\s*-\s+(\S+)", pl)
                mp !== nothing && (cur_pin = mp.captures[1])
                ml = match(r"(?:PLACED|FIXED)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)", pl)
                if ml !== nothing
                    px = parse(Int, ml.captures[1]); py = parse(Int, ml.captures[2])
                end
                if occursin(";", pl) && !isempty(cur_pin)
                    pin_locs[cur_pin] = PinFixed(px, py)
                    cur_pin = ""
                end
                i += 1
            end
            continue
        end

        if startswith(strip(ln), "COMPONENTS ")
            i += 1
            buf = ""
            while i <= nL && !startswith(strip(lines[i]), "END COMPONENTS")
                buf *= " " * strip(lines[i])
                if occursin(";", lines[i])
                    mc = match(r"-\s+(\S+)\s+(\S+)\s+.*?\+\s*(PLACED|FIXED)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)\s*(\S+)", buf)
                    if mc !== nothing
                        cname = mc.captures[1]; mname = mc.captures[2]
                        isfix = mc.captures[3] == "FIXED" || occursin("tapvpwrvgnd", mname) || occursin("decap", mname) || occursin("fill", mname)
                        cx = parse(Int, mc.captures[4]); cy = parse(Int, mc.captures[5])
                        cor = mc.captures[6]
                        w = get(lef_widths, mname, 460)
                        push!(cells, CellInst(cname, mname, cx, cy, cor, isfix, w, Int[]))
                        cell_map[cname] = length(cells)
                    end
                    buf = ""
                end
                i += 1
            end
            continue
        end

        if startswith(strip(ln), "NETS ")
            i += 1
            nbuf = ""
            while i <= nL && !startswith(strip(lines[i]), "END NETS")
                nbuf *= " " * strip(lines[i])
                if occursin(";", lines[i])
                    c_ids = Int[]; p_list = PinFixed[]
                    for mconn in eachmatch(r"\(\s*(\S+)\s+(\S+)\s*\)", nbuf)
                        t1 = mconn.captures[1]; t2 = mconn.captures[2]
                        if t1 == "PIN"
                            haskey(pin_locs, t2) && push!(p_list, pin_locs[t2])
                        else
                            cid = get(cell_map, t1, 0)
                            cid > 0 && push!(c_ids, cid)
                        end
                    end
                    unique!(c_ids)
                    if length(c_ids) + length(p_list) >= 2 && length(c_ids) <= 80
                        nid = length(nets) + 1
                        push!(nets, NetConn(c_ids, p_list))
                        for cid in c_ids; push!(cells[cid].nets, nid); end
                    end
                    nbuf = ""
                end
                i += 1
            end
            continue
        end
        i += 1
    end
    sort!(rows; by = r -> r.y)
    return rows, cells, nets
end

@inline function net_hpwl(net::NetConn, cells::Vector{CellInst})
    xmin = typemax(Int); xmax = typemin(Int)
    ymin = typemax(Int); ymax = typemin(Int)
    @inbounds for cid in net.cells
        c = cells[cid]
        cx = c.x + (c.w_dbu >> 1)
        cy = c.y + 1360
        cx < xmin && (xmin = cx); cx > xmax && (xmax = cx)
        cy < ymin && (ymin = cy); cy > ymax && (ymax = cy)
    end
    @inbounds for p in net.pins
        p.x < xmin && (xmin = p.x); p.x > xmax && (xmax = p.x)
        p.y < ymin && (ymin = p.y); p.y > ymax && (ymax = p.y)
    end
    return (xmax - xmin) + (ymax - ymin)
end

function subset_nets_hpwl(net_ids::Vector{Int}, nets::Vector{NetConn}, cells::Vector{CellInst})
    s = 0
    @inbounds for nid in net_ids
        s += net_hpwl(nets[nid], cells)
    end
    return s
end

function abacus_pack_segment!(cids::Vector{Int}, targets_x::Vector{Float64}, cells::Vector{CellInst},
                              x_lo::Int, x_hi::Int, site_step::Int)
    isempty(cids) && return true
    ord = sortperm(targets_x)
    scids = cids[ord]
    stargs = targets_x[ord]
    # Clump overlapping cells along 1D segment [x_lo, x_hi]
    n_c = length(scids)
    cl_start = Int[]; cl_end = Int[]; cl_w = Int[]; cl_q = Float64[]; cl_x = Int[]
    for k in 1:n_c
        cid = scids[k]
        w = cells[cid].w_dbu
        tx = clamp(round(Int, (stargs[k] - x_lo) / site_step) * site_step + x_lo, x_lo, x_hi - w)
        push!(cl_start, k); push!(cl_end, k); push!(cl_w, w); push!(cl_q, Float64(tx)); push!(cl_x, tx)
        while length(cl_x) >= 2 && cl_x[end - 1] + cl_w[end - 1] > cl_x[end]
            # Merge last two clusters
            s1 = cl_start[end-1]; e2 = cl_end[end]
            w_new = cl_w[end-1] + cl_w[end]
            q_new = 0.5 * (cl_q[end-1] + (cl_q[end] - cl_w[end-1]))
            x_new = clamp(round(Int, (q_new - x_lo) / site_step) * site_step + x_lo, x_lo, x_hi - w_new)
            pop!(cl_start); pop!(cl_end); pop!(cl_w); pop!(cl_q); pop!(cl_x)
            cl_start[end] = s1; cl_end[end] = e2; cl_w[end] = w_new; cl_q[end] = q_new; cl_x[end] = x_new
        end
    end
    # Write back non-overlapping site-aligned coordinates
    for c_idx in eachindex(cl_x)
        cur_x = cl_x[c_idx]
        for k in cl_start[c_idx]:cl_end[c_idx]
            cid = scids[k]
            cur_x + cells[cid].w_dbu > x_hi && return false
            cells[cid].x = cur_x
            cur_x += cells[cid].w_dbu
        end
    end
    return true
end

function target_median_x(cid::Int, cells::Vector{CellInst}, nets::Vector{NetConn})
    xs = Float64[]
    for nid in cells[cid].nets
        net = nets[nid]
        for oc in net.cells
            oc == cid && continue
            push!(xs, Float64(cells[oc].x + (cells[oc].w_dbu >> 1)))
        end
        for p in net.pins
            push!(xs, Float64(p.x))
        end
    end
    isempty(xs) && return Float64(cells[cid].x)
    sort!(xs)
    m = length(xs)
    return isodd(m) ? xs[(m + 1) >> 1] : 0.5 * (xs[m >> 1] + xs[(m >> 1) + 1]) - 0.5 * cells[cid].w_dbu
end

"""
Apply Rips-Homotopy (k=2) 2-Row Subwindow Knapsack + 1D Target-X Packing Refinement
to a legalized DEF file, writing a strictly site-aligned, overlap-free refined DEF.
"""
function refine_def_rips_homotopy!(src_def::String, dst_def::String, net_rips::RipsOrthogonalNet,
                                   lef_widths::Dict{String, Int}; win_sites::Int = 90)
    t0 = time()
    rows, cells, nets = parse_placed_def(src_def, lef_widths)
    row_by_y = Dict{Int, Int}(r.y => idx for (idx, r) in enumerate(rows))
    row_cells = [Int[] for _ in eachindex(rows)]
    for (cid, c) in enumerate(cells)
        ridx = get(row_by_y, c.y, 0)
        ridx > 0 && push!(row_cells[ridx], cid)
    end

    hpwl_init = sum(net_hpwl(n, cells) for n in nets)
    n_wins_solved = 0
    n_wins_improved = 0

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

            # Build obstacle-free subsegments on rowA and rowB
            fixedA = sort([cells[c] for c in row_cells[rA] if cells[c].fixed]; by = c -> c.x)
            fixedB = sort([cells[c] for c in row_cells[rB] if cells[c].fixed]; by = c -> c.x)

            for x_lo in x_min_row:(win_w ÷ 2):(x_max_row - step * 20)
                x_hi = min(x_max_row, x_lo + win_w)
                # Snap [x_lo, x_hi] inward past any straddling cells on rowA or rowB so [eff_lo, eff_hi] is 100% isolated
                eff_lo = x_lo
                eff_hi = x_hi
                for r_chk in (rA, rB), cid in row_cells[r_chk]
                    c = cells[cid]
                    cl = c.x; cr = c.x + c.w_dbu
                    if cl < eff_lo && cr > eff_lo
                        eff_lo = cr
                    elseif cl < eff_hi && cr > eff_hi
                        eff_hi = cl
                    end
                end
                eff_hi - eff_lo < 24 * step && continue
                any(fc -> fc.x < eff_hi && fc.x + fc.w_dbu > eff_lo, fixedA) && continue
                any(fc -> fc.x < eff_hi && fc.x + fc.w_dbu > eff_lo, fixedB) && continue

                # Verify no cell straddles the snapped [eff_lo, eff_hi]
                straddle = false
                for r_chk in (rA, rB), cid in row_cells[r_chk]
                    c = cells[cid]; cl = c.x; cr = c.x + c.w_dbu
                    if (cl < eff_lo && cr > eff_lo) || (cl < eff_hi && cr > eff_hi)
                        straddle = true; break
                    end
                end
                straddle && continue

                # Collect movable cells strictly inside [eff_lo, eff_hi] in rowA and rowB
                movA = [cid for cid in row_cells[rA] if !cells[cid].fixed && cells[cid].x >= eff_lo && cells[cid].x + cells[cid].w_dbu <= eff_hi]
                movB = [cid for cid in row_cells[rB] if !cells[cid].fixed && cells[cid].x >= eff_lo && cells[cid].x + cells[cid].w_dbu <= eff_hi]
                all_mov = vcat(movA, movB)
                n_m = length(all_mov)
                (n_m < 6 || n_m > 64) && continue

                cap_sites = (eff_hi - eff_lo) ÷ step
                w_sites = [Float64(cells[cid].w_dbu ÷ step) for cid in all_mov]
                tot_sites = sum(w_sites)
                tot_sites > 2 * cap_sites && continue

                # Collect incident nets for exact local delta-HPWL check
                inc_nets = Int[]
                for cid in all_mov; append!(inc_nets, cells[cid].nets); end
                unique!(inc_nets)
                isempty(inc_nets) && continue

                saved_state = [(cells[cid].x, cells[cid].y, cells[cid].orient) for cid in all_mov]
                hpwl_before = subset_nets_hpwl(inc_nets, nets, cells)

                # Compute exact vertical + horizontal marginal HPWL preference for rowA vs rowB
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

                # Sign-aware 2-row capacity bi-partitioning:
                # Cells with gains_A > 0 prefer rowA; cells with gains_A <= 0 prefer rowB.
                # Only solve a capacity knapsack when a preferred row exceeds cap_sites!
                wantA = [k for k in 1:n_m if gains_A[k] > 0.0]
                wantB = [k for k in 1:n_m if gains_A[k] <= 0.0]
                sum_wA = sum(w_sites[wantA]; init = 0.0)
                sum_wB = sum(w_sites[wantB]; init = 0.0)
                x_sel = zeros(Int, n_m)
                if sum_wA <= cap_sites && sum_wB <= cap_sites
                    for k in wantA; x_sel[k] = 1; end
                elseif sum_wA > cap_sites
                    # Row A is over-demanded: select optimal subset of wantA fitting in cap_sites via Rips-Homotopy
                    p_sub = gains_A[wantA] .+ 1e-3 .* w_sites[wantA]
                    w_sub = w_sites[wantA]
                    kp = KnapsackInstance(p_sub, w_sub, Float64(cap_sites), :stdcell_placement)
                    _, z_sub, _ = solve_rips_homotopy(kp, net_rips; skeleton_order = 2, branch_budget = 3)
                    for (idx_s, k) in enumerate(wantA); x_sel[k] = z_sub[idx_s]; end
                    n_wins_solved += 1
                else
                    # Row B is over-demanded: select optimal subset of wantB fitting in cap_sites via Rips-Homotopy
                    for k in wantA; x_sel[k] = 1; end
                    p_sub = (-gains_A[wantB]) .+ 1e-3 .* w_sites[wantB]
                    w_sub = w_sites[wantB]
                    kp = KnapsackInstance(p_sub, w_sub, Float64(cap_sites), :stdcell_placement)
                    _, z_sub, _ = solve_rips_homotopy(kp, net_rips; skeleton_order = 2, branch_budget = 3)
                    # Cells NOT kept in rowB (z_sub == 0) spill to rowA (x_sel = 1)
                    for (idx_s, k) in enumerate(wantB); x_sel[k] = 1 - z_sub[idx_s]; end
                    n_wins_solved += 1
                end

                # Verify rowB capacity also respected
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
                        # Update row_cells membership
                        set_mov = Set{Int}(all_mov)
                        filter!(c -> !(c in set_mov), row_cells[rA])
                        filter!(c -> !(c in set_mov), row_cells[rB])
                        append!(row_cells[rA], newA)
                        append!(row_cells[rB], newB)
                        n_wins_improved += 1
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

    # Write updated coordinates back into DEF cleanly (handles both single-line and multi-line COMPONENTS)
    coord_lookup = Dict{String, Tuple{Int,Int,String}}(c.name => (c.x, c.y, c.orient) for c in cells if !c.fixed)
    def_lines = readlines(src_def)
    in_comp = false
    cur_cname = ""
    for i in eachindex(def_lines)
        ln = def_lines[i]
        if startswith(strip(ln), "COMPONENTS ")
            in_comp = true; cur_cname = ""; continue
        elseif startswith(strip(ln), "END COMPONENTS")
            in_comp = false; cur_cname = ""; continue
        end
        if in_comp
            m_head = match(r"^\s*-\s+(\S+)\s+\S+", ln)
            if m_head !== nothing
                cur_cname = m_head.captures[1]
            end
            if !isempty(cur_cname) && haskey(coord_lookup, cur_cname)
                m_pl = match(r"^(.*?\+\s*PLACED\s*)\(\s*-?\d+\s+-?\d+\s*\)\s*\S+(.*)$", ln)
                if m_pl !== nothing
                    nx, ny, nor = coord_lookup[cur_cname]
                    def_lines[i] = "$(m_pl.captures[1])( $nx $ny ) $nor$(m_pl.captures[2])"
                end
            end
            occursin(";", ln) && (cur_cname = "")
        end
    end
    write(dst_def, join(def_lines, "\n") * "\n")
    dt = time() - t0
    return (hpwl_init = hpwl_init, hpwl_final = hpwl_final, wins = n_wins_solved, imp = n_wins_improved, sec = dt)
end

# ==============================================================================
# 2. FLOW RUNNERS: OPENROAD (GPL+OPENDP), DREAMPLACE+ABCDPLACE, & SIGNOFF ROUTE+STA
# ==============================================================================

function strip_def_specials(src_def::String, dst_def::String)
    s = read(src_def, String)
    s = replace(s, r"VIAS \d+ ;.*?END VIAS\r?\n"s => "")
    s = replace(s, r"SPECIALNETS \d+ ;.*?END SPECIALNETS\r?\n"s => "")
    write(dst_def, s)
end

function run_openroad_place(work_dir::String, in_def_name::String, out_def_name::String; density::Float64 = 0.68)
    tcl = joinpath(work_dir, "or_place.tcl")
    write(tcl, """
set LIB      \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
set LEF_TECH \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/techlef/sky130_fd_sc_hd__nom.tlef
set LEF_CELL \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lef/sky130_fd_sc_hd.lef
read_lef \$LEF_TECH
read_lef \$LEF_CELL
read_liberty \$LIB
read_def /out/$(in_def_name)
add_global_connection -net VDD -pin_pattern {^VPWR\$} -power
add_global_connection -net VDD -pin_pattern {^VPB\$}  -power
add_global_connection -net VSS -pin_pattern {^VGND\$} -ground
add_global_connection -net VSS -pin_pattern {^VNB\$}  -ground
global_connect
create_clock -name clk -period 5.0 [get_ports clk]
set_wire_rc -signal -layer met2
set_wire_rc -clock  -layer met4
set_routing_layers -signal li1-met5 -clock met3-met5
set t0 [clock milliseconds]
global_placement -density $(density) -timing_driven -routability_driven
detailed_placement
optimize_mirroring
detailed_placement
check_placement
set t1 [clock milliseconds]
puts "OR_PLACE_MS [expr {\$t1 - \$t0}]"
write_def /out/$(out_def_name)
exit
""")
    out = read(`docker run --rm --entrypoint bash -v $(work_dir):/out $(OR_IMG) -lc "openroad -threads 16 -exit /out/or_place.tcl"`, String)
    m = match(r"OR_PLACE_MS (\d+)", out)
    return m !== nothing ? parse(Float64, m.captures[1]) / 1000.0 : 0.0
end

function run_dreamplace_abcdplace(work_dir::String, in_def_name::String, out_def_name::String; density::Float64 = 0.68)
    dp_sub = joinpath(work_dir, "dp_out")
    rm(dp_sub; force = true, recursive = true)
    mkpath(dp_sub); chmod(dp_sub, 0o777)
    cfg = joinpath(work_dir, "dp_cfg.json")
    write(cfg, """
{
  "lef_input": ["/inputs/tech/sky130_fd_sc_hd__nom.tlef", "/inputs/tech/sky130_fd_sc_hd.lef"],
  "def_input": "/out/$(in_def_name)",
  "gpu": 1,
  "num_bins_x": 256, "num_bins_y": 256,
  "global_place_stages": [{"num_bins_x": 256, "num_bins_y": 256, "iteration": 800, "learning_rate": 0.01, "wirelength": "weighted_average", "optimizer": "nesterov"}],
  "target_density": $(density),
  "density_weight": 8e-5,
  "gamma": 4.0,
  "random_seed": 1000,
  "ignore_net_degree": 100,
  "enable_fillers": 1,
  "gp_noise_ratio": 0.025,
  "global_place_flag": 1,
  "legalize_flag": 1,
  "detailed_place_flag": 1,
  "stop_overflow": 0.08,
  "dtype": "float32",
  "plot_flag": 0,
  "random_center_init_flag": 1,
  "num_threads": 8,
  "sol_file_format": "DEF",
  "result_dir": "/out/dp_out"
}
""")
    out = read(`docker run --rm --gpus all --ipc=host -v $(DP_REPO):/work/DREAMPlace -v $(INPUTS_DIR):/inputs:ro -v $(work_dir):/out $(DP_IMG) python3 /work/DREAMPlace/install/dreamplace/Placer.py /out/dp_cfg.json`, String)
    stem = splitext(in_def_name)[1]
    cp(joinpath(dp_sub, stem, "$(stem).gp.def"), joinpath(work_dir, out_def_name); force = true)
    m = match(r"non-linear placement takes ([0-9.]+) seconds", out)
    return m !== nothing ? parse(Float64, m.captures[1]) : 0.0
end

function compute_routed_def_wl_um(routed_def::String; dbu::Float64 = 1000.0)
    in_nets = false
    in_route = false
    has_pt = false
    cx = 0; cy = 0
    total_dbu = 0
    for ln in eachline(routed_def)
        s = strip(ln)
        if startswith(s, "NETS ")
            in_nets = true; continue
        elseif startswith(s, "END NETS")
            break
        end
        !in_nets && continue
        for tok in eachmatch(r"(\+\s*ROUTED|\bNEW\b|;|\(\s*(\*|-?\d+)\s+(\*|-?\d+)\s*\))", s)
            ms = tok.match
            if startswith(ms, "+") || ms == "NEW"
                in_route = true; has_pt = false
            elseif ms == ";"
                in_route = false; has_pt = false
            elseif in_route && tok.captures[2] !== nothing
                sx = tok.captures[2]; sy = tok.captures[3]
                nx = sx == "*" ? cx : parse(Int, sx)
                ny = sy == "*" ? cy : parse(Int, sy)
                if has_pt
                    total_dbu += abs(nx - cx) + abs(ny - cy)
                end
                cx = nx; cy = ny; has_pt = true
            end
        end
    end
    return total_dbu / dbu
end

function run_signoff_route_sta(work_dir::String, placed_def_name::String, tag::String, clk_period::Float64)
    tcl = joinpath(work_dir, "signoff_$(tag).tcl")
    write(tcl, """
set LIB      \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
set LEF_TECH \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/techlef/sky130_fd_sc_hd__nom.tlef
set LEF_CELL \$::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lef/sky130_fd_sc_hd.lef
set RCX_RULE \$::env(PDK_ROOT)/sky130A/libs.tech/librelane/rules.openrcx.sky130A.nom.spef_extractor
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

global_route -congestion_iterations 50 -allow_congestion
detailed_route -output_drc /out/drc_$(tag).rpt -droute_end_iter 24 -verbose 0
write_def /out/routed_$(tag).def
extract_parasitics -ext_model_file \$RCX_RULE
write_spef /out/spef_$(tag).spef
read_spef /out/spef_$(tag).spef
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
puts [format "SIGNOFF_RES hpwl=%.1f wns=%.4f tns=%.4f" \$hpwl \$wns \$tns]
exit
""")
    out = read(`docker run --rm --entrypoint bash -v $(work_dir):/out $(OR_IMG) -lc "openroad -threads 16 -exit /out/signoff_$(tag).tcl"`, String)
    m = match(r"SIGNOFF_RES hpwl=([0-9.]+) wns=([-0-9.]+) tns=([-0-9.]+)", out)
    rwl_um = compute_routed_def_wl_um(joinpath(work_dir, "routed_$(tag).def"))
    drc_file = joinpath(work_dir, "drc_$(tag).rpt")
    drc_cnt = isfile(drc_file) ? count(ln -> occursin("violation type:", lowercase(ln)), readlines(drc_file)) : -1
    pstr = read(joinpath(work_dir, "pwr_$(tag).rpt"), String)
    mp = match(r"Total\s+[0-9.eE+-]+\s+[0-9.eE+-]+\s+[0-9.eE+-]+\s+([0-9.eE+-]+)", pstr)
    pmw = mp !== nothing ? parse(Float64, mp.captures[1]) * 1e3 : 0.0
    return (
        hpwl = parse(Float64, m.captures[1]),
        rwl  = rwl_um,
        wns  = parse(Float64, m.captures[2]),
        tns  = parse(Float64, m.captures[3]),
        drc  = drc_cnt,
        pwr  = pmw,
    )
end

function main()
    println("=====================================================================================================")
    println("HEAD-TO-HEAD PLACEMENT + TRITONROUTE + OPENRCX SPEF + OPENSTA SIGNOFF BENCHMARK")
    println("  Comparing: OpenROAD (gpl+opendp) vs GPU DREAMPlace 4.1 + ABCDPlace vs + Rips-Homotopy (k=2)")
    println("=====================================================================================================\n")

    rm(WORK_ROOT; force = true, recursive = true)
    mkpath(WORK_ROOT)
    lef_widths = parse_lef_widths_dbu(LEF_PATH)

    # Train Exact-HVP Rips-Homotopy ANN once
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

    suite = [
        ("BitonicSort4",      joinpath(INPUTS_DIR, "designs/BitonicSort4/preplace.def"),      3.00),
        ("FIR4Tap",           joinpath(INPUTS_DIR, "designs/FIR4Tap/preplace.def"),           3.00),
        ("FFTButterflyCh3",   joinpath(INPUTS_DIR, "designs/FFTButterflyCh3/preplace.def"),   4.50),
        ("ai_mac_relu_stage", joinpath(INPUTS_DIR, "designs/ai_mac_relu_stage/preplace.def"), 5.00),
    ]

    for (dname, src_def, clk_ns) in suite
        dw = joinpath(WORK_ROOT, dname)
        mkpath(dw); chmod(dw, 0o777)
        strip_def_specials(src_def, joinpath(dw, "init.def"))

        # 1. OpenROAD (gpl + opendp)
        t_or = run_openroad_place(dw, "init.def", "or_placed.def")
        res_or = run_signoff_route_sta(dw, "or_placed.def", "openroad", clk_ns)

        # 2. OpenROAD + Rips-Homotopy (k=2) 2-Row Refinement
        ref_or = refine_def_rips_homotopy!(joinpath(dw, "or_placed.def"), joinpath(dw, "or_rips.def"), net_rips, lef_widths)
        res_or_rips = run_signoff_route_sta(dw, "or_rips.def", "or_rips", clk_ns)

        # 3. GPU DREAMPlace 4.1 + ABCDPlace
        t_dp = run_dreamplace_abcdplace(dw, "init.def", "dp_placed.def")
        res_dp = run_signoff_route_sta(dw, "dp_placed.def", "dreamplace", clk_ns)

        # 4. GPU DREAMPlace 4.1 + ABCDPlace + Rips-Homotopy (k=2) 2-Row Refinement
        ref_dp = refine_def_rips_homotopy!(joinpath(dw, "dp_placed.def"), joinpath(dw, "dp_rips.def"), net_rips, lef_widths)
        res_dp_rips = run_signoff_route_sta(dw, "dp_rips.def", "dp_rips", clk_ns)

        @printf("=== Design: %s (T_clk = %.2f ns) ===\n", dname, clk_ns)
        @printf("  %-26s | HPWL: %9.1f um | Routed WL: %9.1f um | WNS: %7.4f ns | TNS: %9.4f ns | DRC: %2d | Pwr: %.2f mW | PlaceT: %.2fs\n",
                "OpenROAD (gpl+opendp)", res_or.hpwl, res_or.rwl, res_or.wns, res_or.tns, res_or.drc, res_or.pwr, t_or)
        @printf("  %-26s | HPWL: %9.1f um | Routed WL: %9.1f um | WNS: %7.4f ns | TNS: %9.4f ns | DRC: %2d | Pwr: %.2f mW | +RipsT: %.2fs (%d/%d wins)\n",
                "OpenROAD + Rips (k=2)", res_or_rips.hpwl, res_or_rips.rwl, res_or_rips.wns, res_or_rips.tns, res_or_rips.drc, res_or_rips.pwr, ref_or.sec, ref_or.imp, ref_or.wins)
        @printf("  %-26s | HPWL: %9.1f um | Routed WL: %9.1f um | WNS: %7.4f ns | TNS: %9.4f ns | DRC: %2d | Pwr: %.2f mW | PlaceT: %.2fs\n",
                "DREAMPlace 4.1+ABCDPlace", res_dp.hpwl, res_dp.rwl, res_dp.wns, res_dp.tns, res_dp.drc, res_dp.pwr, t_dp)
        @printf("  %-26s | HPWL: %9.1f um | Routed WL: %9.1f um | WNS: %7.4f ns | TNS: %9.4f ns | DRC: %2d | Pwr: %.2f mW | +RipsT: %.2fs (%d/%d wins)\n\n",
                "DREAMPlace+ABCD + Rips(k=2)", res_dp_rips.hpwl, res_dp_rips.rwl, res_dp_rips.wns, res_dp_rips.tns, res_dp_rips.drc, res_dp_rips.pwr, ref_dp.sec, ref_dp.imp, ref_dp.wins)
        flush(stdout)
    end
end

main()
