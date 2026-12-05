using Random, Statistics, Printf

struct MDKP
    p::Vector{Float64}; w1::Vector{Float64}; w2::Vector{Float64}; C1::Float64; C2::Float64
end

function gen_mdkp(rng, n; R=100)
    # Coupled 2-constraint: items good on w1 may be bad on w2 (timing-power-area like)
    p  = Float64.(rand(rng, 1:R, n))
    w1 = Float64.(rand(rng, 1:R, n))
    # coupling: anti-correlate constraints so 1D ratio is misleading
    w2 = Float64.(clamp.(round.(Int, R .- 0.6 .* w1 .+ 0.4 .* randn(rng,n) .* (R/5)), 1, R))
    C1 = floor(0.35*sum(w1)); C2 = floor(0.35*sum(w2))
    MDKP(p,w1,w2,C1,C2)
end

function exact_mdkp(inst::MDKP)
    n=length(inst.p); C1=Int(round(inst.C1)); C2=Int(round(inst.C2))
    # DP table over (C1,C2)
    dp = fill(-Inf, C1+1, C2+1); dp[1,1]=0.0
    take = falses(n, C1+1, C2+1)
    for i in 1:n
        w1=Int(round(inst.w1[i])); w2=Int(round(inst.w2[i])); p=inst.p[i]
        for c1 in C1+1:-1:w1+1, c2 in C2+1:-1:w2+1
            v = dp[c1-w1,c2-w2] + p
            if v > dp[c1,c2]; dp[c1,c2]=v; take[i,c1,c2]=true; end
        end
    end
    # backtrack best
    best = -Inf; bc1=1; bc2=1
    for c1 in 1:C1+1, c2 in 1:C2+1
        if dp[c1,c2] > best; best=dp[c1,c2]; bc1=c1; bc2=c2; end
    end
    x = falses(n); c1=bc1; c2=bc2
    for i in n:-1:1
        if take[i,c1,c2]; x[i]=true; c1 -= Int(round(inst.w1[i])); c2 -= Int(round(inst.w2[i])); end
    end
    return best, x
end

function value(inst,x); sum(inst.p[i] for i in eachindex(x) if x[i]); end
function feasible(inst,x)
    sum(inst.w1[i] for i in eachindex(x) if x[i]) <= inst.C1+1e-9 &&
    sum(inst.w2[i] for i in eachindex(x) if x[i]) <= inst.C2+1e-9
end

function repair!(inst,x)
    # remove worst combined-ratio items until feasible
    while !feasible(inst,x)
        cand = [i for i in eachindex(x) if x[i]]
        isempty(cand) && break
        # remove item with worst p per combined violation weight
        j = argmin([inst.p[i] / (inst.w1[i]/inst.C1 + inst.w2[i]/inst.C2 + 1e-9) for i in cand])
        x[cand[j]] = false
    end
end

function fill!(inst,x)
    order = sort(eachindex(x), by=i->inst.p[i]/(inst.w1[i]/inst.C1 + inst.w2[i]/inst.C2 + 1e-9), rev=true)
    for i in order
        if !x[i]; x[i]=true; feasible(inst,x) || (x[i]=false); end
    end
end

function three_body_polish!(inst,x; max_pass=2)
    n=length(x)
    for _ in 1:max_pass
        improved=false
        # 1-out/1-in
        for i in 1:n
            x[i] || continue
            x[i]=false
            for j in 1:n
                (j==i || x[j]) && continue
                x[j]=true
                if feasible(inst,x); improved=true; @goto nextpass; else x[j]=false; end
            end
            x[i]=true
        end
        @label nextpass
        improved || break
    end
end

function ms16_d3b_1d(inst::MDKP; B=4)
    n=length(inst.p)
    # 1D scalarized efficiency ratio (Dantzig-style) - ignores 2D coupling
    score = [inst.p[i] / (inst.w1[i]/inst.C1 + inst.w2[i]/inst.C2 + 1e-9) for i in 1:n]
    ord = sortperm(score, rev=true)
    # find break
    x0 = falses(n); w1=0.0; w2=0.0; b=length(ord)
    for (k,i) in enumerate(ord)
        if w1+inst.w1[i] <= inst.C1 && w2+inst.w2[i] <= inst.C2
            x0[i]=true; w1+=inst.w1[i]; w2+=inst.w2[i]
        else b=k; break end
    end
    # 16 starts from break window
    window = ord[max(1,b-B):min(n,b+B-1)]
    bestv=-Inf; bestx=copy(x0)
    for mask in 0:(2^B - 1)
        x = copy(x0)
        for (t,i) in enumerate(window[1:min(B,length(window))])
            x[i] = ((mask >> (t-1)) & 1) == 1
        end
        repair!(inst,x); fill!(inst,x); three_body_polish!(inst,x)
        v=value(inst,x)
        if v>bestv; bestv=v; bestx=copy(x); end
    end
    return bestv,bestx
end

function rips_2d_aware(inst::MDKP; B=4)
    n=length(inst.p)
    # 2D-aware: use two ratios and conflict score (proxy for coupled constraints)
    r1 = [inst.p[i]/(inst.w1[i]+1e-9) for i in 1:n]
    r2 = [inst.p[i]/(inst.w2[i]+1e-9) for i in 1:n]
    rc = [inst.p[i]/(inst.w1[i]/inst.C1 + inst.w2[i]/inst.C2 + 1e-9) for i in 1:n]
    # "harmonic" conflict: items with high r1 but low r2 or vice versa create cycles
    conflict = [abs(r1[i]/(maximum(r1)+1e-9) - r2[i]/(maximum(r2)+1e-9)) for i in 1:n]
    score = [rc[i] - 0.35*maximum(rc)*conflict[i] for i in 1:n] # penalize asymmetric-constraint items
    ord = sortperm(score, rev=true)
    x0 = falses(n)
    for i in ord
        x0[i]=true; feasible(inst,x0) || (x0[i]=false)
    end
    # branch around conflict-heavy boundary
    bord = sortperm(conflict, rev=true)
    window = bord[1:min(2B,n)]
    bestv=value(inst,x0); bestx=copy(x0)
    for mask in 0:(2^B - 1)
        x = copy(x0)
        for (t,i) in enumerate(window[1:min(B,length(window))])
            bit = ((mask >> (t-1)) & 1) == 1
            x[i] = bit
        end
        repair!(inst,x); fill!(inst,x); three_body_polish!(inst,x)
        v=value(inst,x)
        if v>bestv; bestv=v; bestx=copy(x); end
    end
    return bestv,bestx
end

function main()
    rng = MersenneTwister(2026)
    Ns = [30, 40]
    for n in Ns
        gaps_ms = Float64[]; gaps_r2 = Float64[]
        for t in 1:30
            inst = gen_mdkp(rng, n; R=100)
            opt,_ = exact_mdkp(inst)
            vms,_ = ms16_d3b_1d(inst)
            vr2,_ = rips_2d_aware(inst)
            push!(gaps_ms, 100*(opt-vms)/opt)
            push!(gaps_r2, 100*(opt-vr2)/opt)
        end
        @printf("n=%2d | MS16-D3B(1D scalar) gap=%.3f%% (max %.3f%%) | 2D-conflict-aware gap=%.3f%% (max %.3f%%)\n",
            n, mean(gaps_ms), maximum(gaps_ms), mean(gaps_r2), maximum(gaps_r2))
    end
end

main()
