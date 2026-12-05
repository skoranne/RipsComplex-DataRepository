using Random, Statistics, Printf, LinearAlgebra
include(joinpath(@__DIR__, "RipsHomotopyKnapsack.jl"))
using .RipsHomotopyKnapsack

struct MDKP
    p::Vector{Float64}; w::Matrix{Float64}; C::Vector{Float64} # w: d x n
end
ndims_m(inst::MDKP)=size(inst.w,1); nitems(inst::MDKP)=length(inst.p)

struct MCKP
    # groups g has items with profit p[g][j], weights w[g][j][k]
    p::Vector{Vector{Float64}}
    w::Vector{Matrix{Float64}} # per group: d x m_g
    C::Vector{Float64}
end
ngroups(inst::MCKP)=length(inst.p); ndims_m(inst::MCKP)=length(inst.C)

function gen_mdkp(rng,n,d;R=100, tight=0.35, corr=0.6)
    p = Float64.(rand(rng, 1:R, n))
    w = zeros(Float64,d,n)
    w[1,:] = Float64.(rand(rng, 1:R, n))
    for k in 2:d
        w[k,:] = Float64.(clamp.(round.(Int, R .- corr .* w[1,:] .+ (1-corr) .* rand(rng,1:R,n) .+ 0.2*randn(rng,n).*R), 1, R))
    end
    C = [floor(tight*sum(w[k,:])) for k in 1:d]
    MDKP(p,w,C)
end

function gen_mckp(rng,g,m,d;R=100,tight=0.55)
    p = [Float64.(rand(rng,1:R,m)) for _ in 1:g]
    w = [zeros(Float64,d,m) for _ in 1:g]
    for gi in 1:g, j in 1:m
        w[gi][1,j] = Float64(rand(rng,1:R))
        for k in 2:d
            w[gi][k,j] = Float64(clamp(round(Int, R - 0.5*w[gi][1,j] + 0.5*rand(rng,1:R)),1,R))
        end
        p[gi][j] = 0.5*sum(w[gi][:,j])/d + rand(rng)*R/2
    end
    # feasible capacity: enough for min-weight option per group plus slack
    C=zeros(Float64,d)
    for k in 1:d
        minsum = sum(minimum(w[gi][k,:]) for gi in 1:g)
        maxsum = sum(maximum(w[gi][k,:]) for gi in 1:g)
        C[k] = floor(minsum + tight*(maxsum-minsum))
    end
    MCKP(p,w,C)
end

feasible_mdkp(inst::MDKP,x)=all(sum(inst.w[k,i] for i in eachindex(x) if x[i]) <= inst.C[k]+1e-9 for k in 1:ndims_m(inst))
value_mdkp(inst::MDKP,x)=sum(inst.p[i] for i in eachindex(x) if x[i])

function exact_mdkp2(inst::MDKP)
    d = ndims_m(inst); @assert d==2
    n=nitems(inst); C1=Int(round(inst.C[1])); C2=Int(round(inst.C[2]))
    dp=fill(-Inf,C1+1,C2+1); take=falses(n,C1+1,C2+1); dp[1,1]=0.0
    for i in 1:n
        w1=Int(round(inst.w[1,i])); w2=Int(round(inst.w[2,i])); pv=inst.p[i]
        for c1 in C1+1:-1:w1+1, c2 in C2+1:-1:w2+1
            v=dp[c1-w1,c2-w2]+pv
            if v>dp[c1,c2]; dp[c1,c2]=v; take[i,c1,c2]=true; end
        end
    end
    best=-Inf; bc1=1; bc2=1
    for c1 in 1:C1+1,c2 in 1:C2+1; if dp[c1,c2]>best; best=dp[c1,c2]; bc1=c1; bc2=c2; end; end
    x=falses(n); c1=bc1; c2=bc2
    for i in n:-1:1
        if take[i,c1,c2]; x[i]=true; c1-=Int(round(inst.w[1,i])); c2-=Int(round(inst.w[2,i])); end
    end
    best,x
end

# --- Baselines ---
function toyoda_score(inst::MDKP)
    # Toyoda effective gradient: normalize by aggregate resource consumption direction
    n=nitems(inst); d=ndims_m(inst)
    # penalty vector proportional to resource scarcity
    u = [sum(inst.w[k,:])/inst.C[k] for k in 1:d]; u ./= (norm(u)+1e-9)
    s=zeros(n)
    for i in 1:n
        wx = [inst.w[k,i]/inst.C[k] for k in 1:d]
        denom = dot(u,wx) + 1e-9
        s[i]=inst.p[i]/denom
    end
    s
end

function scalar_score(inst::MDKP)
    [inst.p[i]/(sum(inst.w[k,i]/inst.C[k] for k in 1:ndims_m(inst))+1e-9) for i in 1:nitems(inst)]
end

function repair!(inst::MDKP,x)
    while !feasible_mdkp(inst,x)
        cand=[i for i in eachindex(x) if x[i]]; isempty(cand)&&break
        sc=scalar_score(inst)
        j = cand[argmin([inst.p[i]/(sum(inst.w[k,i]/inst.C[k] for k in 1:ndims_m(inst))+1e-9) for i in cand])]
        x[j]=false
    end
end
function fill!(inst::MDKP,x,ord)
    for i in ord
        if !x[i]; x[i]=true; feasible_mdkp(inst,x)||(x[i]=false); end
    end
end
function polish3!(inst::MDKP,x)
    n=nitems(inst); d=ndims_m(inst); improved=true; passes=0
    while improved && passes<2
        improved=false; passes+=1
        for i in 1:n; x[i]||continue; x[i]=false
            rem=[inst.C[k]-sum(inst.w[k,j] for j in 1:n if x[j]) for k in 1:d]
            bestgain=0.0; bj=0; bk=0
            for j in 1:n-1
                (j==i||x[j]) && continue
                any(inst.w[k,j] > rem[k]+1e-9 for k in 1:d) && continue
                for kk in j+1:n
                    (kk==i||x[kk]) && continue
                    ok=true
                    for k in 1:d; if inst.w[k,j]+inst.w[k,kk] > rem[k]+1e-9; ok=false; break; end; end
                    ok || continue
                    gain=inst.p[j]+inst.p[kk]-inst.p[i]
                    if gain>bestgain; bestgain=gain; bj=j; bk=kk; end
                end
            end
            if bestgain>1e-9; x[bj]=true; x[bk]=true; improved=true; else x[i]=true; end
        end
    end
end

function solve_order(inst::MDKP, ord; B=4)
    n=nitems(inst); x0=falses(n)
    for i in ord; x0[i]=true; feasible_mdkp(inst,x0)||(x0[i]=false); end
    repair!(inst,x0); fill!(inst,x0,ord)
    # break window
    bidx=1; x=falses(n)
    for (k,i) in enumerate(ord); x[i]=true; if !feasible_mdkp(inst,x); x[i]=false; bidx=k; break; end; bidx=k; end
    window=ord[max(1,bidx-B):min(n,bidx+B-1)]
    bestv=value_mdkp(inst,x0); bestx=copy(x0)
    for mask in 0:(2^B-1)
        x=copy(x0)
        for (t,i) in enumerate(window[1:min(B,length(window))]); x[i]=((mask>>(t-1))&1)==1; end
        repair!(inst,x); fill!(inst,x,ord); polish3!(inst,x)
        v=value_mdkp(inst,x); if v>bestv; bestv=v; bestx=copy(x); end
    end
    bestv,bestx
end

# --- Rips/NTK-MDKP construction ---
function mdkp_features(inst::MDKP)
    n=nitems(inst); d=ndims_m(inst)
    F=zeros(6+2*d,n)
    ratios=scalar_score(inst); mr=maximum(ratios)+1e-9; mp=maximum(inst.p)+1e-9
    toy=toyoda_score(inst); mt=maximum(toy)+1e-9
    for i in 1:n
        wr=[inst.w[k,i]/inst.C[k] for k in 1:d]; sr=sum(wr)
        F[1,i]=inst.p[i]/mp
        F[2,i]=sr/d
        F[3,i]=maximum(wr)
        F[4,i]=minimum(wr)
        F[5,i]=maximum(wr)-minimum(wr)
        F[6,i]=toy[i]/mt
        for k in 1:d
            F[6+k,i]=wr[k]
            F[6+d+k,i]= (inst.p[i]/(inst.w[k,i]+1e-9)) / (maximum(inst.p ./ (inst.w[k,:].+1e-9))+1e-9)
        end
    end
    F
end

function coupled_rips_scores(net::RipsOrthogonalNet, inst::MDKP, cand::Vector{Int})
    X = mdkp_features(inst)[:,cand]
    _,_,logits,Phi = RipsHomotopyKnapsack.forward_and_tangent(net,X)
    pscore = 1.0 ./ (1.0 .+ exp.(-vec(logits)))
    M = size(Phi,2)
    mu = mean(Phi,dims=2); Pc = Phi .- mu
    norms = sqrt.(sum(Pc.^2,dims=1)); norms .= max.(norms,1e-9)
    Ph = Pc ./ norms
    Gm = clamp.(Ph' * Ph,-1,1); D = max.(0.0,2.0 .- 2.0 .* Gm)
    vals=Float64[]; for j in 1:M, i in 1:j-1; push!(vals,sqrt(D[i,j])); end
    eps = isempty(vals) ? 0.75 : quantile(vals,0.45); eps2=eps*eps
    d = ndims_m(inst)
    edges=Tuple{Int,Int}[]; omega=Float64[]
    for j in 1:M, i in 1:j-1
        if D[i,j] <= eps2
            ii=cand[i]; jj=cand[j]
            # coupled conflict: exceedance on any shared-tight constraint
            clash=0.0
            for k in 1:d
                remk = 0.35*inst.C[k]
                clash += max(0.0, (inst.w[k,ii]+inst.w[k,jj]-remk)/(remk+1e-9))
            end
            clash /= d
            # imbalance mismatch (one heavy on c1 other on c2) creates cycle
            imb = 0.0
            for k in 1:d
                imb += abs(inst.w[k,ii]/inst.C[k] - inst.w[k,jj]/inst.C[k])
            end
            w_e = exp(-D[i,j]/(eps2+1e-9)) * (1.0 + 0.5*clash + 0.5*imb)
            # orient by base desirability difference modulated by conflict
            push!(edges,(i,j))
            push!(omega, w_e * (pscore[j]-pscore[i]) * (1.0 + clash))
        end
    end
    mE=length(edges); h=zeros(M); dH=zeros(M)
    if mE==0; return pscore,h,dH; end
    B1=zeros(M,mE)
    for (e,(i,j)) in enumerate(edges); B1[i,e]=-1; B1[j,e]=1; end
    # 2-simplices
    edge_index=Dict{Tuple{Int,Int},Int}(); for (e,(i,j)) in enumerate(edges); edge_index[(i,j)]=e; end
    tris=Tuple{Int,Int,Int}[]
    for j in 1:M, i in 1:j-1, k in j+1:M
        haskey(edge_index,(i,j)) && haskey(edge_index,(j,k)) && haskey(edge_index,(i,k)) || continue
        # only keep triangles where all three create coupled overload
        ii=cand[i]; jj=cand[j]; kk=cand[k]
        overload=false
        for c in 1:d
            if inst.w[c,ii]+inst.w[c,jj]+inst.w[c,kk] > 0.75*inst.C[c]; overload=true; break; end
        end
        overload && push!(tris,(i,j,k))
    end
    mT=length(tris); B2=zeros(mE,mT)
    for (t,(i,j,k)) in enumerate(tris)
        eij=edge_index[(i,j)]; ejk=edge_index[(j,k)]; eik=edge_index[(i,k)]
        B2[eij,t]=1; B2[ejk,t]=1; B2[eik,t]=-1
    end
    L1 = B1'*B1 + B2*B2'
    x = (L1 + 0.25I) \ omega
    harm = 0.25*x
    hscore = abs.(B1)*abs.(harm)
    dscore = B1*harm
    if maximum(hscore)>0; hscore./=maximum(hscore); end
    if maximum(abs.(dscore))>0; dscore./=maximum(abs.(dscore)); end
    return pscore,hscore,dscore
end

function ripsntk_order(inst::MDKP, net::RipsOrthogonalNet; core_n=24)
    n=nitems(inst)
    base=toyoda_score(inst); ord0=sortperm(base,rev=true)
    x=falses(n); bidx=n
    for (k,i) in enumerate(ord0); x[i]=true; if !feasible_mdkp(inst,x); x[i]=false; bidx=k; break; end; bidx=k; end
    lo=max(1,bidx-core_n÷2); hi=min(n,bidx+core_n÷2-1)
    core=ord0[lo:hi]
    outside=setdiff(collect(1:n),core)
    ratios=scalar_score(inst)
    extra = sort(outside, by=i->(-abs(inst.w[1,i]/inst.C[1]- (ndims_m(inst)>1 ? inst.w[2,i]/inst.C[2] : 0.0)) * ratios[i]/(maximum(ratios)+1e-9)))[1:min(length(outside),12)]
    cand=unique(vcat(core,extra))
    pscore,hscore,dscore = coupled_rips_scores(net,inst,cand)
    score = copy(base) ./ (maximum(base)+1e-9)
    d=ndims_m(inst)
    # constraint tightness
    tight = [sum(inst.w[k,:])/inst.C[k] for k in 1:d]; tight ./= (sum(tight)+1e-9)
    for (t,i) in enumerate(cand)
        wr=[inst.w[k,i]/inst.C[k] for k in 1:d]
        # penalize weighted resource use on tight constraints
        tight_pen = sum(tight[k]*wr[k] for k in 1:d)
        balance = 1.0 - abs(wr[1]- (d>1 ? wr[2] : wr[1]))
        # harmonic centrality: high = on conflict cycle; use as tie-breaker only
        cyc = hscore[t]
        # divergence: positive means pushes toward infeasible conflict direction
        div = dscore[t]
        score[i] = 0.40*score[i] + 0.25*pscore[t] + 0.15*balance - 0.10*tight_pen + 0.15*cyc - 0.10*div
    end
    sortperm(score,rev=true)
end

# --- MCKP ---
function exact_mckp2(inst::MCKP)
    d=ndims_m(inst); @assert d==2
    g=ngroups(inst)
    C1=Int(round(inst.C[1])); C2=Int(round(inst.C[2]))
    dp=fill(-Inf,C1+1,C2+1); choice=fill(0,g,C1+1,C2+1)
    dp[1,1]=0.0
    for gi in 1:g
        newdp=fill(-Inf,C1+1,C2+1); newchoice=fill(0,g,C1+1,C2+1)
        for j in 1:length(inst.p[gi])
            w1=Int(round(inst.w[gi][1,j])); w2=Int(round(inst.w[gi][2,j])); pv=inst.p[gi][j]
            for c1 in C1+1:-1:w1+1, c2 in C2+1:-1:w2+1
                if dp[c1-w1,c2-w2] > -Inf/2
                    v=dp[c1-w1,c2-w2]+pv
                    if v>newdp[c1,c2]
                        newdp[c1,c2]=v
                        newchoice[:,c1,c2] .= choice[:,c1-w1,c2-w2]
                        newchoice[gi,c1,c2]=j
                    end
                end
            end
        end
        dp=newdp; choice=newchoice
    end
    best=-Inf; bc1=1; bc2=1
    for c1 in 1:C1+1,c2 in 1:C2+1; if dp[c1,c2]>best; best=dp[c1,c2]; bc1=c1; bc2=c2; end; end
    best, vec(choice[:,bc1,bc2])
end

function mckp_features(inst::MCKP)
    g=ngroups(inst); d=ndims_m(inst)
    total = sum(length(inst.p[gi]) for gi in 1:g)
    F=zeros(6+2*d,total); labels=zeros(Int,total); gi_of=zeros(Int,total)
    idx=0
    for gi in 1:g
        m=length(inst.p[gi])
        for j in 1:m
            idx+=1; gi_of[idx]=gi
            wr=[inst.w[gi][k,j]/inst.C[k] for k in 1:d]; sr=sum(wr)
            pmax=maximum(inst.p[gi]); wmin=[minimum(inst.w[gi][k,:]) for k in 1:d]
            F[1,idx]=inst.p[gi][j]/(pmax+1e-9)
            F[2,idx]=sr/d; F[3,idx]=maximum(wr); F[4,idx]=minimum(wr); F[5,idx]=maximum(wr)-minimum(wr)
            F[6,idx]=inst.p[gi][j]/(sr+1e-9) / (maximum(inst.p[gi] ./ (vec(sum(inst.w[gi],dims=1))./d .+ 1e-9))+1e-9)
            for k in 1:d; F[6+k,idx]=wr[k]; F[6+d+k,idx]=inst.w[gi][k,j]/(wmin[k]+1e-9); end
        end
    end
    F, gi_of
end

function feasible_mckp(inst::MCKP, sel::Vector{Int})
    d=ndims_m(inst)
    for k in 1:d
        s=0.0
        for gi in 1:ngroups(inst)
            j=sel[gi]; j==0 && continue
            s += inst.w[gi][k,j]
        end
        s <= inst.C[k]+1e-9 || return false
    end
    true
end
value_mckp(inst::MCKP, sel)=sum(sel[gi]==0 ? 0.0 : inst.p[gi][sel[gi]] for gi in 1:ngroups(inst))

function repair_mckp!(inst::MCKP, sel::Vector{Int})
    d=ndims_m(inst)
    while !feasible_mckp(inst,sel)
        # downgrade the worst group choice (highest resource / low profit) to cheapest feasible alternative
        bestgi=0; bestj=0; bestdelta=Inf
        for gi in 1:ngroups(inst)
            j=sel[gi]; j==0 && continue
            # try cheaper options
            for jp in 1:length(inst.p[gi])
                jp==j && continue
                # prefer lower resource use
                delta = (sum(inst.w[gi][k,jp]/inst.C[k] for k in 1:d) - sum(inst.w[gi][k,j]/inst.C[k] for k in 1:d))
                if delta < bestdelta
                    # accept if reduces some overfull constraint
                    bestdelta=delta; bestgi=gi; bestj=jp
                end
            end
        end
        if bestgi==0; break; end
        sel[bestgi]=bestj
        # if still infeasible and no improvement, drop worst
        if !feasible_mckp(inst,sel)
            # force cheapest by resource
            worstgi=0; worstscore=-Inf
            for gi in 1:ngroups(inst); j=sel[gi]; j==0&&continue
                sc=sum(inst.w[gi][k,j]/inst.C[k] for k in 1:d)/(inst.p[gi][j]+1e-9)
                if sc>worstscore; worstscore=sc; worstgi=gi; end
            end
            worstgi==0 && break
            # set to minimum-weight option
            gi=worstgi
            jmin = argmin([sum(inst.w[gi][k,j]/inst.C[k] for k in 1:d) for j in 1:length(inst.p[gi])])
            sel[gi]=jmin
            if !feasible_mckp(inst,sel)
                # last resort: zero out
                sel[gi]=0
            end
        end
        # safety
        feasible_mckp(inst,sel) && break
    end
end

function greedy_mckp(inst::MCKP)
    g=ngroups(inst); d=ndims_m(inst)
    sel=zeros(Int,g)
    # start with min-resource option per group
    for gi in 1:g
        sel[gi] = argmin([sum(inst.w[gi][k,j]/inst.C[k] for k in 1:d) for j in 1:length(inst.p[gi])])
    end
    repair_mckp!(inst,sel)
    # upgrade by best profit/resource gain
    improved=true
    while improved
        improved=false; bestgi=0; bestj=0; bestgain=-Inf
        for gi in 1:g
            cur=sel[gi]
            curp = cur==0 ? 0.0 : inst.p[gi][cur]
            curw = [cur==0 ? 0.0 : inst.w[gi][k,cur] for k in 1:d]
            for j in 1:length(inst.p[gi])
                j==cur && continue
                gain = inst.p[gi][j]-curp
                newsel=copy(sel); newsel[gi]=j
                if gain>bestgain && feasible_mckp(inst,newsel)
                    bestgain=gain; bestgi=gi; bestj=j
                end
            end
        end
        if bestgi!=0 && bestgain>1e-9; sel[bestgi]=bestj; improved=true; end
    end
    sel
end

function ripsntk_mckp_order_scores(inst::MCKP, net::RipsOrthogonalNet)
    F,gi_of = mckp_features(inst)
    _,_,logits,Phi = RipsHomotopyKnapsack.forward_and_tangent(net,F)
    pscore = 1.0 ./ (1.0 .+ exp.(-vec(logits)))
    # local Rips/Hodge per group-pair neighborhood is expensive; use global embedding conflict score
    mu = mean(Phi,dims=2); Pc = Phi .- mu
    norms=sqrt.(sum(Pc.^2,dims=1)); norms.=max.(norms,1e-9); Ph=Pc./norms
    # compute per-item harmonic-ish score via local graph Laplacian on k nearest in embedding
    N=size(Ph,2); kNN=min(12,N-1)
    Gm = Ph'*Ph
    hscore=zeros(N)
    for i in 1:N
        nbr = sortperm(vec(Gm[:,i]),rev=true)[2:kNN+1]
        # local residual: difference between item score and neighbors weighted by coupled conflict
        s=0.0
        for j in nbr
            gi=gi_of[i]; gj=gi_of[j]
            conflict = gi==gj ? 1.0 : 0.2
            s += abs(pscore[i]-pscore[j]) * (1.0+conflict)
        end
        hscore[i]=s/kNN
    end
    if maximum(hscore)>0; hscore./=maximum(hscore); end
    pscore, hscore, gi_of
end

function solve_mckp_ripsntk(inst::MCKP, net::RipsOrthogonalNet)
    g=ngroups(inst); d=ndims_m(inst)
    pscore,hscore,gi_of = ripsntk_mckp_order_scores(inst,net)
    idx=0
    group_scores = [zeros(length(inst.p[gi])) for gi in 1:g]
    for gi in 1:g, j in 1:length(inst.p[gi])
        idx+=1
        base = inst.p[gi][j]/(sum(inst.w[gi][k,j]/inst.C[k] for k in 1:d)+1e-9)
        group_scores[gi][j]=base
    end
    for gi in 1:g; m=maximum(group_scores[gi])+1e-9; group_scores[gi]./=m; end
    idx=0
    for gi in 1:g, j in 1:length(inst.p[gi])
        idx+=1
        group_scores[gi][j] = 0.45*group_scores[gi][j] + 0.35*pscore[idx] - 0.10*hscore[idx]
    end
    sel=[argmax(group_scores[gi]) for gi in 1:g]
    repair_mckp!(inst,sel)
    # Rips-guided local search: evaluate swaps by coupled resource conflict
    improved=true; passes=0
    while improved && passes<4
        improved=false; passes+=1
        # compute current resource usage
        used=[sum(inst.w[gi][k,sel[gi]] for gi in 1:g if sel[gi]>0) for k in 1:d]
        for gi in 1:g
            cur=sel[gi]; curv=value_mckp(inst,sel)
            bestsel=copy(sel); bestv=curv
            order = sortperm(group_scores[gi],rev=true)
            for j in order[1:min(length(order),length(inst.p[gi]))]
                j==cur && continue
                trial=copy(sel); trial[gi]=j
                repair_mckp!(inst,trial)
                v=value_mckp(inst,trial)
                # bonus for reducing max constraint violation pressure
                pres = maximum([sum(inst.w[g2][k,trial[g2]]/inst.C[k] for g2 in 1:g if trial[g2]>0) for k in 1:d])
                vv = v - 0.001*pres*curv
                if vv>bestv+1e-9; bestv=vv; bestsel=copy(trial); end
            end
            if value_mckp(inst,bestsel) > curv+1e-9
                sel=bestsel; improved=true
            end
        end
    end
    sel
end

function train_rips_mckp!(net, rng; Ntrain=30, g=8, m=4, d=2)
    Xtr=zeros(size(net.W1,2),0); ytr=Float64[]
    for _ in 1:Ntrain
        inst=gen_mckp(rng,g,m,d;R=80,tight=0.45)
        opt,sel = exact_mckp2(inst)
        F,gi_of=mckp_features(inst)
        y=zeros(size(F,2))
        idx=0
        for gi in 1:g, j in 1:m
            idx+=1; y[idx] = (sel[gi]==j ? 1.0 : 0.0)
        end
        Xtr=hcat(Xtr,F); append!(ytr,y)
    end
    RipsHomotopyKnapsack.train_rips_ann!(net,Xtr,ytr; epochs=40, mu_1=0.25, mu_2=0.05)
    net
end

function run()
    rng=MersenneTwister(2026)
    println("=== MDKP (2 constraints) ===")
    net = RipsOrthogonalNet(rng, 10, 24)
    # train on MDKP
    Xtr=zeros(10,0); ytr=Float64[]
    for _ in 1:40
        inst=gen_mdkp(rng,24,2;R=80); _,x=exact_mdkp2(inst)
        Xtr=hcat(Xtr,mdkp_features(inst)); append!(ytr,Float64.(x))
    end
    RipsHomotopyKnapsack.train_rips_ann!(net,Xtr,ytr; epochs=40, mu_1=0.25, mu_2=0.05)
    println("trained")
    for n in (30,40)
        g_ms=[]; g_ty=[]; g_r=[]
        for t in 1:40
            inst=gen_mdkp(rng,n,2;R=100); opt,_=exact_mdkp2(inst)
            vms,_=solve_order(inst,sortperm(scalar_score(inst),rev=true);B=4)
            vty,_=solve_order(inst,sortperm(toyoda_score(inst),rev=true);B=4)
            vr,_=solve_order(inst,ripsntk_order(inst,net;core_n=24);B=4)
            push!(g_ms,100*(opt-vms)/opt); push!(g_ty,100*(opt-vty)/opt); push!(g_r,100*(opt-vr)/opt)
        end
        @printf("n=%2d | scalar gap=%.3f%% (max %.3f%%) | Toyoda gap=%.3f%% (max %.3f%%) | RipsNTK-MDKP gap=%.3f%% (max %.3f%%)\n",
            n, mean(g_ms),maximum(g_ms), mean(g_ty),maximum(g_ty), mean(g_r),maximum(g_r))
    end

    println("\n=== MCKP (2 constraints) ===")
    net2 = RipsOrthogonalNet(rng,10,24)
    train_rips_mckp!(net2,rng;Ntrain=40,g=8,m=4,d=2)
    println("trained")
    for gsz in (8,10)
        gaps_gr=[]; gaps_ri=[]
        for t in 1:40
            inst=gen_mckp(rng,gsz,4,2;R=100,tight=0.45)
            opt,_=exact_mckp2(inst)
            selg=greedy_mckp(inst)
            selr=solve_mckp_ripsntk(inst,net2)
            push!(gaps_gr,100*(opt-value_mckp(inst,selg))/max(abs(opt),1e-9))
            push!(gaps_ri,100*(opt-value_mckp(inst,selr))/max(abs(opt),1e-9))
        end
        @printf("groups=%2d m=4 | greedy gap=%.3f%% (max %.3f%%) | RipsNTK-MCKP gap=%.3f%% (max %.3f%%)\n",
            gsz, mean(gaps_gr),maximum(gaps_gr), mean(gaps_ri),maximum(gaps_ri))
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    run()
end
