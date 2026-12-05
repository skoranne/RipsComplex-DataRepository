using Random, Statistics, Printf, LinearAlgebra, SparseArrays

struct MDKP; p::Vector{Float64}; w1::Vector{Float64}; w2::Vector{Float64}; C1::Float64; C2::Float64; end
function gen_mdkp(rng,n;R=100)
    p=Float64.(rand(rng,1:R,n)); w1=Float64.(rand(rng,1:R,n))
    w2=Float64.(clamp.(round.(Int, R .- 0.6 .* w1 .+ 0.4 .* randn(rng,n) .* (R/5)),1,R))
    MDKP(p,w1,w2,floor(0.35*sum(w1)),floor(0.35*sum(w2)))
end
function exact_mdkp(inst::MDKP)
    n=length(inst.p); C1=Int(round(inst.C1)); C2=Int(round(inst.C2))
    dp=fill(-Inf,C1+1,C2+1); take=falses(n,C1+1,C2+1); dp[1,1]=0.0
    for i in 1:n
        w1=Int(round(inst.w1[i])); w2=Int(round(inst.w2[i])); pv=inst.p[i]
        for c1 in C1+1:-1:w1+1, c2 in C2+1:-1:w2+1
            v=dp[c1-w1,c2-w2]+pv
            if v>dp[c1,c2]; dp[c1,c2]=v; take[i,c1,c2]=true; end
        end
    end
    best=-Inf; bc1=1; bc2=1
    for c1 in 1:C1+1,c2 in 1:C2+1; if dp[c1,c2]>best; best=dp[c1,c2]; bc1=c1; bc2=c2; end; end
    x=falses(n); c1=bc1; c2=bc2
    for i in n:-1:1
        if take[i,c1,c2]; x[i]=true; c1-=Int(round(inst.w1[i])); c2-=Int(round(inst.w2[i])); end
    end
    best,x
end
feasible(inst,x)=sum(inst.w1[i] for i in eachindex(x) if x[i])<=inst.C1+1e-9 && sum(inst.w2[i] for i in eachindex(x) if x[i])<=inst.C2+1e-9
value(inst,x)=sum(inst.p[i] for i in eachindex(x) if x[i])
function repair!(inst,x)
    while !feasible(inst,x)
        cand=[i for i in eachindex(x) if x[i]]; isempty(cand)&&break
        j=argmin([inst.p[i]/(inst.w1[i]/inst.C1+inst.w2[i]/inst.C2+1e-9) for i in cand]); x[cand[j]]=false
    end
end
function fill!(inst,x,ord)
    for i in ord; if !x[i]; x[i]=true; feasible(inst,x)||(x[i]=false); end; end
end
function polish3!(inst,x)
    n=length(x); improved=true; passes=0
    while improved && passes < 2
        improved=false; passes+=1
        for i in 1:n; x[i]||continue; x[i]=false
            rem1=inst.C1-sum(inst.w1[k] for k in 1:n if x[k]); rem2=inst.C2-sum(inst.w2[k] for k in 1:n if x[k])
            bestgain=0.0; bj=0; bk=0
            for j in 1:n-1; (j==i||x[j]||inst.w1[j]>rem1 || inst.w2[j]>rem2)&&continue
                for k in j+1:n; (k==i||x[k])&&continue
                    if inst.w1[j]+inst.w1[k]<=rem1+1e-9 && inst.w2[j]+inst.w2[k]<=rem2+1e-9
                        gain=inst.p[j]+inst.p[k]-inst.p[i]; if gain>bestgain; bestgain=gain; bj=j; bk=k; end
                    end
                end
            end
            if bestgain>1e-9; x[bj]=true; x[bk]=true; improved=true; else x[i]=true; end
        end
    end
end
function solve_with_order(inst,ord;B=4)
    n=length(inst.p); x0=falses(n)
    for i in ord; x0[i]=true; feasible(inst,x0)||(x0[i]=false); end
    repair!(inst,x0); fill!(inst,x0,ord)
    bidx=1; x=falses(n)
    for (k,i) in enumerate(ord); x[i]=true; if !feasible(inst,x); x[i]=false; bidx=k; break; end; bidx=k; end
    window=ord[max(1,bidx-B):min(n,bidx+B-1)]
    bestv=value(inst,x0); bestx=copy(x0)
    for mask in 0:(2^B-1)
        x=copy(x0)
        for (t,i) in enumerate(window[1:min(B,length(window))]); x[i]=((mask>>(t-1))&1)==1; end
        repair!(inst,x); fill!(inst,x,ord); polish3!(inst,x)
        v=value(inst,x); if v>bestv; bestv=v; bestx=copy(x); end
    end
    bestv,bestx
end

# Proposed 2D-coupled Rips/graph-Laplacian selector:
# build item feature cloud in constraint-normalized space, make Rips edges on close/tied items,
# compute graph Laplacian harmonic/conflict score to penalize items in high-conflict cycles.
function rips2d_order(inst; eps_quantile=0.35)
    n=length(inst.p)
    # 2D-normalized features
    X = zeros(4,n)
    for i in 1:n
        X[:,i] = [inst.w1[i]/inst.C1, inst.w2[i]/inst.C2, inst.p[i]/maximum(inst.p),
                  inst.p[i]/(inst.w1[i]/inst.C1 + inst.w2[i]/inst.C2 + 1e-9)]
    end
    # normalize rows
    for r in 1:3
        mu=mean(X[r,:]); sd=std(X[r,:]); X[r,:] .= (X[r,:] .- mu) ./ (sd+1e-9)
    end
    X[4,:] .= X[4,:] ./ (maximum(abs.(X[4,:]))+1e-9)
    # pairwise distances
    D=zeros(n,n)
    for j in 1:n, i in 1:j-1
        d=norm(X[:,i]-X[:,j]); D[i,j]=d; D[j,i]=d
    end
    # epsilon from quantile of upper triangle
    vals=sort([D[i,j] for j in 1:n for i in 1:j-1])
    eps=vals[max(1,Int(round(eps_quantile*length(vals))))]
    # graph Laplacian on Rips 1-skeleton
    Wg=zeros(n,n)
    for j in 1:n, i in 1:j-1
        if D[i,j] <= eps
            # edge weight emphasizes conflict: similar efficiency but opposite constraint burden
            conflict = abs((inst.w1[i]/inst.C1)-(inst.w2[i]/inst.C2)) + abs((inst.w1[j]/inst.C1)-(inst.w2[j]/inst.C2))
            Wg[i,j]=exp(-D[i,j])*(1+0.5*conflict); Wg[j,i]=Wg[i,j]
        end
    end
    deg=vec(sum(Wg,dims=2)); L=Diagonal(deg)-Wg
    # smooth a score field over graph (diffusion/harmonic-like): low Laplacian energy / central in feasible-high-profit region
    base = [inst.p[i]/(inst.w1[i]/inst.C1 + inst.w2[i]/inst.C2 + 1e-9) for i in 1:n]
    base = base ./ (maximum(base)+1e-9)
    # solve (L + tau I) s = base
    tau=0.25
    s=(L + tau*I) \ base
    # conflict penalty from local Laplacian residual
    resid = abs.(L*s)
    score = s .- 0.35 .* resid ./ (maximum(resid)+1e-9)
    sortperm(score, rev=true)
end

function run()
    rng=MersenneTwister(2026)
    for n in (30,40)
        gaps_ms=[]; gaps_r=[]
        for t in 1:30
            inst=gen_mdkp(rng,n;R=100); opt,_=exact_mdkp(inst)
            rc=inst.p ./ (inst.w1./inst.C1 .+ inst.w2./inst.C2 .+ 1e-9)
            ord_ms=sortperm(rc,rev=true)
            vms,_=solve_with_order(inst,ord_ms;B=4)
            ord_r=rips2d_order(inst)
            vr,_=solve_with_order(inst,ord_r;B=4)
            push!(gaps_ms,100*(opt-vms)/opt); push!(gaps_r,100*(opt-vr)/opt)
        end
        @printf("n=%2d | MS16-D3B scalar gap=%.3f%% (max %.3f%%) | Rips2D-L1 graph selector gap=%.3f%% (max %.3f%%)\n", n, mean(gaps_ms), maximum(gaps_ms), mean(gaps_r), maximum(gaps_r))
    end
end
run()
