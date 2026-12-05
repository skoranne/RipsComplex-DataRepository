using Random, Statistics, Printf, LinearAlgebra
include("/Users/skoranne/GITHUB/RipsComplex/RipsHomotopyKnapsack.jl")
using .RipsHomotopyKnapsack

struct MDKP
    p::Vector{Float64}; w::Matrix{Float64}; C::Vector{Float64}
end
ndims_m(inst::MDKP)=size(inst.w,1); nitems(inst::MDKP)=length(inst.p)
function gen_mdkp(rng,n,d;R=100, tight=0.35, corr=0.6)
    p = Float64.(rand(rng, 1:R, n)); w = zeros(Float64,d,n)
    w[1,:] = Float64.(rand(rng, 1:R, n))
    for k in 2:d
        w[k,:] = Float64.(clamp.(round.(Int, R .- corr .* w[1,:] .+ (1-corr) .* rand(rng,1:R,n) .+ 0.2*randn(rng,n).*R), 1, R))
    end
    C = [floor(tight*sum(w[k,:])) for k in 1:d]; MDKP(p,w,C)
end
feasible(inst::MDKP,x)=all(sum(inst.w[k,i] for i in eachindex(x) if x[i]) <= inst.C[k]+1e-9 for k in 1:ndims_m(inst))
value(inst::MDKP,x)=sum(inst.p[i] for i in eachindex(x) if x[i])
function exact_mdkp2(inst::MDKP)
    d=ndims_m(inst); @assert d==2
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
toyoda(inst)=begin n=nitems(inst); d=ndims_m(inst); u=[sum(inst.w[k,:])/inst.C[k] for k in 1:d]; u./=(norm(u)+1e-9);
    [inst.p[i]/(dot(u,[inst.w[k,i]/inst.C[k] for k in 1:d])+1e-9) for i in 1:n] end
scalar_s(inst)=[inst.p[i]/(sum(inst.w[k,i]/inst.C[k] for k in 1:ndims_m(inst))+1e-9) for i in 1:nitems(inst)]
function repair!(inst,x)
    while !feasible(inst,x)
        cand=[i for i in eachindex(x) if x[i]]; isempty(cand)&&break
        j=cand[argmin([inst.p[i]/(sum(inst.w[k,i]/inst.C[k] for k in 1:ndims_m(inst))+1e-9) for i in cand])]
        x[j]=false
    end
end
function fill!(inst,x,ord)
    for i in ord; if !x[i]; x[i]=true; feasible(inst,x)||(x[i]=false); end; end
end
function polish3!(inst,x)
    n=nitems(inst); d=ndims_m(inst); improved=true; passes=0
    while improved && passes<2
        improved=false; passes+=1
        for i in 1:n; x[i]||continue; x[i]=false
            rem=[inst.C[k]-sum(inst.w[k,j] for j in 1:n if x[j]) for k in 1:d]
            bestgain=0.0; bj=0; bk=0
            for j in 1:n-1
                (j==i||x[j]) && continue; any(inst.w[k,j]>rem[k]+1e-9 for k in 1:d) && continue
                for kk in j+1:n
                    (kk==i||x[kk]) && continue
                    any(inst.w[k,j]+inst.w[k,kk]>rem[k]+1e-9 for k in 1:d) && continue
                    gain=inst.p[j]+inst.p[kk]-inst.p[i]
                    if gain>bestgain; bestgain=gain; bj=j; bk=kk; end
                end
            end
            if bestgain>1e-9; x[bj]=true; x[bk]=true; improved=true; else x[i]=true; end
        end
    end
end
function solve_order(inst,ord;B=4)
    n=nitems(inst); x0=falses(n)
    for i in ord; x0[i]=true; feasible(inst,x0)||(x0[i]=false); end
    repair!(inst,x0); fill!(inst,x0,ord)
    bidx=1; x=falses(n)
    for (k,i) in enumerate(ord); x[i]=true; if !feasible(inst,x); x[i]=false; bidx=k; break; end; bidx=k; end
    window=ord[max(1,bidx-B):min(n,bidx+B-1)]
    bestv=value(inst,x0)
    for mask in 0:(2^B-1)
        x=copy(x0)
        for (t,i) in enumerate(window[1:min(B,length(window))]); x[i]=((mask>>(t-1))&1)==1; end
        repair!(inst,x); fill!(inst,x,ord); polish3!(inst,x)
        v=value(inst,x); if v>bestv; bestv=v; end
    end
    bestv
end

# --- Improved Rips/NTK MDKP: Hodge-guided swap solver ---
function mdkp_features(inst)
    n=nitems(inst); d=ndims_m(inst); F=zeros(6+2*d,n)
    ratios=scalar_s(inst); mr=maximum(ratios)+1e-9; mp=maximum(inst.p)+1e-9
    toy=toyoda(inst); mt=maximum(toy)+1e-9
    for i in 1:n
        wr=[inst.w[k,i]/inst.C[k] for k in 1:d]; sr=sum(wr)
        F[1,i]=inst.p[i]/mp; F[2,i]=sr/d; F[3,i]=maximum(wr); F[4,i]=minimum(wr)
        F[5,i]=maximum(wr)-minimum(wr); F[6,i]=toy[i]/mt
        for k in 1:d
            F[6+k,i]=wr[k]
            F[6+d+k,i]=(inst.p[i]/(inst.w[k,i]+1e-9))/(maximum(inst.p ./ (inst.w[k,:].+1e-9))+1e-9)
        end
    end
    F
end

function hodge_conflict_scores(net,inst,cand,solmask)
    X=mdkp_features(inst)[:,cand]
    _,_,logits,Phi = RipsHomotopyKnapsack.forward_and_tangent(net,X)
    pscore = 1.0 ./ (1.0 .+ exp.(-vec(logits)))
    M=size(Phi,2); mu=mean(Phi,dims=2); Pc=Phi.-mu
    norms=sqrt.(sum(Pc.^2,dims=1)); norms.=max.(norms,1e-9); Ph=Pc./norms
    Gm=clamp.(Ph'*Ph,-1,1); Dm=max.(0.0,2.0.-2.0.*Gm)
    vals=Float64[]; for j in 1:M, i in 1:j-1; push!(vals,sqrt(Dm[i,j])); end
    eps = isempty(vals) ? 0.75 : quantile(vals,0.50); eps2=eps*eps
    d=ndims_m(inst)
    edges=Tuple{Int,Int}[]; omega=Float64[]
    for j in 1:M, i in 1:j-1
        Dm[i,j] <= eps2 || continue
        ii=cand[i]; jj=cand[j]
        # conflict: both selected or both attractive but jointly overload any constraint
        clash=0.0
        for k in 1:d
            remk=inst.C[k]-sum(inst.w[k,c] for c in cand if solmask[findfirst(==(c),cand)]>0.5) # rough
            clash += max(0.0,(inst.w[k,ii]+inst.w[k,jj]-0.5*inst.C[k])/(0.5*inst.C[k]+1e-9))
        end
        clash/=d
        # orientation: prefer keeping higher-profit/lower-tightness item
        si = pscore[i]; sj=pscore[j]
        # frustration if one in solution one out but close
        in_i = solmask[i]>0.5; in_j = solmask[j]>0.5
        sign = (in_i==in_j) ? (sj-si) : (in_j ? 1.0 : -1.0)
        push!(edges,(i,j)); push!(omega, exp(-Dm[i,j]/(eps2+1e-9))*(1+clash)*sign)
    end
    mE=length(edges); h=zeros(M); dH=zeros(M)
    if mE==0; return pscore,h,dH; end
    B1=zeros(M,mE); for (e,(i,j)) in enumerate(edges); B1[i,e]=-1; B1[j,e]=1; end
    edge_index=Dict((i,j)=>e for (e,(i,j)) in enumerate(edges))
    tris=Tuple{Int,Int,Int}[]
    for j in 1:M, i in 1:j-1, k in j+1:M
        haskey(edge_index,(i,j)) && haskey(edge_index,(j,k)) && haskey(edge_index,(i,k)) || continue
        ii=cand[i]; jj=cand[j]; kk=cand[k]
        overload=any(inst.w[c,ii]+inst.w[c,jj]+inst.w[c,kk] > 0.75*inst.C[c] for c in 1:d)
        overload && push!(tris,(i,j,k))
    end
    mT=length(tris); B2=zeros(mE,mT)
    for (t,(i,j,k)) in enumerate(tris)
        eij=edge_index[(i,j)]; ejk=edge_index[(j,k)]; eik=edge_index[(i,k)]
        B2[eij,t]=1; B2[ejk,t]=1; B2[eik,t]=-1
    end
    L1=B1'*B1 + B2*B2'; xsol=(L1+0.25I)\omega; harm=0.25*xsol
    h=abs.(B1)*abs.(harm); dH=B1*harm
    if maximum(h)>0; h./=maximum(h); end
    if maximum(abs.(dH))>0; dH./=maximum(abs.(dH)); end
    pscore,h,dH
end

function solve_ripsntk_mdkp(inst,net;B=4)
    n=nitems(inst); d=ndims_m(inst)
    base=toyoda(inst); ord0=sortperm(base,rev=true)
    # initial feasible
    x=falses(n); for i in ord0; x[i]=true; feasible(inst,x)||(x[i]=false); end
    repair!(inst,x); fill!(inst,x,ord0); polish3!(inst,x)
    bestv=value(inst,x); bestx=copy(x)
    # candidate set around break
    bidx=1; xt=falses(n); for (k,i) in enumerate(ord0); xt[i]=true; if !feasible(inst,xt); xt[i]=false; bidx=k; break; end; bidx=k; end
    cand=ord0[max(1,bidx-12):min(n,bidx+12)]
    # a few Hodge-guided swap rounds
    for round in 1:3
        solmask=[x[i] ? 1.0 : 0.0 for i in cand]
        pscore,hscore,dscore = hodge_conflict_scores(net,inst,cand,solmask)
        # score items for inclusion
        rankscore=zeros(n)
        for i in 1:n; rankscore[i]=base[i]/(maximum(base)+1e-9); end
        for (t,i) in enumerate(cand)
            tightpen=sum((inst.w[k,i]/inst.C[k]) for k in 1:d)/d
            rankscore[i] = 0.45*rankscore[i] + 0.35*pscore[t] + 0.15*hscore[t] - 0.20*dscore[t] - 0.10*tightpen
        end
        ord = sortperm(rankscore,rev=true)
        v = solve_order(inst,ord;B=B)
        # reconstruct best solution for that order
        x2=falses(n); for i in ord; x2[i]=true; feasible(inst,x2)||(x2[i]=false); end
        repair!(inst,x2); fill!(inst,x2,ord)
        bidx2=1; xt=falses(n); for (k,i) in enumerate(ord); xt[i]=true; if !feasible(inst,xt); xt[i]=false; bidx2=k; break; end; bidx2=k; end
        window=ord[max(1,bidx2-B):min(n,bidx2+B-1)]
        for mask in 0:(2^B-1)
            xt=copy(x2); for (t,i) in enumerate(window[1:min(B,length(window))]); xt[i]=((mask>>(t-1))&1)==1; end
            repair!(inst,xt); fill!(inst,xt,ord); polish3!(inst,xt)
            vv=value(inst,xt); if vv>bestv; bestv=vv; bestx=copy(xt); x=copy(xt); end
        end
    end
    bestv,bestx
end

# train
rng=MersenneTwister(2026)
net = RipsOrthogonalNet(rng,10,24)
Xtr=zeros(10,0); ytr=Float64[]
for _ in 1:60
    inst=gen_mdkp(rng,24,2;R=80); _,xsol=exact_mdkp2(inst)
    global Xtr = hcat(Xtr,mdkp_features(inst)); append!(ytr,Float64.(xsol))
end
RipsHomotopyKnapsack.train_rips_ann!(net,Xtr,ytr; epochs=60, mu_1=0.25, mu_2=0.05)
println("trained")

for n in (30,40)
    g_ms=[]; g_ty=[]; g_r=[]
    for t in 1:40
        inst=gen_mdkp(rng,n,2;R=100); opt,_=exact_mdkp2(inst)
        vms=solve_order(inst,sortperm(scalar_s(inst),rev=true);B=4)
        vty=solve_order(inst,sortperm(toyoda(inst),rev=true);B=4)
        vr,_=solve_ripsntk_mdkp(inst,net;B=4)
        push!(g_ms,100*(opt-vms)/opt); push!(g_ty,100*(opt-vty)/opt); push!(g_r,100*(opt-vr)/opt)
    end
    @printf("n=%2d | scalar gap=%.3f%% (max %.3f%%) | Toyoda gap=%.3f%% (max %.3f%%) | RipsNTK-Hodge-MDKP gap=%.3f%% (max %.3f%%)\n",
        n, mean(g_ms),maximum(g_ms), mean(g_ty),maximum(g_ty), mean(g_r),maximum(g_r))
end
