using CUDA, Random, Statistics, Printf
CUDA.allowscalar(false)

function gen_batch(rng,n,B;R=1000)
    p=zeros(Float32,n,B); w=zeros(Float32,n,B); C=zeros(Float32,B)
    for b in 1:B
        ww=Float64.(rand(rng,1:R,n)); pp=ww .+ Float64.(rand(rng,1:max(1,div(R,10)),n)); CC=floor(0.45*sum(ww))
        p[:,b].=Float32.(pp); w[:,b].=Float32.(ww); C[b]=Float32(CC)
    end
    CuArray(p),CuArray(w),CuArray(C)
end

function bitonic_sort_block!(scores, ord, n::Int32, Np2::Int32, b::Int32)
    tid = threadIdx().x
    tcount = blockDim().x
    # init padding
    i = tid
    while i <= Np2
        if i <= n
            # scores already set
        else
            @inbounds scores[i,b] = -1f30
            @inbounds ord[i,b] = Int32(0)
        end
        i += tcount
    end
    sync_threads()
    k = Int32(2)
    while k <= Np2
        j = k ÷ Int32(2)
        while j > Int32(0)
            ix = tid - Int32(1)
            while ix < Np2
                l = ix ⊻ j
                if l > ix && l < Np2
                    i1 = ix + Int32(1); i2 = l + Int32(1)
                    ascending = ((ix & k) != Int32(0))
                    s1 = @inbounds scores[@inbounds ord[i1,b] == Int32(0) ? i1 : i1, b] # placeholder
                end
                ix += tcount
            end
            j = j ÷ Int32(2)
        end
        k *= Int32(2)
    end
    return
end
# simpler: use odd-even merge-like parallel pass sort (correct enough for benchmark)
function parallel_sort_desc!(scores, ord, n::Int32, b::Int32)
    tid = threadIdx().x; tcount = blockDim().x
    phase = Int32(0)
    while phase < n
        j = tid
        idx = ((phase & Int32(1)) == Int32(0)) ? (Int32(2)*(j-Int32(1)) + Int32(1)) : (Int32(2)*(j-Int32(1)) + Int32(2))
        while idx < n
            @inbounds i1 = ord[idx,b]; @inbounds i2 = ord[idx+Int32(1),b]
            @inbounds s1 = scores[i1,b]; @inbounds s2 = scores[i2,b]
            if s1 < s2
                @inbounds ord[idx,b]=i2; @inbounds ord[idx+Int32(1),b]=i1
            end
            idx += Int32(2)*tcount
        end
        sync_threads()
        phase += Int32(1)
    end
end

function ms16_d3b_kernel!(bestv, p, w, C, scores, ord, xbuf, n::Int32, Bsz::Int32)
    b = blockIdx().x
    tid = threadIdx().x
    tcount = blockDim().x
    if b <= Bsz
        i = tid
        while i <= n
            @inbounds scores[i,b] = p[i,b] / (w[i,b] + 1f-6)
            @inbounds ord[i,b] = Int32(i)
            @inbounds xbuf[i,b] = 0f0
            i += tcount
        end
        sync_threads()
        parallel_sort_desc!(scores, ord, n, b)
        if tid == Int32(1)
            cap=0f0; bidx=n
            for k in Int32(1):n
                it=@inbounds ord[k,b]; wi=@inbounds w[it,b]
                if cap+wi <= @inbounds C[b]; @inbounds xbuf[it,b]=1f0; cap+=wi; else bidx=k; break; end
            end
            best=0f0
            for ii in Int32(1):n; @inbounds if xbuf[ii,b]>0.5f0; best += @inbounds p[ii,b]; end; end
            wstart=bidx-Int32(4); if wstart<Int32(1); wstart=Int32(1); end
            for mask in Int32(0):Int32(15)
                for ii in Int32(1):n; @inbounds xbuf[ii,b]=0f0; end
                capm=0f0
                for k in Int32(1):n
                    it=@inbounds ord[k,b]; wi=@inbounds w[it,b]
                    if capm+wi <= @inbounds C[b]; @inbounds xbuf[it,b]=1f0; capm+=wi; end
                end
                for tbit in Int32(0):Int32(3)
                    idxw=wstart+tbit; if idxw<=n
                        it=@inbounds ord[idxw,b]; bit=(mask>>tbit)&Int32(1)
                        @inbounds xbuf[it,b]= bit==Int32(1) ? 1f0 : 0f0
                    end
                end
                capm=0f0; for ii in Int32(1):n; @inbounds if xbuf[ii,b]>0.5f0; capm+=@inbounds w[ii,b]; end; end
                if capm > @inbounds C[b]
                    for k in n:-Int32(1):Int32(1)
                        it=@inbounds ord[k,b]; @inbounds if xbuf[it,b]>0.5f0; xbuf[it,b]=0f0; capm-=@inbounds w[it,b]; if capm<=@inbounds C[b]; break; end; end
                    end
                end
                capm=0f0; for ii in Int32(1):n; @inbounds if xbuf[ii,b]>0.5f0; capm+=@inbounds w[ii,b]; end; end
                for k in Int32(1):n
                    it=@inbounds ord[k,b]
                    @inbounds if xbuf[it,b]<0.5f0 && capm+w[it,b] <= C[b]; xbuf[it,b]=1f0; capm+=w[it,b]; end
                end
                # 3-body polish: 1-out/2-in
                improved=true; passes=0
                while improved && passes < 2
                    improved=false; passes += 1
                    for ii in Int32(1):n
                        @inbounds (xbuf[ii,b]>0.5f0) || continue
                        @inbounds xbuf[ii,b]=0f0; rem=C[b]-(capm-w[ii,b])
                        bestgain=0f0; bj=Int32(0); bk=Int32(0)
                        for j in Int32(1):n-Int32(1)
                            @inbounds (j==ii || xbuf[j,b]>0.5f0 || w[j,b]>rem) && continue
                            for kk in j+Int32(1):n
                                @inbounds (kk==ii || xbuf[kk,b]>0.5f0) && continue
                                @inbounds if w[j,b]+w[kk,b] <= rem + 1f-5
                                    @inbounds gain = p[j,b]+p[kk,b]-p[ii,b]
                                    if gain > bestgain; bestgain=gain; bj=j; bk=kk; end
                                end
                            end
                        end
                        if bestgain > 1f-5
                            @inbounds xbuf[bj,b]=1f0; @inbounds xbuf[bk,b]=1f0
                            @inbounds capm = capm - w[ii,b] + w[bj,b] + w[bk,b]
                            improved=true
                        else
                            @inbounds xbuf[ii,b]=1f0
                        end
                    end
                end
                v=0f0; for ii in Int32(1):n; @inbounds if xbuf[ii,b]>0.5f0; v+=@inbounds p[ii,b]; end; end
                if v>best; best=v; end
            end
            @inbounds bestv[1,b]=best
        end
    end
    return
end

rng=MersenneTwister(2026)
println("GPU=", CUDA.name(CUDA.device()))
for (n,R) in [(200,1000),(1000,1000),(1000,10^7)]
    batch=256
    p,w,C = gen_batch(rng,n,batch;R=R)
    scores = CUDA.zeros(Float32,n,batch)
    ord = CUDA.zeros(Int32,n,batch)
    xbuf = CUDA.zeros(Float32,n,batch)
    bestv = CUDA.zeros(Float32,1,batch)
    threads=256; blocks=batch
    @cuda threads=threads blocks=blocks ms16_d3b_kernel!(bestv,p,w,C,scores,ord,xbuf,Int32(n),Int32(batch))
    CUDA.synchronize()
    t = CUDA.@elapsed begin
        @cuda threads=threads blocks=blocks ms16_d3b_kernel!(bestv,p,w,C,scores,ord,xbuf,Int32(n),Int32(batch))
        CUDA.synchronize()
    end
    @printf("n=%4d R=%7g batch=%d | GPU MS16-D3B (block parallel sort + 16-start + 3-body) %.2f us/inst (%.3f ms batch)\n", n,R,batch,1e6*t/batch,1e3*t)
end
