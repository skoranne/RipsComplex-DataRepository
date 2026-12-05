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

function ms16_block_kernel!(bestv, p, w, C, scores, ord, xbuf, n::Int32, Bsz::Int32)
    b = blockIdx().x
    tid = threadIdx().x
    tcount = blockDim().x
    if b <= Bsz
        # init scores and ord
        i = tid
        while i <= n
            @inbounds scores[i,b] = p[i,b] / (w[i,b] + 1f-6)
            @inbounds ord[i,b] = Int32(i)
            @inbounds xbuf[i,b] = 0f0
            i += tcount
        end
        sync_threads()
        # odd-even transposition sort (descending by score)
        phase = Int32(0)
        while phase < n
            j = tid
            # even phase / odd phase
            if (phase & Int32(1)) == Int32(0)
                idx = Int32(2)*(j-Int32(1)) + Int32(1) # 1-based pair start
            else
                idx = Int32(2)*(j-Int32(1)) + Int32(2)
            end
            while idx < n
                i1 = ord[idx,b]; i2 = ord[idx+Int32(1),b]
                s1 = scores[i1,b]; s2 = scores[i2,b]
                if s1 < s2
                    ord[idx,b]=i2; ord[idx+Int32(1),b]=i1
                end
                idx += Int32(2)*tcount
            end
            sync_threads()
            phase += Int32(1)
        end
        # Dantzig
        if tid == Int32(1)
            cap=0f0; bidx=n
            for k in Int32(1):n
                it=ord[k,b]; wi=w[it,b]
                if cap+wi <= C[b]; xbuf[it,b]=1f0; cap+=wi; else bidx=k; break; end
            end
            best=0f0
            for ii in Int32(1):n; if xbuf[ii,b]>0.5f0; best += p[ii,b]; end; end
            wstart=bidx-Int32(4); if wstart<Int32(1); wstart=Int32(1); end
            for mask in Int32(0):Int32(15)
                # reset to Dantzig
                for ii in Int32(1):n; xbuf[ii,b]=0f0; end
                capm=0f0
                for k in Int32(1):n
                    it=ord[k,b]; wi=w[it,b]
                    if capm+wi <= C[b]; xbuf[it,b]=1f0; capm+=wi; end
                end
                for t in Int32(0):Int32(3)
                    idxw=wstart+t; if idxw<=n
                        it=ord[idxw,b]; bit=(mask>>t)&Int32(1)
                        xbuf[it,b]= bit==Int32(1) ? 1f0 : 0f0
                    end
                end
                capm=0f0; for ii in Int32(1):n; if xbuf[ii,b]>0.5f0; capm+=w[ii,b]; end; end
                if capm > C[b]
                    for k in n:-Int32(1):Int32(1)
                        it=ord[k,b]; if xbuf[it,b]>0.5f0; xbuf[it,b]=0f0; capm-=w[it,b]; if capm<=C[b]; break; end; end
                    end
                end
                capm=0f0; for ii in Int32(1):n; if xbuf[ii,b]>0.5f0; capm+=w[ii,b]; end; end
                for k in Int32(1):n
                    it=ord[k,b]; if xbuf[it,b]<0.5f0 && capm+w[it,b]<=C[b]; xbuf[it,b]=1f0; capm+=w[it,b]; end
                end
                # 1-out/1-in polish
                for ii in Int32(1):n
                    if xbuf[ii,b]>0.5f0
                        xbuf[ii,b]=0f0; rem2=C[b]-(capm-w[ii,b])
                        bestj=Int32(0); bestgain=0f0
                        for j in Int32(1):n
                            if xbuf[j,b]<0.5f0 && w[j,b]<=rem2
                                gain=p[j,b]-p[ii,b]
                                if gain>bestgain; bestgain=gain; bestj=j; end
                            end
                        end
                        if bestj>Int32(0); xbuf[bestj,b]=1f0; capm=capm-w[ii,b]+w[bestj,b]; else xbuf[ii,b]=1f0; end
                    end
                end
                v=0f0; for ii in Int32(1):n; if xbuf[ii,b]>0.5f0; v+=p[ii,b]; end; end
                if v>best; best=v; end
            end
            bestv[1,b]=best
        end
    end
    return
end

rng=MersenneTwister(2026)
println("GPU=", CUDA.name(CUDA.device()))
for (n,R) in [(1000,1000),(1000,10^7)]
    batch=256
    p,w,C = gen_batch(rng,n,batch;R=R)
    scores = CUDA.zeros(Float32,n,batch)
    ord = CUDA.zeros(Int32,n,batch)
    xbuf = CUDA.zeros(Float32,n,batch)
    bestv = CUDA.zeros(Float32,1,batch)
    threads=256; blocks=batch
    @cuda threads=threads blocks=blocks ms16_block_kernel!(bestv,p,w,C,scores,ord,xbuf,Int32(n),Int32(batch))
    CUDA.synchronize()
    t = CUDA.@elapsed begin
        @cuda threads=threads blocks=blocks ms16_block_kernel!(bestv,p,w,C,scores,ord,xbuf,Int32(n),Int32(batch))
        CUDA.synchronize()
    end
    @printf("n=%d R=%g batch=%d | GPU MS16 block (parallel sort, serial polish) %.2f us/inst (%.3f ms batch)\n", n,R,batch,1e6*t/batch,1e3*t)
end
