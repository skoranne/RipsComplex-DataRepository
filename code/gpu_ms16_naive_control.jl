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

function ms16_gpu_kernel!(bestv, p, w, C, ord, xbuf, n::Int32, Bsz::Int32)
    b = (blockIdx().x-Int32(1))*blockDim().x + threadIdx().x
    if b <= Bsz
        @inbounds for i in Int32(1):n; ord[i,b]=i; end
        @inbounds for i in Int32(2):n
            key = ord[i,b]
            keyr = p[key,b]/(w[key,b]+1f-6)
            j=i-Int32(1)
            while j>=Int32(1)
                oj=ord[j,b]; orr=p[oj,b]/(w[oj,b]+1f-6)
                if orr < keyr
                    ord[j+Int32(1),b]=oj; j-=Int32(1)
                else
                    break
                end
            end
            ord[j+Int32(1),b]=key
        end
        @inbounds for i in Int32(1):n; xbuf[i,b]=0f0; end
        cap=0f0
        @inbounds for k in Int32(1):n
            i=ord[k,b]; wi=w[i,b]
            if cap+wi <= C[b]; xbuf[i,b]=1f0; cap+=wi; end
        end
        v=0f0; @inbounds for i in Int32(1):n; if xbuf[i,b]>0.5f0; v+=p[i,b]; end; end
        best = v
        bidx = Int32(1)
        cap2=0f0
        @inbounds for k in Int32(1):n
            i=ord[k,b]; if cap2+w[i,b] <= C[b]; cap2+=w[i,b]; bidx=k; else bidx=k; break; end
        end
        wstart = bidx-Int32(4); if wstart < Int32(1); wstart=Int32(1); end
        for mask in Int32(0):Int32(15)
            @inbounds for i in Int32(1):n; xbuf[i,b]=0f0; end
            capm=0f0
            @inbounds for k in Int32(1):n
                i=ord[k,b]; wi=w[i,b]
                if capm+wi <= C[b]; xbuf[i,b]=1f0; capm+=wi; end
            end
            for t in Int32(0):Int32(3)
                idx = wstart+t; if idx<=n
                    it = ord[idx,b]; bit = (mask >> t) & Int32(1)
                    xbuf[it,b] = bit==Int32(1) ? 1f0 : 0f0
                end
            end
            capm=0f0; @inbounds for i in Int32(1):n; if xbuf[i,b]>0.5f0; capm+=w[i,b]; end; end
            if capm > C[b]
                for k in n:-Int32(1):Int32(1)
                    i=ord[k,b]
                    if xbuf[i,b]>0.5f0; xbuf[i,b]=0f0; capm-=w[i,b]; if capm<=C[b]; break; end; end
                end
            end
            capm=0f0; @inbounds for i in Int32(1):n; if xbuf[i,b]>0.5f0; capm+=w[i,b]; end; end
            @inbounds for k in Int32(1):n
                i=ord[k,b]
                if xbuf[i,b]<0.5f0 && capm+w[i,b] <= C[b]; xbuf[i,b]=1f0; capm+=w[i,b]; end
            end
            for i in Int32(1):n
                if xbuf[i,b]>0.5f0
                    xbuf[i,b]=0f0; rem2=C[b]-(capm-w[i,b])
                    bestj=Int32(0); bestgain=0f0
                    for j in Int32(1):n
                        if xbuf[j,b]<0.5f0 && w[j,b]<=rem2
                            gain=p[j,b]-p[i,b]
                            if gain>bestgain; bestgain=gain; bestj=j; end
                        end
                    end
                    if bestj>Int32(0); xbuf[bestj,b]=1f0; capm=capm-w[i,b]+w[bestj,b]; else xbuf[i,b]=1f0; end
                end
            end
            v=0f0; @inbounds for i in Int32(1):n; if xbuf[i,b]>0.5f0; v+=p[i,b]; end; end
            if v>best; best=v; end
        end
        bestv[1,b]=best
    end
    return
end

rng=MersenneTwister(2026)
println("GPU=", CUDA.name(CUDA.device()))
for (n,R) in [(1000,1000),(1000,10^7)]
    batch=256
    p,w,C = gen_batch(rng,n,batch;R=R)
    ord = CUDA.zeros(Int32,n,batch)
    xbuf = CUDA.zeros(Float32,n,batch)
    bestv = CUDA.zeros(Float32,1,batch)
    threads=64; blocks=cld(batch,threads)
    @cuda threads=threads blocks=blocks ms16_gpu_kernel!(bestv,p,w,C,ord,xbuf,Int32(n),Int32(batch))
    CUDA.synchronize()
    t = CUDA.@elapsed begin
        @cuda threads=threads blocks=blocks ms16_gpu_kernel!(bestv,p,w,C,ord,xbuf,Int32(n),Int32(batch))
        CUDA.synchronize()
    end
    @printf("n=%d R=%g batch=%d | GPU MS16-D1Sw baseline kernel %.2f us/inst (%.3f ms batch)\n", n,R,batch,1e6*t/batch,1e3*t)
end
