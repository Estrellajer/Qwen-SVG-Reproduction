#!/usr/bin/env python3
"""WORLD-JS research codec: 16 kHz, 32 spectral bands, Python and Node synthesis."""
from __future__ import annotations

import hashlib
import math
import re
import subprocess
from typing import Any

import numpy as np

SR = 16000
HOP = 320
WIN = 640
NFFT = 512
HALF_N = NFFT // 2
NUM_BANDS = 32
NUM_AP = 5
LEVEL_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
LEVEL_INDEX = {ch: idx for idx, ch in enumerate(LEVEL_CHARS)}
DB_FLOOR = -102.0
DB_STEP = 1.5
SIL_DB = -112.0

AP_CENTERS = np.array([250.0, 900.0, 2200.0, 4200.0, 7000.0], dtype=np.float64)
AP_MAP = np.array([0.01, 0.04, 0.09, 0.16, 0.25, 0.36, 0.49, 0.64, 0.81, 1.0], dtype=np.float64)


def _make_erb_centers() -> np.ndarray:
    e_min = 21.4 * math.log10(1.0 + 0.00437 * 55.0)
    e_max = 21.4 * math.log10(1.0 + 0.00437 * 7800.0)
    es = np.linspace(e_min, e_max, NUM_BANDS)
    return (10.0 ** (es / 21.4) - 1.0) / 0.00437


CENTERS = _make_erb_centers()
LOG_CENTERS = np.log(CENTERS)
FREQS = np.fft.rfftfreq(NFFT, d=1.0 / SR)
LOG_FREQS = np.log(np.maximum(FREQS, CENTERS[0]))

WORLDJS_BLOCK_RE = re.compile(r'<worldjs\s+(samples|tail)="([0-9]+)"(?:\s+hop="([0-9]+)")?>\s*([\s\S]*?)\s*</worldjs>')
WORLDJS_HDR_RE = re.compile(r"^@([a-z0-9_]+)\s+([0-9]+)$")
WORLDJS_SIL_RE = re.compile(r"^_(?:~([2-9]|[1-9][0-9]))?$")
WORLDJS_FRM_RE = re.compile(r"^([0-9]{1,4})\s+([0-9]{5})\s+([0-9A-Za-z]{32})(?:~([2-9]|[1-9][0-9]))?$")

# Standalone ~148-line pure JavaScript causal minimum-phase pitch-synchronous vocoder.
WORLDJS_SYNTH_JS = r"""
const WJ_CHARS="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const WJ_APC=[250,900,2200,4200,7000],WJ_APMAP=[0.01,0.04,0.09,0.16,0.25,0.36,0.49,0.64,0.81,1];
function wjFft(re,im,inv){
 const n=re.length;
 for(let i=1,j=0;i<n;i++){
  let bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;
  if(i<j){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t;}
 }
 const sgn=inv?2*Math.PI:-2*Math.PI;
 for(let len=2;len<=n;len<<=1){
  const ang=sgn/len,wlenR=Math.cos(ang),wlenI=Math.sin(ang),half=len>>1;
  for(let i=0;i<n;i+=len){
   let wr=1,wi=0;
   for(let k=0;k<half;k++){
    const u=i+k,v=u+half,vr=re[v]*wr-im[v]*wi,vi=re[v]*wi+im[v]*wr;
    re[v]=re[u]-vr;im[v]=im[u]-vi;re[u]+=vr;im[u]+=vi;
    const nw=wr*wlenR-wi*wlenI;wi=wr*wlenI+wi*wlenR;wr=nw;
   }
  }
 }
 if(inv){const sc=1/n;for(let i=0;i<n;i++){re[i]*=sc;im[i]*=sc;}}
}
function synthesizeWorldJs(code){
 const m=code.match(/<worldjs\s+(samples|tail)="([0-9]+)"(?:\s+hop="([0-9]+)")?>([\s\S]*?)<\/worldjs>/);
 if(!m)throw Error("missing <worldjs>");
 const hdrKind=m[1],hdrVal=+m[2],H=m[3]?+m[3]:320,SR=16000,N=512,HN=256,NB=32,NAP=5;
 if(H!==320&&H!==640)throw Error("bad hop "+H);
 const lines=m[4].split(/\r?\n/).map(s=>s.trim()).filter(s=>s&&!s.startsWith("#"));
 const frames=[];
 let hasActive=false;
 for(let i=0;i<lines.length;){
  const hm=lines[i++].match(/^@([a-z0-9_]+)\s+([0-9]+)$/);
  if(!hm)throw Error("expected @seg header");
  const sname=hm[1],span=+hm[2];
  if(!(span>=1&&span<=600))throw Error("bad span");
  if(sname==="sil"&&i<lines.length&&lines[i]==="_"&&(span===1||i+1===lines.length||lines[i+1].startsWith("@"))){
   i++;for(let k=0;k<span;k++)frames.push([0,null,null]);continue;
  }
  for(let k=0;k<span;){
   if(i>=lines.length)throw Error("truncated segment");
   const fl=lines[i++],sm=fl.match(/^_(?:~([2-9]|[1-9][0-9]))?$/);
   if(sm){
    const rep=sm[1]?+sm[1]:1;if(k+rep>span)throw Error("rle exceeds span");
    for(let r=0;r<rep;r++)frames.push([0,null,null]);k+=rep;continue;
   }
   const fm=fl.match(/^([0-9]{1,4})\s+([0-9]{5})\s+([0-9A-Za-z]{32})(?:~([2-9]|[1-9][0-9]))?$/);
   if(!fm)throw Error("bad frame: "+fl);
   const f02=+fm[1],rep=fm[4]?+fm[4]:1;
   if(k+rep>span)throw Error("rle exceeds span");
   if(!(f02===0||(f02>=110&&f02<=1120)))throw Error("out-of-domain f0x2 "+f02);
   const ap=new Float64Array(NAP),env=new Float64Array(NB);
   for(let a=0;a<NAP;a++)ap[a]=WJ_APMAP[fm[2].charCodeAt(a)-48];
   let nz=false;
   for(let b=0;b<NB;b++){
    const idx=WJ_CHARS.indexOf(fm[3][b]);if(idx<0)throw Error("bad level char");
    if(idx>0){nz=true;env[b]=-102+idx*1.5;}else env[b]=-112;
   }
   if(!nz)throw Error("empty non-underscore frame");
   hasActive=true;
   for(let r=0;r<rep;r++)frames.push([f02*0.5,ap,env]);
   k+=rep;
  }
 }
 if(!hasActive)throw Error("all frames silent");
 const expected=frames.length,minF=H===640?4:6,maxF=H===640?360:720;
 if(!(expected>=minF&&expected<=maxF))throw Error("bad frame count "+expected);
 const samples=hdrKind==="samples"?hdrVal:(expected-2)*H+hdrVal;
 if(hdrKind==="samples"&&Math.floor((samples+H-1)/H)+1!==expected)throw Error("samples mismatch");
 if(hdrKind!=="samples"&&!(hdrVal>=1&&hdrVal<=H))throw Error("bad tail "+hdrVal);
 if(!(samples>=1200&&samples<=230400))throw Error("bad samples "+samples);
 const logC=new Float64Array(NB),eMin=21.4*Math.log10(1+0.00437*55),eMax=21.4*Math.log10(1+0.00437*7800);
 const c0=(Math.pow(10,eMin/21.4)-1)/0.00437;
 for(let b=0;b<NB;b++)logC[b]=Math.log((Math.pow(10,(eMin+(eMax-eMin)*b/(NB-1))/21.4)-1)/0.00437);
 const cIdx=new Int32Array(HN+1),cWt=new Float64Array(HN+1),aIdx=new Int32Array(HN+1),aWt=new Float64Array(HN+1);
 for(let k=0;k<=HN;k++){
  const fk=k*SR/N,lf=Math.log(Math.max(fk,c0));
  let ci=0;while(ci<NB-2&&lf>logC[ci+1])ci++;
  cIdx[k]=ci;cWt[k]=Math.max(0,Math.min(1,(lf-logC[ci])/(logC[ci+1]-logC[ci])));
  let ai=0;while(ai<NAP-2&&fk>WJ_APC[ai+1])ai++;
  aIdx[k]=ai;aWt[k]=Math.max(0,Math.min(1,(fk-WJ_APC[ai])/(WJ_APC[ai+1]-WJ_APC[ai])));
 }
 const taper=new Float64Array(N);
 for(let n=0;n<N;n++)taper[n]=n<HN?1:0.5*(1+Math.cos(Math.PI*(n-HN)/HN));
 const out=new Float64Array((expected+2)*H);
 const cre=new Float64Array(N),cim=new Float64Array(N),hr=new Float64Array(HN+1),hi=new Float64Array(HN+1);
 const xr=new Float64Array(N),xi=new Float64Array(N),nr=new Float64Array(N),ni=new Float64Array(N);
 const ldb32=new Float64Array(NB),ap5=new Float64Array(NAP),ap257=new Float64Array(HN+1);
 let seed=2463534242>>>0;
 function rnd(){seed^=(seed<<13)>>>0;seed^=seed>>>17;seed^=(seed<<5)>>>0;return((seed>>>0)/2147483648)-1;}
 const ln10_20=Math.LN10/20;
 let tCur=H/2;
 while(tCur<samples+H/2){
  const fm=Math.max(0,Math.min(expected-1.001,(tCur-H/2)/H)),m0=Math.floor(fm),u=fm-m0,m1=Math.min(expected-1,m0+1);
  const fA=frames[m0],fB=frames[m1],fa=fA[0],fb=fB[0];
  let f0=200,voiced=false;
  if(fa>0&&fb>0){f0=fa+(fb-fa)*u;voiced=true;}
  else if(fa>0&&u<0.5){f0=fa;voiced=true;}
  else if(fb>0&&u>=0.5){f0=fb;voiced=true;}
  const T0=voiced?SR/f0:80,eA=fA[2],eB=fB[2],aA=fA[1],aB=fB[1];
  let maxLdb=-112;
  for(let b=0;b<NB;b++){const v=(1-u)*(eA?eA[b]:-112)+u*(eB?eB[b]:-112);ldb32[b]=v;if(v>maxLdb)maxLdb=v;}
  if(maxLdb<=-107){tCur+=T0;continue;}
  for(let a=0;a<NAP;a++)ap5[a]=voiced?(1-u)*(aA?aA[a]:1)+u*(aB?aB[a]:1):1;
  for(let k=0;k<=HN;k++){
   const ci=cIdx[k],cw=cWt[k],lm=((1-cw)*ldb32[ci]+cw*ldb32[ci+1])*ln10_20;
   cre[k]=lm;cim[k]=0;if(k>0&&k<HN){cre[N-k]=lm;cim[N-k]=0;}
   const ai=aIdx[k],aw=aWt[k];ap257[k]=(1-aw)*ap5[ai]+aw*ap5[ai+1];
  }
  wjFft(cre,cim,true);
  for(let k=1;k<HN;k++){cre[k]*=2;cim[k]*=2;}
  for(let k=HN+1;k<N;k++){cre[k]=0;cim[k]=0;}
  wjFft(cre,cim,false);
  for(let k=0;k<=HN;k++){const mg=Math.exp(cre[k]);hr[k]=mg*Math.cos(cim[k]);hi[k]=mg*Math.sin(cim[k]);}
  const posI=Math.floor(tCur),frac=tCur-posI,gain=Math.sqrt(T0*HN)*1.60;
  if(voiced){
   for(let k=0;k<=HN;k++){
    const wp=Math.sqrt(Math.max(0,1-ap257[k]*ap257[k])),ang=-2*Math.PI*k*frac/N,cs=Math.cos(ang),sn=Math.sin(ang);
    const rv=(hr[k]*cs-hi[k]*sn)*wp,iv=(hr[k]*sn+hi[k]*cs)*wp;
    xr[k]=rv;xi[k]=(k===0||k===HN)?0:iv;if(k>0&&k<HN){xr[N-k]=rv;xi[N-k]=-iv;}
   }
   wjFft(xr,xi,true);
   if(posI+N<out.length)for(let n=0;n<N;n++)out[posI+n]+=xr[n]*gain*taper[n];
  }
  const Ln=Math.max(32,Math.min(N,Math.round(2*T0)));
  let eSum=0;
  for(let i=0;i<Ln;i++){const v=rnd()*1.7320508*(0.5-0.5*Math.cos(2*Math.PI*(i+0.5)/Ln));nr[i]=v;ni[i]=0;eSum+=v*v;}
  for(let i=Ln;i<N;i++){nr[i]=0;ni[i]=0;}
  const nSc=gain/Math.sqrt(eSum+1e-12);
  for(let i=0;i<Ln;i++)nr[i]*=nSc;
  wjFft(nr,ni,false);
  for(let k=0;k<=HN;k++){
   const ak=ap257[k],hrk=hr[k]*ak,hik=hi[k]*ak,rv=nr[k]*hrk-ni[k]*hik,iv=nr[k]*hik+ni[k]*hrk;
   nr[k]=rv;ni[k]=(k===0||k===HN)?0:iv;if(k>0&&k<HN){nr[N-k]=rv;ni[N-k]=-iv;}
  }
  wjFft(nr,ni,true);
  const stN=Math.max(0,posI-Math.floor(Ln/4));
  if(stN+N<out.length)for(let n=0;n<N;n++)out[stN+n]+=nr[n];
  tCur+=T0;
 }
 const res=new Float32Array(samples);let pk=0;
 for(let i=0;i<samples;i++){res[i]=out[H/2+i];pk=Math.max(pk,Math.abs(res[i]));}
 if(pk>0.99){const sc=0.99/pk;for(let i=0;i<samples;i++)res[i]*=sc;}
 return {rate:SR,samples:res,duration:samples/SR};
}
""".strip()

WORLDJS_JS_SHA = hashlib.sha256(WORLDJS_SYNTH_JS.encode("utf-8")).hexdigest()


def parse_worldjs_frames(code: str) -> tuple[int, int, list[tuple[float, np.ndarray | None, np.ndarray | None]], list[dict[str, Any]]]:
    """Parse `<worldjs>` block strictly into `(samples, hop, frames, segments)`."""
    body_src = code.split("</think>", 1)[1] if "</think>" in code else code
    m = WORLDJS_BLOCK_RE.search(body_src)
    if m is None:
        raise ValueError("missing <worldjs>")
    hdr_kind, hdr_val, hop_s, body = m.group(1), int(m.group(2)), m.group(3), m.group(4)
    hop = int(hop_s) if hop_s else HOP
    if hop not in (320, 640):
        raise ValueError(f"bad hop {hop}")
    lines = [ln.strip() for ln in re.split(r"\r?\n", body) if ln.strip() and not ln.strip().startswith("#")]
    frames: list[tuple[float, np.ndarray | None, np.ndarray | None]] = []
    segs: list[dict[str, Any]] = []
    has_active = False
    i = 0
    while i < len(lines):
        hm = WORLDJS_HDR_RE.match(lines[i])
        if hm is None:
            raise ValueError(f"expected @seg header, got {lines[i]!r}")
        i += 1
        sname, span = hm.group(1), int(hm.group(2))
        if not (1 <= span <= 600):
            raise ValueError(f"bad span {span}")
        start_idx = len(frames)
        if sname == "sil" and i < len(lines) and lines[i] == "_" and (
            span == 1 or i + 1 == len(lines) or lines[i + 1].startswith("@")
        ):
            i += 1
            frames.extend([(0.0, None, None)] * span)
        else:
            k = 0
            while k < span:
                if i >= len(lines):
                    raise ValueError("truncated segment")
                fl = lines[i]
                i += 1
                sm = WORLDJS_SIL_RE.match(fl)
                if sm is not None:
                    rep = int(sm.group(1)) if sm.group(1) else 1
                    if k + rep > span:
                        raise ValueError("rle exceeds span")
                    frames.extend([(0.0, None, None)] * rep)
                    k += rep
                    continue
                fm = WORLDJS_FRM_RE.match(fl)
                if fm is None:
                    raise ValueError(f"bad frame: {fl!r}")
                f02 = int(fm.group(1))
                rep = int(fm.group(4)) if fm.group(4) else 1
                if k + rep > span:
                    raise ValueError("rle exceeds span")
                if not (f02 == 0 or (110 <= f02 <= 1120)):
                    raise ValueError(f"out-of-domain f0x2={f02}")
                ap = np.array([AP_MAP[ord(ch) - 48] for ch in fm.group(2)], dtype=np.float64)
                env = np.full(NUM_BANDS, SIL_DB, dtype=np.float64)
                nz = False
                for b, ch in enumerate(fm.group(3)):
                    idx = LEVEL_INDEX.get(ch, -1)
                    if idx < 0:
                        raise ValueError(f"bad level char {ch!r}")
                    if idx > 0:
                        nz = True
                        env[b] = DB_FLOOR + idx * DB_STEP
                if not nz:
                    raise ValueError("empty non-underscore frame")
                has_active = True
                frames.extend([(f02 * 0.5, ap, env)] * rep)
                k += rep
        segs.append({"label": sname, "start": start_idx, "span": span})
    if not has_active:
        raise ValueError("all frames silent")
    expected = len(frames)
    min_f, max_f = (4, 360) if hop == 640 else (6, 720)
    if not (min_f <= expected <= max_f):
        raise ValueError(f"bad frame count {expected}")
    if hdr_kind == "samples":
        samples = hdr_val
        if (samples + hop - 1) // hop + 1 != expected:
            raise ValueError("samples mismatch")
    else:
        if not (1 <= hdr_val <= hop):
            raise ValueError(f"bad tail {hdr_val}")
        samples = (expected - 2) * hop + hdr_val
    if not (1200 <= samples <= 230400):
        raise ValueError(f"bad samples {samples}")
    return samples, hop, frames, segs


def _synth_worldjs_arrays(
    samples: int,
    hop: int,
    f0s: np.ndarray,
    env_db_mat: np.ndarray,
    ap_val_mat: np.ndarray,
) -> np.ndarray:
    """Bit-matched Python synthesis matching `WORLDJS_SYNTH_JS` identically."""
    expected = len(f0s)
    taper = np.ones(NFFT, dtype=np.float64)
    taper[HALF_N:] = 0.5 * (1.0 + np.cos(math.pi * np.arange(HALF_N) / HALF_N))
    out = np.zeros((expected + 2) * hop, dtype=np.float64)
    k_bins = np.arange(HALF_N + 1, dtype=np.float64)
    ln10_20 = math.log(10.0) / 20.0
    seed = 2463534242

    def rnd() -> float:
        nonlocal seed
        seed ^= (seed << 13) & 0xFFFFFFFF
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xFFFFFFFF
        return (seed / 2147483648.0) - 1.0

    t_cur = float(hop // 2)
    while t_cur < samples + hop / 2.0:
        fm = max(0.0, min(expected - 1.001, (t_cur - hop / 2.0) / float(hop)))
        m0 = int(math.floor(fm))
        u = fm - m0
        m1 = min(expected - 1, m0 + 1)
        fa, fb = float(f0s[m0]), float(f0s[m1])
        if fa > 0.0 and fb > 0.0:
            f0 = fa + (fb - fa) * u
            voiced = True
        elif fa > 0.0 and u < 0.5:
            f0 = fa
            voiced = True
        elif fb > 0.0 and u >= 0.5:
            f0 = fb
            voiced = True
        else:
            f0 = 200.0
            voiced = False

        T0 = SR / f0 if voiced else 80.0
        ldb_32 = (1.0 - u) * env_db_mat[m0] + u * env_db_mat[m1]
        if float(np.max(ldb_32)) <= -107.0:
            t_cur += T0
            continue
        ap_5 = ((1.0 - u) * ap_val_mat[m0] + u * ap_val_mat[m1]) if voiced else np.ones(NUM_AP, dtype=np.float64)

        ldb_257 = np.interp(LOG_FREQS, LOG_CENTERS, ldb_32)
        log_mag = ldb_257 * ln10_20
        ap_257 = np.interp(FREQS, AP_CENTERS, ap_5)

        full_log = np.concatenate([log_mag, log_mag[-2:0:-1]])
        cep = np.fft.ifft(full_log)
        cep[1:HALF_N] *= 2.0
        cep[HALF_N + 1 :] = 0.0
        h_min = np.exp(np.fft.fft(cep)[: HALF_N + 1])

        pos_i = int(math.floor(t_cur))
        frac = t_cur - pos_i
        gain = math.sqrt(T0 * HALF_N) * 1.60

        if voiced:
            w_p = np.sqrt(np.maximum(0.0, 1.0 - ap_257 * ap_257))
            shift = np.exp(-1j * 2.0 * math.pi * k_bins * frac / NFFT)
            spec = h_min * w_p * shift
            spec[0] = complex(spec[0].real, 0.0)
            spec[HALF_N] = complex(spec[HALF_N].real, 0.0)
            imp = np.fft.irfft(spec, NFFT) * gain * taper
            if pos_i + NFFT < len(out):
                out[pos_i : pos_i + NFFT] += imp

        # Exact JS Math.round(2 * T0) == floor(2 * T0 + 0.5) for positive values
        l_n = max(32, min(NFFT, int(math.floor(2.0 * T0 + 0.5))))
        nz = np.empty(l_n, dtype=np.float64)
        for i in range(l_n):
            nz[i] = rnd() * 1.7320508 * (0.5 - 0.5 * math.cos(2.0 * math.pi * (i + 0.5) / l_n))
        e_sum = float(np.dot(nz, nz))
        nz_pad = np.zeros(NFFT, dtype=np.float64)
        nz_pad[:l_n] = nz * (gain / math.sqrt(e_sum + 1e-12))
        nspec = np.fft.rfft(nz_pad, NFFT) * (h_min * ap_257)
        nspec[0] = complex(nspec[0].real, 0.0)
        nspec[HALF_N] = complex(nspec[HALF_N].real, 0.0)
        nz_filt = np.fft.irfft(nspec, NFFT)
        st_n = max(0, pos_i - (l_n // 4))
        if st_n + NFFT < len(out):
            out[st_n : st_n + NFFT] += nz_filt

        t_cur += T0

    res = out[hop // 2 : hop // 2 + samples].astype(np.float32)
    pk = float(np.max(np.abs(res)))
    if pk > 0.99:
        res = (res * (0.99 / pk)).astype(np.float32)
    return res


def decode_worldjs_python(code: str) -> np.ndarray:
    """Reference Python decoder bit-matched against `WORLDJS_SYNTH_JS`."""
    samples, hop, frames, _ = parse_worldjs_frames(code)
    nf = len(frames)
    f0s = np.zeros(nf, dtype=np.float64)
    env_db_mat = np.full((nf, NUM_BANDS), SIL_DB, dtype=np.float64)
    ap_val_mat = np.ones((nf, NUM_AP), dtype=np.float64)
    for m, (f0, ap, env) in enumerate(frames):
        f0s[m] = f0
        if ap is not None and env is not None:
            ap_val_mat[m] = ap
            env_db_mat[m] = env
    return _synth_worldjs_arrays(samples, hop, f0s, env_db_mat, ap_val_mat)


def decode_worldjs_node(code: str, node_bin: str = "node") -> np.ndarray:
    """Execute standalone pure-JS `synthesizeWorldJs` in Node.js and return float32 PCM."""
    if "</think>" in code:
        code = code.split("</think>", 1)[1]
    script = (
        WORLDJS_SYNTH_JS
        + "\nconst code = require('fs').readFileSync(0, 'utf8');\n"
        + "const r = synthesizeWorldJs(code);\n"
        + "process.stdout.write(Buffer.from(r.samples.buffer, r.samples.byteOffset, r.samples.byteLength));\n"
    )
    proc = subprocess.run(
        [node_bin, "-e", script],
        input=code.encode("utf-8"),
        capture_output=True,
        timeout=25,
        check=True,
    )
    y = np.frombuffer(proc.stdout, dtype="<f4").copy()
    if not np.isfinite(y).all() or float(y.std()) <= 1e-4:
        raise ValueError("WORLD-JS synthesis returned invalid or silent waveform")
    return y


def viterbi_f0(x: np.ndarray, hop: int = HOP) -> np.ndarray:
    """Parabolic-interpolated autocorrelation + Viterbi DP pitch contour (0.5 Hz resolution)."""
    nf = (len(x) + hop - 1) // hop + 1
    win = 2 * hop
    pad = np.pad(x.astype(np.float64), (win // 2, nf * hop + win))
    hw = np.hanning(win)
    lo, hi = int(SR / 540.0), int(SR / 72.0)
    nfft_p = max(1024, 1 << (win - 1).bit_length())
    fq = np.fft.rfftfreq(nfft_p, 1.0 / SR)
    cands: list[list[tuple[float, float]]] = []
    for m in range(nf):
        seg = pad[m * hop : m * hop + win]
        if math.sqrt(float(np.mean(seg * seg)) + 1e-12) < 1.2e-3:
            cands.append([(0.0, 0.0)])
            continue
        sp = np.fft.rfft(seg * hw, nfft_p)
        hi_ratio = float(np.sum(np.abs(sp[fq >= 2800.0]) ** 2) / (np.sum(np.abs(sp[fq < 2000.0]) ** 2) + 1e-9))
        sp[fq > 1400.0] = 0.0
        lp = np.fft.irfft(sp, nfft_p)[:win]
        lp = lp - lp.mean()
        e0 = float(np.dot(lp, lp))
        if e0 < 1e-9 or hi_ratio > 3.5:
            cands.append([(0.0, 0.0)])
            continue
        ac = np.correlate(lp, lp, mode="full")[win - 1 :] / e0
        fc: list[tuple[float, float]] = [(0.0, 0.36)]
        for lag in range(lo, min(hi, len(ac) - 2)):
            if ac[lag] > 0.30 and ac[lag] >= ac[lag - 1] and ac[lag] >= ac[lag + 1]:
                denom = ac[lag - 1] - 2.0 * ac[lag] + ac[lag + 1]
                delta = 0.5 * (ac[lag - 1] - ac[lag + 1]) / denom if abs(denom) > 1e-9 else 0.0
                true_lag = lag + max(-0.5, min(0.5, float(delta)))
                val = float(ac[lag] - 0.25 * (ac[lag - 1] - ac[lag + 1]) * delta)
                score = val - 0.03 * math.log2(max(1.0, 160.0 / true_lag))
                f_hz = max(55.0, min(560.0, SR / true_lag))
                fc.append((f_hz, score))
        cands.append(fc)

    dp: list[list[float]] = []
    back: list[list[int]] = []
    for m, fc in enumerate(cands):
        if m == 0:
            dp.append([s for _, s in fc])
            back.append([-1] * len(fc))
            continue
        cur_dp: list[float] = []
        cur_bk: list[int] = []
        prev_fc = cands[m - 1]
        prev_dp = dp[-1]
        for f_cur, s_cur in fc:
            best_v, best_i = -1e9, 0
            for i_p, (f_prev, _) in enumerate(prev_fc):
                if f_cur == 0.0 and f_prev == 0.0:
                    trans = 0.0
                elif (f_cur == 0.0) != (f_prev == 0.0):
                    trans = -0.14
                else:
                    st = abs(12.0 * math.log2(f_cur / f_prev))
                    trans = -0.09 * st - (0.35 if st > 3.5 else 0.0)
                v = prev_dp[i_p] + trans + s_cur
                if v > best_v:
                    best_v, best_i = v, i_p
            cur_dp.append(best_v)
            cur_bk.append(best_i)
        dp.append(cur_dp)
        back.append(cur_bk)

    f0s = np.zeros(nf, dtype=np.float64)
    idx = int(np.argmax(dp[-1]))
    for m in range(nf - 1, -1, -1):
        f0s[m] = cands[m][idx][0]
        idx = back[m][idx]
    return np.round(f0s * 2.0) / 2.0


def _rle_pack(lines: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(lines):
        j = i + 1
        while j < len(lines) and lines[j] == lines[i] and (j - i) < 99:
            j += 1
        cnt = j - i
        out.append(lines[i] if cnt == 1 else f"{lines[i]}~{cnt}")
        i = j
    return out


def _assemble_worldjs(
    f0s: np.ndarray,
    ap_q: np.ndarray,
    lvl_mat: np.ndarray,
    segments: list[tuple[str, int, int]] | None,
    samples: int,
    hop: int,
    use_rle: bool,
) -> str:
    nf = len(f0s)
    frame_lines: list[str] = []
    for m in range(nf):
        row = lvl_mat[m]
        if not np.any(row > 0):
            frame_lines.append("_")
            continue
        f02 = 0 if f0s[m] <= 0.0 else max(110, min(1120, int(round(f0s[m] * 2.0))))
        ap_s = "".join(str(int(v)) for v in ap_q[m])
        lv_s = "".join(LEVEL_CHARS[int(v)] for v in row)
        frame_lines.append(f"{f02} {ap_s} {lv_s}")

    if not segments:
        segs: list[tuple[str, int, int]] = []
        i = 0
        while i < nf:
            if frame_lines[i] == "_":
                lbl = "sil"
            elif frame_lines[i].startswith("0 "):
                lbl = "breath"
            else:
                lbl = "vox"
            j = i + 1
            while j < nf:
                nxt = "sil" if frame_lines[j] == "_" else ("breath" if frame_lines[j].startswith("0 ") else "vox")
                if nxt != lbl:
                    break
                j += 1
            segs.append((lbl, i, j))
            i = j
    else:
        segs = segments

    tail = ((samples - 1) % hop) + 1
    hop_attr = f' hop="{hop}"' if hop != 320 else ""
    body = [f'<worldjs tail="{tail}"{hop_attr}>']
    for lbl, l, r in segs:
        clean_lbl = re.sub(r"[^a-z0-9_]", "", lbl.lower()) or "vox"
        span = r - l
        if span <= 0:
            continue
        body.append(f"@{clean_lbl} {span}")
        if clean_lbl == "sil" and all(fl == "_" for fl in frame_lines[l:r]):
            body.append("_")
        else:
            body.extend(_rle_pack(frame_lines[l:r]) if use_rle else frame_lines[l:r])
    body.append("</worldjs>")
    return "\n".join(body)


def encode_worldjs_dsl(
    x: np.ndarray,
    segments: list[tuple[str, int, int]] | None = None,
    *,
    hop: int = HOP,
    use_rle: bool = True,
    calibrate: bool = True,
) -> str:
    """Encode 16 kHz mono PCM into `<worldjs>` minimum-phase pure-JS code."""
    if hop not in (320, 640):
        raise ValueError("hop must be 320 or 640")
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1 or not (1200 <= len(x) <= 230400) or not np.isfinite(x).all():
        raise ValueError("invalid PCM input for WORLD-JS (1200..230400 finite samples)")
    samples = len(x)
    nf = (samples + hop - 1) // hop + 1
    if nf > (360 if hop == 640 else 720):
        raise ValueError(f"frame count {nf} exceeds WORLD-JS cap")

    f0s = viterbi_f0(x, hop)
    win = 2 * hop
    pad = np.pad(x.astype(np.float64), (win // 2, nf * hop + win))
    hw = np.hanning(win)
    w_norm = float(np.sum(hw * hw))
    nfft_a = max(1024, 1 << (win - 1).bit_length())
    fq = np.fft.rfftfreq(nfft_a, 1.0 / SR)

    band_masks: list[list[np.ndarray]] = []
    ap_masks = []
    for afc in AP_CENTERS:
        bw_a = max(300.0, afc * 0.45)
        ap_masks.append((fq >= max(60.0, afc - bw_a)) & (fq <= min(7900.0, afc + bw_a)))

    lvl_mat = np.zeros((nf, NUM_BANDS), dtype=np.int32)
    ap_q = np.zeros((nf, NUM_AP), dtype=np.int32)
    ap_scales = (0.45, 0.70, 0.92, 0.92, 0.92)

    for m in range(nf):
        raw_seg = pad[m * hop : m * hop + win]
        if math.sqrt(float(np.mean(raw_seg * raw_seg))) < 4e-4:
            band_masks.append([])
            continue
        ps = (np.abs(np.fft.rfft(raw_seg * hw, nfft_a)) ** 2) * 2.0 / (nfft_a * w_norm)
        f0 = float(f0s[m])
        bw = max(55.0, f0 * 0.92) if f0 > 0.0 else 80.0
        masks_m: list[np.ndarray] = []
        for b, fc in enumerate(CENTERS):
            lo_f = max(35.0, fc - 0.60 * max(bw, fc * 0.13))
            hi_f = min(7980.0, fc + 0.60 * max(bw, fc * 0.13))
            mk = (fq >= lo_f) & (fq <= hi_f)
            if not mk.any():
                mk = np.zeros_like(fq, dtype=bool)
                mk[int(np.argmin(np.abs(fq - fc)))] = True
            masks_m.append(mk)
            val_db = 10.0 * math.log10(max(1e-12, float(np.mean(ps[mk]))))
            lvl_mat[m, b] = 0 if val_db <= DB_FLOOR else max(1, min(61, int(round((val_db - DB_FLOOR) / DB_STEP))))
        band_masks.append(masks_m)

        if f0 <= 0.0:
            ap_q[m, :] = 9
        else:
            for ab, mk in enumerate(ap_masks):
                w_cos = np.cos(2.0 * math.pi * fq[mk] / f0)
                comb = float(np.sum(ps[mk] * w_cos) / (np.sum(ps[mk]) + 1e-10))
                ap_val = math.sqrt(max(0.0001, 1.0 - min(0.999, max(0.0, comb / 0.72)))) * ap_scales[ab]
                ap_q[m, ab] = int(np.argmin(np.abs(AP_MAP - ap_val)))

    if calibrate and np.any(lvl_mat > 0):
        env_db_mat = np.where(lvl_mat > 0, DB_FLOOR + lvl_mat * DB_STEP, SIL_DB)
        ap_val_mat = AP_MAP[ap_q]
        y0 = _synth_worldjs_arrays(samples, hop, f0s, env_db_mat, ap_val_mat)
        pad_y = np.pad(y0.astype(np.float64), (win // 2, nf * hop + win))
        for m in range(nf):
            if not np.any(lvl_mat[m] > 0) or not band_masks[m]:
                continue
            ps_s = np.abs(np.fft.rfft(pad[m * hop : m * hop + win] * hw, nfft_a)) ** 2 + 1e-12
            ps_r = np.abs(np.fft.rfft(pad_y[m * hop : m * hop + win] * hw, nfft_a)) ** 2 + 1e-12
            for b, mk in enumerate(band_masks[m]):
                if lvl_mat[m, b] == 0:
                    continue
                diff_db = 10.0 * math.log10(float(np.mean(ps_s[mk])) / float(np.mean(ps_r[mk])))
                step = max(-5, min(5, int(round(diff_db / DB_STEP))))
                lvl_mat[m, b] = max(1, min(61, lvl_mat[m, b] + step))

    return _assemble_worldjs(f0s, ap_q, lvl_mat, segments, samples, hop, use_rle)


def run_self_tests() -> None:
    import time

    sr = SR
    samples = 32000  # 2.0 s
    t = np.arange(samples, dtype=np.float64) / sr
    rng = np.random.default_rng(123)
    x = np.zeros(samples, dtype=np.float32)
    # 0.0..0.2s silence, 0.2..0.7s smooth vowel, 0.7..0.95s gasp noise, 0.95..1.85s rising/falling laugh burst
    m1 = (t >= 0.2) & (t < 0.7)
    x[m1] = (0.30 * np.sin(2 * np.pi * 240 * t[m1]) + 0.14 * np.sin(2 * np.pi * 720 * t[m1]) + 0.05 * np.sin(2 * np.pi * 1680 * t[m1])).astype(np.float32)
    m2 = (t >= 0.7) & (t < 0.95)
    x[m2] = (0.09 * rng.standard_normal(int(m2.sum()))).astype(np.float32)
    m3 = (t >= 0.95) & (t < 1.85)
    t3 = t[m3]
    env3 = 0.5 + 0.5 * np.sin(2 * np.pi * 5.0 * (t3 - 0.95))
    f0_3 = 410.0 - 150.0 * (t3 - 0.95) / 0.9
    ph3 = 2 * np.pi * np.cumsum(f0_3) / sr
    x[m3] = (env3 * (0.28 * np.sin(ph3) + 0.11 * np.sin(2 * ph3) + 0.04 * rng.standard_normal(len(t3)))).astype(np.float32)

    code = encode_worldjs_dsl(x)
    y_py = decode_worldjs_python(code)
    t0 = time.perf_counter()
    y_js = decode_worldjs_node(code)
    node_ms = (time.perf_counter() - t0) * 1000.0
    if y_py.shape != (samples,) or y_js.shape != (samples,):
        raise RuntimeError(f"Shape mismatch: py={y_py.shape}, js={y_js.shape}, exp={samples}")
    max_diff = float(np.max(np.abs(y_py - y_js)))
    if not np.isfinite(y_js).all() or max_diff > 1e-5:
        raise RuntimeError(f"Python/Node parity failed: max_abs_diff={max_diff}")

    non_empty_js_lines = sum(1 for ln in WORLDJS_SYNTH_JS.splitlines() if ln.strip())
    print(
        f"WORLDJS_SELF_TEST_PASS js_lines={non_empty_js_lines} sha={WORLDJS_JS_SHA[:16]} "
        f"parity_diff={max_diff:.2e} code_chars={len(code)} node_wall_ms={node_ms:.1f} rms={float(y_js.std()):.4f}"
    )


if __name__ == "__main__":
    run_self_tests()
