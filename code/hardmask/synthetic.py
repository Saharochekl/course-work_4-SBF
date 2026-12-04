"""A9: repeat the archived FFT-only toy and apply paired tail treatments to the same trials.

The published control predates conjugate-mode error counting. Its 512² grid,
96 expectation fields, 32 observed fields and bin errors are retained here
for comparability. The science fits use the independent-mode errors.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from astropy.stats import sigma_clipped_stats
from scipy.fft import fft2, ifft2


def synthetic_trials(psf, reference, cache, progress=print):
    psf = np.array(psf, float, copy=True)
    psf /= psf.sum()
    key = hashlib.sha256(Path(__file__).read_bytes() + psf.tobytes() + Path(reference).read_bytes()).hexdigest()[:20]
    path = Path(cache) / f"synthetic_A9_{key}.csv"
    if path.is_file():
        saved = pd.read_csv(path)
        if len(saved) == 96 and saved.groupby("branch").trial.nunique().eq(32).all():
            return saved
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3055 + 2700)
    n = 512
    yy, xx = np.indices((n, n))
    r = np.hypot(yy-n/2, xx-n/2)
    model = 150 + 1800 * np.exp(-(r/115)**0.55)
    coverage = np.ones_like(r, dtype=bool)
    win = (r >= 70) & (r <= 200)
    for _ in range(35):
        x,y = rng.uniform(90,422,2)
        coverage &= np.hypot(xx-x, yy-y) > rng.uniform(2.5,5)
    win &= coverage
    padded = np.zeros_like(r)
    h = psf.shape[0]//2
    padded[n//2-h:n//2+h+1,n//2-h:n//2+h+1] = psf
    transfer = fft2(padded)
    freq = np.fft.fftfreq(n)
    kr = np.hypot(freq[:,None],freq[None,:])
    edges = np.linspace(0,kr.max(),80)
    k = (edges[:-1]+edges[1:])/2
    idx = np.digitize(kr.ravel(),edges)-1
    ok = (idx >= 0) & (idx < len(k))
    bins = idx[ok]
    cnt = np.bincount(bins,minlength=len(k))

    def power(x,mask):
        sampled = np.zeros_like(x)
        sampled[mask] = x[mask]-x[mask].mean()
        return np.abs(fft2(sampled))**2 / mask.sum()

    def bin_mean(p):
        return np.bincount(bins, weights=p.ravel()[ok], minlength=len(k)) / cnt

    def expectation(mask):
        acc = np.zeros_like(r)
        for field in draws:
            acc += power(field,mask)
        return bin_mean(acc)/len(draws)

    def fitted(q, mask, E):
        p = power(q,mask)
        mean = bin_mean(p)
        err = np.sqrt(np.maximum(bin_mean(p*p)-mean**2,0)/np.maximum(cnt-1,1))
        keep = (k>=.04)&(k<=.25)&(err>0)&np.isfinite(err)
        A = np.column_stack((E[keep], np.ones(keep.sum())))
        w = 1/err[keep]**2
        return np.linalg.solve(A.T@(w[:,None]*A), A.T@(w*mean[keep]))

    draws = [ifft2(fft2(rng.normal(size=r.shape))*transfer).real for _ in range(96)]
    e_ref = expectation(win)
    control = pd.read_csv(reference).set_index("trial")
    rows = []
    for trial in range(32):
        field = ifft2(fft2(rng.normal(size=r.shape))*transfer).real
        q = np.sqrt(.90)*field + np.sqrt(.08)*rng.normal(size=r.shape)
        q = (model + np.sqrt(model)*q - model)/np.sqrt(model)
        _, med, std = sigma_clipped_stats(q[coverage], sigma=3.5,maxiters=5)
        lo,hi = med-3.5*std, med+3.5*std
        hard = win & (q>=lo)&(q<=hi)
        for branch, values, mask, E in (("paper_fft",q,win,e_ref),
                    ("old",np.clip(q,lo,hi),win,e_ref),("new",q,hard,expectation(hard))):
            p0,p1 = fitted(values,mask,E)
            if branch == "paper_fft" and not np.isclose(p0, control.loc[trial,"P0_recovered"], atol=2e-6, rtol=0):
                raise ValueError(f"A9 trial {trial}: archive {control.loc[trial,'P0_recovered']} vs {p0}")
            rows.append(dict(trial=trial,branch=branch,P0_true=.90,P0_recovered=p0,
                      P1_recovered=p1,mbar_error_mag=-2.5*np.log10(p0/.9),n_use=int(mask.sum())))
        if (trial+1)%4==0: progress(f"A9: {trial+1}/32 paired trials")
    out = pd.DataFrame(rows)
    temp = path.with_suffix(".partial")
    out.to_csv(temp,index=False)
    temp.replace(path)
    return out
