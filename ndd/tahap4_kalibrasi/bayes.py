# -*- coding: utf-8 -*-
"""Langkah 12: kalibrasi Bayes M0, L, M2 dengan NUTS (NumPyro) pada surrogate 2.140 run (putaran 3).

Inti model (fungsi siapkan, z_surr, ll_grid, model_disk, model_M0_j, bridge_logZ) disalin dari p3nuts.py (13 Des 2026,
putaran 2-3) tanpa perubahan rumus; penjelasan model dalam docstring asli di bawah. Tambahan paket: jalankan_nuts,
m0_strata (bukti marginal per strata P1 dengan bridge sampling), theta_wakil (sel 79), muat/simpan posterior npz.

Pengaturan putaran 3 (sel notebook 77): target_accept 0,95, init_to_median(15), 4 rantai paralel;
  M2: 2.000 + 3.000, kunci 20261215; M0 strata P1 = j: 1.500 + 2.500, kunci 300 + j, bridge benih 1, 2, 3;
  L: 3.000 + 6.000, kunci 20261216. Butuh jax_enable_x64 dan numpyro.set_host_device_count(4) sebelum impor JAX dipakai.

Docstring asli p3nuts.py: Kalibrasi NUTS paper 2 dengan P1 diskret (13 Des 2026, akun pribadi, cloud).

Dasar: P1 (ObsrvdVehs) bilangan bulat di VISSIM dan surrogate dilatih pada nilai bulat; P1 kontinu pada M0 membuat posterior
bercabang dua (P1 rendah + P6 tinggi lawan P1 tinggi + P6 rendah) sehingga rantai NUTS tidak bercampur (R-hat 1,051).

Perubahan terhadap kalibrasi_akhir_nuts.py (akun Team) dan nuts ulang 13 Des 00.49:
  * P1 diskret 2..10 (9 nilai), prior seragam; P6 dan P7 tetap kontinu pada skala u in [-1, 1].
  * Permintaan laten non-centered: ln s = ln J21 + 0,10 eps, eps ~ N(0, 1); dinding rentang LHS dipertahankan.
  * M0: dimarginalkan dalam NUTS masih bercabang (R-hat 1,05). Versi akhir: strata P1 = j (NUTS bersyarat tiap j), bobot
    P(P1 = j | y) dari bukti marginal p(y | j) dengan bridge sampling (Meng & Wong 1996; Gronau dkk. 2017), proposal normal
    multivariat di ruang tak-terkendala, 3 benih. Posterior M0 = campuran sum_j P(j|y) p(phi | y, j).
  * L dan M2: P1_k per kelas dimarginalkan eksak per kelas (kemungkinan bersyarat saling bebas antarkelas, 9 x 4 evaluasi):
      P(P1_k = j) ~ exp(-(j - mu_k)^2 / (2 sig^2)), dinormalkan atas j.
      L : mu_k = a1 + b1 x_k (x_k dipusatkan), a1 ~ U(2, 10), b1 ~ N(0, 4), sig = 0,5 (pembulatan lunak), dinding mu_k in [2, 10].
      M2: mu_k = mu1 ~ U(2, 10), sig = sqrt(0,5^2 + sig_h^2), sig_h ~ HalfNormal(1,2) (= tau P1 0,3 pada skala u).
    P1 untuk WAIC/LOO, theta, dan kontras ditarik dari bersyarat penuhnya per sampel (augmentasi data, eksak).
Galat: sd = sqrt(RMSE_log CV surrogate ulang^2 + 0,05^2) (sama dengan nuts ulang 13 Des; mereproduksi elpd_waic M0 -64,80).
Data: surrogate840_ulang.pkl (MLP 14-8-1 x 5), target v3 berbobot waktu 06.00-21.00, jangkar J21 (kolom skala, ketersediaan_jangkar_3target).
"""
import numpy as np, jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from jax.scipy.special import logsumexp as jlse
from jax.nn import softmax
from scipy.stats import multivariate_normal

ARM = ['Barat', 'Utara', 'Timur', 'Selatan']; KEL = ['lenggang', 'normal', 'padat', 'jenuh']
LO = np.array([1, 50, 0, 20, 0, 0, 0, 0.3, 0.2, 0.5]); HI = np.array([10, 400, 20, 250, 20, 3, 10, 1.0, 1.0, 5.0])
TETAP = {1: 250.0, 2: 0.0, 3: 150.0, 4: 0.0, 7: 0.6, 8: 0.2, 9: 1.47}
BASE = (LO + HI) / 2.
for i, v in TETAP.items(): BASE[i] = v
JG = np.arange(2, 11).astype(float); NJ = len(JG); S0 = 0.5
LNV_LO = np.log(np.full(4, 0.6)); LNV_HI = np.log(np.array([4.18, 8.30, 4.72, 3.51]))


def siapkan(SP, Td, Tq, xk, J21, sd_d, sd_q):
    """SP: dict surrogate per keluaran {mx, sx, mt, st, W1, b1, W2, b2}; Td, Tq, J21: kelas x lengan."""
    g = dict(SPJ={o: {k: jnp.asarray(v) for k, v in f.items()} for o, f in SP.items()},
             LTd=jnp.asarray(np.log1p(Td)), LTq=jnp.asarray(np.log1p(Tq)), SDD=jnp.asarray(sd_d), SDQ=jnp.asarray(sd_q),
             LNJ21=jnp.asarray(np.log(J21)), XC=jnp.asarray(xk - xk.mean()))
    globals().update(g)


def z_surr(o, X):
    f = SPJ[o]; Z = (X - f['mx']) / f['sx']
    h = jnp.tanh(jnp.einsum('ni,mij->mnj', Z, f['W1']) + f['b1'][:, None, :])
    return f['mt'] + f['st'] * (jnp.einsum('mnj,mj->mn', h, f['W2']) + f['b2'][:, None]).mean(0)


def dinding(x, lo, hi):
    return -1e4 * (jnp.clip(lo - x, 0, None) ** 2 + jnp.clip(x - hi, 0, None) ** 2).sum()


def ll_grid(p6, p7, lns, le, ga):
    """-> log-kemungkinan per (nilai P1 j, kelas) (9, 4) dan z tundaan (9, 4, 4)."""
    B = jnp.broadcast_to(jnp.asarray(BASE), (NJ, 4, 10))
    B = B.at[:, :, 0].set(jnp.asarray(JG)[:, None]).at[:, :, 5].set(p6[None]).at[:, :, 6].set(p7[None])
    X = jnp.concatenate([B, jnp.broadcast_to(jnp.exp(lns)[None], (NJ, 4, 4))], -1).reshape(NJ * 4, 14)
    zd = jnp.stack([z_surr(f'd500_{a}', X) for a in ARM], -1).reshape(NJ, 4, 4)
    zq = jnp.stack([z_surr(f'q_{a}', X) for a in ARM], -1).reshape(NJ, 4, 4)
    ld = dist.Normal(zd, SDD).log_prob(LTd[None]); lq = dist.Normal(zq - le - ga * LTq[None], SDQ).log_prob(0.)
    return (ld + lq).sum(-1), zd


def _permintaan_dan_operator():
    eps = numpyro.sample('eps', dist.Normal(0, 1).expand([4, 4]).to_event(2))
    lns = numpyro.deterministic('lns', LNJ21 + 0.10 * eps)
    numpyro.factor('batas_s', dinding(lns, jnp.asarray(LNV_LO)[None], jnp.asarray(LNV_HI)[None]))
    le = numpyro.sample('ln_eta', dist.Uniform(-2.5, 2.5).expand([4]).to_event(1))
    ga = numpyro.sample('gamma', dist.Uniform(0.3, 5.0).expand([4]).to_event(1))
    return lns, le, ga


def model_disk(jenis):
    """L atau M2 (dan M0 versi dimarginalkan, tidak dipakai untuk angka akhir karena bercabang)."""
    if jenis == 'M0':
        u = numpyro.sample('u', dist.Uniform(-1, 1).expand([2]).to_event(1)); u2 = jnp.tile(u[None], (4, 1))
    elif jenis == 'L':
        a = numpyro.sample('a', dist.Uniform(-1, 1).expand([2]).to_event(1)); b = numpyro.sample('b', dist.Normal(0, 1).expand([2]).to_event(1))
        u2 = a[None] + XC[:, None] * b[None]
        a1 = numpyro.sample('a1', dist.Uniform(2., 10.)); b1 = numpyro.sample('b1', dist.Normal(0., 4.))
        mu = a1 + b1 * XC; sig = S0
        numpyro.factor('batas_mu', dinding(mu, 2., 10.))
    else:
        u0 = numpyro.sample('u0', dist.Uniform(-1, 1).expand([2]).to_event(1)); tau = numpyro.sample('tau', dist.HalfNormal(0.3).expand([2]).to_event(1))
        z = numpyro.sample('z', dist.Normal(0, 1).expand([4, 2]).to_event(2)); u2 = u0[None] + tau[None] * z
        mu1 = numpyro.sample('mu1', dist.Uniform(2., 10.)); sh = numpyro.sample('sig_h', dist.HalfNormal(1.2))
        mu = jnp.full(4, mu1); sig = jnp.sqrt(S0 ** 2 + sh ** 2)
    numpyro.deterministic('u2', u2); numpyro.factor('batas_u', dinding(u2, -1., 1.))
    lns, le, ga = _permintaan_dan_operator()
    llg, zd = ll_grid((u2[:, 0] + 1) / 2 * 3., (u2[:, 1] + 1) / 2 * 10., lns, le, ga)
    if jenis == 'M0':
        tot = llg.sum(1) - jnp.log(NJ); numpyro.factor('ll', jlse(tot)); w = jnp.tile(softmax(tot)[None], (4, 1))
    else:
        lp = -(jnp.asarray(JG)[:, None] - mu[None]) ** 2 / (2 * sig ** 2); lp = lp - jlse(lp, 0)
        tot = lp + llg; numpyro.factor('ll', jlse(tot, 0).sum()); w = softmax(tot, 0).T
    numpyro.deterministic('w', w)                       # P(P1_k = j | parameter lain, y)
    numpyro.deterministic('EP1', w @ jnp.asarray(JG))


def model_M0_j(j):
    """M0 bersyarat P1 = j (strata)."""
    u = numpyro.sample('u', dist.Uniform(-1, 1).expand([2]).to_event(1))
    lns, le, ga = _permintaan_dan_operator()
    B = jnp.broadcast_to(jnp.asarray(BASE), (4, 10)).at[:, 0].set(j).at[:, 5].set((u[0] + 1) / 2 * 3.).at[:, 6].set((u[1] + 1) / 2 * 10.)
    X = jnp.concatenate([B, jnp.exp(lns)], -1)
    zd = jnp.stack([z_surr(f'd500_{a}', X) for a in ARM], -1); zq = jnp.stack([z_surr(f'q_{a}', X) for a in ARM], -1)
    numpyro.factor('ll', dist.Normal(zd, SDD).log_prob(LTd).sum() + dist.Normal(zq - le - ga * LTq, SDQ).log_prob(0.).sum())


def bridge_logZ(pot, zpost, n_fit, seed, maxit=1000):
    """Bridge sampling iteratif; pot = energi potensial NumPyro (−log gabungan, tak-terkendala), zpost = sampel tak-terkendala."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(zpost.shape[0]); fit, br = zpost[idx[:n_fit]], zpost[idx[n_fit:]]
    g = multivariate_normal(fit.mean(0), np.cov(fit.T)); prop = g.rvs(size=br.shape[0], random_state=rng)
    l1 = -pot(br) - g.logpdf(br); l2 = -pot(prop) - g.logpdf(prop)
    s1 = len(l1) / (len(l1) + len(l2)); s2 = 1 - s1; ls = np.median(l1); e1, e2 = np.exp(l1 - ls), np.exp(l2 - ls); r = 1.0
    for _ in range(maxit):
        rn = np.mean(e2 / (s1 * e2 + s2 * r)) / np.mean(1 / (s1 * e1 + s2 * r))
        if abs(np.log(rn) - np.log(r)) < 1e-10: r = rn; break
        r = rn
    return np.log(r) + ls

# Pengaturan yang dipakai (13 Des 2026):
#   M0 strata: NUTS(target_accept 0,95, init_to_median), 4 rantai x (1500 + 2500), kunci acak 100 + j; bridge benih 1, 2, 3.
#   L : 4 x (3000 + 6000), kunci 20261214.  M2: 4 x (2000 + 3000), kunci 20261213.  Potensial: numpyro.infer.util.initialize_model;
#   transformasi tak-terkendala: numpyro.infer.util.unconstrain_fn.


# ---------------- tambahan paket (sel notebook 77 dan 79)
import time as _time
import pandas as _pd


def jalankan_nuts(model, arg, warm, samp, kunci, situs):
    from numpyro.infer import MCMC, NUTS, init_to_median
    from numpyro.diagnostics import split_gelman_rubin, effective_sample_size
    t0 = _time.time()
    mc = MCMC(NUTS(model, target_accept_prob=0.95, init_strategy=init_to_median(num_samples=15)), num_warmup=warm, num_samples=samp,
              num_chains=4, chain_method='parallel', progress_bar=False)
    mc.run(jax.random.PRNGKey(kunci), arg, extra_fields=('diverging',))
    sm = {k: np.asarray(v) for k, v in mc.get_samples(group_by_chain=True).items()}
    rh = max(float(np.nanmax(np.atleast_1d(split_gelman_rubin(sm[k])))) for k in situs)
    es = min(float(np.nanmin(np.atleast_1d(effective_sample_size(sm[k])))) for k in situs)
    return sm, dict(rhat=rh, ess=es, div=int(np.asarray(mc.get_extra_fields()['diverging']).sum()), detik=_time.time() - t0)


SITUS = dict(M2=['u0', 'tau', 'z', 'mu1', 'sig_h', 'eps', 'ln_eta', 'gamma', 'EP1'], L=['a', 'b', 'a1', 'b1', 'eps', 'ln_eta', 'gamma', 'EP1'],
             M0=['u', 'eps', 'ln_eta', 'gamma'])


def m0_strata(warm=1500, samp=2500, kunci0=300, benih_bridge=(1, 2, 3)):
    from numpyro.infer.util import initialize_model, unconstrain_fn
    from jax.flatten_util import ravel_pytree
    STR = {}
    for j in JG:
        jj = jnp.asarray(j)
        smj, dg = jalankan_nuts(model_M0_j, jj, warm, samp, int(kunci0 + j), SITUS['M0'])
        flat = {k: jnp.asarray(smj[k].reshape((-1,) + smj[k].shape[2:])) for k in SITUS['M0']}
        zun = jax.vmap(lambda p: unconstrain_fn(model_M0_j, (jj,), {}, p))(flat)
        unr = ravel_pytree(jax.tree_util.tree_map(lambda a: a[0], zun))[1]
        zmat = np.asarray(jax.vmap(lambda t: ravel_pytree(t)[0])(zun))
        mi = initialize_model(jax.random.PRNGKey(0), model_M0_j, model_args=(jj,))
        potf = jax.jit(jax.vmap(lambda v: mi.potential_fn(unr(v))))
        lz = [bridge_logZ(lambda Z: np.asarray(potf(jnp.asarray(Z))), zmat, zmat.shape[0] // 2, seed=s) for s in benih_bridge]
        STR[int(j)] = dict(s=smj, logZ=lz, **dg)
    return STR


from .posterior import peluang_P1_M0, theta_wakil, simpan_npz, muat_npz   # noqa: E402,F401  (fungsi tanpa JAX)
