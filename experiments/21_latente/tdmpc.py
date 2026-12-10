"""Modelo del mundo latente con valor, al estilo TD-MPC2 (Hansen et al., ICLR 2024), a escala pequena.

Piezas: codificador obs -> latente (SimNorm), dinamica latente, recompensa y valor como clasificacion en dos
casillas (two-hot sobre symlog), final de episodio, conjunto de redes de valor con copia lenta y politica.
Se entrena sin reconstruir la observacion (consistencia latente + recompensa + valor + final) y conduce
planificando en el latente con MPPI: horizonte corto y, mas alla, el valor.

Diferencias con el publicado: tamanos menores (para procesador) y nada mas; ver README.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# escala fija de la observacion: 12 numeros base (x, y, cos, sin, v, delta, dx, dy, cos, sin, marcha, cambio) y
# los 7 parametros reales, que ya vienen en [0, 1]
ESCALA_OBS = np.array([5, 5, 1, 1, 1, 0.6, 5, 5, 1, 1, 1, 1] + [1] * 7, dtype=np.float32)

# Memoria (experimento 29): lo que hizo el vehiculo en cada decision anterior, visto por los sensores. Por cada
# paso del simulador de la decision (hasta SUB): avance y desvio en ejes del vehiculo, giro, velocidad y angulo
# de las ruedas; ademas la orden dada, la marcha al empezar, que parte de los pasos se dio y una marca de fila
# valida (las filas de relleno, antes del principio del episodio, son todo ceros).
SUB = 5
TRAZA = 5 * SUB + 5


def traza(estados, a, marcha: int) -> np.ndarray:
    """Fila de memoria de una decision. `estados`: (x, y, th, v, delta) medidos antes de la decision y despues
    de cada paso del simulador (2 a SUB + 1 filas); `a`: la orden en [-1, 1]; `marcha`: la engranada al empezar."""
    e = np.asarray(estados, dtype=np.float64)
    f = np.zeros(TRAZA, dtype=np.float32)
    n = min(len(e) - 1, SUB)
    for i in range(n):
        x0, y0, th0 = e[i, :3]
        dx, dy = e[i + 1, 0] - x0, e[i + 1, 1] - y0
        c, s = np.cos(th0), np.sin(th0)
        dth = (e[i + 1, 2] - th0 + np.pi) % (2 * np.pi) - np.pi
        f[5 * i:5 * i + 5] = (10.0 * (c * dx + s * dy), 10.0 * (-s * dx + c * dy), 10.0 * dth, e[i + 1, 3],
                              e[i + 1, 4] / 0.6)
    f[5 * SUB:] = (a[0], a[1], float(marcha), n / SUB, 1.0)
    return f


@dataclass
class Cfg:
    obs_dim: int = 19
    act_dim: int = 2
    latent: int = 128
    hidden: int = 128
    simnorm: int = 8
    n_q: int = 3
    bins: int = 101
    vmin: float = -10.0
    vmax: float = 10.0
    horizon: int = 3
    gamma: float = 0.995
    rho: float = 0.5
    lr: float = 3e-4
    enc_lr_scale: float = 0.3
    tau: float = 0.01
    w_cons: float = 20.0
    w_rew: float = 0.1
    w_val: float = 0.1
    w_term: float = 1.0
    entropy_coef: float = 1e-4
    grad_clip: float = 20.0
    batch: int = 256
    # planificador
    n_samples: int = 256
    n_pi: int = 16
    n_elite: int = 32
    iters: int = 4
    temp: float = 0.5
    min_std: float = 0.05
    max_std: float = 2.0
    # segunda tanda (README): pasos del simulador que se mantiene cada orden, dinamica que predice el cambio y
    # peso de los finales de episodio en las perdidas de recompensa y de final. Por defecto, la primera tanda
    repetir: int = 1
    residual: bool = False
    w_fin: float = 1.0
    # experimento 29: memoria. mem = decisiones anteriores que ve el codificador (0 = sin memoria, lo de siempre).
    # Con memoria, los 4 parametros del vehiculo de la observacion se tapan (valen siempre 0,5) y el codificador
    # recibe en su lugar un resumen de las ultimas `mem` filas de `traza`. w_aux > 0 anade una salida que
    # predice esos 4 parametros a partir del resumen (solo hace falta la etiqueta al entrenar)
    mem: int = 0
    mem_hidden: int = 64
    mem_out: int = 32
    w_aux: float = 0.0
    # experimento 30: mapa. mapa = lado, en celdas, del mapa local de ocupacion que ve el codificador (0 = sin mapa,
    # lo de siempre). Con mapa, los 3 numeros del vinedo de la observacion se tapan (valen siempre 0,5) y el
    # codificador recibe en su lugar un resumen del mapa (headland_rl/envs/mapa.py) que hace una red de
    # convolucion pequena. No hay perdida nueva: la consistencia latente ya obliga a predecir, sin reconstruir
    # nada, el resumen de lo que se vera despues de cada orden
    mapa: int = 0
    mapa_out: int = 64


def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


class SimNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        s = x.shape
        return F.softmax(x.view(*s[:-1], -1, self.dim), dim=-1).view(*s)


def mlp(n_in: int, hidden: int, n_out: int, capas: int = 2, fin: nn.Module | None = None) -> nn.Sequential:
    m, d = [], n_in
    for _ in range(capas):
        m += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.Mish()]
        d = hidden
    m.append(nn.Linear(d, n_out))
    if fin is not None:
        m.append(fin)
    return nn.Sequential(*m)


class ConjuntoQ(nn.Module):
    """E redes de valor iguales evaluadas a la vez: (B, n_in) -> (E, B, n_out)."""

    def __init__(self, E: int, n_in: int, hidden: int, n_out: int):
        super().__init__()
        self.E = E
        dims = [n_in, hidden, hidden, n_out]
        self.w = nn.ParameterList()
        self.b = nn.ParameterList()
        self.g = nn.ParameterList()
        self.s = nn.ParameterList()
        for i in range(3):
            lim = 1.0 / np.sqrt(dims[i])
            self.w.append(nn.Parameter(torch.empty(E, dims[i], dims[i + 1]).uniform_(-lim, lim)))
            self.b.append(nn.Parameter(torch.zeros(E, 1, dims[i + 1])))
            if i < 2:
                self.g.append(nn.Parameter(torch.ones(E, 1, dims[i + 1])))
                self.s.append(nn.Parameter(torch.zeros(E, 1, dims[i + 1])))
        with torch.no_grad():  # la salida arranca en cero, como en TD-MPC2
            self.w[2].zero_()

    def forward(self, x):
        forma = x.shape[:-1]
        x = x.reshape(1, -1, x.shape[-1]).expand(self.E, -1, -1)
        for i in range(3):
            x = torch.baddbmm(self.b[i], x, self.w[i])
            if i < 2:
                x = F.mish(F.layer_norm(x, x.shape[-1:]) * self.g[i] + self.s[i])
        return x.reshape(self.E, *forma, x.shape[-1])


class Escala:
    """Rango (percentiles 5-95) de los valores, con media movil: normaliza el valor en la perdida de la politica."""

    def __init__(self, tau: float = 0.01):
        self.tau, self.v = tau, None

    def update(self, x: torch.Tensor) -> None:
        q = torch.quantile(x.detach().flatten(), torch.tensor([0.05, 0.95], device=x.device))
        v = float(torch.clamp(q[1] - q[0], min=1.0))
        self.v = v if self.v is None else self.v + self.tau * (v - self.v)

    @property
    def valor(self) -> float:
        return 1.0 if self.v is None else self.v


class Agente(nn.Module):
    def __init__(self, cfg: Cfg | None = None):
        super().__init__()
        self.cfg = c = cfg or Cfg()
        za = c.latent + c.act_dim
        extra = (c.mapa_out if c.mapa else 0) + (c.mem_out if c.mem else 0)
        self.enc = mlp(c.obs_dim + extra, c.hidden, c.latent, fin=SimNorm(c.simnorm))
        if c.mapa:
            assert c.mapa % 8 == 0, "el lado del mapa, multiplo de 8"
            lado = c.mapa // 8
            self.vis = nn.Sequential(
                nn.Conv2d(1, 16, 3, 2, 1), nn.Mish(), nn.Conv2d(16, 32, 3, 2, 1), nn.Mish(),
                nn.Conv2d(32, 32, 3, 2, 1), nn.Mish(), nn.Flatten(),
                nn.Linear(32 * lado * lado, c.mapa_out), nn.LayerNorm(c.mapa_out), nn.Tanh())
        if c.mem:
            self.mem_gru = nn.GRU(TRAZA, c.mem_hidden, batch_first=True)
            self.mem_fin = nn.Sequential(nn.Linear(c.mem_hidden, c.mem_out), nn.LayerNorm(c.mem_out), nn.Tanh())
            self.aux = mlp(c.mem_out, c.hidden, 4)
        self.norma = SimNorm(c.simnorm)
        self.dyn = mlp(za, c.hidden, c.latent, fin=None if c.residual else SimNorm(c.simnorm))
        if c.residual:  # arranca prediciendo 'no cambia nada'
            with torch.no_grad():
                self.dyn[-1].weight.zero_()
                self.dyn[-1].bias.zero_()
        self.rew = mlp(za, c.hidden, c.bins)
        self.term = mlp(c.latent, c.hidden, 1)
        self.pi = mlp(c.latent, c.hidden, 2 * c.act_dim)
        self.Q = ConjuntoQ(c.n_q, za, c.hidden, c.bins)
        self.Q_lenta = ConjuntoQ(c.n_q, za, c.hidden, c.bins)
        self.Q_lenta.load_state_dict(self.Q.state_dict())
        for p in self.Q_lenta.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            self.rew[-1].weight.zero_()
        self.register_buffer("casillas", torch.linspace(c.vmin, c.vmax, c.bins))
        self.register_buffer("escala_obs", torch.from_numpy(ESCALA_OBS[:c.obs_dim].copy()))
        self.escala = Escala()
        self.opt = self.opt_pi = None
        self._media = None

    # ------------------------------------------------------------------ piezas
    def contexto(self, hist):
        """Resumen de la memoria: (..., mem, TRAZA) -> (..., mem_out)."""
        forma = hist.shape[:-2]
        h = self.mem_gru(hist.reshape(-1, *hist.shape[-2:]))[1][0]
        return self.mem_fin(h).reshape(*forma, -1)

    def contexto_seq(self, hist):
        """Resumen tras cada fila: (B, n, TRAZA) -> (B, n, mem_out). Al aprender, una sola pasada da la memoria
        de la observacion de partida y la de cada paso siguiente de la secuencia."""
        return self.mem_fin(self.mem_gru(hist)[0])

    def vista(self, mapa):
        """Resumen del mapa local: (..., lado, lado) con valores de 0 a 255 -> (..., mapa_out)."""
        forma = mapa.shape[:-2]
        g = mapa.reshape(-1, 1, *mapa.shape[-2:]).float() / 255.0
        return self.vis(g).reshape(*forma, -1)

    def codificar(self, obs, hist=None, ctx=None, mapa=None):
        c = self.cfg
        if not (c.mem or c.mapa):
            return self.enc(obs / self.escala_obs)
        o = (obs / self.escala_obs).clone()
        partes = [o]
        if c.mapa:
            o[..., 12:15] = 0.5  # el vinedo no se le da en numeros: lo tiene que sacar del mapa
            partes.append(self.vista(mapa))
        if c.mem:
            o[..., 15:19] = 0.5  # el vehiculo no se le da: lo tiene que sacar de la memoria
            partes.append(self.contexto(hist) if ctx is None else ctx)
        return self.enc(torch.cat(partes, -1))

    def _mapa(self, mapa):
        if not self.cfg.mapa:
            return None
        return torch.as_tensor(mapa).view(1, self.cfg.mapa, self.cfg.mapa)

    def _hist(self, hist):
        if not self.cfg.mem:
            return None
        if hist is None:
            return torch.zeros(1, self.cfg.mem, TRAZA)
        return torch.as_tensor(hist, dtype=torch.float32).view(1, self.cfg.mem, TRAZA)

    def siguiente(self, z, a):
        return self._dyn(z, torch.cat([z, a], -1))

    def _dyn(self, z, za):
        if self.cfg.residual:
            # el latente es un softmax por grupos: sumar la correccion a su logaritmo y volver a normalizar
            return self.norma(torch.log(z + 1e-6) + self.dyn(za))
        return self.dyn(za)

    def two_hot(self, x):
        c = self.cfg
        x = torch.clamp(symlog(x), c.vmin, c.vmax)
        paso = (c.vmax - c.vmin) / (c.bins - 1)
        pos = (x - c.vmin) / paso
        i = torch.clamp(torch.floor(pos), max=c.bins - 2).long()
        f = (pos - i).unsqueeze(-1)
        out = torch.zeros(*x.shape, c.bins, device=x.device)
        out.scatter_(-1, i.unsqueeze(-1), 1 - f)
        out.scatter_(-1, (i + 1).unsqueeze(-1), f)
        return out

    def de_logits(self, logits):
        return symexp((F.softmax(logits, -1) * self.casillas).sum(-1))

    def recompensa(self, z, a):
        return self.de_logits(self.rew(torch.cat([z, a], -1)))

    def actuar_pi(self, z, muestrear: bool = True):
        """Orden de la politica en [-1, 1] y su log-probabilidad."""
        mu, ls = self.pi(z).chunk(2, -1)
        ls = -10.0 + 0.5 * 12.0 * (torch.tanh(ls) + 1)  # log_std en [-10, 2]
        eps = torch.randn_like(mu) if muestrear else torch.zeros_like(mu)
        u = mu + eps * ls.exp()
        a = torch.tanh(u)
        logp = (-0.5 * eps.pow(2) - ls - 0.5 * np.log(2 * np.pi)).sum(-1) - torch.log(1 - a.pow(2) + 1e-6).sum(-1)
        return a, logp

    def valor(self, z, a, lenta: bool = False, modo: str = "media"):
        """Valor escalar: 'media' del conjunto o 'min' de dos redes al azar."""
        q = (self.Q_lenta if lenta else self.Q)(torch.cat([z, a], -1))
        if modo == "min":
            i = torch.randperm(self.cfg.n_q)[:2]
            return torch.minimum(self.de_logits(q[i[0]]), self.de_logits(q[i[1]]))
        return self.de_logits(q).mean(0)

    # ------------------------------------------------------------------ aprendizaje
    def preparar(self) -> None:
        c = self.cfg
        # en tarjeta grafica, Adam en una sola operacion por paso (mismas cuentas, menos llamadas)
        mas = {"fused": True} if next(self.parameters()).is_cuda else {}
        self.opt = torch.optim.Adam([
            {"params": list(self.enc.parameters()) + (list(self.mem_gru.parameters()) + list(self.mem_fin.parameters())
                                                       + list(self.aux.parameters()) if c.mem else [])
             + (list(self.vis.parameters()) if c.mapa else []),
             "lr": c.lr * c.enc_lr_scale},
            {"params": self.dyn.parameters()}, {"params": self.rew.parameters()},
            {"params": self.term.parameters()}, {"params": self.Q.parameters()}], lr=c.lr, **mas)
        self.opt_pi = torch.optim.Adam(self.pi.parameters(), lr=c.lr, eps=1e-5, **mas)

    def actualizar(self, o, a, r, o2, fin, val, h=None, g=None, g2=None, mundo: bool = False,
                   medir: bool = False) -> dict:
        """Un paso de aprendizaje. o, o2: (H, B, obs); a: (H, B, 2); r, fin, val: (H, B). `val` es 0 en los pasos
        que quedan mas alla del final del episodio de la secuencia. Con memoria, h: (B, mem + H, TRAZA) son las
        `mem` filas anteriores a o[0] y las H de la propia secuencia: tras la fila mem - 1 + t esta la memoria de
        o[t], y tras la fila mem + t, la de o2[t] (que al conducir ve como mucho `mem` filas; aqui, hasta mem + H).
        Con mapa, g: (B, lado, lado) es el mapa de o[0] y g2: (H, B, lado, lado) los de o2.

        Experimento 34 (reajuste con registros): `mundo=True` aprende solo el modelo del mundo (prediccion del
        latente siguiente, recompensa y final); el valor y la politica no se tocan. Que piezas cambian lo decide
        quien llama, dejando sin gradiente las demas. `medir=True` devuelve las perdidas sin aprender nada."""
        c = self.cfg
        H = o.shape[0]
        ctxs = self.contexto_seq(h) if c.mem else None
        with torch.no_grad():
            z2 = self.codificar(o2, ctx=ctxs[:, c.mem:].transpose(0, 1) if c.mem else None, mapa=g2)
            a2, _ = self.actuar_pi(z2)
            objetivo = r + c.gamma * (1 - fin) * self.valor(z2, a2, lenta=True, modo="min")
            obj_q = self.two_hot(objetivo)
            obj_r = self.two_hot(r)
        p_aux = torch.zeros((), device=o.device)
        ctx = ctxs[:, c.mem - 1] if c.mem else None
        z = self.codificar(o[0], ctx=ctx, mapa=g)
        if c.mem and c.w_aux > 0:
            p_aux = F.mse_loss(torch.sigmoid(self.aux(ctx)), o[0][:, 15:19].clamp(0, 1))
        zs, zas = [z], []
        for t in range(H):  # la dinamica se desenrolla paso a paso; las cabezas, de una vez sobre todos los pasos
            zas.append(torch.cat([z, a[t]], -1))
            z = self._dyn(z, zas[-1])
            zs.append(z)
        zas, zp = torch.stack(zas), torch.stack(zs[1:])  # (H, B, .)
        pesos = (torch.tensor([c.rho ** t for t in range(H)], device=o.device).view(H, 1) * val / val.sum(1, keepdim=True).clamp(min=1.0))
        pf = pesos * (1.0 + (c.w_fin - 1.0) * fin)  # los finales (choque o llegada) pesan mas
        p_rew = (-(obj_r * F.log_softmax(self.rew(zas), -1)).sum(-1) * pf).sum()
        p_val = (-(obj_q * F.log_softmax(self.Q(zas), -1)).sum(-1).mean(0) * pesos).sum()
        p_cons = (F.mse_loss(zp, z2, reduction="none").mean(-1) * pesos).sum()
        p_term = (F.binary_cross_entropy_with_logits(self.term(zp).squeeze(-1), fin, reduction="none") * pf).sum()
        f = lambda x: float(x.detach())  # noqa: E731
        p_mundo = (c.w_cons * p_cons + c.w_rew * p_rew + c.w_term * p_term) / H
        if medir:
            return {"mundo": f(p_mundo), "cons": f(p_cons) / H, "rew": f(p_rew) / H, "val": f(p_val) / H,
                    "term": f(p_term) / H}
        total = p_mundo if mundo else ((c.w_cons * p_cons + c.w_rew * p_rew + c.w_val * p_val + c.w_term * p_term) / H
                                       + c.w_aux * p_aux)  # sin `mundo`, la cuenta de siempre
        self.opt.zero_grad(set_to_none=True)
        total.backward()
        norma = torch.nn.utils.clip_grad_norm_(
            [p for g in self.opt.param_groups for p in g["params"]], c.grad_clip)
        self.opt.step()
        if mundo:
            return {"total": f(total), "mundo": f(p_mundo), "cons": f(p_cons) / H, "rew": f(p_rew) / H,
                    "term": f(p_term) / H, "grad": f(norma)}

        # politica: maximiza el valor (normalizado) mas un poco de entropia, sobre los latentes ya calculados
        zd = torch.stack(zs[:H]).detach()
        ap, logp = self.actuar_pi(zd)
        for p in self.Q.parameters():
            p.requires_grad_(False)
        q = self.valor(zd, ap)
        for p in self.Q.parameters():
            p.requires_grad_(True)
        self.escala.update(q[0])
        p_pi = ((c.entropy_coef * logp - q / self.escala.valor) * pesos).sum() / H
        self.opt_pi.zero_grad(set_to_none=True)
        p_pi.backward()
        torch.nn.utils.clip_grad_norm_(self.pi.parameters(), c.grad_clip)
        self.opt_pi.step()

        with torch.no_grad():
            for pl, p in zip(self.Q_lenta.parameters(), self.Q.parameters()):
                pl.lerp_(p, c.tau)
        return {"total": f(total), "mundo": f(p_mundo), "cons": f(p_cons) / H, "rew": f(p_rew) / H, "val": f(p_val) / H, "term": f(p_term) / H,
                "pi": f(p_pi), "q": f(q.mean()), "escala": self.escala.valor, "grad": f(norma), "aux": f(p_aux)}

    # ------------------------------------------------------------------ conducir
    @torch.no_grad()
    def _valor_secuencias(self, z, acciones):
        """Lo que se espera ganar con cada secuencia de ordenes (H, N, 2) desde el latente z (N, L)."""
        c = self.cfg
        G = torch.zeros(z.shape[0])
        desc = torch.ones(z.shape[0])
        for t in range(acciones.shape[0]):
            G = G + desc * self.recompensa(z, acciones[t])
            z = self.siguiente(z, acciones[t])
            vivo = (self.term(z).squeeze(-1) < 0).float()  # prob. de final < 0,5
            desc = desc * c.gamma * vivo
        a, _ = self.actuar_pi(z)
        return G + desc * self.valor(z, a)

    @torch.no_grad()
    def valor_imaginado(self, z, a, pasos: int):
        """Lo que el modelo espera ganar dando la orden a (N, 2) desde z (N, L) y siguiendo despues su propia
        politica: imagina `pasos` decisiones con su dinamica, su recompensa y su prediccion de final, y cierra con
        su valor. Con pasos=0 es el valor aprendido tal cual. (Experimento 27.)"""
        c = self.cfg
        G = torch.zeros(z.shape[0])
        desc = torch.ones(z.shape[0])
        for _ in range(pasos):
            G = G + desc * self.recompensa(z, a)
            z = self.siguiente(z, a)
            desc = desc * c.gamma * (self.term(z).squeeze(-1) < 0).float()
            a = self.actuar_pi(z, False)[0]
        return G + desc * self.valor(z, a)

    @torch.no_grad()
    def final_imaginado(self, z, a, pasos: int):
        """Si el modelo imagina que el episodio se acaba en las proximas `pasos` decisiones, dando la orden a (N, 2)
        desde z (N, L) y siguiendo despues su politica (el mismo recorrido que valor_imaginado). Devuelve la
        decision en que se acaba (0 = la primera; -1 = no se acaba) y la recompensa imaginada de esa decision: un
        choque resta 10 y llegar suma 100, asi que el signo dice cual de los dos finales imagina. (Experimento 33.)"""
        paso = torch.full((z.shape[0],), -1, dtype=torch.long)
        r_fin = torch.zeros(z.shape[0])
        for t in range(pasos):
            r = self.recompensa(z, a)
            z = self.siguiente(z, a)
            fin = (self.term(z).squeeze(-1) >= 0) & (paso < 0)
            paso[fin] = t
            r_fin[fin] = r[fin]
            a = self.actuar_pi(z, False)[0]
        return paso, r_fin

    @torch.no_grad()
    def planificar(self, obs: np.ndarray, t0: bool, explorar: bool, hist=None, mapa=None) -> np.ndarray:
        """Orden en [-1, 1]^2 planificando en el latente (MPPI). `t0`: primer paso del episodio. `hist`: la
        memoria (mem, TRAZA) si el modelo la usa. `mapa`: el mapa local (lado, lado) si el modelo lo usa."""
        c = self.cfg
        H, N = c.horizon, c.n_samples
        z = self.codificar(torch.as_tensor(obs, dtype=torch.float32).view(1, -1), self._hist(hist),
                           mapa=self._mapa(mapa))
        acciones = torch.empty(H, N, c.act_dim)
        if c.n_pi > 0:
            zp = z.repeat(c.n_pi, 1)
            for t in range(H):
                acciones[t, :c.n_pi], _ = self.actuar_pi(zp)
                zp = self.siguiente(zp, acciones[t, :c.n_pi])
        z = z.repeat(N, 1)
        media = torch.zeros(H, c.act_dim)
        if not t0 and self._media is not None:
            media[:-1] = self._media[1:]
        std = torch.full((H, c.act_dim), c.max_std)
        for _ in range(c.iters):
            ruido = torch.randn(H, N - c.n_pi, c.act_dim)
            acciones[:, c.n_pi:] = (media.unsqueeze(1) + std.unsqueeze(1) * ruido).clamp(-1, 1)
            v = self._valor_secuencias(z, acciones).nan_to_num(0.0)
            idx = torch.topk(v, c.n_elite).indices
            ve, ae = v[idx], acciones[:, idx]
            p = torch.exp(c.temp * (ve - ve.max()))
            p = p / p.sum()
            media = (p.view(1, -1, 1) * ae).sum(1)
            std = ((p.view(1, -1, 1) * (ae - media.unsqueeze(1)) ** 2).sum(1)).sqrt().clamp(c.min_std, c.max_std)
        self._media = media
        a = ae[0, int(torch.multinomial(p, 1))]
        if explorar:
            a = a + std[0] * torch.randn(c.act_dim)
        return a.clamp(-1, 1).numpy()

    @torch.no_grad()
    def politica(self, obs: np.ndarray, muestrear: bool = False, hist=None, mapa=None) -> np.ndarray:
        """Orden de la politica sola, sin planificar."""
        z = self.codificar(torch.as_tensor(obs, dtype=torch.float32).view(1, -1), self._hist(hist),
                           mapa=self._mapa(mapa))
        return self.actuar_pi(z, muestrear)[0][0].numpy()

    @torch.no_grad()
    def vehiculo_estimado(self, hist) -> np.ndarray:
        """Los 4 parametros del vehiculo (0-1) que la salida auxiliar lee de la memoria. Solo para medir."""
        return torch.sigmoid(self.aux(self.contexto(self._hist(hist))))[0].numpy()

    # ------------------------------------------------------------------ disco
    def pesos(self) -> dict:
        # siempre en procesador: los conductores y el examen lo cargan sin tarjeta grafica
        return {"cfg": asdict(self.cfg), "modelo": {k: v.detach().cpu() for k, v in self.state_dict().items()},
                "escala": self.escala.v}

    @staticmethod
    def cargar(ruta: str) -> "Agente":
        d = torch.load(ruta, map_location="cpu", weights_only=False)
        ag = Agente(Cfg(**d["cfg"]))
        ag.load_state_dict(d["modelo"])
        ag.escala.v = d.get("escala")
        ag.eval()
        return ag
