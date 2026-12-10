"""La regla de parar del conjunto de modelos del mundo (experimentos 27 y 33). Sin torch: la usan igual el examen
(latente.py, decision a decision) y el analisis de trazas (experiments/33_latente_parar/elegir.py).

En cada decision el conjunto da dos datos sobre la orden que ha elegido:
  nota      lo que los modelos esperan ganar con ella (media de los modelos)
  n_choque  cuantos modelos imaginan que, dandola y siguiendo su politica, el episodio se acaba con un choque
            dentro de lo que imaginan (5 s)

  veto=u       en la primera decision, no arranca si la nota queda por debajo de u            (experimento 27)
  aborta=u     despues, abandona si la nota queda por debajo de u...                           (experimento 27)
  persiste=k   ...durante k decisiones seguidas (1 = en cuanto baja, lo de siempre)            (experimento 33)
  choque=m     para si al menos m modelos imaginan un choque...                                (experimento 33)
  choque_k=k   ...durante k decisiones seguidas; en la primera decision cuenta como no arrancar
"""
from __future__ import annotations

SIGUE, NO_ARRANCA, ABANDONA = 0, 1, 2


class Regla:
    def __init__(self, veto: float | None = None, aborta: float | None = None, persiste: int = 1, choque: int = 0,
                 choque_k: int = 1):
        assert persiste >= 1 and choque_k >= 1 and choque >= 0, (persiste, choque, choque_k)
        self.veto, self.aborta, self.persiste = veto, aborta, int(persiste)
        self.choque, self.choque_k = int(choque), int(choque_k)
        self.reset()

    @property
    def activa(self) -> bool:
        return self.veto is not None or self.aborta is not None or self.choque > 0

    def reset(self) -> None:
        self._bajo, self._ch = 0, 0

    def decide(self, t0: bool, nota: float, n_choque: int = 0) -> int:
        """Que hacer en esta decision. Hay que llamarla en todas, en orden, tras reset() al empezar el episodio."""
        self._bajo = self._bajo + 1 if (self.aborta is not None and nota < self.aborta) else 0
        self._ch = self._ch + 1 if (self.choque > 0 and n_choque >= self.choque) else 0
        if t0 and self.veto is not None and nota < self.veto:
            return NO_ARRANCA
        if not t0 and self.aborta is not None and self._bajo >= self.persiste:
            return ABANDONA
        if self.choque > 0 and self._ch >= self.choque_k:
            return NO_ARRANCA if t0 else ABANDONA
        return SIGUE


def dispara(regla: Regla, notas, choques) -> tuple[int, int]:
    """Sobre la traza de un episodio conducido SIN regla: (decision en la que la regla habria parado, -1 si en
    ninguna; que habria hecho). Hasta esa decision el episodio con regla es identico al grabado."""
    regla.reset()
    for i, (v, c) in enumerate(zip(notas, choques)):
        d = regla.decide(i == 0, float(v), int(c))
        if d:
            return i, d
    return -1, SIGUE
