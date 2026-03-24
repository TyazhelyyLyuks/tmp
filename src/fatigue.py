"""
Расчёт усталостной повреждаемости сварного шва.

Методики:
  1. Линейное суммирование Майнера–Пальмгрена.
  2. Кривые S-N по EN 1993-1-9 (EC3) / IIW.
  3. Диаграмма Гудмана для учёта среднего напряжения.
  4. Метод подсчёта циклов Rain-Flow (упрощённая реализация).

Классы деталей (FAT-категории) для угловых швов диафрагм
по EC3 (таблица 8.5):
  - Шов по стенке (продольный угловой): FAT 71
  - Шов по поясу (поперечный угловой): FAT 63 или FAT 71
    в зависимости от направления нагружения.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Sequence
import numpy as np
from scipy.interpolate import interp1d


# ─── Кривые S-N (EC3 / IIW) ───────────────────────────────────────────────────

# Параметры для двухнаклонной кривой S-N по EC3:
#   σ_R = ΔσC * (2e6 / N)^(1/m)
#   m = 3 при N ≤ N_L (5×10⁶ — колено кривой)
#   m = 5 при N_L < N ≤ N_D (горизонтальный порог при N = 1×10⁸)
#
# ΔσC — категория детали при N = 2×10⁶ циклов (FAT-значение), МПа.

EC3_SN_PARAMS = {
    # FAT-категория: (ΔσC МПа, N_R=2e6, N_L=5e6, N_D=1e8, m1=3, m2=5)
    36:  (36,  2e6, 5e6, 1e8, 3, 5),
    40:  (40,  2e6, 5e6, 1e8, 3, 5),
    45:  (45,  2e6, 5e6, 1e8, 3, 5),
    50:  (50,  2e6, 5e6, 1e8, 3, 5),
    56:  (56,  2e6, 5e6, 1e8, 3, 5),
    63:  (63,  2e6, 5e6, 1e8, 3, 5),
    71:  (71,  2e6, 5e6, 1e8, 3, 5),
    80:  (80,  2e6, 5e6, 1e8, 3, 5),
    90:  (90,  2e6, 5e6, 1e8, 3, 5),
    100: (100, 2e6, 5e6, 1e8, 3, 5),
    112: (112, 2e6, 5e6, 1e8, 3, 5),
    125: (125, 2e6, 5e6, 1e8, 3, 5),
    140: (140, 2e6, 5e6, 1e8, 3, 5),
    160: (160, 2e6, 5e6, 1e8, 3, 5),
}


def N_at_stress(delta_sigma: float, fat_class: int) -> float:
    """
    Число циклов до разрушения N при размахе напряжения Δσ (МПа)
    по двухнаклонной кривой EC3.

    Parameters
    ----------
    delta_sigma : МПа
    fat_class : FAT-категория (например 71)

    Returns
    -------
    N : float  (np.inf если ниже порога усталости)
    """
    if fat_class not in EC3_SN_PARAMS:
        raise ValueError(f"FAT-класс {fat_class} не найден. Доступны: {sorted(EC3_SN_PARAMS)}")

    dsc, N_R, N_L, N_D, m1, m2 = EC3_SN_PARAMS[fat_class]

    # Порог усталости (cut-off limit) по EC3: ΔσD = ΔσC * (2e6/N_D)^(1/m2)
    delta_D = dsc * (N_R / N_D) ** (1 / m2)

    if delta_sigma <= 0:
        return np.inf
    if delta_sigma < delta_D:
        return np.inf

    # Колено кривой: σ_L = σC * (2e6/5e6)^(1/3)
    delta_L = dsc * (N_R / N_L) ** (1 / m1)

    if delta_sigma >= delta_L:
        # Крутой участок (m=3)
        return N_R * (dsc / delta_sigma) ** m1
    else:
        # Пологий участок (m=5)
        return N_L * (delta_L / delta_sigma) ** m2


def stress_at_N(N: float, fat_class: int) -> float:
    """
    Допустимый размах напряжения Δσ при заданном числе циклов N
    по кривой EC3. МПа.
    """
    if fat_class not in EC3_SN_PARAMS:
        raise ValueError(f"FAT-класс {fat_class} не найден")

    dsc, N_R, N_L, N_D, m1, m2 = EC3_SN_PARAMS[fat_class]
    delta_L = dsc * (N_R / N_L) ** (1 / m1)
    delta_D = dsc * (N_R / N_D) ** (1 / m2)

    if N <= 0:
        return np.inf
    if N >= N_D:
        return delta_D
    if N >= N_L:
        return delta_L * (N_L / N) ** (1 / m2)
    return dsc * (N_R / N) ** (1 / m1)


# ─── Диаграмма Гудмана ────────────────────────────────────────────────────────

def goodman_equivalent(delta_sigma: float,
                       sigma_mean: float,
                       sigma_uts: float) -> float:
    """
    Приведённый размах напряжения по линейной диаграмме Гудмана:

        Δσ_eq = Δσ / (1 - σ_mean / σ_UTS)

    Parameters
    ----------
    delta_sigma : размах (амплитуда × 2), МПа
    sigma_mean  : среднее напряжение цикла, МПа
    sigma_uts   : предел прочности, МПа

    Returns
    -------
    delta_sigma_eq : МПа
    """
    if sigma_uts <= 0:
        raise ValueError("sigma_uts должен быть > 0")
    if sigma_mean >= sigma_uts:
        raise ValueError("sigma_mean >= sigma_uts — статическое разрушение")
    return delta_sigma / (1.0 - sigma_mean / sigma_uts)


# ─── Правило Майнера (линейное суммирование) ──────────────────────────────────

@dataclass
class LoadBlock:
    """
    Блок нагружения для расчёта по Майнеру.

    Parameters
    ----------
    delta_sigma : размах напряжения в блоке, МПа
    n_cycles    : число циклов в блоке за расчётный период
    sigma_mean  : среднее напряжение (для поправки Гудмана), МПа
    """
    delta_sigma: float    # МПа
    n_cycles: float       # количество циклов
    sigma_mean: float = 0.0


@dataclass
class MinerDamage:
    """
    Вычисляет накопленное повреждение по правилу Майнера–Пальмгрена.

    D = Σ (n_i / N_i)

    Разрушение при D ≥ D_cr (обычно 1.0, для ответственных конструкций
    принимают 0.5).

    Parameters
    ----------
    fat_class : int
        FAT-категория по EC3
    D_cr : float
        Критическое повреждение (по умолчанию 1.0)
    use_goodman : bool
        Применять ли поправку Гудмана
    sigma_uts : float
        Предел прочности (нужен для поправки Гудмана), МПа
    """
    fat_class: int = 71
    D_cr: float = 1.0
    use_goodman: bool = False
    sigma_uts: float = 510.0   # МПа (С355 / аналог)

    blocks: list[LoadBlock] = field(default_factory=list)

    def add_block(self, delta_sigma: float, n_cycles: float,
                  sigma_mean: float = 0.0):
        """Добавить блок нагружения."""
        self.blocks.append(LoadBlock(delta_sigma, n_cycles, sigma_mean))

    def damage_per_block(self) -> list[dict]:
        """
        Повреждение по каждому блоку.

        Returns
        -------
        list of dicts с ключами:
            Δσ_МПа, n_i, N_i, d_i
        """
        result = []
        for b in self.blocks:
            ds = b.delta_sigma
            if self.use_goodman and b.sigma_mean != 0.0:
                ds = goodman_equivalent(ds, b.sigma_mean, self.sigma_uts)
            Ni = N_at_stress(ds, self.fat_class)
            di = b.n_cycles / Ni if Ni < np.inf else 0.0
            result.append({
                "Δσ, МПа": b.delta_sigma,
                "Δσ_eq (Гудман), МПа": ds,
                "σ_mean, МПа": b.sigma_mean,
                "n_i, циклов": b.n_cycles,
                "N_i, циклов": Ni,
                "d_i": di,
            })
        return result

    @property
    def D(self) -> float:
        """Суммарное накопленное повреждение D = Σ d_i."""
        return sum(r["d_i"] for r in self.damage_per_block())

    @property
    def is_failed(self) -> bool:
        """True, если D ≥ D_cr."""
        return self.D >= self.D_cr

    @property
    def residual_life_fraction(self) -> float:
        """Доля оставшегося ресурса (1 - D/D_cr)."""
        return max(0.0, 1.0 - self.D / self.D_cr)

    def equivalent_stress_range(self) -> float:
        """
        Эквивалентный (взвешенный) размах напряжения по правилу Майнера:

            Δσ_eq = ( Σ n_i * Δσ_i^m / Σ n_i )^(1/m)

        при m = 3 (крутой участок).
        """
        m = 3
        total_n = sum(b.n_cycles for b in self.blocks)
        if total_n == 0:
            return 0.0
        weighted = sum(b.n_cycles * b.delta_sigma ** m for b in self.blocks)
        return (weighted / total_n) ** (1 / m)

    def summary(self) -> dict:
        return {
            "FAT-класс": self.fat_class,
            "D_cr": self.D_cr,
            "Накопленное повреждение D": self.D,
            "Разрушение": self.is_failed,
            "Остаточный ресурс, %": round(self.residual_life_fraction * 100, 2),
            "Δσ_eq (взвешенный), МПа": round(self.equivalent_stress_range(), 2),
        }


# ─── Rain-Flow подсчёт циклов (упрощённый алгоритм ASTM E 1049) ──────────────

def rainflow_count(signal: np.ndarray) -> list[tuple[float, float, float]]:
    """
    Упрощённый Rain-Flow подсчёт циклов по сигналу напряжений.

    Parameters
    ----------
    signal : 1D-массив значений напряжений (временная история)

    Returns
    -------
    cycles : список кортежей (range, mean, count)
        range  — размах полуцикла/цикла
        mean   — среднее напряжение
        count  — 0.5 для полуцикла, 1.0 для полного цикла
    """
    # Извлекаем пики и впадины (реверсивные точки)
    s = np.asarray(signal, dtype=float)
    diff = np.diff(s)
    # Индексы реверсов: смена знака производной
    rev_idx = np.where(np.diff(np.sign(diff)) != 0)[0] + 1
    rev_idx = np.concatenate([[0], rev_idx, [len(s) - 1]])
    pts = s[rev_idx]

    # Алгоритм ASTM E 1049 (упрощённый «стек»)
    stack = []
    cycles = []

    for pt in pts:
        stack.append(pt)
        while len(stack) >= 3:
            X = abs(stack[-1] - stack[-2])
            Y = abs(stack[-2] - stack[-3])
            if X >= Y:
                rng = Y
                mean = (stack[-2] + stack[-3]) / 2
                if len(stack) == 3:
                    cycles.append((rng, mean, 0.5))
                    stack.pop(-3)
                else:
                    cycles.append((rng, mean, 1.0))
                    stack.pop(-2)
                    stack.pop(-2)
            else:
                break

    # Остаток стека — полуциклы
    for i in range(len(stack) - 1):
        rng = abs(stack[i + 1] - stack[i])
        mean = (stack[i + 1] + stack[i]) / 2
        cycles.append((rng, mean, 0.5))

    return cycles


def rainflow_to_blocks(cycles: list[tuple[float, float, float]],
                       bin_edges: np.ndarray = None,
                       n_bins: int = 10) -> list[LoadBlock]:
    """
    Группирует циклы Rain-Flow в блоки нагружения (гистограмма по размаху).

    Parameters
    ----------
    cycles : результат rainflow_count()
    bin_edges : границы диапазонов (МПа); если None — строится автоматически
    n_bins : число диапазонов при автоматическом построении

    Returns
    -------
    blocks : list[LoadBlock]
    """
    if not cycles:
        return []

    ranges = np.array([c[0] for c in cycles])
    means  = np.array([c[1] for c in cycles])
    counts = np.array([c[2] for c in cycles])

    if bin_edges is None:
        bin_edges = np.linspace(0, ranges.max() * 1.001, n_bins + 1)

    blocks = []
    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (ranges >= lo) & (ranges < hi)
        n_total = counts[mask].sum()
        if n_total > 0:
            ds_mid = (lo + hi) / 2
            sm_mean = float(np.average(means[mask], weights=counts[mask]))
            blocks.append(LoadBlock(
                delta_sigma=ds_mid,
                n_cycles=float(n_total),
                sigma_mean=sm_mean,
            ))
    return blocks
