"""
Расчёт напряжений в угловом сварном шве, которым диафрагма
приваривается к стенке и поясу коробчатой балки.

Модель:
  - Диафрагма воспринимает поперечную силу, передавая её стенкам
    через угловые швы.
  - Шов по контуру диафрагмы (периметр) несёт срезающие и нормальные
    напряжения.
  - Концентрация напряжений в шве учитывается через коэффициент Kt
    (по умолчанию принимается по EC3 / IIW-рекомендациям).

Типы швов диафрагмы:
  1. «Шов по стенке»  — вертикальный угловой шов высотой h_w
  2. «Шов по поясу»   — горизонтальный угловой шов шириной b_f
"""

from dataclasses import dataclass
import numpy as np
from .box_beam import BoxBeam


@dataclass
class WeldParameters:
    """
    Геометрия и нормативные характеристики сварного шва.

    Parameters
    ----------
    a_w : float
        Расчётная высота углового шва (катет × 0.707), м
    Kt_web : float
        Коэффициент концентрации напряжений для шва по стенке.
        По EC3 рекомендуется: FAT-класс 71 → Kt ≈ 1.0 (уже учтён в S-N).
        Здесь — дополнительный конструктивный Kt.
    Kt_flange : float
        Коэффициент концентрации напряжений для шва по поясу.
    """
    a_w: float        # катет шва × 0.707, м
    Kt_web: float = 1.0
    Kt_flange: float = 1.25


@dataclass
class DiaphragmWeldStress:
    """
    Вычисляет напряжения в швах диафрагмы.

    Parameters
    ----------
    beam : BoxBeam
    weld : WeldParameters
    """
    beam: BoxBeam
    weld: WeldParameters

    # ─── Швы по стенке ────────────────────────────────────────────────────────

    def tau_web(self, x: np.ndarray,
                q: float = 0.0, P: float = 0.0,
                x_P: float = None) -> np.ndarray:
        """
        Срезающее напряжение в вертикальном шве диафрагма–стенка, Па.

        Каждая стенка воспринимает половину поперечной силы.
        Шов длиной h_w = h (высота стенки) несёт:

            τ_w = Q / (2 * h_w * a_w) * Kt_web
        """
        Q = self.beam.shear_force(x, q=q, P=P, x_P=x_P)
        h_w = self.beam.section.h
        a_w = self.weld.a_w
        tau = np.abs(Q) / (2 * h_w * a_w) * self.weld.Kt_web
        return tau

    def sigma_web_normal(self, x: np.ndarray,
                         q: float = 0.0, P: float = 0.0,
                         x_P: float = None,
                         q_lateral: float = 0.0) -> np.ndarray:
        """
        Нормальное напряжение в шве по стенке от изгиба стенки между
        соседними диафрагмами под действием поперечного давления
        на стенку (например, ветровое или гидростатическое давление).

        Нагрузка вдоль оси балки q вызывает только касательные
        напряжения в стенке (от поперечной силы), но не изгибает
        стенку поперечно — для этого нужно отдельное боковое давление.

        Parameters
        ----------
        q_lateral : Па  — нормированное боковое давление на стенку (Н/м²)

        Формула:
            M_loc = q_lateral * a_d² / 10  (Н·м / м ширины)
            W_loc = t_w² / 6               (м³ / м ширины)
            σ_n   = M_loc / W_loc * Kt

        Returns
        -------
        sigma : ndarray, Па
        """
        x = np.asarray(x, dtype=float)
        if q_lateral == 0.0:
            return np.zeros_like(x)
        a_d = self.beam.a_d
        t_w = self.beam.section.t_w
        W_loc = t_w ** 2 / 6
        M_loc = q_lateral * a_d ** 2 / 10
        sigma = M_loc / W_loc * self.weld.Kt_web
        return np.full_like(x, sigma)

    def tau_eq_web(self, x: np.ndarray,
                   q: float = 0.0, P: float = 0.0,
                   x_P: float = None,
                   q_lateral: float = 0.0) -> np.ndarray:
        """
        Эквивалентное напряжение в шве по стенке (von Mises):

            σ_eq = sqrt(σ_n² + 3·τ²)
        """
        tau = self.tau_web(x, q=q, P=P, x_P=x_P)
        sigma_n = self.sigma_web_normal(x, q_lateral=q_lateral)
        return np.sqrt(sigma_n ** 2 + 3 * tau ** 2)

    # ─── Швы по поясу ─────────────────────────────────────────────────────────

    def tau_flange(self, x: np.ndarray,
                   q: float = 0.0, P: float = 0.0,
                   x_P: float = None) -> np.ndarray:
        """
        Срезающее напряжение в горизонтальном шве диафрагма–пояс, Па.

        Диафрагма передаёт на пояс нормальную силу N_d:
            N_d = M(x) / h  (от разности моментов на гранях панели)

        Для крайних швов:
            τ_f = N_d / (2 * b * a_w) * Kt_flange

        Здесь берём среднее значение N_d = ΔM/a_d × a_d/2 ≈ Q(x).
        """
        Q = self.beam.shear_force(x, q=q, P=P, x_P=x_P)
        b_f = self.beam.section.b
        a_w = self.weld.a_w
        tau = np.abs(Q) / (2 * b_f * a_w) * self.weld.Kt_flange
        return tau

    def sigma_flange_normal(self, x: np.ndarray,
                            q: float = 0.0, P: float = 0.0,
                            x_P: float = None) -> np.ndarray:
        """
        Нормальное напряжение вдоль шва пояса от общего изгиба балки.
        Вычисляется как σ = M(x) * (h/2) / Iz — напряжение в поясе,
        передаваемое через шов.
        """
        M = self.beam.bending_moment(x, q=q, P=P, x_P=x_P)
        z_flange = self.beam.section.h / 2
        sigma = M * z_flange / self.beam.section.Iz * self.weld.Kt_flange
        return sigma

    def tau_eq_flange(self, x: np.ndarray,
                      q: float = 0.0, P: float = 0.0,
                      x_P: float = None) -> np.ndarray:
        """
        Эквивалентное напряжение в шве пояса (von Mises):

            σ_eq = sqrt(σ²  + 3·τ²)
        """
        tau = self.tau_flange(x, q=q, P=P, x_P=x_P)
        sigma = self.sigma_flange_normal(x, q=q, P=P, x_P=x_P)
        return np.sqrt(sigma ** 2 + 3 * tau ** 2)

    # ─── Сводка в опасном сечении ─────────────────────────────────────────────

    def critical_stresses(self, q: float = 0.0, P: float = 0.0,
                          x_P: float = None,
                          q_lateral: float = 0.0) -> dict:
        """
        Возвращает напряжения в обоих типах швов для всех диафрагм.

        Parameters
        ----------
        q          : Н/м  — равномерная нагрузка вдоль оси балки
        P          : Н    — сосредоточенная сила
        x_P        : м    — положение P (None = середина пролёта)
        q_lateral  : Па   — боковое давление на стенку (необязательно)
        """
        positions = self.beam.diaphragm_positions
        if len(positions) == 0:
            raise ValueError("В балке нет промежуточных диафрагм (проверьте шаг a_d)")

        tau_w    = self.tau_web(positions, q=q, P=P, x_P=x_P)
        tau_eq_w = self.tau_eq_web(positions, q=q, P=P, x_P=x_P, q_lateral=q_lateral)
        tau_f    = self.tau_flange(positions, q=q, P=P, x_P=x_P)
        tau_eq_f = self.tau_eq_flange(positions, q=q, P=P, x_P=x_P)

        return {
            "x_diaphragms, м": positions,
            "τ_шов_стенка, МПа": tau_w / 1e6,
            "σ_eq_шов_стенка, МПа": tau_eq_w / 1e6,
            "τ_шов_пояс, МПа": tau_f / 1e6,
            "σ_eq_шов_пояс, МПа": tau_eq_f / 1e6,
        }
