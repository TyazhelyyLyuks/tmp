"""
Геометрия и сечение коробчатой балки.

Балка прямоугольного замкнутого сечения с двумя стенками,
верхним и нижним поясами. Диафрагмы вварены в пролётах
с шагом a_d.

Система координат:
    x  — вдоль оси балки
    y  — горизонталь в плоскости сечения
    z  — вертикаль (вверх положительно)
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class BoxBeamSection:
    """
    Поперечное сечение коробчатой балки.

    Parameters
    ----------
    b : float
        Ширина сечения (расстояние между осями стенок), м
    h : float
        Высота сечения (расстояние между осями поясов), м
    t_w : float
        Толщина стенки, м
    t_f : float
        Толщина пояса, м
    """

    b: float        # ширина, м
    h: float        # высота, м
    t_w: float      # толщина стенки, м
    t_f: float      # толщина пояса, м

    def __post_init__(self):
        self._validate()

    def _validate(self):
        for name, val in [("b", self.b), ("h", self.h),
                          ("t_w", self.t_w), ("t_f", self.t_f)]:
            if val <= 0:
                raise ValueError(f"{name} должно быть положительным, получено {val}")
        if self.t_w >= self.b / 2:
            raise ValueError("Толщина стенки слишком велика относительно ширины сечения")
        if self.t_f >= self.h / 2:
            raise ValueError("Толщина пояса слишком велика относительно высоты сечения")

    # ── Площади элементов ─────────────────────────────────────────────────────

    @property
    def A_web(self) -> float:
        """Площадь одной стенки, м²"""
        return self.h * self.t_w

    @property
    def A_flange(self) -> float:
        """Площадь одного пояса, м²"""
        return self.b * self.t_f

    @property
    def A_total(self) -> float:
        """Полная площадь сечения (два пояса + две стенки), м²"""
        return 2 * self.A_flange + 2 * self.A_web

    # ── Момент инерции и момент сопротивления ────────────────────────────────

    @property
    def Iz(self) -> float:
        """
        Момент инерции относительно горизонтальной нейтральной оси (z = 0 — середина
        высоты), м⁴.

        Формула для тонкостенного прямоугольного замкнутого сечения:
            I = 2 * [t_f * b * (h/2)²]        — вклад поясов
              + 2 * [t_w * h³ / 12]            — вклад стенок
        """
        I_flanges = 2 * self.t_f * self.b * (self.h / 2) ** 2
        I_webs = 2 * self.t_w * self.h ** 3 / 12
        return I_flanges + I_webs

    @property
    def W_el(self) -> float:
        """Упругий момент сопротивления, м³"""
        return self.Iz / (self.h / 2)

    # ── Крутильные характеристики (Бредт) ────────────────────────────────────

    @property
    def A_enc(self) -> float:
        """Площадь, охватываемая средней линией замкнутого контура, м²"""
        return self.b * self.h

    @property
    def It(self) -> float:
        """
        Крутильная жёсткость (момент инерции при кручении) по Бредту, м⁴.

            J_t = 4 * A_enc² / (2 * (b/t_f + h/t_w))
        """
        perimeter_integral = 2 * (self.b / self.t_f + self.h / self.t_w)
        return 4 * self.A_enc ** 2 / perimeter_integral

    # ── Удобный вывод ─────────────────────────────────────────────────────────

    def summary(self) -> dict:
        return {
            "A_total, м²": self.A_total,
            "Iz, м⁴": self.Iz,
            "W_el, м³": self.W_el,
            "It (Бредт), м⁴": self.It,
        }


@dataclass
class BoxBeam:
    """
    Коробчатая балка с диафрагмами на свободных опорах.

    Parameters
    ----------
    section : BoxBeamSection
    L : float
        Пролёт балки, м
    a_d : float
        Шаг диафрагм, м
    t_d : float
        Толщина диафрагмы, м
    E : float
        Модуль Юнга материала, Па (сталь по умолчанию)
    nu : float
        Коэффициент Пуассона
    """

    section: BoxBeamSection
    L: float
    a_d: float
    t_d: float
    E: float = 2.1e11      # Па, сталь
    nu: float = 0.3

    def __post_init__(self):
        if self.L <= 0:
            raise ValueError("Пролёт L должен быть положительным")
        if self.a_d <= 0 or self.a_d > self.L:
            raise ValueError("Шаг диафрагм должен быть в диапазоне (0, L]")

    @property
    def G(self) -> float:
        """Модуль сдвига, Па"""
        return self.E / (2 * (1 + self.nu))

    @property
    def n_diaphragms(self) -> int:
        """Количество промежуточных диафрагм"""
        return max(0, int(self.L / self.a_d) - 1)

    @property
    def diaphragm_positions(self) -> np.ndarray:
        """Координаты x промежуточных диафрагм, м"""
        n = self.n_diaphragms
        if n == 0:
            return np.array([])
        return np.linspace(self.a_d, self.L - self.a_d, n)

    def bending_moment(self, x: np.ndarray, q: float = 0.0,
                       P: float = 0.0, x_P: float = None) -> np.ndarray:
        """
        Изгибающий момент M(x) для балки на двух опорах.

        Учитываются:
          - равномерно распределённая нагрузка q (Н/м)
          - сосредоточенная сила P в точке x_P (Н)

        Parameters
        ----------
        x : ndarray, координаты вдоль оси балки, м
        q : распределённая нагрузка, Н/м
        P : сосредоточенная сила, Н
        x_P : положение P, м; если None — середина пролёта

        Returns
        -------
        M : ndarray, Н·м
        """
        x = np.asarray(x, dtype=float)
        L = self.L
        if x_P is None:
            x_P = L / 2

        # Опорные реакции
        R_A_q = q * L / 2
        R_A_P = P * (L - x_P) / L

        M = np.zeros_like(x)

        # Вклад q
        M += R_A_q * x - q * x ** 2 / 2

        # Вклад P
        mask = x <= x_P
        M[mask] += R_A_P * x[mask]
        M[~mask] += R_A_P * x[~mask] - P * (x[~mask] - x_P)

        return M

    def shear_force(self, x: np.ndarray, q: float = 0.0,
                    P: float = 0.0, x_P: float = None) -> np.ndarray:
        """
        Поперечная сила Q(x).
        """
        x = np.asarray(x, dtype=float)
        L = self.L
        if x_P is None:
            x_P = L / 2

        R_A_q = q * L / 2
        R_A_P = P * (L - x_P) / L

        Q = np.zeros_like(x)
        Q += R_A_q - q * x
        mask = x <= x_P
        Q[mask] += R_A_P
        Q[~mask] += R_A_P - P

        return Q

    def normal_stress_at(self, x: np.ndarray, z: float,
                         q: float = 0.0, P: float = 0.0,
                         x_P: float = None) -> np.ndarray:
        """
        Нормальное напряжение σ_x(x, z) = M(x) * z / I_z, Па.

        z — расстояние от нейтральной оси (положительно вверх), м.
        """
        M = self.bending_moment(x, q=q, P=P, x_P=x_P)
        return M * z / self.section.Iz

    def shear_stress_web(self, x: np.ndarray,
                         q: float = 0.0, P: float = 0.0,
                         x_P: float = None) -> np.ndarray:
        """
        Среднее касательное напряжение в стенке τ(x) = Q(x) / (2 * t_w * h), Па.
        (формула для замкнутого тонкостенного сечения по Журавскому, упрощённо)
        """
        Q = self.shear_force(x, q=q, P=P, x_P=x_P)
        return Q / (2 * self.section.t_w * self.section.h)
