"""
Transient 1D radial heat conduction in a cylinder, by the method of lines.

    ρ·Cₚ(T)·∂T/∂t = (1/r)·∂/∂r[r·k(T)·∂T/∂r] + Q_vol(t)

    r = 0:  ∂T/∂r = 0                    (symmetry)
    r = R:  −k·∂T/∂r = h·(T_s − T_∞)     (convection)

Space is discretised with central differences and time is integrated in years.
"""

import numpy as np
from scipy.integrate import solve_ivp

from aethon.constants import DEFAULT_RTOL, SEC_PER_YEAR


class WasteForm:
    """
    Thermal model of one cylindrical canister.

    ``properties`` holds the callables ``decay`` (t [yr] → W/kg), ``cp``
    (T [K] → J/(kg·K)) and ``k`` (T [K] → W/(m·K)).  ``cooling_years`` is the
    decay time already elapsed when the transient starts.
    """

    def __init__(
        self,
        R: float,
        ambient_T: float,
        h_coeff: float,
        loading_fraction: float,
        properties: dict,
        cooling_years: float,
        effective_density: float,
        n_nodes: int = 50,
    ):
        self.R = R
        self.T_inf = ambient_T
        self.h = h_coeff
        self.loading = loading_fraction
        self.t_cool = cooling_years
        self.rho = effective_density

        self.decay_f = properties["decay"]
        self.cp_f = properties["cp"]
        self.k_f = properties["k"]

        self.N = n_nodes
        self.r = np.linspace(0, R, n_nodes)
        self.dr = R / (n_nodes - 1)
        self.inv_r = np.zeros(n_nodes)
        self.inv_r[1:] = 1.0 / self.r[1:]

    def get_source_term(self, t_sim_years: float) -> float:
        """Volumetric heat generation [W/m³] at a time since encapsulation."""
        return self.decay_f(t_sim_years + self.t_cool) * self.rho * self.loading

    def model_derivative(self, t_yrs: float, T: np.ndarray) -> np.ndarray:
        """dT/dt [K/yr] at every radial node."""
        k = self.k_f(T)
        cp = self.cp_f(T)
        Q_vol = self.get_source_term(t_yrs)

        alpha = (k / (self.rho * cp)) * SEC_PER_YEAR
        source = (Q_vol / (self.rho * cp)) * SEC_PER_YEAR

        dT_dt = np.zeros_like(T)

        d2T_dr2 = (T[2:] - 2 * T[1:-1] + T[:-2]) / (self.dr**2)
        dT_dr = (T[2:] - T[:-2]) / (2 * self.dr)
        dT_dt[1:-1] = (
            alpha[1:-1] * (d2T_dr2 + self.inv_r[1:-1] * dT_dr) + source[1:-1]
        )

        # At r = 0, L'Hôpital turns (1/r)·∂T/∂r into ∂²T/∂r²
        dT_dt[0] = alpha[0] * (4 * (T[1] - T[0]) / (self.dr**2)) + source[0]

        # At r = R, an energy balance over the outer half-cell
        q_cond = k[-1] * (T[-2] - T[-1]) / self.dr
        q_conv = self.h * (T[-1] - self.T_inf)
        dT_dt[-1] = (
            (2.0 / (self.rho * cp[-1] * self.dr)) * (q_cond - q_conv)
            + Q_vol / (self.rho * cp[-1])
        ) * SEC_PER_YEAR

        return dT_dt

    def peak_detector(self, t: float, T: np.ndarray) -> float:
        """``solve_ivp`` event: dT/dt at the centre, zero when it peaks."""
        term = SEC_PER_YEAR / (self.rho * self.cp_f(T[0]))
        alpha = self.k_f(T[0]) * term
        d2T = 4 * (T[1] - T[0]) / (self.dr**2)
        return alpha * d2T + self.get_source_term(t) * term

    peak_detector.terminal = True
    peak_detector.direction = -1

    def solve_for_peak(self, max_years: float = 50.0) -> tuple:
        """
        Integrate from a uniform T_∞ until the centre temperature peaks.

        Returns ``(t_peak [yr], T_center [K], T_surface [K])``.  If no peak
        occurs within *max_years*, reports the hottest centre temperature seen.
        """
        sol = solve_ivp(
            fun=self.model_derivative,
            t_span=(0, max_years),
            y0=np.ones(self.N) * self.T_inf,
            method="BDF",
            events=self.peak_detector,
            rtol=DEFAULT_RTOL,
        )
        peaked = sol.status == 1
        T_center = sol.y[0, -1] if peaked else np.max(sol.y[0])
        return sol.t[-1], T_center, sol.y[-1, -1]
