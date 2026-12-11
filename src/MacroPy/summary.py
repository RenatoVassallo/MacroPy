import numpy as np
import pandas as pd
from importlib.metadata import PackageNotFoundError, version

from IPython.display import Markdown

__all__ = [
    "generate_summary",
    "generate_uc_summary",
    "generate_tvarsv_summary",
    "generate_tvar_summary",
    "generate_tvpvar_summary",
]

try:
    __version__ = version("MacroPy")
except PackageNotFoundError:  # package is not installed (e.g. running from a source checkout)
    __version__ = "0.0.0+unknown"


def _format_exogenous(settings):
    pieces = []
    if getattr(settings, "constant", False):
        pieces.append("Constant")
    if getattr(settings, "timetrend", False):
        pieces.append("Trend")
    # BayesianVAR uses `exog_names`; BayesianPanelVAR uses `exo_names`. Cover both.
    pieces.extend(getattr(settings, "exo_names", []) or getattr(settings, "exog_names", []))
    return ", ".join(pieces) if pieces else "None"


def _panel_equations():
    return r"""
\begin{align*}
y_{u,t} &= \sum_{\ell=1}^{p} A_{u,\ell} y_{u,t-\ell} + C_{u} x_t + e_{u,t},
\qquad e_{u,t} \sim \mathcal{N}(0, \Sigma_u) \\
\beta_u &= \mathrm{vec}\left(A_{u,1}, \ldots, A_{u,p}\right) \\
\beta_u &\sim \mathcal{N}\!\left(\bar{\beta}, \lambda \Omega_u\right)
\end{align*}
"""


def _var_equations(settings):
    equations = r"\begin{align*}" + "\n"
    for i, var in enumerate(settings.names):
        equation = f"{var}_{{t}} &="
        for lag in range(1, settings.lags + 1):
            for j, other_var in enumerate(settings.names):
                equation += f" b_{{{i+1},{j+1}}}^{({lag})} {other_var}_{{t-{lag}}} +"
        equation += f" c_{{{i+1}}} + e_{{t}}^{{{var}}} \\\\\n"
        equations += equation
    equations += r"\end{align*}"
    return equations


def generate_summary(settings):
    """
    Generate a structured Markdown summary for MacroPy models.
    """
    linkedin_text = "Renato Vassallo"
    linkedin_url = "https://www.linkedin.com/in/renatovassallo"

    model_type = getattr(
        settings,
        "model_type",
        "Bayesian VAR" if hasattr(settings, "prior_name") else "Classic VAR",
    )
    exog_text = _format_exogenous(settings)

    if hasattr(settings, "n_units"):
        if getattr(settings, "is_balanced_panel", True):
            sample_start = settings.yy_dates[0].date()
            sample_end = settings.yy_dates[-1].date()
            obs_text = f"{settings.nobs} observations per unit"
        else:
            sample_start = min(dates[0] for dates in settings.yy_dates_units).date()
            sample_end = max(dates[-1] for dates in settings.yy_dates_units).date()
            obs_text = (
                f"{settings.min_nobs} to {settings.max_nobs} observations per unit "
                "(unit-specific windows)"
            )
        panel_block = f"""
- **Panel Units**: {', '.join(map(str, settings.units))}
- **Number of Units**: {settings.n_units}
- **Panel Structure**: {getattr(settings, "panel_balance", "Balanced")}
"""
        equations = _panel_equations()
    else:
        sample_start = pd.Timestamp(settings.dates[settings.lags]).date()
        sample_end = pd.Timestamp(settings.dates[-1]).date()
        obs_text = f"{settings.yy.shape[0]} observations"
        panel_block = ""
        equations = _var_equations(settings)

    summary = f"""
**MacroPy: A Toolbox for Bayesian Macroeconometric Analysis in Python**
Developed by [{linkedin_text}]({linkedin_url}) - Institute for Economic Analysis (IAE-CSIC)
Version {__version__}

---

**Model Specifications**  
- **Model Type**: {model_type}
- **Endogenous Variables**: {', '.join(map(str, settings.names))}
- **Exogenous Variables**: {exog_text}
- **Number of Lags**: {settings.lags}
- **Sample Period**: {sample_start} to {sample_end} ({obs_text})
{panel_block}- **Total Parameters Estimated**: {settings.ncoeff}
"""

    if hasattr(settings, "prior_name"):
        summary += f"""
---

**Bayesian Estimation Settings**
- **Posterior Simulation**: Gibbs Sampling
- **Prior Type**: {settings.prior_name}
- **Total Draws**: {settings.post_draws}
- **Burn-in**: {settings.burnin} ({settings.burnin / settings.post_draws:.0%})
"""
        if hasattr(settings, "n_units"):
            summary += f"- **Hierarchical Pooling Parameter**: lambda\n"
        covid_mode = getattr(settings, "covid_mode", None)
        if covid_mode is not None:
            start, end = settings.covid_window
            label = ("Lenza-Primiceri volatility scaling"
                     if covid_mode == "lenza-primiceri" else "Time dummies")
            summary += f"- **COVID Treatment**: {label} ({start} to {end})\n"
            scales = getattr(settings, "covid_scales", None)
            if scales is not None:
                shown = ", ".join(f"{s:.1f}" for s in scales[:6])
                more = ", ..." if len(scales) > 6 else ""
                summary += f"- **COVID Volatility Scales**: [{shown}{more}]\n"
        if getattr(settings, "ss_active", False):
            pairs = ", ".join(
                f"{name}: {m:g} (sd {s:g})"
                for name, m, s in zip(settings.names, settings.ss_m0, settings.ss_sd0)
            )
            summary += (f"- **Steady-State Prior (Villani 2009)**: "
                        f"mu ~ N(m0, V0) with {pairs}\n")
        if getattr(settings, "n_soc_dio", 0) > 0:
            pp = settings.prior_params
            parts = []
            soc = pp.get("soc")
            if soc is not None and (isinstance(soc, dict) or np.ndim(soc) > 0):
                mu_i = settings._soc_tightness(soc)
                shown = ", ".join(f"{name}: {m:g}" for name, m in zip(settings.names, mu_i)
                                  if np.isfinite(m))
                parts.append(f"sum-of-coefficients ({shown})")
            elif soc is not None:
                parts.append(f"sum-of-coefficients (mu = {soc:g})")
            if pp.get("dio") is not None:
                parts.append(f"dummy-initial-observation (delta = {pp['dio']:g})")
            summary += f"- **Dummy Priors**: {' + '.join(parts)}\n"
        pp_all = getattr(settings, "prior_params", None)
        mn = pp_all.get("mn_mean") if isinstance(pp_all, dict) else None
        if mn is not None and np.ndim(mn) > 0:
            shown = ", ".join(f"{name}: {m:g}" for name, m in zip(settings.names, mn))
            summary += f"- **Minnesota Prior Mean**: {shown}\n"
        if hasattr(settings, "root_bound"):
            bound = settings.root_bound
            text = ("none (unit and explosive roots allowed)" if bound is None
                    else f"companion roots below {bound:g}")
            summary += f"- **Stability Bound**: {text}\n"
        if getattr(settings, "seed", None) is not None:
            summary += f"- **Random Seed**: {settings.seed}\n"

    summary += f"""
---

**Forecast & IRF Details**
- **Impulse Response Horizon**: {settings.hor}
- **Forecast Horizon**: {settings.fhor}
- **IRF Computation**: {'1 Standard Deviation' if getattr(settings, 'irf_1std', 1) == 1 else 'Unit Shock'}

---

**Model Equations**

$$
{equations}
$$
"""

    return Markdown(summary)


def _uc_equations(settings):
    rho_line = (r"g_t &= \rho_g g_{t-1} + (1-\rho_g)\bar{g} + \zeta_t, "
                r"& \zeta_t &\sim \mathcal{N}(0,\, \lambda_{\zeta,t}\sigma_\zeta^2)"
                if settings.drift == "ar1" else
                r"g_t &= g_{t-1} + \zeta_t, "
                r"& \zeta_t &\sim \mathcal{N}(0,\, \lambda_{\zeta,t}\sigma_\zeta^2)")
    eta_line = (r"\tau_t &= \tau_{t-1} + g_{t-1} + \eta_t, "
                r"& \eta_t &\sim \mathcal{N}(0,\, \lambda_{\eta,t}\sigma_\eta^2)"
                if settings.level_noise else
                r"\tau_t &= \tau_{t-1} + g_{t-1}")
    return (r"""
\begin{align*}
y_t &= \tau_t + c_t \\
""" + eta_line + r" \\" + "\n" + rho_line + r" \\" + "\n"
        + r"""c_t &= \phi_1 c_{t-1} + \phi_2 c_{t-2} + \varepsilon_t,
& \varepsilon_t &\sim \mathcal{N}(0,\, \lambda_{c,t}\sigma_c^2)
\end{align*}
""")


def generate_uc_summary(settings):
    """
    Generate a structured Markdown summary for the UC trend-cycle model,
    matching the layout of :func:`generate_summary`.
    """
    linkedin_text = "Renato Vassallo"
    linkedin_url = "https://www.linkedin.com/in/renatovassallo"

    sample_start = settings.dates[0].date()
    sample_end = settings.dates[-1].date()
    drift_label = ("AR(1) around mean growth (mean-reverting)"
                   if settings.drift == "ar1" else "Random walk (Clark, 1987)")
    cycle_label = ("AR(2)" if settings.fix_phi is None else
                   f"AR(2) fixed at ({settings.fix_phi[0]:g}, {settings.fix_phi[1]:g})")

    summary = f"""
**MacroPy: A Toolbox for Bayesian Macroeconometric Analysis in Python**
Developed by [{linkedin_text}]({linkedin_url}) - Institute for Economic Analysis (IAE-CSIC)
Version {__version__}

---

**Model Specifications**
- **Model Type**: Unobserved-Components Trend-Cycle (Grant & Chan, 2017)
- **Observed Series**: {settings.name}
- **Trend Drift**: {drift_label}
- **Trend-Level Shock**: {"Included" if settings.level_noise else "Excluded (smooth trend)"}
- **Cycle**: {cycle_label}
- **Sample Period**: {sample_start} to {sample_end} ({settings.T} observations)

---

**Bayesian Estimation Settings**
- **Posterior Simulation**: Gibbs Sampling (precision-based simulation smoother)
- **Prior Calibration Rules**: {"On (data-relative kappa rules)" if settings.calibrate else "Off (generic defaults)"}
- **Total Draws**: {settings.post_draws}
- **Burn-in**: {settings.burnin} ({settings.burnin / settings.post_draws:.0%})
"""
    if getattr(settings, "thin", 1) > 1:
        summary += (f"- **Thinning**: every {settings.thin} sweeps "
                    f"({settings.n_draws} draws stored)\n")
    if settings.covid_t0 is not None:
        t0_date = settings.dates[settings.covid_t0].date()
        comps = ", ".join(settings.covid_components)
        summary += (f"- **COVID Treatment**: Lenza-Primiceri variance scales "
                    f"from {t0_date} on ({comps}; {settings.covid_nfree} free "
                    f"scales, griddy Gibbs)\n")
    if getattr(settings, "seed", None) is not None:
        summary += f"- **Random Seed**: {settings.seed}\n"

    summary += f"""
---

**Model Equations**

$$
{_uc_equations(settings)}
$$
"""
    return Markdown(summary)


def _tvarsv_equations():
    return r"""
\begin{align*}
Z_t &= \Big(c_1 + \sum_{j=1}^{P} B_{1,j} Z_{t-j} + \sum_{j=0}^{J}\gamma_{1,j}\ln\lambda_{t-j} + \Omega_{1,t}^{1/2} e_t\Big)\,\tilde S_t \\
&\;+ \Big(c_2 + \sum_{j=1}^{P} B_{2,j} Z_{t-j} + \sum_{j=0}^{J}\gamma_{2,j}\ln\lambda_{t-j} + \Omega_{2,t}^{1/2} e_t\Big)(1-\tilde S_t) \\
\tilde S_t &= 1 \iff F_{t-d} \le Z^{*} \\
\Omega_{i,t} &= A_i^{-1} H_t A_i^{-1\prime}, \qquad H_t = \lambda_t \, \mathrm{diag}(s_1,\dots,s_N) \\
\ln \lambda_t &= \alpha + F \ln \lambda_{t-1} + \eta_t, \qquad \eta_t \sim \mathcal{N}(0, Q)
\end{align*}
"""


def generate_tvarsv_summary(settings):
    """
    Generate a structured Markdown summary for the Threshold VAR-SV model,
    matching the layout of :func:`generate_summary`.
    """
    linkedin_text = "Renato Vassallo"
    linkedin_url = "https://www.linkedin.com/in/renatovassallo"

    sample_start = settings.dates[settings.start].date()
    sample_end = settings.dates[-1].date()
    var_params = 2 * settings.k * settings.N
    total_draws = settings.post_draws  # post_draws is the total (incl. burn-in)

    summary = f"""
**MacroPy: A Toolbox for Bayesian Macroeconometric Analysis in Python**
Developed by [{linkedin_text}]({linkedin_url}) - Institute for Economic Analysis (IAE-CSIC)
Version {__version__}

---

**Model Specifications**
- **Model Type**: Threshold VAR with Stochastic Volatility (Alessandri & Mumtaz, 2019)
- **Endogenous Variables**: {', '.join(map(str, settings.names))}
- **Threshold Variable**: {settings.threshold_name}
- **Number of Lags (P)**: {settings.lags}
- **Volatility-in-Mean Lags (J)**: {settings.vol_lags}
- **Maximum Threshold Delay**: {settings.max_delay}
- **Sample Period**: {sample_start} to {sample_end} ({settings.T} observations)
- **VAR Parameters (both regimes)**: {var_params}

---

**Bayesian Estimation Settings**
- **Posterior Simulation**: Gibbs Sampling
- **Regimes**: 2 (calm / crisis), endogenous threshold and delay
- **Stochastic Volatility**: single common factor, AR(1) in logs
- **Total Draws**: {total_draws}
- **Burn-in**: {settings.burnin} ({settings.burnin / total_draws:.0%})

---

**Impulse Response Details**
- **GIRF Horizon**: {settings.hor}
- **Identification**: Generalized IRF (Koop, Pesaran & Potter, 1996)

---

**Model Equations**

$$
{_tvarsv_equations()}
$$
"""

    return Markdown(summary)


def _tvar_equations():
    return r"""
\begin{align*}
Z_t &= \Big(c_1 + \sum_{j=1}^{P} B_{1,j} Z_{t-j} + u_{1,t}\Big)\,\tilde S_t
 + \Big(c_2 + \sum_{j=1}^{P} B_{2,j} Z_{t-j} + u_{2,t}\Big)(1-\tilde S_t) \\
u_{i,t} &\sim \mathcal{N}(0, \Sigma_i), \qquad \tilde S_t = 1 \iff F_{t-d} \le Z^{*}
\end{align*}
"""


def _tvar_block_equations():
    return r"""
\begin{align*}
X_t &= c_x + \sum_{j=1}^{P} A_j X_{t-j} + u^x_t, \qquad u^x_t \sim \mathcal{N}(0, \Sigma_x) \\
D_t &= \Big(c_1 + \sum_{j=1}^{P} B_{1,j} D_{t-j} + \sum_{j=0}^{P} \Gamma_{1,j} X_{t-j} + u_{1,t}\Big)\,\tilde S_t
 + \Big(c_2 + \sum_{j=1}^{P} B_{2,j} D_{t-j} + \sum_{j=0}^{P} \Gamma_{2,j} X_{t-j} + u_{2,t}\Big)(1-\tilde S_t) \\
u_{i,t} &\sim \mathcal{N}(0, \Sigma_i), \qquad \tilde S_t = 1 \iff F_{t-d} \le Z^{*}
\end{align*}
"""


def generate_tvar_summary(settings):
    """
    Structured Markdown summary for :class:`MacroPy.ThresholdVAR`, matching
    :func:`generate_tvarsv_summary`.
    """
    linkedin_text = "Renato Vassallo"
    linkedin_url = "https://www.linkedin.com/in/renatovassallo"

    sample_start = settings.dates[settings.start].date()
    sample_end = settings.dates[-1].date()
    total_draws = settings.post_draws
    pp = settings.prior_params
    nx = getattr(settings, "n_ext", 0)
    if nx:
        nd = settings.N - nx
        external, domestic = settings.names[:nx], settings.names[nx:]
        blocks = (f"\n- **Block Exogeneity**: external block (linear BVAR, no regime switch): "
                  f"{', '.join(map(str, external))}; domestic block (threshold, on its own lags "
                  f"and on current and lagged external variables): "
                  f"{', '.join(map(str, domestic))}")
        params = (f"external block {settings.k_ext * nx} coefficients, 1 covariance matrix; "
                  f"domestic block {2 * settings.k * nd} coefficients, 2 covariance matrices")
        prior_extra = (f"; external regressors in the domestic block: contemporaneous "
                       f"{pp['lamda0P']}, lags {pp['lamdaP']}")
        equations = _tvar_block_equations()
    else:
        blocks, prior_extra, equations = "", "", _tvar_equations()
        params = f"{2 * settings.k * settings.N} coefficients, 2 covariance matrices"

    summary = f"""
**MacroPy: A Toolbox for Bayesian Macroeconometric Analysis in Python**
Developed by [{linkedin_text}]({linkedin_url}) - Institute for Economic Analysis (IAE-CSIC)
Version {__version__}

---

**Model Specifications**
- **Model Type**: Threshold VAR with regime-specific covariances (Alessandri & Mumtaz, 2017)
- **Endogenous Variables**: {', '.join(map(str, settings.names))}{blocks}
- **Threshold Variable**: {settings.threshold_name}
- **Number of Lags (P)**: {settings.lags}
- **Maximum Threshold Delay**: {settings.max_delay}
- **Sample Period**: {sample_start} to {sample_end} ({settings.T} observations)
- **VAR Parameters (both regimes)**: {params}

---

**Bayesian Estimation Settings**
- **Posterior Simulation**: exact (threshold and delay on the full grid of regime splits, then independent Normal-inverse-Wishart draws)
- **Regimes**: 2, endogenous threshold and delay
- **Prior**: dummy observations (tightness {pp["lamdaP"]}, sum of coefficients {pp["tauP"]}, constant {pp["epsilonP"]}{prior_extra}); threshold N(mean, {pp["tarvariance"]})
- **Total Draws**: {total_draws}
- **Burn-in**: {settings.burnin} ({settings.burnin / total_draws:.0%})

---

**Impulse Response Details**
- **GIRF Horizon**: {settings.hor}
- **Identification**: Generalized IRF (Koop, Pesaran & Potter, 1996), recursive shocks by regime

---

**Model Equations**

$$
{equations}
$$
"""
    return Markdown(summary)


_TVP_DESCRIPTIONS = {
    "C": "Constant coefficients, constant variances",
    "C-SV": "Constant coefficients, stochastic volatility",
    "TVP": "Time-varying B_t and A_t, constant variances",
    "TVP-SV": "Time-varying B_t and A_t, stochastic volatility",
    "TVP-R1-SV": "Time-varying A_t only, stochastic volatility",
    "TVP-R2-SV": "Time-varying B_t (with intercepts) only, stochastic volatility",
    "TVP-R3-SV": "Time-varying intercepts only, stochastic volatility",
}


def _tvpvar_equations(settings):
    mu = r"\mu_t" if settings.drift in ("all", "coef", "intercept") else r"\mu"
    B = r"B_{j,t}" if settings.drift in ("all", "coef") else r"B_j"
    A = r"A_t" if settings.drift in ("all", "impact") else r"A"
    if settings.sv:
        var = (r"\Sigma_t &= \mathrm{diag}\big(e^{h_{1t}},\dots,e^{h_{nt}}\big), \qquad "
               r"h_t = h_{t-1} + \zeta_t, \quad \zeta_t \sim \mathcal{N}(0, \mathrm{diag}(\sigma^2_h))")
    else:
        var = r"\Sigma_t &= \Sigma = \mathrm{diag}(\sigma^2_1,\dots,\sigma^2_n)"
    rw = (r"\\ \theta_t &= \theta_{t-1} + \eta_t, \quad \eta_t \sim \mathcal{N}(0, "
          r"\mathrm{diag}(\sigma^2_\theta)) \quad \text{(time-varying block)}"
          if settings.drift else "")
    return rf"""
\begin{{align*}}
{A}\, y_t &= {mu} + \sum_{{j=1}}^{{p}} {B}\, y_{{t-j}} + \varepsilon_t, \qquad
\varepsilon_t \sim \mathcal{{N}}(0, \Sigma_t) \\
{var}{rw}
\end{{align*}}
"""


def generate_tvpvar_summary(settings):
    """
    Generate a structured Markdown summary for the time-varying parameter VAR
    (Chan & Eisenstat, 2018), matching the layout of :func:`generate_summary`.
    """
    linkedin_text = "Renato Vassallo"
    linkedin_url = "https://www.linkedin.com/in/renatovassallo"
    pp = settings.prior_params
    total_draws = settings.post_draws
    sample_start = settings.yy_dates[0].date()
    sample_end = settings.yy_dates[-1].date()
    vol_line = (f"random-walk log-volatilities, IG prior mean {pp['vol_var']:g} "
                f"(df {pp['vol_df']:g})" if settings.sv
                else f"constant, IG prior mean {pp['sigma_var']:g} (df {pp['sigma_df']:g})")
    exo = getattr(settings, "b_exo", None)
    exo_line = ("" if exo is None else
                f"\n- **Block Exogeneity**: {len(settings._restricted)} lag coefficients "
                f"fixed at zero (`b_exo`)")

    summary = f"""
**MacroPy: A Toolbox for Bayesian Macroeconometric Analysis in Python**
Developed by [{linkedin_text}]({linkedin_url}) - Institute for Economic Analysis (IAE-CSIC)
Version {__version__}

---

**Model Specifications**
- **Model Type**: {settings.model}, {_TVP_DESCRIPTIONS[settings.model]} (Chan & Eisenstat, 2018)
- **Endogenous Variables**: {', '.join(map(str, settings.names))} (recursive ordering)
- **Number of Lags (p)**: {settings.lags}
- **Sample Period**: {sample_start} to {sample_end} ({settings.T} observations, {settings.presample} presample)
- **Time-varying States per Period**: {settings.ks}
- **Constant Coefficients**: {settings.kc}{exo_line}

---

**Bayesian Estimation Settings**
- **Posterior Simulation**: Gibbs sampling (precision-based states, auxiliary mixture SV)
- **Coefficient Priors**: N(0, {pp['coef_var']:g}) for constant coefficients and initial states
- **State Innovations**: IG prior means of sd {pp['state_sd']:g} (lags, A_t) and {pp['intercept_state_sd']:g} (intercepts), df {pp['state_df']:g}
- **Variances**: {vol_line}
- **Total Draws**: {total_draws}
- **Burn-in**: {settings.burnin} ({settings.burnin / total_draws:.0%})

---

**Impulse Response Details**
- **IRF Horizon**: {settings.hor}
- **Identification**: recursive, A_t^(-1) Sigma_t^(1/2), date by date

---

**Model Equations**

$$
{_tvpvar_equations(settings)}
$$
"""

    return Markdown(summary)
