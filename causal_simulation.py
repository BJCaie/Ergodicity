"""
Causal simulation utilities
===========================

Generative models, statistical analyses, repeated simulations, parameter sweeps,
and plotting utilities.

The simulation functions return data/results. Plotting is kept in separate
functions so simulations can be run in notebooks or batch jobs without creating
figures.

Dependencies
------------
numpy, pandas, scipy, matplotlib, statsmodels
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from scipy.stats import norm
from statsmodels.api import OLS


# =============================================================================
# 1. Random-number utility
# =============================================================================

def _get_rng(rng=None):
    """Return the supplied NumPy Generator or create a new one."""
    return rng if rng is not None else np.random.default_rng()


# =============================================================================
# 2. Generative models
# =============================================================================

# -----------------------------------------------------------------------------
# Distribution generation
# -----------------------------------------------------------------------------

def generate_mixture_distribution(distributions, cutoff):
    """
    Evaluate an equally weighted mixture of probability distributions.

    Parameters
    ----------
    distributions : sequence
        Sequence of objects exposing a ``pdf`` method.
    cutoff : int
        Number of integer-valued points at which to evaluate the PDFs.

    Returns
    -------
    np.ndarray
        Mixture density evaluated at 0, 1, ..., cutoff - 1.
    """
    if cutoff <= 0:
        raise ValueError("cutoff must be a positive integer.")
    if len(distributions) == 0:
        raise ValueError("distributions cannot be empty.")

    x = np.arange(cutoff)
    mixture = np.zeros(cutoff, dtype=float)

    for distribution in distributions:
        mixture += distribution.pdf(x)

    return mixture / len(distributions)


def generate_gaussian_distribution(walk, scale=1.0):
    """
    Generate one Gaussian distribution centered on each value in a walk.

    Parameters
    ----------
    walk : array-like
        Values used as Gaussian means.
    scale : float, default=1.0
        Standard deviation of each Gaussian.

    Returns
    -------
    list
        SciPy normal distribution objects.
    """
    if scale <= 0:
        raise ValueError("scale must be positive.")

    return [norm(loc=mean, scale=scale) for mean in walk]


# -----------------------------------------------------------------------------
# Basic random walks
# -----------------------------------------------------------------------------

def generate_random_walk(length, rng=None):
    """Generate a zero-drift, unit-variance random walk."""
    if length < 0:
        raise ValueError("length must be non-negative.")

    rng = _get_rng(rng)
    return np.cumsum(rng.normal(size=length))


def simulate_2d_random_walk(n_steps, rng=None):
    """
    Simulate a two-dimensional random walk.

    Returns
    -------
    x, y : np.ndarray
        The x- and y-coordinate time series.
    """
    if n_steps < 0:
        raise ValueError("n_steps must be non-negative.")

    rng = _get_rng(rng)
    if n_steps == 0:
        return np.array([]), np.array([])

    steps = rng.normal(size=(n_steps - 1, 2))

    x = np.zeros(n_steps)
    y = np.zeros(n_steps)

    if n_steps > 1:
        x[1:] = np.cumsum(steps[:, 0])
        y[1:] = np.cumsum(steps[:, 1])

    return x, y


# -----------------------------------------------------------------------------
# Autoregressive process
# -----------------------------------------------------------------------------

def simulate_ar(n, phi, sigma=1.0, drift=0.0, rng=None):
    """
    Simulate an AR(1) process.

        X_t = phi * X_(t-1) + epsilon_t + drift
        epsilon_t ~ Normal(0, sigma**2)

    The process starts from zero before the first observation. Consequently,
    the first returned observation is epsilon_0 + drift, matching the
    initialization convention in the original implementation.

    Parameters
    ----------
    n : int
        Number of observations.
    phi : float
        Autoregressive coefficient.
    sigma : float, default=1.0
        Standard deviation of the Gaussian innovations.
    drift : float, default=0.0
        Constant additive drift.
    rng : numpy.random.Generator, optional
        Random-number generator.

    Returns
    -------
    np.ndarray
        Simulated time series.
    """
    if n < 0:
        raise ValueError("n must be non-negative.")
    if sigma < 0:
        raise ValueError("sigma must be non-negative.")

    rng = _get_rng(rng)

    if n == 0:
        return np.array([], dtype=float)

    noise = rng.normal(loc=0.0, scale=sigma, size=n)
    process = np.zeros(n, dtype=float)

    process[0] = noise[0] + drift

    for t in range(1, n):
        process[t] = phi * process[t - 1] + noise[t] + drift

    return process


# -----------------------------------------------------------------------------
# Causal Intervention Model
# -----------------------------------------------------------------------------

def simulate_intervention_neural_behaviour(
    num_trials,
    intervention,
    intervention_gain,
    neural_gain,
    drift_n=0.0,
    drift_b=0.0,
    sigma=1.0,
    phi=1.0,
    rng=None,
):
    """
    Simulate neural and behavioural AR(1)-like processes driven by intervention.

        N_t = phi * N_(t-1) + drift_n
              + intervention_gain * I_t + noise_n[t]

        B_t = phi * B_(t-1) + drift_b
              + neural_gain * N_t + noise_b[t]

    The intervention is treated as an externally supplied time series.
    """
    if num_trials < 0:
        raise ValueError("num_trials must be non-negative.")
    if len(intervention) != num_trials:
        raise ValueError("intervention must have length num_trials.")
    if sigma < 0:
        raise ValueError("sigma must be non-negative.")

    rng = _get_rng(rng)

    neural = np.zeros(num_trials)
    behavioural = np.zeros(num_trials)

    noise_n = rng.normal(0.0, sigma, num_trials)
    noise_b = rng.normal(0.0, sigma, num_trials)

    for t in range(1, num_trials):
        neural[t] = (
            phi * neural[t - 1]
            + drift_n
            + intervention_gain * intervention[t]
            + noise_n[t]
        )

        behavioural[t] = (
            phi * behavioural[t - 1]
            + drift_b
            + neural_gain * neural[t]
            + noise_b[t]
        )

    correlation = (
        stats.pearsonr(neural, behavioural).statistic
        if num_trials > 1 and np.std(neural) > 0 and np.std(behavioural) > 0
        else np.nan
    )

    return neural, behavioural, correlation


# =============================================================================
# 3. Statistical analyses
# =============================================================================

def sobel_test(a, b, se_a, se_b):
    """
    Aroian-adjusted Sobel test of the indirect effect a*b.

    Returns
    -------
    z, p_value : float
        Normal-approximation test statistic and two-sided p-value.
    """
    standard_error = np.sqrt(
        (b**2 * se_a**2)
        + (a**2 * se_b**2)
        + (se_a**2 * se_b**2)
    )

    if standard_error == 0:
        return np.nan, np.nan

    z = (a * b) / standard_error
    p_value = 2 * stats.norm.sf(abs(z))

    return z, p_value


def mediation_tests(behavioural, neural, intervention):
    """
    Fit the simple mediation regressions:

        Neural ~ Intervention
        Behaviour ~ Neural

    This is the unadjusted second-stage model. For the direct-effect-adjusted
    second stage, use ``mediation_tests_adjusted``.
    """
    intervention = np.asarray(intervention)
    neural = np.asarray(neural)
    behavioural = np.asarray(behavioural)

    if not (len(intervention) == len(neural) == len(behavioural)):
        raise ValueError("All input time series must have the same length.")

    X_a = pd.DataFrame({
        "Intercept": np.ones(len(intervention)),
        "I": intervention,
    })
    regression_a = OLS(neural, X_a).fit()

    X_b = pd.DataFrame({
        "Intercept": np.ones(len(neural)),
        "N": neural,
    })
    regression_b = OLS(behavioural, X_b).fit()

    return regression_a, regression_b


def mediation_tests_adjusted(behavioural, neural, intervention):
    """
    Fit mediation regressions:

        Neural ~ Intervention
        Behaviour ~ Neural + Intervention

    The second regression estimates the neural-to-behaviour association
    conditional on intervention, as well as the direct intervention effect.
    """
    intervention = np.asarray(intervention)
    neural = np.asarray(neural)
    behavioural = np.asarray(behavioural)

    if not (len(intervention) == len(neural) == len(behavioural)):
        raise ValueError("All input time series must have the same length.")

    X_a = pd.DataFrame({
        "Intercept": np.ones(len(intervention)),
        "I": intervention,
    })
    regression_a = OLS(neural, X_a).fit()

    X_b = pd.DataFrame({
        "Intercept": np.ones(len(intervention)),
        "N": neural,
        "I": intervention,
    })
    regression_b = OLS(behavioural, X_b).fit()

    return regression_a, regression_b


# =============================================================================
# 4. Simulation experiments
# =============================================================================

def perform_mediation(
    num_tests,
    num_phis,
    num_trials,
    static_intervention,
    ax=None,
    alpha=0.05,
    rng=None,
):
    """
    Estimate the proportion of significant tests across AR coefficients.

    The pairwise tests in this function are independent-samples t-tests
    comparing the means of two time series. They are not correlation tests.

    Parameters
    ----------
    num_tests : int
        Number of simulated experiments per phi value.
    num_phis : int
        Number of phi values between 0.7 and 1.0.
    num_trials : int
        Number of observations per simulated time series.
    static_intervention : bool
        If True, intervention is white noise; otherwise it is an AR(1) process.
    ax : matplotlib.axes.Axes, optional
        Axis on which to plot. If omitted, no figure is created.
    alpha : float, default=0.05
        Significance threshold.
    rng : numpy.random.Generator, optional
        Random-number generator.

    Returns
    -------
    dict
        Phi values and proportions of significant results.
    """
    if num_tests <= 0 or num_phis <= 0 or num_trials <= 0:
        raise ValueError("num_tests, num_phis, and num_trials must be positive.")

    rng = _get_rng(rng)
    phis = np.linspace(0.7, 1.0, num_phis)

    proportions = {
        "intervention_neural": np.zeros(num_phis),
        "intervention_behaviour": np.zeros(num_phis),
        "neural_behaviour": np.zeros(num_phis),
        "mediation": np.zeros(num_phis),
    }

    for phi_index, phi in enumerate(phis):
        significant = {key: 0 for key in proportions}

        for _ in range(num_tests):
            if static_intervention:
                intervention = rng.normal(0.0, 1.0, num_trials)
            else:
                intervention = simulate_ar(
                    n=num_trials, phi=phi, sigma=1.0, drift=0.0, rng=rng
                )

            neural = simulate_ar(
                n=num_trials, phi=phi, sigma=1.0, drift=0.0, rng=rng
            )
            behavioural = simulate_ar(
                n=num_trials, phi=phi, sigma=1.0, drift=0.0, rng=rng
            )

            # These are tests of differences in means, not correlations.
            _, p_neural = stats.ttest_ind(intervention, neural)
            _, p_behaviour = stats.ttest_ind(behavioural, intervention)
            _, p_pair = stats.ttest_ind(behavioural, neural)

            regression_a, regression_b = mediation_tests_adjusted(
                behavioural, neural, intervention
            )

            _, p_mediation = sobel_test(
                regression_a.params["I"],
                regression_b.params["N"],
                regression_a.bse["I"],
                regression_b.bse["N"],
            )

            p_values = {
                "intervention_neural": p_neural,
                "intervention_behaviour": p_behaviour,
                "neural_behaviour": p_pair,
                "mediation": p_mediation,
            }

            for key, p_value in p_values.items():
                if np.isfinite(p_value) and p_value < alpha:
                    significant[key] += 1

        for key in proportions:
            proportions[key][phi_index] = significant[key] / num_tests

    results = {"phis": phis, **proportions}

    if ax is not None:
        ax.plot(phis, results["intervention_neural"],
                label="Intervention–Neural")
        ax.plot(phis, results["intervention_behaviour"],
                label="Intervention–Behaviour")
        ax.plot(phis, results["neural_behaviour"],
                label="Neural–Behaviour")
        ax.plot(phis, results["mediation"], label="Mediation")
        ax.set_xlabel("AR coefficient (phi)")
        ax.set_ylabel("Proportion significant")
        ax.set_ylim(-0.01, 1.0)

    return results


def simulate_pvalues(
    static_intervention,
    causal,
    drift_n,
    drift_b,
    drift_i,
    num_experiments,
    neural_gain,
    intervention_gain,
    num_trials,
    phi_i,
    phi_nb,
    sigma_i,
    sigma_nb,
    rng=None,
):
    """
    Run repeated intervention -> neural -> behaviour simulations.

    Parameters describing the causal model are passed explicitly. When
    ``causal=False``, both intervention-to-neural and neural-to-behaviour
    gains are set to zero.

    Returns
    -------
    dict
        P-values, regression coefficients, R-squared values, and the final
        simulated experiment's time series.
    """
    if num_experiments <= 0 or num_trials <= 0:
        raise ValueError("num_experiments and num_trials must be positive.")

    rng = _get_rng(rng)

    p_values = np.full(num_experiments, np.nan)
    coefficients = np.full(num_experiments, np.nan)
    r_squared = np.full(num_experiments, np.nan)

    intervention = neural = behavioural = None

    for i in range(num_experiments):
        if static_intervention:
            intervention = rng.normal(0.0, sigma_i, num_trials)
        else:
            intervention = simulate_ar(
                n=num_trials,
                phi=phi_i,
                sigma=sigma_i,
                drift=drift_i,
                rng=rng,
            )

        effective_intervention_gain = intervention_gain if causal else 0.0
        effective_neural_gain = neural_gain if causal else 0.0

        neural, behavioural, _ = simulate_intervention_neural_behaviour(
            num_trials=num_trials,
            intervention=intervention,
            intervention_gain=effective_intervention_gain,
            neural_gain=effective_neural_gain,
            drift_n=drift_n,
            drift_b=drift_b,
            sigma=sigma_nb,
            phi=phi_nb,
            rng=rng,
        )

        regression_a, regression_b = mediation_tests_adjusted(
            behavioural, neural, intervention
        )

        coefficients[i] = regression_a.params["I"]
        r_squared[i] = regression_a.rsquared

        _, p_values[i] = sobel_test(
            regression_a.params["I"],
            regression_b.params["N"],
            regression_a.bse["I"],
            regression_b.bse["N"],
        )

    return {
        "p_values": p_values,
        "coefficients": coefficients,
        "r_squared": r_squared,
        "intervention": intervention,
        "neural": neural,
        "behavioural": behavioural,
    }


# =============================================================================
# 5. Parameter sweeps
# =============================================================================

def parameter_sweep_noise_vs_gain(
    static_intervention,
    causal,
    num_experiments,
    num_trials,
    min_gain,
    max_gain,
    min_sigma,
    max_sigma,
    num_steps=10,
    neural_gain=0.05,
    phi_i=1.0,
    phi_nb=1.0,
    sigma_nb=0.5,
    drift_i=0.0,
    drift_n=0.0,
    drift_b=0.0,
    alpha=0.05,
    rng=None,
):
    """
    Sweep intervention gain and intervention noise.

    Returns both the number and proportion of significant mediation tests.
    No figures are created by this function.
    """
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")

    rng = _get_rng(rng)

    gains = np.linspace(min_gain, max_gain, num_steps)
    sigmas = np.linspace(min_sigma, max_sigma, num_steps)

    significant_counts = np.zeros((num_steps, num_steps), dtype=int)
    proportions = np.zeros((num_steps, num_steps), dtype=float)

    for gain_index, gain in enumerate(gains):
        for sigma_index, sigma in enumerate(sigmas):
            results = simulate_pvalues(
                static_intervention=static_intervention,
                causal=causal,
                drift_n=drift_n,
                drift_b=drift_b,
                drift_i=drift_i,
                num_experiments=num_experiments,
                neural_gain=neural_gain,
                intervention_gain=gain,
                num_trials=num_trials,
                phi_i=phi_i,
                phi_nb=phi_nb,
                sigma_i=sigma,
                sigma_nb=sigma_nb,
                rng=rng,
            )

            p_values = results["p_values"]
            count = np.sum(np.isfinite(p_values) & (p_values < alpha))

            significant_counts[gain_index, sigma_index] = count
            proportions[gain_index, sigma_index] = count / num_experiments

    return {
        "gains": gains,
        "sigmas": sigmas,
        "significant_counts": significant_counts,
        "proportion_significant": proportions,
        "num_experiments": num_experiments,
        "alpha": alpha,
        "static_intervention": static_intervention,
        "causal": causal,
    }

def paramSweep(staticIntervention, 
               effect, 
               driftN, 
               driftB, 
               driftI, 
               num_experiments, 
               num_trials,
               min_gain, 
               min_sigma,
               max_gain, 
               max_sigma,
               sigma_NB, 
               static_gain,
               varyGain, 
               indivplotting):

    """Function to plot proportion of significant mediation effects."""

    ## Set simulation parameters
    numsteps = 10
    alpha = .05

    ## Initialize parameter arrays
    gains = np.linspace(min_gain, max_gain, numsteps)
    sigmas = np.linspace(min_sigma, max_sigma, numsteps)
    phiIs = np.linspace(0, .9, 5)
    phiNBs = np.linspace(0, .9, 5)

    ## Initialize 4D result array
    pr_significant = np.zeros((
        len(phiIs),
        len(phiNBs),
        numsteps,
        numsteps
    ))

    ## Calculate total number of simulations
    total_simulations = (
        len(phiIs) * len(phiNBs) * len(gains) * len(sigmas)
    )

    ## Create figure with subplots
    fig, axes = plt.subplots(
        len(phiIs), len(phiNBs),
        figsize=(20, 20),
        sharex=True,
        sharey=True
    )

    ## Initialize progress bar
    with tqdm(total=total_simulations, desc="Parameter sweep",
              unit="simulation") as pbar:

        ## Loop over phi_I and phi_NB
        for i, phi_I in enumerate(phiIs):
            for j, phi_NB in enumerate(phiNBs):

                ## Loop over gains and sigmas
                for gainstep, gain in enumerate(gains):
                    for sigmastep, sigma in enumerate(sigmas):
                        if varyGain == 'Intervention':
                            pvals_iteration, _, _ = simulate_pvalues(
                                staticIntervention,
                                causal=effect,
                                driftN = driftN,
                                driftB = driftB,
                                driftI = driftI,
                                sigma_I=sigma,
                                sigma_NB=sigma_NB,
                                num_experiments=num_experiments,
                                neural_gain=static_gain,
                                intervention_gain=gain,
                                num_trials=num_trials,
                                phi_I=phi_I,
                                phi_NB=phi_NB,
                                plotting=indivplotting
                            )
                        elif varyGain == 'Neural':
                            pvals_iteration, _, _ = simulate_pvalues(
                                staticIntervention,
                                causal=effect,
                                driftN = driftN,
                                driftB = driftB,
                                driftI = driftI,
                                sigma_I=sigma,
                                sigma_NB=sigma_NB,
                                num_experiments=num_experiments,
                                neural_gain=gain,
                                intervention_gain=static_gain,
                                num_trials=num_trials,
                                phi_I=phi_I,
                                phi_NB=phi_NB,
                                plotting=indivplotting
                            )


                        ## Store proportion of significant experiments
                        pr_significant[i, j, gainstep, sigmastep] = (
                            np.sum(pvals_iteration <= alpha) / num_experiments
                        )

                        ## Update progress bar
                        pbar.update(1)

                ## Plot heatmap for this phi combination
                ax = axes[i, j]

                im = ax.imshow(
                    pr_significant[i, j, :, :],
                    vmin=0,
                    vmax=1,
                    origin='lower',
                    aspect='auto',
                    cmap = 'cividis'
                )

                ax.set_xticks([0, numsteps - 1])
                ax.set_xticklabels([min_sigma, max_sigma])

                ax.set_yticks([0, numsteps - 1])
                ax.set_yticklabels([min_gain, max_gain])

                ax.set_title(
                    rf'$\phi_I={phi_I:.2f}, \phi_{{NB}}={phi_NB:.2f}$',
                    fontsize=9
                )

                if i == len(phiIs) - 1:
                    ax.set_xlabel(rf'$\sigma_I')

                if j == 0:
                    ax.set_ylabel(rf'$\kappa')

    ## Shared colorbar
    fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        label='Proportion of significant experiments',
        shrink=0.8
    )

    fig.suptitle(
        'Significant mediation effects across intervention parameters',
        fontsize=16
    )

    plt.savefig(rf'Parameter Sweep_11_17_2026_{varyGain}.svg')
    plt.show()

    return pr_significant, phiIs, phiNBs, gains, sigmas
# =============================================================================
# 6. Visualization
# =============================================================================

def plot_simulation_diagnostics(results, bins=20, figsize=(14, 10)):
    """
    Plot diagnostics for the output of ``simulate_pvalues``.

    Returns
    -------
    fig, axes
    """
    p_values = results["p_values"]
    coefficients = results["coefficients"]
    r_squared = results["r_squared"]

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    valid_p = p_values[np.isfinite(p_values)]
    axes[0, 0].hist(valid_p, bins=bins)
    axes[0, 0].set_title("Mediation p-value distribution")
    axes[0, 0].set_xlabel("p-value")
    axes[0, 0].set_ylabel("Count")

    axes[0, 1].plot(results["intervention"], label="Intervention")
    axes[0, 1].plot(results["neural"], label="Neural")
    axes[0, 1].plot(results["behavioural"], label="Behaviour")
    axes[0, 1].set_title("Example simulated experiment")
    axes[0, 1].set_xlabel("Time")
    axes[0, 1].set_ylabel("Activity")
    axes[0, 1].legend()

    valid_coeff = np.isfinite(coefficients) & np.isfinite(r_squared)
    if np.sum(valid_coeff) > 1:
        bin_means, bin_edges, _ = stats.binned_statistic(
            coefficients[valid_coeff],
            r_squared[valid_coeff],
            statistic="mean",
            bins=bins,
        )
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        axes[1, 0].plot(bin_centers, bin_means, marker="o")

    axes[1, 0].set_title("Intervention → Neural coefficient vs R-squared")
    axes[1, 0].set_xlabel("Regression coefficient")
    axes[1, 0].set_ylabel("R-squared")

    valid = np.isfinite(p_values) & np.isfinite(r_squared)
    if np.sum(valid) > 1:
        bin_means, bin_edges, _ = stats.binned_statistic(
            p_values[valid],
            r_squared[valid],
            statistic="mean",
            bins=bins,
        )
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        axes[1, 1].plot(bin_centers, bin_means, marker="o")

    axes[1, 1].set_title("Mediation p-value vs R-squared")
    axes[1, 1].set_xlabel("p-value")
    axes[1, 1].set_ylabel("R-squared")

    fig.tight_layout()
    return fig, axes


def plot_parameter_sweep(results, ax=None, colorbar=True, title=None):
    """
    Plot the proportion-significant matrix returned by
    ``parameter_sweep_noise_vs_gain``.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    image = ax.imshow(
        results["proportion_significant"],
        origin="lower",
        aspect="auto",
        vmin=0,
        vmax=1,
        extent=[
            results["sigmas"][0],
            results["sigmas"][-1],
            results["gains"][0],
            results["gains"][-1],
        ],
    )

    ax.set_xlabel("Intervention noise standard deviation")
    ax.set_ylabel("Intervention gain")
    ax.set_title(title or "Proportion of significant mediation tests")

    if colorbar:
        ax.figure.colorbar(image, ax=ax, label="Proportion significant")

    return ax


def plot_noise_gain_subtractions(
    acausal_static,
    causal_static,
    acausal_dynamic,
    causal_dynamic,
    static_extent=None,
    dynamic_extent=None,
    vmin=-70,
    vmax=40,
):
    """
    Plot non-causal minus causal significant-test matrices for static and
    dynamic interventions.

    Inputs can be either count matrices or proportion matrices, provided
    each pair uses the same scale.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    dynamic_difference = np.asarray(acausal_dynamic) - np.asarray(causal_dynamic)
    static_difference = np.asarray(acausal_static) - np.asarray(causal_static)

    im_dynamic = axes[0].imshow(
        dynamic_difference,
        vmin=vmin,
        vmax=vmax,
        origin="lower",
        aspect="auto",
        extent=dynamic_extent,
    )
    axes[0].set_title("Random-walk intervention")
    axes[0].set_xlabel("Intervention noise")
    axes[0].set_ylabel("Intervention gain")
    fig.colorbar(im_dynamic, ax=axes[0],
                 label="Non-causal − causal")

    im_static = axes[1].imshow(
        static_difference,
        vmin=vmin,
        vmax=vmax,
        origin="lower",
        aspect="auto",
        extent=static_extent,
    )
    axes[1].set_title("White-noise intervention")
    axes[1].set_xlabel("Intervention noise")
    axes[1].set_ylabel("Intervention gain")
    fig.colorbar(im_static, ax=axes[1],
                 label="Non-causal − causal")

    fig.tight_layout()
    return fig, axes


# =============================================================================
# 7. Example usage
# =============================================================================

if __name__ == "__main__":
    # Reproducible random-number generator
    rng = np.random.default_rng(42)

    # Example: four mediation simulations on separate subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    conditions = [
        (True, 50, "Static intervention — 50 observations"),
        (True, 500, "Static intervention — 500 observations"),
        (False, 50, "AR intervention — 50 observations"),
        (False, 500, "AR intervention — 500 observations"),
    ]

    for ax, (static, n_trials, title) in zip(axes.flat, conditions):
        perform_mediation(
            num_tests=1000,
            num_phis=30,
            num_trials=n_trials,
            static_intervention=static,
            ax=ax,
            rng=rng,
        )
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig.tight_layout()
    plt.show()
