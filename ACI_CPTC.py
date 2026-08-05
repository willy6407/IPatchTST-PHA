import torch
import os
import numpy as np
from tqdm import tqdm
import math
import numpy as np
from statsmodels.regression.quantile_regression import QuantReg
import argparse
from pathlib import Path
from scipy.optimize import minimize
from matplotlib import pyplot as plt

def conformal_prediction_cptc(gt, preds, z_prob, z_mean, T=100, alpha=0.1, gamma=0.2, max_width=3,  min_residuals=25):
    """
    Conformal Prediction for Time series with Change Points (CPTC)
    
    Parameters:
    
    Returns:
    Prediction intervals for future time steps t > T
    """

    def A(gt, pred):
        return np.linalg.norm(gt - pred)
        

    all_coverages = []
    all_widths = []
    
    # Initialization of variables
    states = list(range(z_prob.shape[-1]))  # Get the list of states z

    prediction_intervals = {}  # Store prediction intervals Γ(xt) for t > T
    S_z = {z: [max_width] for z in states}  # Residuals for each state z
    alpha_z_T = {z: alpha for z in states}  # Initialize alpha_z,T for each state

    # Calculate prediction residuals for warm start data
    for t in range(T):
        #z_t = np.argmax(z_prob[t])
        for z, p_z_t in enumerate(z_prob[t]):
            if p_z_t > 0.3:
                S_z[z].append( A(gt[t], preds[t]) )

    # Add all residuals to "all" key, fallback for when state calibaration data is too little
    S_z["all"] = [A(gt[t], preds[t]) for t in range(T)] + [max_width]

    # Main loop for t > T
    for t in range(T, gt.shape[0]):
        # Initialize an empty prediction set for this time step
        prediction_intervals[t] = []

        # Loop over each state z
        for z in states:
            # Step 4: Calculate state probability p_z,t
            p_z_t = z_prob[t, z]
            if p_z_t == 0:
                continue

            # Step 5: Obtain state-specific confidence level alpha_hat_z,t
            alpha_hat_z_t = alpha_z_T[z]

            # Step 6: Calculate conformal prediction set Γ_z,t
            residuals = S_z[z]

            if len(residuals) < min_residuals:
                residuals = S_z["all"]

            # if residuals is empty, use all residuals
            if len(residuals) == 0:
                all_residuals = np.concatenate(list(S_z.values()))
                score = np.quantile(all_residuals, np.clip(1 - alpha_hat_z_t, 0, 1))
            else:
                score = np.quantile(residuals, np.clip(1 - alpha_hat_z_t, 0, 1))
            
            # mean, radius, probability of interval
            interval = (z_mean[t, z].squeeze(), score, z_prob[t, z])
            prediction_intervals[t].append(interval)

        # Step 7: Output confidence region Γ_t(x_t), here is union of all intervals   
        prediction_intervals[t] = sorted(prediction_intervals[t], key=lambda x: x[2])
        smallest_set = []
        running_sum = 0
        
        for interval in prediction_intervals[t]:
            if running_sum < 1-alpha:
                smallest_set.append(interval)
                running_sum += interval[2]
            else:
                break

        final_confidence_region = smallest_set

        #final_confidence_region = np.max(prediction_intervals[t])
        def get_width(intervals):
            width = 0
            for interval in intervals:
                mean, radius, _ = interval
                if len(mean.shape) <= 1:
                    return radius
                else:
                    # multivariate case. For this paper only 2d is supported
                    return math.pi * (radius ** 2)

        all_widths.append(get_width(final_confidence_region))

        # Step 8: Sample state at time t from predicted distribution
        z_hat_t = np.random.choice(states, p=z_prob[t])

        # Step 9: Observe true y_t (this will be given or simulated)
        y_t = gt[t]

        # Step 10: Calculate error
        def is_in_interval(final_confidence_region, y_t):
            for interval in final_confidence_region:
                mean, radius, _ = interval
                if len(y_t.shape) == 0 or y_t.shape[-1] == 1:
                    if y_t >= mean - radius and y_t <= mean + radius:
                        return True
                else:
                    if np.linalg.norm(y_t[:2] - mean[:2]) <= radius:
                        return True
            return False

        covered = is_in_interval(final_confidence_region, y_t)
        all_coverages.append(covered)
        err_t = int(not covered)

        # Step 11: Update alpha for the predicted state
        alpha_z_T[z_hat_t] = alpha_z_T[z_hat_t] + gamma * (alpha - err_t)

        # Step 12: Update nonconformity scores with residuals
        S_z[z_hat_t].append(A(preds[t], y_t))

    return all_coverages, all_widths, prediction_intervals

### This file contains two functions for running adaptive conformal inference in order to reproduce Figures 1, 2, 4, 5, 6, and 7 in https://arxiv.org/abs/2106.00170. 

class MultidimensionalQuantileRegression:
    def __init__(self, q=0.5, max_iter=1000):
        """
        Initialize the MultidimensionalQuantileRegression object.
        
        Parameters:
        q : float, optional (default=0.5)
            The quantile to estimate (0 < q < 1).
        max_iter : int, optional (default=1000)
            Maximum number of iterations for the optimization.
        """
        self.q = q
        self.max_iter = max_iter
        self.beta = None

    def fit(self, X, Y):
        """
        Fit the quantile regression model.
        
        Parameters:
        X : array-like of shape (n_samples, n_features)
            The input samples.
        Y : array-like of shape (n_samples, n_targets)
            The target values.
        
        Returns:
        self : object
            Returns self.
        """
        n_samples, n_features = X.shape
        n_targets = Y.shape[1]
        
        def objective(beta):
            beta = beta.reshape(n_features, n_targets)
            residuals = Y - X @ beta
            return np.sum(np.maximum(self.q * residuals, (self.q - 1) * residuals))
        
        beta_init = np.zeros(n_features * n_targets)
        
        result = minimize(objective, beta_init, method='BFGS', options={'maxiter': self.max_iter})
        
        self.beta = result.x.reshape(n_features, n_targets)
        
        return self

    def predict(self, X):
        """
        Predict using the fitted quantile regression model.
        
        Parameters:
        X : array-like of shape (n_samples, n_features)
            The input samples.
        
        Returns:
        Y_pred : array of shape (n_samples, n_targets)
            The predicted values.
        """
        if self.beta is None:
            raise ValueError("Model has not been fitted yet. Call 'fit' before using 'predict'.")
        
        return X @ self.beta

### Main method for forming election night predictions of county vote totals as in Figure 2

def ACI(Y, X, alpha, gamma, t_init=500, split_size=0.75, update_method="Simple", momentum_bw=0.95, max_band = 10):
    T = len(Y)
    # Initialize data storage variables
    alpha_trajectory = [alpha] * (T - t_init)
    adapt_err_seq = [0] * (T - t_init)
    no_adapt_error_seq = [0] * (T - t_init)
    alpha_t = alpha
    band_native = []
    band_adapt = []
    
    for t in range(t_init, T):
        # Split data into training and calibration set
        train_points = np.random.choice(t, size=int(split_size*t), replace=False)
        cal_points = np.setdiff1d(np.arange(t), train_points)
        X_train, Y_train = X[train_points], Y[train_points]
        X_cal, Y_cal = X[cal_points], Y[cal_points]
        
        # flatten multi-dimensional inputs
        # X_train = X_train.reshape(X_train.shape[0], -1)
        # X_cal = X_cal.reshape(X_cal.shape[0], -1)
        # Y_train = Y_train.reshape(Y_train.shape[0], -1)
        # Y_cal = Y_cal.reshape(Y_cal.shape[0], -1)
        #print(X_train.shape, X_cal.shape, Y_train.shape, Y_cal.shape)

        ### Fit quantile regression on training setting ###
        if len(X_train.shape) > 1:
            model_upper = MultidimensionalQuantileRegression(q=1-alpha/2)
            model_lower = MultidimensionalQuantileRegression(q=alpha/2)
            res_upper = model_upper.fit(X_train, Y_train)
            res_lower = model_lower.fit(X_train, Y_train)
        else:
            model_upper = QuantReg(Y_train, X_train)
            model_lower = QuantReg(Y_train, X_train)
            res_upper = model_upper.fit(q=1-alpha/2)
            res_lower = model_lower.fit(q=alpha/2)
        
        # Compute conformity score on calibration set and on new data example
        pred_low_for_cal = res_lower.predict(X_cal)
        pred_up_for_cal = res_upper.predict(X_cal)
        if len(X_train.shape) == 1:
            scores = np.maximum(Y_cal - pred_up_for_cal, pred_low_for_cal - Y_cal)
        else:
            scores = np.maximum( np.linalg.norm(Y_cal - pred_up_for_cal, axis=1), np.linalg.norm(pred_low_for_cal - Y_cal, axis=1))
        q_up = res_upper.predict(X[t].reshape(1, -1))[0]
        q_low = res_lower.predict(X[t].reshape(1, -1))[0]
        if len(X_train.shape) == 1:
            new_score = max(Y[t] - q_up, q_low - Y[t])
        else:
            new_score = np.maximum( np.linalg.norm(Y[t] - q_up), np.linalg.norm(q_low - Y[t]))
        
        # Compute errt for both methods
        conf_quant_naive = np.quantile(scores, 1-alpha)
        no_adapt_error_seq[t-t_init] = float(conf_quant_naive < new_score)
        band_native.append(conf_quant_naive)
        
        if alpha_t >= 1:
            adapt_err_seq[t-t_init] = 1
            band_adapt.append(0)
        elif alpha_t <= 0:
            adapt_err_seq[t-t_init] = 0
            band_adapt.append(max_band)
        else:
            conf_quant_adapt = np.quantile(scores, 1-alpha_t)
            adapt_err_seq[t-t_init] = float(conf_quant_adapt < new_score)
            band_adapt.append(conf_quant_adapt)
        # update alpha_t
        alpha_trajectory[t-t_init] = alpha_t
        if update_method == "Simple":
            alpha_t += gamma * (alpha - adapt_err_seq[t-t_init])
        elif update_method == "Momentum":
            w = momentum_bw ** np.arange(t-t_init+1)[::-1]
            w /= w.sum()
            alpha_t += gamma * (alpha - np.sum(adapt_err_seq[:t-t_init+1] * w))
        
        # if t % 100 == 0:
        #     print(f"Done {t} time steps")
    
    return alpha_trajectory, adapt_err_seq, no_adapt_error_seq, (band_native, band_adapt)

class AdaptiveConformalInterval:
    """
    Online Adaptive Conformal Inference (ACI) for symmetric prediction intervals
    around point forecasts.

    Interval at time t:
        [y_hat_t - q_t, y_hat_t + q_t]

    where q_t is the (1 - alpha_t)-quantile of past conformity scores
        s_i = |y_i - y_hat_i|
    and alpha_t is updated online.
    """
    def __init__(
        self,
        alpha=0.1,
        gamma=0.01,
        warmup=100,
        update_method="Simple",
        momentum_bw=0.95,
        max_q=None
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.warmup = warmup
        self.update_method = update_method
        self.momentum_bw = momentum_bw
        self.max_q = max_q

        self.alpha_t = alpha
        self.scores = []
        self.err_history = []
        self.alpha_history = []
        self.q_history = []

    def _get_quantile(self):
        if len(self.scores) == 0:
            q = 0.0
        else:
            level = np.clip(1.0 - self.alpha_t, 1e-6, 1 - 1e-6)
            q = float(np.quantile(self.scores, level))
        if self.max_q is not None:
            q = min(q, self.max_q)
        return q

    def predict_interval(self, y_hat):
        """
        y_hat: scalar or ndarray
        """
        q = self._get_quantile() if len(self.scores) >= self.warmup else (
            float(np.max(self.scores)) if len(self.scores) > 0 else 0.0
        )
        self.q_history.append(q)
        self.alpha_history.append(self.alpha_t)

        lower = y_hat - q
        upper = y_hat + q
        return lower, upper, q

    def update(self, y_true, y_hat):
        """
        Update with realized observation.
        """
        score = float(np.max(np.abs(np.asarray(y_true) - np.asarray(y_hat))))
        self.scores.append(score)

        q = self.q_history[-1] if len(self.q_history) > 0 else 0.0
        err_t = float(score > q)
        self.err_history.append(err_t)

        if self.update_method == "Simple":
            self.alpha_t = self.alpha_t + self.gamma * (self.alpha - err_t)

        elif self.update_method == "Momentum":
            errs = np.asarray(self.err_history, dtype=float)
            w = self.momentum_bw ** np.arange(len(errs))[::-1]
            w = w / w.sum()
            avg_err = float(np.sum(errs * w))
            self.alpha_t = self.alpha_t + self.gamma * (self.alpha - avg_err)

        else:
            raise ValueError(f"Unknown update_method: {self.update_method}")

        self.alpha_t = float(np.clip(self.alpha_t, 1e-4, 1 - 1e-4))
        
def build_cptc_intervals_from_point_forecasts(y_true, y_pred, alpha=0.1, gamma=0.2, warmup=None, max_width=None, min_residuals=25):
    """ 
    Use conformal_prediction_cptc with a single fallback state when the model
    only provides point forecasts.

    Parameters
    ----------
    y_true : np.ndarray, shape [N, pred_len, 1] or [N]
    y_pred : np.ndarray, shape [N, pred_len, 1] or [N]
    warmup : int or None
        Number of initial points used to initialize residuals.
    """

    y_true = np.asarray(y_true).reshape(len(y_true), -1)
    y_pred = np.asarray(y_pred).reshape(len(y_pred), -1)

    n = len(y_true)
    if warmup is None:
        warmup = max(min_residuals, int(0.2 * n))
    warmup = min(max(1, warmup), n - 1)

    if max_width is None:
        # robust default from calibration residuals
        init_res = np.abs(y_true[:warmup] - y_pred[:warmup]).reshape(-1)
        max_width = max(np.quantile(init_res, 0.95), 1e-6)

    # Single-state fallback
    z_prob = np.ones((n, 1), dtype=float)       # one regime/state only
    z_mean = y_pred[:, None, :]                 # shape [N, 1, D]

    coverages, widths, prediction_intervals = conformal_prediction_cptc(
        gt=y_true,
        preds=y_pred,
        z_prob=z_prob,
        z_mean=z_mean,
        T=warmup,
        alpha=alpha,
        gamma=gamma,
        max_width=max_width,
        min_residuals=min_residuals
    )

    lower = np.full_like(y_true, np.nan, dtype=float)
    upper = np.full_like(y_true, np.nan, dtype=float)

    for t in range(warmup, n):
        intervals_t = prediction_intervals[t]

        if len(intervals_t) == 0:
            continue

        # union of intervals -> lower=min(mean-radius), upper=max(mean+radius)
        lows = []
        highs = []
        for mean, radius, _ in intervals_t:
            mean = np.asarray(mean).reshape(-1)
            lows.append(mean - radius)
            highs.append(mean + radius)

        lower[t] = np.min(np.stack(lows, axis=0), axis=0)
        upper[t] = np.max(np.stack(highs, axis=0), axis=0)

    return {
        "lower": lower,
        "upper": upper,
        "warmup": warmup,
        "coverages": coverages,
        "widths": widths,
        "prediction_intervals": prediction_intervals,
    }

def plot_seq(y_seq,pred, lb, ub, lens= None, range = None, color="black", label="method", ax=None):
    if ax is None:
        # fig = plt.figure(figsize=(7, 4))
        fig = plt.figure(figsize=(10, 5))
        ax = fig.gca()

    if range is None:
        range = (0, lens)
    time = np.arange(range[0], range[1])
    ax.plot(time, y_seq, label="True power", color="black", alpha=0.5, linewidth=3)
    ax.plot(time, pred, label="Predicted hydropower", linestyle="--", color="red", linewidth=3 )

    #plot between lb and ub
    ax.fill_between(time, lb, ub, color=color, alpha=0.5, label=label)

    ax.legend(loc='best')
    
# def plot_seq(y_seq, pred, lb, ub, length=None, x_range=None,
#              color="black", label="method", ax=None):
#     if ax is None:
#         fig, ax = plt.subplots(figsize=(10, 5))
#         plt.rc('font', family='Times New Roman')

#     if length is None:
#         length = len(y_seq)

#     if x_range is None:
#         x_range = (0, length)

#     # slice everything consistently
#     s, e = x_range
#     time = np.arange(s, e)

#     ax.plot(time, y_seq[s:e], label="True solar power", color="black", alpha=0.5, linewidth=3)
#     ax.plot(time, pred[s:e], label="Predicted solar power", linestyle="--", color="red", linewidth=3)

#     # plot between lb and ub
#     ax.fill_between(time, lb[s:e], ub[s:e], color=color, alpha=0.5, label=label)
#     ax.legend(loc='lower right')
#     return ax