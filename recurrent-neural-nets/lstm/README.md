# Chaos: Predictability and LSTM Models of Nonlinear Dynamics

*Manil Bastola · [June 21, 2020](https://web.archive.org/web/20210120152819/http://blog.roodrakx.com/index.php/2020/06/21/chaos/)*

This study examines how far a learned model can forecast a deterministic chaotic system before small errors dominate its trajectory. It compares Fourier reconstruction, Kalman filtering, ARIMA, and long short-term memory (LSTM) networks on four sequences: a sinusoid, Fibonacci numbers modulo 113, the logistic map, and the decimal digits of π.

The central result is a limited forecast horizon. The logistic-map experiment yielded an average threshold-crossing time of approximately 7.68 iterations at an absolute-error tolerance of 0.1. Added process noise reduced that interval to approximately four iterations. Periodic corrections using observed values extended tracking, while experiments on the digits of π did not demonstrate generalization.

![Buddhabrot visualization](gifs/restored2.jpg)

*Self rendered "Buddhabrot" cover image. Equation and renderer in the files.*

## Contents

- [Research question and experimental systems](#research-question-and-experimental-systems)
- [Structure and predictability](#structure-and-predictability)
- [Learning a rule from a sequence](#learning-a-rule-from-a-sequence)
- [Baseline experiments](#baseline-experiments)
- [LSTM experiments](#lstm-experiments)
- [Results and interpretation](#results-and-interpretation)
- [Code and reproducibility](#code-and-reproducibility)
- [Sources and image provenance](#sources-and-image-provenance)

## Research question and experimental systems

Determinism specifies how a state evolves. It does not guarantee that a trajectory can be forecast accurately from finite-precision observations or an approximate transition model. The experiments investigate three distinct capabilities: reconstructing a periodic signal, learning a local transition rule, and repeatedly applying that rule to forecast an unseen trajectory.

The four sequences provide different forms of structure:

| System | Definition and parameters | Role in the study |
| --- | --- | --- |
| Sinusoid | $x_n=\sin(2\pi f n)$, $f=0.04$ cycles/sample | Smooth periodic control, with period 25 samples |
| Fibonacci modulo a prime | $x_n=F_n\bmod 113$, $F_0=0$, $F_1=1$ | Discrete periodic control, with period 76 samples |
| Logistic map | $x_{n+1}=r x_n(1-x_n)$, $r=4$, $x_0=0.2$ | Deterministic system with chaotic behavior for typical initial conditions |
| Digits of π | $x_n$ is the next decimal digit in the stored sequence | Deterministic sequence without an established short-window prediction rule in these experiments |

Sample index $n$ denotes discrete time. Some plots label this axis $t$. The logistic parameter is written as $r$ here to distinguish it from the Lyapunov exponent; some plots use $\lambda$ for this parameter. Several learning experiments rescale their inputs to $[0,1]$, so their vertical axes differ from the unscaled diagnostic plots.

| Sinusoid | Fibonacci modulo 113 |
| --- | --- |
| ![Samples of the sinusoidal sequence](images/sine_.png) | ![Samples of Fibonacci numbers modulo 113](images/fib_mod_.png) |
| **Logistic map** | **Digits of π** |
| ![Samples of the logistic map at parameter four](images/logistic_.png) | ![Samples of the decimal digits of pi](images/pi_.png) |

*Figure 1. The four sequences used in this study.*

The Fibonacci sequence modulo 113 is periodic despite its irregular appearance. Tracking the pair $(F_n,F_{n+1})\bmod 113$ gives a finite, invertible state transition; the initial pair $(0,1)$ first returns after 76 steps. This is its [Pisano period](https://mathworld.wolfram.com/PisanoPeriod.html). The digits of π serve a different purpose: failure to predict their next digit from a short history does not establish that they are a chaotic dynamical system.

## Structure and predictability

### Period doubling in the logistic map

The logistic map illustrates how a simple recurrence can generate complex trajectories. As $r$ increases, an attracting fixed point gives way to a two-cycle, then further period doublings. The principal cascade accumulates near $r=3.56995$; periodic windows also occur beyond that point. The diagram shows long-run iterates after a transient, rather than roots of $r x(1-x)=0$. See the [logistic-map reference](https://mathworld.wolfram.com/LogisticMap.html) for the parameter dependence.

![Logistic-map bifurcation diagram as the parameter varies](images/logistic_roots_.png)

*Figure 2. Bifurcation diagram of the logistic map. The plotted values are iterated states after a transient.*

### Periodicity: Fourier spectra and autocorrelation

The discrete Fourier transform (DFT), computed using a fast Fourier transform (FFT), describes the frequency content of a finite sample. For the sinusoid, the spectrum has a dominant peak at 0.04 cycles per sample. The other sequences distribute their energy across more frequencies. A broad spectrum alone does not establish chaos or nonperiodicity.

| Sinusoid | Fibonacci modulo 113 |
| --- | --- |
| ![Fourier spectrum of the sinusoid](images/sine_fft_pos_.png) | ![Fourier spectrum of Fibonacci numbers modulo 113](images/fib_mod_fft_pos_.png) |
| **Logistic map** | **Digits of π** |
| ![Fourier spectrum of the logistic sequence](images/logistic_fft_pos_.png) | ![Fourier spectrum of pi digits](images/pi_fft_pos_.png) |

*Figure 3. Fourier spectra of the first 1,000 samples.*

Autocorrelation measures dependence between a sequence and shifted copies of itself. Its recurring peaks identify the periods of the sinusoid and Fibonacci control. The sampled logistic and π sequences do not show comparable periodic peaks in the displayed ranges. Absence of a visible peak in a finite sample is insufficient to prove either independence or chaos.

| Sinusoid | Fibonacci modulo 113 |
| --- | --- |
| ![Autocorrelation of the sinusoid](images/sine_auto_corr_.png) | ![Autocorrelation showing the period of Fibonacci modulo 113](images/fib_auto_corr_.png) |
| **Logistic map** | **Digits of π** |
| ![Autocorrelation of the logistic sequence](images/logistic_auto_corr_.png) | ![Autocorrelation of pi digits](images/pi_auto_corr_.png) |

*Figure 4. Autocorrelation plots. The 10,000-sample extent used for some plots is an experimental choice, not a limit imposed by Python.*

### Sensitivity to initial conditions

Two logistic-map trajectories starting at $x_0$ and $x_0+\delta_0$ initially remain close, then separate. The plots compare perturbations of $10^{-3}$ and $10^{-12}$. Smaller initial uncertainty delays substantial disagreement without eliminating it.

| Trajectories | Absolute separation |
| --- | --- |
| ![Logistic trajectories with initial separation of one thousandth](today/logistc-lyaounov_0.2_1e-3.jpg) | ![Growth of the initial separation of one thousandth](today/logistc-lyaounov_0.2_1e-3_diff.jpg) |
| ![Logistic trajectories with initial separation of one trillionth](today/logistc-lyaounov_0.2_1e-12.jpg) | ![Growth of the initial separation of one trillionth](today/logistc-lyaounov_0.2_1e-12_diff.jpg) |

*Figure 5. Sensitivity to initial conditions. Upper row: $\delta_0=10^{-3}$. Lower row: $\delta_0=10^{-12}$.*

For a differentiable one-dimensional map $g$, the Lyapunov exponent along an orbit is

$$
\Lambda=\lim_{N\to\infty}\frac{1}{N}\sum_{n=0}^{N-1}\ln\left|g'(x_n)\right|.
$$

For the logistic map, $g'(x)=r(1-2x)$. At $r=4$, the numerical calculation gave $\Lambda\approx0.693$, consistent with $\ln 2$ for typical trajectories. While perturbations remain small enough for local linearization,

$$
\delta_n\approx\delta_0 e^{\Lambda n},
\qquad
n_\varepsilon\approx\frac{\ln(\varepsilon/\delta_0)}{\Lambda}.
$$

With $\varepsilon=0.1$, this estimate gives about 6.64 iterations for $\delta_0=10^{-3}$ and 36.54 iterations for $\delta_0=10^{-12}$. These are tolerance-dependent forecast horizons. The characteristic Lyapunov time is $1/\Lambda$; it should be distinguished from the time required to reach a specified error threshold. Once trajectories separate substantially, their bounded separation no longer follows unrestricted exponential growth.

### Symbolic dynamics and observable structure

Thresholding the logistic sequence produces a binary sequence:

$$
b_n=\begin{cases}
0,&x_n\leq0.5,\\
1,&x_n>0.5.
\end{cases}
$$

For the first 20 iterates starting at 0.2, the resulting symbols are:

```text
0 1 1 0 1 1 1 0 0 1 0 1 1 0 0 0 0 0 0 1
```

This encoding discards the continuous state that determines the next iterate. Learning from the symbols therefore presents a different inference problem from learning the real-valued transition. Apparent randomness in a short symbol sequence does not establish independence, and failure of one classifier does not establish the security of a random-number generator.

Lag-one plots of $(x_n,x_{n+1})$ make the underlying differences visible. The logistic data lie on a parabola; the other plots expose the geometry or discrete support available to a predictor. These are return plots, also known as Poincaré plots, rather than sections through a continuous-time flow.

| Sinusoid | Fibonacci modulo 113 |
| --- | --- |
| ![Lag-one return plot of the sinusoid](images/sine_poincare_.png) | ![Lag-one return plot of Fibonacci modulo 113](images/fib_mod_poincare_.png) |
| **Logistic map** | **Digits of π** |
| ![Parabolic return plot of the logistic map](images/logistic_poincare_.png) | ![Discrete return plot of adjacent pi digits](images/pi_poincare_.png) |

*Figure 6. Lag-one return plots. Dense support or weak linear correlation does not by itself measure learnability.*

## Learning a rule from a sequence

A model can fit observed samples without recovering the rule that generated them. The distinction is particularly important for deterministic sequences: low training error can reflect memorization, whereas forecasting requires a rule that remains useful on unseen inputs and under repeated application.

Description length provides one perspective on this distinction. A computable number can have an arbitrarily long expansion while admitting a compact generating algorithm. Such a representation does not imply that a model trained on short windows of its digits can infer that algorithm. [Grünwald and Vitányi](https://arxiv.org/abs/cs/0410002) discuss the relationship between information, coding, and algorithmic complexity. π has known computation and digit-extraction methods, but those methods are not equivalent to predicting decimal digits from a fixed recent history; see the [π reference](https://mathworld.wolfram.com/Pi.html).

The evaluation must also distinguish three protocols:

| Protocol | Input available at each prediction | What it measures |
| --- | --- | --- |
| One-step prediction | A window of actual past observations | Local transition accuracy |
| Recursive forecasting | An initial observed window, followed by the model's own outputs | Accumulation of model and state error |
| Forecasting with periodic observations | Recursive outputs between scheduled resets to actual observations | Tracking with intermittent access to the true state |

A visually accurate plot under the third protocol cannot establish an unlimited forecast horizon under the second. In addition, the logistic map is a first-order recurrence: a successful one-sample predictor demonstrates transition approximation, without establishing a need for long-term memory or a recurrent architecture.

## Baseline experiments

### Fourier reconstruction

Fourier reconstruction works well when a finite training window captures a repeating signal. The sinusoid and Fibonacci control can be reconstructed from complete periods. Extending a finite Fourier representation of the logistic or π sequence instead repeats the fitted structure and fails to reproduce the subsequent samples in these experiments.

| Sinusoid | Fibonacci modulo 113 |
| --- | --- |
| ![Fourier reconstruction of the sinusoid](images/sine_fft_recon_.png) | ![Fourier reconstruction of Fibonacci modulo 113](images/fibo_fft_recon_1.png) |
| **Logistic map** | **Digits of π** |
| ![Fourier reconstruction failing to forecast the logistic sequence](images/logistic_fft_recon_1.png) | ![Fourier reconstruction failing to forecast pi digits](images/pi_fft_recon_1.png) |

*Figure 7. Fourier reconstruction experiments. Reconstruction of a fitted window and extrapolation beyond that window are separate tasks.*

### Kalman filtering

A Kalman filter combines a model-based state prediction with a measurement update, weighting information according to its uncertainty. Its usefulness depends on the transition model, observation model, and noise assumptions. The extended Kalman filter (EKF) applies local linearization to nonlinear models.

| Linear Kalman filter: logistic map | Linear Kalman filter: π |
| --- | --- |
| ![Kalman-filter reconstruction of the logistic sequence](images/logistic_kalman_recon2.png) | ![Kalman-filter reconstruction of pi digits](images/pi_kalman_recon2.png) |
| **Extended Kalman filter: π** | **Extended Kalman filter: logistic map** |
| ![Extended Kalman experiment on pi digits](images/pi_ext_kalman_recon.png) | ![Extended Kalman experiment on the logistic sequence](images/logistic_ext_kalman_recon.png) |

*Figure 8. Kalman and extended Kalman experiments.*

These figures document preliminary implementations. In [logistic.ipynb](logistic.ipynb), the linear filter's test loop supplies its predicted state as its own measurement, rather than incorporating a new observation. The EKF uses `hx(x) = x` with a sigmoid derivative as `HJacobian_at(x)`, although the derivative of that observation function is 1. It also does not implement the logistic recurrence as its nonlinear transition. These choices prevent the figures from supporting a general conclusion about Kalman filtering of chaotic systems.

### ARIMA

An ARIMA$(p,d,q)$ model combines autoregressive terms, differencing, and a moving-average model of innovations. Here $p$ is the autoregressive order, $d$ is the differencing order, and $q$ is the moving-average order. The experiments applied ARIMA to the logistic and π sequences, including variants with additional lag differencing.

| Logistic map | Digits of π |
| --- | --- |
| ![ARIMA forecast of the logistic sequence](images/logistic_arima_recon.png) | ![ARIMA forecast of pi digits](images/pi_arima_recon.png) |
| **Logistic map with lag differencing** | **π with lag differencing** |
| ![ARIMA logistic forecast after additional differencing](images/logistic_arima_st_recon2.png) | ![ARIMA pi forecast after additional differencing](images/pi_arima_st_recon.png) |

*Figure 9. ARIMA experiments. Model orders and lag settings appear in the plot titles.*

These trials showed useful agreement for at most approximately two future steps. The saved notebook uses a legacy `statsmodels` ARIMA implementation, negates predictions in its plotting code, and reverses lag differencing by adding one fixed past value to the forecast vector. That is not a general recursive inversion of lag differencing. Several saved fits also report Hessian-inversion warnings. The plots therefore do not provide a controlled comparison establishing LSTM superiority over a validated ARIMA baseline.

## LSTM experiments

LSTMs use a recurrent cell state and gates to regulate information flow and mitigate the gradient problems of basic recurrent networks. [Olah's explanation of LSTM networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) provides background on the architecture.

The experiments construct windows of past values and train networks to predict subsequent values. A bidirectional layer processes an available input window in both directions; it need not expose observations beyond the forecast origin. With a look-back of one, however, there is no multi-sample temporal context within that window.

### Logistic map: fitting and recursive forecasting

The experiment record specifies the following configuration:

| Setting | Reported value |
| --- | --- |
| Sequence | 10,000 logistic-map samples, $r=4$, $x_0=0.2$ |
| Split | First 67% for training; remainder for testing |
| Look-back | One sample |
| Architecture | Two bidirectional LSTM layers with 4 and 2 units, then dense hidden layers with 8 and 4 units |
| Optimization | Adam; approximately 1,000 epochs |
| Regularization | No dropout for the noiseless experiment |
| Training error | Approximately $10^{-3}$ |

**Configuration qualification.** The saved checkpoint differs from the configuration recorded above. The notebook evaluates `model5`, whose [serialized architecture](models/model5.json) contains bidirectional LSTM layers with 16 and 4 units, dense layers of 8, 4, and 4 units, and a scalar output. Its recurrent layers use `tanh` with `hard_sigmoid` gates, and its dense layers use linear activations.

The notebook's function named `rms_loss` computes the mean of $\sqrt{(y-\hat y)^2}$, which is **mean absolute error (MAE)**, not root mean squared error (RMSE). A saved output records mean absolute training error of approximately 0.001386 for `trainPredict5`. The errors below should therefore be interpreted using their stated metric.

![LSTM fit across the training boundary and the beginning of recursive logistic prediction](images/lstm_recon.png)

![Uncorrected recursive logistic forecast and its absolute error](images/lstm_recon_test_error2.png)

*Figure 10. Logistic-map reconstruction near the training boundary, followed by a recursive forecast and its absolute error. The initial agreement deteriorates as predictions are fed back into the model.*

For each test origin, the notebook initializes the predictor from observed data and rolls forward until absolute error exceeds 0.1 or the available sequence ends. The saved mean is approximately **7.6868 iterations**. The helper `test_epsilon_time` includes the first threshold-exceeding prediction in its count, and origins near the end of the sequence are truncated by the remaining data. This is a reported threshold-crossing statistic, not a guarantee of 7.68 accurate steps at every origin.

![Threshold-crossing iteration counts across logistic test origins](images/lstm_prediction_interval.png)

![Logistic tracking with observed-state corrections every six iterations](images/lstm_recon_test_error4.png)

*Figure 11. Forecast duration varies with the starting state. Resetting the input from observations every six iterations maintains agreement over the displayed interval.*

The average duration is of a similar order to the perturbation-growth estimate for an initial error of $10^{-3}$. This is a qualitative consistency check: model error is introduced repeatedly during recursive prediction, whereas the simple Lyapunov estimate describes propagation of an initial perturbation. Training MAE cannot be substituted for initial-state uncertainty as an exact identity.

Periodic resetting uses fresh information. It supports sustained tracking over the illustrated interval, but does not demonstrate indefinite prediction without observations.

### Logistic map: other initial conditions

The study also evaluated trajectories starting at 0.3, 0.4, 0.02, and 0.8. These trials yielded similar short forecast intervals of approximately eight iterations. These trials probe reuse of the learned transition on other trajectories at the same parameter value; they do not establish transfer to other dynamical systems or other logistic parameters.

| $x_0=0.3$ | $x_0=0.4$ |
| --- | --- |
| ![Logistic forecast starting at 0.3](images/lstm_recon_x0_0.3.png) | ![Logistic forecast starting at 0.4](images/lstm_recon_x0_0.4.png) |
| **$x_0=0.02$** | **$x_0=0.8$** |
| ![Logistic forecast starting at 0.02](images/lstm_recon_x0_0.02.png) | ![Logistic forecast starting at 0.8](images/lstm_recon_x0_0.8.png) |

*Figure 12. Forecasts from the four additional initial conditions. Because $g(x)=g(1-x)$, the 0.8 trial shares its trajectory with the 0.2 trial after one exact iteration; it is not an independent generalization case.*

### Logistic map: process noise

The noisy generator perturbs the evolving state:

$$
z_{n+1}=4x_n(1-x_n),\qquad
\eta_n\sim\mathcal{N}(0,\sigma_\eta^2),\quad\sigma_\eta=0.01,
$$

$$
x_{n+1}=\begin{cases}
z_{n+1}+\eta_n,&0\leq z_{n+1}+\eta_n\leq1,\\
z_{n+1},&\text{otherwise}.
\end{cases}
$$

The implementation passes 0.01 as the normal distribution's **standard deviation**. A draw that would leave $[0,1]$ is replaced with zero rather than resampled. Consequently, the effective perturbation is state-dependent near the boundaries. This is process noise, because the perturbed state determines the next transition; it is not simply noisy observation of an unchanged deterministic trajectory.

The noisy experiment used dropout rates of 5% and 1%, reached a training error around 0.034, and yielded an average forecast interval of approximately four steps. The saved [model7 architecture](models/model7.json) contains those dropout rates. These results describe individual runs, without an estimate of variation across repeated training seeds or noise realizations.

![LSTM reconstruction of the logistic map with process noise](images/lstm_recon_noisy.png)

![Recursive noisy logistic forecast and absolute error](images/lstm_recon_noisy1.png)

*Figure 13. The noisy logistic experiment and its uncorrected recursive forecast.*

![Forecast threshold-crossing counts for the noisy logistic experiment](images/lstm_recon_noisy2.png)

![Noisy logistic tracking with observations every three iterations](images/lstm_recon_noisy4.png)

*Figure 14. Noise reduces the observed forecast interval. Corrections from observed values every three iterations improve tracking over the plotted interval.*

### Logistic map: symbolic prediction

For the binary sequence obtained by thresholding at 0.5, the LSTM classifier reached approximately 52% training accuracy and 50% test accuracy. The test result provides no evidence of an advantage over uniform binary guessing. Training accuracy alone, particularly without uncertainty estimates, does not establish predictive structure in unseen symbols.

This outcome is compatible with successful regression on continuous logistic states. The regression model receives substantially more state information than the binary classifier.

### Digits of π

The π regression experiment used the first 1,500 stored digits, scaled to $[0,1]$, with a reported 67% training split. The documented configuration comprises bidirectional LSTM layers with 16 and 4 units, followed by dense hidden layers of 8, 4, and 4 units, trained with Adam and no dropout. A six-sample look-back trained for approximately 4,000 epochs reached a reported training error of 0.09. Larger look-backs of 64–128 samples were also explored without a successful reported result.

![LSTM fit to pi digits with overshooting test predictions](images/lstm_recon_pi3.png)

![Pi-digit recursive forecasts and their absolute errors](images/lstm_recon_pi5.png)

*Figure 15. The π regressor fits parts of the training sequence but produces poor predictions outside the training interval, including values outside the scaled digit range.*

The evidence supports overfitting and failure to generalize in this setup. It does not identify Runge's phenomenon: the experiment does not establish that the network is performing high-degree polynomial interpolation. An unconstrained scalar output and repeated feedback of erroneous predictions are sufficient concerns when interpreting the observed overshoot.

A ten-class classifier reached approximately 24% training accuracy and 10% test accuracy. The latter matches the accuracy of uniform guessing among ten digits. These experiments do not establish a useful next-digit prediction rule, nor do they prove that no other representation or method could succeed.

### Periodic controls

The periodic-control experiments evaluate LSTM reconstruction of the sinusoid and Fibonacci sequence modulo 113. The saved plots show agreement over the displayed test intervals, with nonzero error. Since both sequences are periodic, Fourier or direct periodic repetition baselines remain essential comparisons.

![LSTM reconstruction of the periodic sinusoid](images/lstm_recon_sine.png)

![Sinusoidal test forecast and absolute error](images/lstm_recon_sine2.png)

![LSTM reconstruction of Fibonacci numbers modulo 113](images/lstm_recon_fibo6.png)

![Fibonacci test forecast and absolute error](images/lstm_recon_fibo7.png)

*Figure 16. LSTM reconstruction and forecast errors for the periodic controls. The corresponding logistic and π results appear in Figures 10 and 15.*

## Results and interpretation

| Experiment | Observation | Supported interpretation |
| --- | --- | --- |
| Fourier reconstruction of periodic controls | Accurate reconstruction from complete periods | Periodic structure supports extrapolation by repetition |
| Kalman and ARIMA trials | Limited forecast agreement in the displayed examples | Preliminary baselines requiring implementation and protocol validation |
| Noiseless logistic LSTM | Error of order $10^{-3}$ on training data; mean threshold-crossing count about 7.68 | A learned transition can support a short recursive forecast before errors grow |
| Noisy logistic LSTM | Reported training error about 0.034; forecast interval about four steps | Process noise further limits forecast duration in these trials |
| Logistic model with corrections | Sustained agreement over the displayed interval with resets every six or three steps | New observations can maintain tracking |
| Binary logistic classifier | About 52% training accuracy and 50% test accuracy | No demonstrated test advantage over uniform binary guessing |
| π regressor | Reported training error about 0.09; poor test behavior | Training fit does not establish a generalizable digit rule |
| π classifier | About 24% training accuracy and 10% test accuracy | No demonstrated test advantage over uniform ten-class guessing |

The principal finding is that local transition approximation and long-range trajectory prediction are different objectives. The logistic recurrence is simple enough to approximate, yet repeated application of an imperfect model leads to rapid trajectory divergence. Observation updates can control the accumulated error by providing additional state information.

The experiments do not isolate the contribution of LSTM memory. In particular, a one-sample logistic input provides no history beyond the current state. A stronger comparison would include the known recurrence, a fitted quadratic, a small feedforward network, and persistence, evaluated with identical forecast origins and error definitions. Repeated seeds, independent trajectories, corrected baseline implementations, and a clearly specified threshold-crossing convention would be needed for quantitative model ranking.

![Animation connecting Mandelbrot geometry and the logistic map](gifs/gifs-20200509T185110Z-001/gifs/out3.gif)

*“The Mandelbrot Logistic.” For context, see [Ron Record's discussion of the Buddhabrot, Mandelbrot set, and logistic map](https://blog.ronrecord.com/index.php/2019/03/06/the-buddhabrot-fractal-mandelbrot-set-and-the-logistic-map/).*

## Code and reproducibility

| File or directory | Connection to this article |
| --- | --- |
| [logistic.ipynb](logistic.ipynb) | Sequence generators, spectral and autocorrelation diagnostics, bifurcation and sensitivity calculations, Fourier, Kalman, and ARIMA experiments |
| [lstm_single_step_predict.ipynb](lstm_single_step_predict.ipynb) | One-step training, recursive rollouts, observation resets, threshold-crossing measurements, noise experiments, and classification |
| [lstm_multi_step_predict.ipynb](lstm_multi_step_predict.ipynb) | Additional experiments with multiple future values as regression targets; distinct from recursively applying a one-step model |
| [lstm.py](lstm.py) | Standalone logistic experiment using a different split and architecture from the article |
| [models/](models/) | Saved Keras architectures and weights |
| [pi.txt](pi.txt) | Stored digit sequence read by the notebooks |
| [lorenz.ipynb](lorenz.ipynb) | Related Lorenz-system exploration; outside the four-system study presented here |
| [images/](images/) and [today/](today/) | Existing experiment figures used in this document |
| [gifs/](gifs/) | Existing cover illustration and closing animation |

The notebooks are research records with accumulated interactive state. They contain saved outputs, changed hyperparameters, and cells that reference models or arrays not established by preceding cells. Their current source is not a frozen script for reproducing every published figure. For example, `lstm.py` trains on the first 10% of its sequence, while the current single-step regressor uses 2.5%; neither matches the 67% split documented for these experiments.

For reproduction, begin with the generator and evaluation functions in the single-step notebook, select a documented model configuration, and establish an explicit execution order. The notebook imports include NumPy, SciPy, Matplotlib, scikit-learn, Keras/TensorFlow, statsmodels, and FilterPy. Reproducing the experiments requires a compatible environment and support for the legacy model-loading APIs. The repository does not provide a validated environment specification.

Three implementation details affect interpretation directly:

1. `test_running_model` feeds predictions back into its input window. Setting a positive `observe_step` resets that window from actual observations.
2. `test_epsilon_time` counts the prediction that first violates the tolerance and can terminate at the end of available data. Report both conventions when comparing horizons.
3. `rms_loss` is MAE despite its name. Keep optimization loss, one-step test error, and recursive forecast duration separate when reporting results.

## Sources and image provenance

An [archived publication of this article](https://web.archive.org/web/20210120152819/http://blog.roodrakx.com/index.php/2020/06/21/chaos/) is available from January 20, 2021. The experiments and figures presented here are supported by the saved notebooks and model files, subject to the reproducibility qualifications above.

All 51 scientific plots, the Buddhabrot cover, and the closing animation are stored in this repository and linked directly. The plots use files in `images/` and `today/`; the cover and animation use files in `gifs/`. Figures retain the filenames used by the experiment code. No image depends on an external host.

### References

1. Tien-Yien Li and James A. Yorke. “Period Three Implies Chaos.” *The American Mathematical Monthly*, 82(10), 985–992, 1975.
2. Richard Fitzpatrick. [“Chaos,” lecture notes](https://farside.ph.utexas.edu/teaching/329/lectures/node57.html).
3. Steven H. Strogatz. *Nonlinear Dynamics and Chaos: With Applications to Physics, Biology, Chemistry, and Engineering*. 1994. Pages 21, 367, and 371.
4. [Logistic-map lecture notes, Drexel University](https://www.physics.drexel.edu/~bob/PHYS750_NLD/ch2.pdf), page 22.
5. Peter Grünwald and Paul Vitányi. [“Shannon Information and Kolmogorov Complexity.”](https://arxiv.org/abs/cs/0410002) 2004.
6. Finn V. Jensen. *Bayesian Networks and Decision Graphs*. Springer, 2001, page 69.
7. Christopher Olah. [“Understanding LSTM Networks.”](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) 2015.
8. Jason Brownlee. [“Time Series Prediction with LSTM Recurrent Neural Networks in Python with Keras.”](https://machinelearningmastery.com/time-series-prediction-lstm-recurrent-neural-networks-python-keras/)

Additional mathematical references: Wolfram MathWorld on the [logistic map](https://mathworld.wolfram.com/LogisticMap.html), [Pisano period](https://mathworld.wolfram.com/PisanoPeriod.html), and [π](https://mathworld.wolfram.com/Pi.html).
