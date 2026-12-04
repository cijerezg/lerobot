# First-Principles Math of Joint Video-Action Flow, RTC Guidance, and $C^1$ Handoffs

**Date:** 2026-12-03  
**Scope:** Complete, zero-skipped-steps derivations for FLUX 3 (`flux3_rl`) joint video + action flow matching, Real-Time Chunking (RTC / $\Pi$GDM) Bayesian guidance, anisotropic trajectory covariance, multistep UniPC integration, and $C^1$ sampled-data seam kinematics.

---

## 1. Conditional Expectation $\mathbb{E}[x_0 \mid x_t]$ From Elementary Gaussian Algebra

### 1.1 Forward Interpolation (Scalar Case First)
In rectified flow matching (`lerobot/src/lerobot/policies/flux3/f3/packing.py`, `add_noise`), flow time $t \in [0, 1]$ runs from clean data ($t = 0$) to pure Gaussian noise ($t = 1$):

$$x_t = (1 - t)\,x_0 + t\,\varepsilon$$

Start with the **isotropic unit-variance Gaussian prior** assumed by the RTC paper:
- $x_0 \sim \mathcal{N}(0, 1)$ (clean scalar action)
- $\varepsilon \sim \mathcal{N}(0, 1)$ (standard Gaussian noise, **independent** of $x_0$)

Independence and standard normality give the four moments we need:

$$\mathbb{E}[x_0] = 0, \qquad \mathbb{E}[\varepsilon] = 0, \qquad \mathbb{E}[x_0^2] = 1, \qquad \mathbb{E}[\varepsilon^2] = 1, \qquad \mathbb{E}[x_0\,\varepsilon] = \mathbb{E}[x_0]\mathbb{E}[\varepsilon] = 0$$

### 1.2 Joint $2 \times 2$ Covariance of $(x_0, x_t)$
Because $(x_0, x_t)$ is a linear transformation of the independent Gaussian vector $(x_0, \varepsilon)$, the pair $(x_0, x_t)$ is **jointly Gaussian** with mean $(0, 0)$. Compute the three entries of its covariance matrix explicitly:

1. **Prior variance of $x_0$:**
   $$\mathrm{Var}(x_0) = \mathbb{E}[x_0^2] = 1$$

2. **Cross-covariance between $x_0$ and $x_t$:**
   $$\mathrm{Cov}(x_0, x_t) = \mathbb{E}[x_0 \cdot x_t] = \mathbb{E}\!\bigl[x_0\bigl((1 - t)x_0 + t\varepsilon\bigr)\bigr] = (1 - t)\underbrace{\mathbb{E}[x_0^2]}_{=1} + t\underbrace{\mathbb{E}[x_0\varepsilon]}_{=0} = 1 - t$$

3. **Marginal variance of $x_t$ (denoted $r_t^2$ in the RTC paper):**
   $$r_t^2 \triangleq \mathrm{Var}(x_t) = \mathbb{E}\!\bigl[\bigl((1 - t)x_0 + t\varepsilon\bigr)^2\bigr] = (1 - t)^2\underbrace{\mathbb{E}[x_0^2]}_{=1} + 2t(1 - t)\underbrace{\mathbb{E}[x_0\varepsilon]}_{=0} + t^2\underbrace{\mathbb{E}[\varepsilon^2]}_{=1} = (1 - t)^2 + t^2$$

> Note: $r_t^2 < 1$ for $t \in (0, 1)$; at $t = 0.5$, $r_{0.5}^2 = 0.25 + 0.25 = 0.50$.

### 1.3 Conditioning $x_0$ on $x_t$
For any zero-mean jointly Gaussian pair $(A, B)$, decompose $A = c B + \eta$ where $\eta \perp B$. Orthogonality $\mathbb{E}[(A - cB)B] = 0$ immediately gives $c = \frac{\mathrm{Cov}(A, B)}{\mathrm{Var}(B)}$, and because uncorrelated jointly Gaussian variables are independent, $A \mid (B = b) \sim \mathcal{N}\!\bigl(c\,b,\; \mathrm{Var}(A) - c^2\mathrm{Var}(B)\bigr)$:

$$\mathbb{E}[A \mid B = b] = \frac{\mathrm{Cov}(A, B)}{\mathrm{Var}(B)}\,b, \qquad \mathrm{Var}(A \mid B = b) = \mathrm{Var}(A) - \frac{\mathrm{Cov}(A, B)^2}{\mathrm{Var}(B)}$$

Plug in $A = x_0$ and $B = x_t$:

$$\hat{x}_0(x_t) \triangleq \mathbb{E}[x_0 \mid x_t] = \frac{\mathrm{Cov}(x_0, x_t)}{\mathrm{Var}(x_t)}\,x_t = \frac{1 - t}{(1 - t)^2 + t^2}\,x_t$$

$$\sigma_{0 \mid t}^2 \triangleq \mathrm{Var}(x_0 \mid x_t) = 1 - \frac{(1 - t)^2}{(1 - t)^2 + t^2} = \frac{(1 - t)^2 + t^2 - (1 - t)^2}{(1 - t)^2 + t^2} = \frac{t^2}{(1 - t)^2 + t^2}$$

Differentiating $\hat{x}_0(x_t)$ with respect to $x_t$ yields the **exact scalar Jacobian**:

$$\frac{\partial \hat{x}_0(x_t)}{\partial x_t} = \frac{1 - t}{(1 - t)^2 + t^2}$$

**Boundary sanity checks:**
- $t = 1$ (pure noise $x_1 = \varepsilon$): $\hat{x}_0(x_1) = 0$, $\frac{\partial \hat{x}_0}{\partial x_1} = 0$, $\sigma_{0 \mid 1}^2 = 1$ (noise tells you nothing about $x_0$).
- $t = 0.5$: $\hat{x}_0(x_{0.5}) = \frac{0.5}{0.5}x_{0.5} = x_{0.5}$, $\frac{\partial \hat{x}_0}{\partial x_{0.5}} = 1.0$, $\sigma_{0 \mid 0.5}^2 = 0.5$.
- $t = 0$ (clean action $x_0$): $\hat{x}_0(x_0) = x_0$, $\frac{\partial \hat{x}_0}{\partial x_0} = 1.0$, $\sigma_{0 \mid 0}^2 = 0$.

---

## 2. Deriving Physical Intelligence's RTC Formula—and Why Two Assumptions Broke

### 2.1 Connecting Flow Velocity $v(x_t, t)$ to the Score $\nabla_{x_t}\ln p_t(x_t)$ (NO Gaussian Assumption on $x_0$!)
A natural question is: *"$p_0(x_0)$ for robot actions is multimodal and non-Gaussian—so why does $\nabla_{x_t}\ln p_t(x_t)$ look like the gradient of a Gaussian?"*

Because **only the added noise $\varepsilon \sim \mathcal{N}(0, I)$ needs to be Gaussian!** Let $p_0(x_0)$ be **any** arbitrary, non-Gaussian, multimodal distribution. By the law of total probability, $p_t(x_t)$ is the marginal integral:

$$p_t(x_t) = \int p(x_t \mid x_0)\,p_0(x_0)\,dx_0$$

Here $p_t(x_t)$ itself is **not** Gaussian. However, **inside** the integral, for each fixed $x_0$, $x_t = (1 - t)x_0 + t\varepsilon$ only has randomness from $\varepsilon \sim \mathcal{N}(0, I)$, so the **transition kernel** $p(x_t \mid x_0)$ **is** an exact Gaussian centered at $(1 - t)x_0$ with variance $t^2$:

$$p(x_t \mid x_0) = \frac{1}{(2\pi t^2)^{d/2}}\exp\!\left(-\frac{\|x_t - (1 - t)x_0\|^2}{2t^2}\right)$$

Now differentiate $\ln p_t(x_t)$ using $\nabla \ln f = \frac{\nabla f}{f}$ and differentiate under the integral sign:

$$\nabla_{x_t}\ln p_t(x_t) = \frac{\nabla_{x_t} p_t(x_t)}{p_t(x_t)} = \frac{1}{p_t(x_t)}\int \bigl[\nabla_{x_t} p(x_t \mid x_0)\bigr]\,p_0(x_0)\,dx_0$$

Since $\nabla_{x_t} e^{g(x_t)} = e^{g(x_t)}\nabla_{x_t} g(x_t)$, we have $\nabla_{x_t} p(x_t \mid x_0) = p(x_t \mid x_0)\left(-\frac{x_t - (1 - t)x_0}{t^2}\right)$. Substitute this back in:

$$\nabla_{x_t}\ln p_t(x_t) = \int \left(-\frac{x_t - (1 - t)x_0}{t^2}\right)\underbrace{\frac{p(x_t \mid x_0)\,p_0(x_0)}{p_t(x_t)}}_{=\,p(x_0 \mid x_t)\text{ by Bayes' rule!}}\,dx_0 = -\frac{x_t - (1 - t)\,\mathbb{E}[x_0 \mid x_t]}{t^2}$$

That is **First-Order Tweedie's Identity**: it holds **identically for ANY non-Gaussian $p_0(x_0)$** ($x_t + t^2\nabla_{x_t}\ln p_t(x_t) = (1 - t)\hat{x}_0(x_t)$).

Meanwhile, the rectified-flow velocity target is $\varepsilon - x_0 = \frac{x_t - x_0}{t}$, which also holds for **any** $p_0(x_0)$:

$$v(x_t, t) = \mathbb{E}[\varepsilon - x_0 \mid x_t] = \mathbb{E}\!\left[\frac{x_t - x_0}{t} \,\Bigg|\, x_t\right] = \frac{x_t - \hat{x}_0(x_t)}{t} \quad \Longleftrightarrow \quad \hat{x}_0(x_t) = x_t - t\,v(x_t, t)$$

Substitute $\hat{x}_0(x_t) = \frac{x_t + t^2\nabla_{x_t}\ln p_t(x_t)}{1 - t}$ into $v(x_t, t) = \frac{x_t - \hat{x}_0(x_t)}{t}$:

$$v(x_t, t) = \frac{1}{t}\!\left(x_t - \frac{x_t}{1 - t} - \frac{t^2}{1 - t}\nabla_{x_t}\ln p_t(x_t)\right) = -\frac{x_t}{1 - t} - \frac{t}{1 - t}\,\nabla_{x_t}\ln p_t(x_t)$$

> **Everything up to here—and `c = t / (1 - t)` in Step 2.2 below—makes ZERO Gaussian assumption on $x_0$!**

### 2.2 Bayes' Rule for Conditioning on Known Prefix $y$
Suppose we want to sample from the conditional process given prefix target $y$. By Bayes' rule:

$$\ln p_t(x_t \mid y) = \ln p_t(x_t) + \ln p(y \mid x_t) - \ln p(y) \implies \nabla_{x_t}\ln p_t(x_t \mid y) = \nabla_{x_t}\ln p_t(x_t) + \nabla_{x_t}\ln p(y \mid x_t)$$

Plugging this conditional score into the velocity-score relation above leaves $-\frac{x_t}{1 - t}$ unchanged and shifts the velocity by:

$$\tilde{v}(x_t, t) = v(x_t, t) - \underbrace{\frac{t}{1 - t}}_{\texttt{c}\text{ in modeling\_rtc.py}}\nabla_{x_t}\ln p(y \mid x_t)$$

*(In `modeling_rtc.py`, $\tau = 1 - t$, so $\frac{1 - \tau}{\tau} = \frac{t}{1 - t}$ is the variable `c` on line 232.)*

### 2.3 The $\Pi$GDM Approximation for $\nabla_{x_t}\ln p(y \mid x_t)$
$\Pi$GDM (Song et al., 2023; Black et al., RTC 2025) approximates the reverse posterior $p(x_0 \mid x_t)$ by a Gaussian with mean $\hat{x}_0(x_t) = x_t - t\,v_\theta(x_t, t)$ and the isotropic variance $\sigma_{0 \mid t}^2 = \frac{t^2}{(1 - t)^2 + t^2}$ derived in §1.3:

$$p(y \mid x_t) \approx \mathcal{N}\!\bigl(y;\; \hat{x}_0(x_t),\; \sigma_{0 \mid t}^2 I\bigr) \implies \ln p(y \mid x_t) \approx -\frac{\|y - \hat{x}_0(x_t)\|^2}{2\,\sigma_{0 \mid t}^2} + \text{const}$$

Taking the gradient with respect to $x_t$ via the multivariable chain rule gives a **Vector-Jacobian Product (VJP)**:

$$\nabla_{x_t}\ln p(y \mid x_t) = \frac{1}{\sigma_{0 \mid t}^2}\!\left(\frac{\partial \hat{x}_0(x_t)}{\partial x_t}\right)^{\!\top}\!\bigl(y - \hat{x}_0(x_t)\bigr) = \underbrace{\frac{(1 - t)^2 + t^2}{t^2}}_{\texttt{inv\_r2}\text{ in modeling\_rtc.py}}\!\left(\frac{\partial \hat{x}_0(x_t)}{\partial x_t}\right)^{\!\top}\!\bigl(y - \hat{x}_0(x_t)\bigr)$$

Multiplying `c` and `inv_r2` yields the RTC paper's exact update (with soft prefix weights $w_k \in [0, 1]$):

$$\tilde{v}(x_t, t) = v(x_t, t) - \underbrace{\frac{t^2 + (1 - t)^2}{t(1 - t)}}_{g_{\mathrm{RTC}}(t)}\!\left(\frac{\partial \hat{x}_0(x_t)}{\partial x_t}\right)^{\!\top}\!\Bigl(w \odot \bigl(y - \hat{x}_0(x_t)\bigr)\Bigr)$$

### 2.4 The Exact Algebraic Cancellation—and Why Upstream `lerobot` Broke It
Check what happens on the exact isotropic Gaussian model from §1.3, where $\frac{\partial \hat{x}_0}{\partial x_t} = \frac{1 - t}{t^2 + (1 - t)^2} I$:

$$g_{\mathrm{RTC}}(t)\cdot\frac{\partial \hat{x}_0}{\partial x_t} = \frac{\cancel{t^2 + (1 - t)^2}}{t\,\cancel{(1 - t)}} \cdot \frac{\cancel{1 - t}}{\cancel{t^2 + (1 - t)^2}}\,I = \frac{1}{t}\,I$$

When $w = 1$, this produces:

$$\tilde{v}(x_t, t) = v(x_t, t) - \frac{1}{t}\bigl(y - \hat{x}_0(x_t)\bigr) = \frac{x_t - \hat{x}_0}{t} - \frac{y - \hat{x}_0}{t} = \frac{x_t - y}{t}$$

which is **the exact conditional straight-line velocity** $\mathbb{E}[\varepsilon - x_0 \mid x_t, x_0 = y] = \frac{x_t - y}{t}$, giving $\tilde{x}_0 = x_t - t\tilde{v} = y$ at **every** $t \in (0, 1]$!

**Failure #1 (Upstream `lerobot`'s swapped line):**  
Upstream `modeling_rtc.py` computed `v_t = model(x_t)` with `x_t.requires_grad == False` and called `x_t.requires_grad_(True)` *afterward*, setting $\frac{\partial v_t}{\partial x_t} = 0 \implies \frac{\partial \hat{x}_0}{\partial x_t} = I$. That left the factor $\frac{t^2 + (1 - t)^2}{1 - t}$ uncancelled:

$$t \cdot g_{\mathrm{RTC}}(t) \cdot I = \frac{t^2 + (1 - t)^2}{1 - t} = \begin{cases} > 1 & \text{for } t > 0.5 \quad (\text{e.g. } \mathbf{1.413} \text{ at } t = 0.624 \implies 41.3\% \text{ wrong-way overshoot!}) \\ = 1 & \text{only at } t = 0.5 \\ < 1 & \text{for } t < 0.5 \quad (\text{e.g. } \mathbf{0.833} \text{ at } t = 0.333 \implies 16.7\% \text{ under-pull!}) \end{cases}$$

### 2.5 Second-Order Tweedie's Identity: Why We Never Needed $x_0 \sim \mathcal{N}(0, I)$ at All!
Why did §1 and Physical Intelligence's RTC paper introduce $x_0 \sim \mathcal{N}(0, I)$? **Only** because in §2.3, the neural network outputs the posterior mean $\hat{x}_0(x_t) = \mathbb{E}[x_0 \mid x_t]$, not the posterior covariance $\Sigma_{0 \mid t} = \mathrm{Cov}(x_0 \mid x_t)$—so PI plugged in a crude surrogate $\Sigma_{0 \mid t} \approx \frac{t^2}{(1 - t)^2 + t^2}I$ by pretending $x_0 \sim \mathcal{N}(0, I)$!

In fact, **Second-Order Tweedie's Identity** gives the **exact** posterior covariance $\mathrm{Cov}(x_0 \mid x_t)$ for **any arbitrary non-Gaussian $p_0(x_0)$** directly in terms of the Jacobian $J(x_t) = \frac{\partial \hat{x}_0(x_t)}{\partial x_t}$! Differentiate $\ln p(x_0 \mid x_t) = \ln p(x_t \mid x_0) + \ln p_0(x_0) - \ln p_t(x_t)$ with respect to $x_t$:

$$\nabla_{x_t}\ln p(x_0 \mid x_t) = -\frac{x_t - (1 - t)x_0}{t^2} - \left(-\frac{x_t - (1 - t)\hat{x}_0(x_t)}{t^2}\right) = \frac{1 - t}{t^2}\bigl(x_0 - \hat{x}_0(x_t)\bigr)$$

Now differentiate $\hat{x}_0(x_t) = \int x_0\,p(x_0 \mid x_t)\,dx_0$ with respect to $x_t$:

$$J(x_t) = \frac{\partial \hat{x}_0(x_t)}{\partial x_t} = \int x_0\bigl(\nabla_{x_t} p(x_0 \mid x_t)\bigr)^{\!\top}dx_0 = \frac{1 - t}{t^2}\int x_0\bigl(x_0 - \hat{x}_0(x_t)\bigr)^{\!\top}p(x_0 \mid x_t)\,dx_0 = \frac{1 - t}{t^2}\,\mathrm{Cov}(x_0 \mid x_t)$$

Therefore, **without any Gaussian prior assumption on $x_0$**:

$$\mathrm{Cov}(x_0 \mid x_t) = \frac{t^2}{1 - t}\,J(x_t)$$

Partition the chunk into **guided prefix $A$** ($x_{0,A} = y_A$) and **unguided future $B$** ($x_{0,B}$), so $\Sigma_{AA} = \frac{t^2}{1 - t}J_{AA}$. Using the true prefix covariance $\Sigma_{AA}$ in the likelihood score $\nabla_{x_t}\ln p(y_A \mid x_t) \approx J_{\cdot A}^\top \Sigma_{AA}^{-1}(y_A - \hat{x}_{0,A})$ and multiplying by `c` $= \frac{t}{1 - t}$ gives (cf. Boys et al., TMPD, ICML 2024):

$$\tilde{v}(x_t, t) = v(x_t, t) - \frac{\cancel{t}}{\cancel{1 - t}}\begin{bmatrix} J_{AA} \\ J_{BA} \end{bmatrix}\left(\frac{\cancel{1 - t}}{t^{\cancel{2}}}\,J_{AA}^{-1}\right)\bigl(y_A - \hat{x}_{0,A}\bigr) = v(x_t, t) - \frac{1}{t}\begin{bmatrix} y_A - \hat{x}_{0,A} \\ J_{BA}\,J_{AA}^{-1}\bigl(y_A - \hat{x}_{0,A}\bigr) \end{bmatrix}$$

Look at both blocks:
1. **Prefix block $A$:** $J_{AA}J_{AA}^{-1} = I$, so the prefix correction is **always $\frac{1}{t}(y_A - \hat{x}_{0,A})$**—completely independent of $p_0(x_0)$!
2. **Future block $B$:** $J_{BA}J_{AA}^{-1} = \mathrm{Cov}(x_{0,B}, x_{0,A} \mid x_t)\,\mathrm{Cov}(x_{0,A} \mid x_t)^{-1}$ is the local linear regression of the future onto the prefix; in multi-step sampling with low action noise ($t_a \in [0.25, 0.82]$), the DiT's next forward pass resolves $x_{0,B}$ nonlinearly from the updated prefix without needing $J_{AA}^{-1}$!

---

## 3. Multivariate / Correlated Tweedie Theory: Why Real Action Chunks Have $J_{\mathrm{emp}} > 1$

### 3.1 Anisotropic Action Prior $x_0 \sim \mathcal{N}(\mu_0, \Sigma_0)$ vs. White Noise $\varepsilon \sim \mathcal{N}(0, I)$
Even if you fix `requires_grad_(True)` to run **before** the 7B DiT, PI's scalar $g_{\mathrm{RTC}}(t)$ **still overshoots** on FLUX 3 (`t * g_RTC * J_emp = 7.59` at $t=0.833$ and `2.23` at $t=0.624$!). Why?

Because a `60`-tick `30 Hz` robot trajectory (packed at `action_scale = 2.0`) is **strongly correlated across time**, NOT 60 independent $\mathcal{N}(0, 1)$ draws!

Let $x_0 \mid \text{obs} \sim \mathcal{N}(\mu_0, \Sigma_0)$ in $\mathbb{R}^{60 \times 7}$, while $\varepsilon \sim \mathcal{N}(0, I)$ is independent white noise across every tick. Let $u$ ($\|u\| = 1$) be an eigenvector of $\Sigma_0$ with eigenvalue $\lambda_0 > 0$:
- For a **high-frequency zig-zag** vector $u$, trajectory power is tiny: $\lambda_0 \ll 1$.
- For a **smooth prefix offset** across $M \approx 28$ consecutive `30 Hz` ticks, all $28$ ticks move coherently together, so $\lambda_0 \approx M\,\sigma_{\text{tick}}^2 \approx 8\text{–}15 \gg 1$, while white noise projected onto unit vector $u$ still has variance $u^\top I u = 1$!

Project $x_t = (1 - t)x_0 + t\varepsilon$ onto $u$ by setting $a_0 = u^\top(x_0 - \mu_0) \sim \mathcal{N}(0, \lambda_0)$, $e = u^\top\varepsilon \sim \mathcal{N}(0, 1)$, and $z_t = (1 - t)a_0 + t e$:
1. $\mathrm{Cov}(a_0, z_t) = (1 - t)\,\lambda_0$
2. $\mathrm{Var}(z_t) = (1 - t)^2\lambda_0 + t^2$
3. Repeat §1.3 verbatim:

$$J_u(t) = u^\top\frac{\partial \hat{x}_0}{\partial x_t}u = \frac{(1 - t)\,\lambda_0}{(1 - t)^2\lambda_0 + t^2}, \qquad \mathrm{Var}(a_0 \mid z_t) = \frac{t^2\,\lambda_0}{(1 - t)^2\lambda_0 + t^2}$$

**Why can $J_u(t)$ exceed $1.0$ (peaking around `1.78` on `000800` at $t = 0.75$)?**  
At $t = 0.75$, $z_t = 0.25\,a_0 + 0.75\,e$. Along a smooth 28-tick mode ($\lambda_0 \approx 10$), the clean signal's variance $(0.25)^2 \cdot 10 = 0.625$ already exceeds the white noise variance $(0.75)^2 \cdot 1 = 0.5625$. Because $a_0$ was attenuated by $(1 - t) = 0.25$ inside $z_t$, recovering $a_0$ from $z_t$ **amplifies** smooth perturbations by $\frac{0.25 \times 10}{0.625 + 0.5625} = \mathbf{2.11 > 1}$!

| Flow Time $t$ | Measured 7B DiT $J_{\mathrm{emp}}(t)$ (`000800`) | Isotropic Tweedie ($\lambda_0 = 1$) | Correlated Tweedie ($\lambda_0 = 8$) | Off-Diagonal Tail/Prefix VJP Ratio |
| :---: | :---: | :---: | :---: | :---: |
| `0.999` | `0.110` | `0.001` | `0.008` | `1.254` |
| `0.833` | `1.756` | `0.231` | `1.454` | `0.498` |
| `0.750` | `1.780` | `0.400` | `1.882` | `0.409` |
| `0.624` | `1.580` | `0.708` | `1.989` | `0.309` |
| `0.500` | `1.442` | `1.000` | `1.778` | `0.237` |
| `0.333` | `1.286` | `1.200` | `1.455` | `0.155` |
| `0.250` | `1.215` | `1.200` | `1.319` | `0.104` |

### 3.2 Covariance-Invariant Cancellation ($\lambda_0$ Drops Out Identically!)
Now compute the **true anisotropic $\Pi$GDM weight** along mode $u$ using the true posterior variance $\mathrm{Var}(a_0 \mid z_t) = \frac{t^2\lambda_0}{(1 - t)^2\lambda_0 + t^2}$:

$$g_{\lambda_0}(t) = \frac{t}{1 - t}\cdot\frac{1}{\mathrm{Var}(a_0 \mid z_t)} = \frac{(1 - t)^2\lambda_0 + t^2}{t(1 - t)\lambda_0}$$

Multiply $g_{\lambda_0}(t)$ by $J_u(t)$:

$$g_{\lambda_0}(t)\cdot J_u(t) = \frac{\cancel{(1 - t)^2\lambda_0 + t^2}}{t\,\cancel{(1 - t)\lambda_0}} \cdot \frac{\cancel{(1 - t)\lambda_0}}{\cancel{(1 - t)^2\lambda_0 + t^2}} = \mathbf{\frac{1}{t}} \qquad \forall\,\lambda_0 > 0$$

**Two profound consequences:**
1. **Zero-Overhead Analytic Inpainting (`g(t) = 1/t`, `correction = err`):**  
   Setting $\tilde{v}_t = v_t - \frac{1}{t}\,w\odot(y - \hat{x}_0)$ gives $\tilde{x}_0 = (1 - w)\hat{x}_0 + w\,y$ **identically for every covariance spectrum $\Sigma_0$, every `action_scale`, and every $t \in (0, 1]$**, with `0 ms` autograd cost and full `torch.compile` compatibility. On subsequent solver steps ($m = 1, 2, 3$), the Transformer's self-attention sees the clean-ish blended prefix inside $x_{t_m}$ and adapts the future tail `[d+R : H]`.
2. **Self-Normalized VJP (Gauss-Newton Projection, if single-step VJP coupling is desired):**  
   If you compute the real VJP $q = \left(\frac{\partial \hat{x}_0}{\partial x_t}\right)^{\!\top}\text{err}$, normalizing by its own directional Rayleigh quotient eliminates the unknown $\lambda_0$ automatically:
   $$\tilde{v}_t = v_t - \frac{1}{t}\cdot\frac{\|\text{err}\|^2}{\langle \text{err},\, q\rangle}\,q \quad \Longrightarrow \quad \langle \text{err},\; \tilde{x}_0 - \hat{x}_0\rangle = \|\text{err}\|^2$$

---

## 4. Multi-Modal Flow Schedules, Log-SNR Shifts, and UniPC Compatibility

### 4.1 Why `rational_time_shift(t, s)` Equals Constant Log-SNR Shift
For $x_t = (1 - t)x_0 + t\varepsilon$, define amplitude SNR $\rho(t) = \frac{1 - t}{t}$ and log-SNR $\lambda(t) = \ln\frac{1 - t}{t}$ (`sampling.py:154`):

$$\lambda(t) = \ln\frac{1 - t}{t} \quad \Longleftrightarrow \quad t(\lambda) = \frac{1}{1 + e^{\lambda}} = \sigma(-\lambda)$$

In $D$ correlated dimensions, coherent signal power scales with correlation volume while white noise does not, shifting the critical SNR transition by $s > 1$: $\tilde{\rho} = \frac{1}{s}\rho(t)$, i.e. $\tilde{\lambda} = \lambda - \ln s$. Solving $\frac{1 - \tilde{t}}{\tilde{t}} = \frac{1}{s}\frac{1 - t}{t}$ for $\tilde{t}$:

$$\frac{1}{\tilde{t}} - 1 = \frac{1 - t}{s\,t} \implies \frac{1}{\tilde{t}} = \frac{1 + (s - 1)t}{s\,t} \implies \tilde{t} = \frac{s\,t}{1 + (s - 1)t}$$

And if $t = \sigma(z)$, then $\tilde{\lambda} = -z - \ln s \implies \tilde{t} = \sigma(z + \ln s)$:
- **Video (`507 × 96 = 48,672` dims):** Training uses `z ~ N(1.08, 1.0^2)` $\implies s_{\text{vid}} = e^{1.08} = \mathbf{2.945 \approx 3.0}$.
- **Action (`60 × 7 = 420` smooth dims):** Low intrinsic dimensionality (~3–4 spline DoFs per joint); Step 0 ($t_0 = 0.999$) already predicts $\mathbb{E}[x_0 \mid \text{obs}]$, so $s_{\text{act}} \in [1.0, 2.0]$ places Steps 1–3 in $t \in [0.25, 0.85]$ where curvature, velocity, and RTC prefix conditioning are resolved.

### 4.2 Validity of Curved 2-Time Paths $\bigl(t_v(\tau), t_a(\tau)\bigr) \in [0, 1]^2$
Define the 2-parameter family of joint marginals $p_{t_v, t_a}(x_v, x_a \mid \text{obs})$ via:

$$x_v = (1 - t_v)x_{v,0} + t_v\varepsilon_v, \qquad x_a = (1 - t_a)x_{a,0} + t_a\varepsilon_a$$

Along **any** smooth monotone curve $\tau \in [0, 1] \mapsto \bigl(t_v(\tau), t_a(\tau)\bigr)$ from $(1, 1)$ to $(0, 0)$, differentiating the characteristic function $\Phi(\omega_v, \omega_a; \tau) = \mathbb{E}\bigl[e^{i(\omega_v^\top x_v + \omega_a^\top x_a)}\bigr]$ with respect to $\tau$ via the multivariable chain rule gives the exact probability-flow continuity equation with drift:

$$\frac{dx_v}{d\tau} = \dot{t}_v(\tau)\,\mathbb{E}[\varepsilon_v - x_{v,0} \mid x_v, x_a, t_v(\tau), t_a(\tau)], \qquad \frac{dx_a}{d\tau} = \dot{t}_a(\tau)\,\mathbb{E}[\varepsilon_a - x_{a,0} \mid x_v, x_a, t_v(\tau), t_a(\tau)]$$

Because `separate_timesteps: True` (`modeling_flux3.py:652`) sampled $(t_v, t_a)$ **independently** across the entire square $[0, 1]^2$ during training, the DiT directly learned both partial conditional expectations everywhere on $[0, 1]^2$—not just along the diagonal $t_v = t_a$.

### 4.3 Exact Fixed-Point Property of `g(t) = 1/t` Inside `cosmos_unipc_order2`
In `cosmos_unipc_order2` (`sampling.py:161–217`), with $h = \lambda(t_{\text{next}}) - \lambda(t_{\text{curr}})$ and $h_{\phi_1} = e^{-h} - 1 = \frac{t_{\text{next}}(1 - t_{\text{curr}})}{(1 - t_{\text{next}})t_{\text{curr}}} - 1$:

$$-(1 - t_{\text{next}})\,h_{\phi_1} = 1 - t_{\text{next}} - \frac{t_{\text{next}}(1 - t_{\text{curr}})}{t_{\text{curr}}} = 1 - \frac{t_{\text{next}}}{t_{\text{curr}}}$$

When $g(t) = \frac{1}{t}$, on any locked prefix tick ($w_k = 1$), $\tilde{x}_{0,m} = y$ is **constant** across all steps $m = 0, 1, 2, 3$. Consequently:
1. All multistep finite differences `older - prev_x0 = y - y = 0` and `x0 - prev_x0 = y - y = 0` **vanish identically**, and
2. Both UniP and UniC collapse to:
   $$x_{t_{\text{next}}} = \frac{t_{\text{next}}}{t_{\text{curr}}}x_{t_{\text{curr}}} + \left(1 - \frac{t_{\text{next}}}{t_{\text{curr}}}\right)y = t_{\text{next}}\,\varepsilon + (1 - t_{\text{next}})\,y$$
   preserving the **exact conditional noise marginal** at every step without multistep ringing! (By contrast, when $g_{\mathrm{RTC}}(t)$ varied wildly across steps under the broken formula, `x0 - prev_x0` was huge and UniPC's 2nd-order extrapolator amplified the overshoot.)

---

## 5. $C^1$ Sampled-Data Seam Kinematics (Why Half-Cosine Eliminates Velocity Shocks)

Across the blend window $u \in [0, 1]$ ($k = d - 1 \dots d + R$), write the blended trajectory in terms of old trajectory $a^{\text{old}}(u)$ and discrepancy $\delta(u) = \hat{a}^{\text{new}}(u) - a^{\text{old}}(u)$:

$$a(u) = a^{\text{old}}(u) + \bigl(1 - w(u)\bigr)\,\delta(u)$$

Differentiate with respect to time ($\dot{a} = \frac{da}{du}\frac{du}{dt}$):

$$\frac{da}{du} = \frac{da^{\text{old}}}{du} + \bigl(1 - w(u)\bigr)\frac{d\delta}{du} - w'(u)\,\delta(u)$$

Evaluate the velocity jump across the **seam entry** $u = 0$ ($w(0^-) = 1, w'(0^-) = 0$) and **blend exit** $u = 1$ ($w(1^+) = 0, w'(1^+) = 0$) when $\delta(0) \neq 0$:

$$\Delta\dot{a}\big|_{u=0} \propto -w'(0^+)\,\delta(0), \qquad \Delta\dot{a}\big|_{u=1} \propto +w'(1^-)\,\delta(1)$$

| Schedule $w(u)$ on $u \in [0, 1]$ | Entry Slope $w'(0^+)$ | Exit Slope $w'(1^-)$ | Continuity Class |
| :--- | :---: | :---: | :--- |
| **`EXP`** ($\frac{(1-u)(e^{1-u}-1)}{e-1}$) | **`−2.582`** | `−0.582` | $C^0$ only (**2.6× worse entry shock**) |
| **`LINEAR`** ($1 - u$) | **`−1.000`** | `−1.000` | $C^0$ only (instant velocity step at both ends) |
| **`COSINE`** ($\frac{1}{2}(1 + \cos(\pi u))$) | **`0.000`** | **`0.000`** | **$C^1$ (continuous position AND velocity!)** |

---

## 6. Controlled Empirical Verification on `20261202/000800`

Generated via `outputs/analysis/rtc_handoff_deep_dive_2026-12-03/run_first_principles_study.py` (raw JSON in `first_principles_study.json`), using `LeRobotDataset` timestamp-exact video decoding on `rebot_val_2026-12-03-inference-v2-annotated-v1` (40 windows across all 8 held-out episodes) and 6 hardware merge events from `10-38-00`.

### 6.1 Solver ODE Fidelity, Multimodal Seed Spread, and Held-Out Accuracy (`Part 2A & 2B`)

| Solver & 4-Step Schedule `(vid, act)` | 32-Step ODE Error (`diag32` / `sep32`) | 4-Seed Multimodal Spread (`ratio vs 16-step`) | Held-Out `L1[15:35]` (40 win) | Chunk Roughness `‖Δ²a‖` |
| :--- | :---: | :---: | :---: | :---: |
| **`UniPC-4` `vid=5.0, act=5.0` (current)** | `0.889°` / `0.926°` | `1.424°` (`0.83×`) | `2.341°` | `0.872°` |
| `Euler-4` `vid=5.0, act=5.0` | `0.933°` / `0.961°` | `1.245°` (`0.72×`) | `2.228°` | `0.841°` |
| **`UniPC-4` `vid=5.0, act=2.0` (matches train shift)** | **`0.785°` / `0.791°` (best!)** | **`1.406°` (`0.82×`)** | `2.309°` | `0.731°` (`−16%`) |
| `Euler-4` `vid=5.0, act=2.0` | `0.873°` / `0.872°` | `1.198°` (`0.70×`) | `2.198°` | `0.697°` |
| `UniPC-4` `vid=3.0, act=2.0` | `0.868°` / `0.881°` | `1.309°` (`0.76×`) | `2.254°` | `0.717°` |
| **`UniPC-4` `vid=3.0, act=1.5`** | `0.855°` / `0.861°` | `1.273°` (`0.74×`) | `2.239°` | **`0.666°` (`−24%`)** |
| `Euler-4` `vid=3.0, act=1.5` | `0.934°` / `0.936°` | `1.085°` (`0.63×` damped) | `2.144°` | `0.658°` |
| `UniPC-4` `vid=3.0, act=1.0` | `0.883°` / `0.872°` | `1.219°` (`0.71×`) | `2.235°` | `0.638°` |
| `Euler-16` `vid=3.0, act=1.5` (16-step ref) | — | `1.720°` (`1.00×` ref) | `2.625°` | `0.556°` |

**Key findings:**
1. **`UniPC-4` strictly beats `Euler-4` on true ODE fidelity and multimodality:** `Euler-4` damps 4-seed mode diversity (`0.60–0.72×` vs `UniPC-4`'s `0.74–0.83×`), which artificially lowers open-loop L1 via mode averaging (note that the sharper 16-step reference has `L1 = 2.625°`), while `UniPC-4` integrates the actual learned vector field `10%` more accurately.
2. **Matching `sampler_shift_action = 2.0` to `train_timestep_shift = 2.0` (`vid=5.0, act=2.0` or `vid=3.0, act=1.5–2.0`):** `UniPC-4 (5.0, 2.0)` achieves the lowest ODE truncation error (`0.785°`, `−15%` vs `5.0/5.0`), preserves full `0.82×` multimodal spread, and cuts chunk roughness `‖Δ²a‖` by `16%` (`24%` at `3.0/1.5`).

### 6.2 Head-to-Head RTC Guidance Across 6 Real Hardware Merges (`Part 3`)

| RTC Method (6 Merges: Screwdriver, Nut Hover ×2, Die, Plug ×2) | Mean Step Jump `‖Δa‖` (Max) | Mean Seam Kink `‖Δ²a‖` | Blend Exit Kink | Mean `α` Toward New | DiT 4-Step Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0. Current Prod (`UniPC 5/5`, Broken `I`-approx, `LINEAR`)** | `1.828°` (`4.48°`) | `2.353°` | `0.197°` | **`−0.232` (wrong way!)** | `336 ms` |
| 1. Raw PI True VJP (`UniPC 5/5`, `COSINE`) | `2.376°` (`6.24°`) | `2.430°` | `0.285°` | `+0.135` | `700 ms` (`2.1×` slower) |
| 2. Raw PI True VJP (`UniPC 3/1.5`, `COSINE`) | `0.974°` (`1.72°`) | `1.004°` | `0.161°` | `+0.086` | `699 ms` |
| 3. Self-Norm True VJP Action (`UniPC 3/1.5`, `COSINE`) | `0.643°` (`1.26°`) | `0.696°` | `0.063°` | `−0.030` | `722 ms` |
| 4. Self-Norm True VJP Act+Vid (`UniPC 3/1.5`, `COSINE`) | `0.526°` (`0.95°`) | `0.587°` | `0.058°` | `−0.032` | `747 ms` |
| **6. Analytic `1/t` Inpaint (`UniPC 3/1.5`, `COSINE`)** | **`0.170°` (`0.27°`)** | **`0.150°`** | **`0.112°`** | **`−0.001` (exact!)** | **`343 ms` (`0 ms` cost!)** |
| 8. Pi-Formula Cap `≤ 1/t` (`UniPC 3/1.5`, `COSINE`) | `0.290°` (`0.64°`) | `0.356°` | `0.099°` | `+0.042` | `356 ms` |

**Key findings:**
- **Raw PI True VJP (`#1`)** confirms §3.1: even with exact autograd through the 7B DiT, PI's $\mathcal{N}(0, I)$ scalar gain overshoots (`max 6.24°` jump) while more than doubling latency (`336 ms → 700 ms`, pushing delay `d` from `15` to `25+` ticks).
- **Zero-cost Analytic `1/t` + `COSINE` (`#6`)** wins decisively: **`10.8×` smaller mean step jump** (`0.17°` vs `1.83°`, max `0.27°` vs `4.48°` = `16.6×` lower), **`15.7×` smaller seam kink** (`0.15°` vs `2.35°`), **`2.4×` smoother than capping PI's formula** (`0.15°` vs `0.36°`), exact `α = 0.00` (no wrong-way recoil), zero latency overhead, and full `torch.compile` compatibility.
