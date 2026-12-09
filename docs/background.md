# Physics Background, Equations, and Data Sources

This document records the governing equations, explicit modelling assumptions, launch-vehicle payload figures, and primary literature referenced across `src/`.

---

## 1. Orbital Dynamics (`src/dynamics/`)

### Circular Restricted Three-Body Problem with Solar Radiation Pressure
In the synodic rotating frame centred at the Sun–secondary barycentre (length unit $1\;\text{AU}$, time unit $1/n$ so one sidereal year is $2\pi$, mass parameter $\mu = GM_2/(GM_\odot + GM_2)$), a flat Sun-facing shade experiences radial solar radiation pressure opposing solar gravity by a constant factor $(1-\beta)$:

$$
\beta = \frac{F_{\mathrm{rad}}}{F_{\mathrm{grav}}} = Q\,\frac{\sigma^*}{\sigma}, \qquad \sigma^* = \frac{L_\odot}{2\pi GM_\odot c} \approx 1.53\;\text{g/m}^2.
$$

The effective potential and equations of motion are:

$$
U(x,y,z) = \frac{x^2 + y^2}{2} + \frac{(1-\beta)(1-\mu)}{r_1} + \frac{\mu}{r_2},
$$

$$
\ddot{x} - 2\dot{y} = \frac{\partial U}{\partial x}, \qquad \ddot{y} + 2\dot{x} = \frac{\partial U}{\partial y}, \qquad \ddot{z} = \frac{\partial U}{\partial z},
$$

with conserved Jacobi integral $C = 2U - v^2$ for constant $\beta$. All trajectories are integrated using SciPy's 8th-order Dormand–Prince method (`DOP853`, `rtol <= 1e-10`).

### Station Keeping
Linearising about the collinear equilibrium reveals one unstable mode ($+\lambda$), one stable mode ($-\lambda$), and in-plane/out-of-plane oscillatory centre modes. Using the normalised unstable left eigenvector $\mathbf{w}$ ($\mathbf{w}\cdot\mathbf{u}=1$), the unstable amplitude $\alpha = \mathbf{w}\cdot\boldsymbol{\delta}$ is zeroed periodically via minimum-norm impulse:

$$
\Delta\mathbf{v} = -\alpha_{\mathrm{est}}\,\frac{\mathbf{w}_v}{\|\mathbf{w}_v\|^2}.
$$

Alternatively, propellantless radial control is achieved by modulating $\beta$ (e.g., via tilting or variable-reflectivity trim tabs), where $\Delta\beta = U_{xx}\,\Delta x / g_\odot$ statically balances an along-axis offset $\Delta x$.

---

## 2. Shadow Optics (`src/optics/shadow.py`)

In the small-angle regime ($\theta_s = R_\odot / D \approx 0.266^\circ$), an observer at transverse position $\mathbf{p}$ on Earth sees a shade element at transverse position $\mathbf{q}$ in a plane at distance $d$ from Earth at off-solar-centre angle:

$$
\psi = \left|\frac{\mathbf{q}}{d} - \mathbf{p}\left(\frac{1}{d} - \frac{1}{D}\right)\right|.
$$

Using linear solar limb darkening $I(\psi) = I_0[1 - u(1 - \sqrt{1 - (\psi/\theta_s)^2})]$ with $u = 0.6$, each opaque non-overlapping element of area $dA$ removes a fraction $I(\psi)\,dA / (d^2 F)$ of the observer's sunlight. Integrating over Earth's disk via Gauss–Legendre polar quadrature yields the blocking efficiency:

$$
\varepsilon = \frac{f\,\pi R_E^2}{A}.
$$

Because the shade orbits the Sun–(Earth+Moon) barycentre while Earth orbits that barycentre at radius $\approx 4{,}671\;\text{km}$, `monthly_mean_efficiency` averages $\varepsilon$ over one synodic lunar phase cycle.

---

## 3. Climate Models (`src/climate/`)

### Zero-Dimensional Global Energy Balance Model (`ebm.py`)
$$
C\frac{dT}{dt} = \frac{S(1-f)(1-\alpha)}{4} - \epsilon\sigma_{\mathrm{SB}}T^4 + 5.35\ln\!\left(\frac{\mathrm{CO}_2}{\mathrm{CO}_{2,\mathrm{ref}}}\right) + \lambda_{\mathrm{fb}}(T - T_{\mathrm{ref}})
$$

- Calibrated to present-day equilibrium ($T_{\mathrm{ref}} = 288\;\text{K}$ at $\mathrm{CO}_{2,\mathrm{ref}} = 420\;\text{ppm}$, $\alpha = 0.30$), fixing effective emissivity $\epsilon \approx 0.6105$.
- Default $\lambda_{\mathrm{fb}} = 0$ isolates pure Planck response ($\sim 1.1\;\text{K}$ per $\mathrm{CO}_2$ doubling); passing `sensitivity=3.0` enables linearised net feedback calibration.
- The shade fraction cancelling a $\mathrm{CO}_2$ doubling depends only on solar constant and Bond albedo ($f \approx 1.56\%$), independent of $\epsilon$, $C$, or $\lambda_{\mathrm{fb}}$.

### One-Dimensional Diffusive Budyko–Sellers Model (`latitude.py`)
Solves steady-state zonal temperature $T(x)$ ($x = \sin\phi$, 90 equal-area bands) with exact orbitally integrated annual-mean insolation $s(x)$ (obliquity $23.44^\circ$), fixed meridional albedo profile $\alpha(x) = \alpha_0 + \alpha_2 P_2(x)$, and diffusive meridional heat transport $\frac{d}{dx}[D(1-x^2)\frac{dT}{dx}]$.
- **Caveat:** Fixed albedo excludes ice–albedo feedback, cloud/circulation shifts, seasonality, and hydrological responses; the model intentionally isolates the geometric mismatch between uniform $\mathrm{CO}_2$ forcing and insolation-weighted shading.

---

## 4. Launch Vehicle Operator Payload Figures (`src/engineering/budget.py`)

Payload-to-LEO figures used in `LAUNCH_VEHICLES` reflect published operator specifications:

| Vehicle | Payload to LEO | Transfer Note | Source Basis |
| :--- | :---: | :--- | :--- |
| **Falcon Heavy (expendable)** | 63,800 kg | Demonstrated heavy-lift baseline | SpaceX published capabilities page |
| **SLS Block 1** | 95,000 kg | Demonstrated Artemis I configuration | NASA SLS Block 1 reference fact sheet |
| **Starship (reusable)** | 100,000 kg | Design target ("100+ t"), not yet demonstrated | SpaceX Starship capability target |

Transfer delivery fractions compare two bounding cases:
- `"self"`: Shade flyers sail or ion-propel from LEO to $L_1$ (delivery fraction $1.0$, optimistic upper bound following Angel 2006 and Fuglesang & García de Herreros 2021).
- `"chemical"`: Ideal Tsiolkovsky rocket equation with $I_{\mathrm{sp}} = 450\;\text{s}$ providing $C_3 = 0$ escape $\Delta v = (\sqrt{2}-1)v_{\mathrm{circ}}$ from 200 km LEO ($\approx 3.22\;\text{km/s}$, delivering $\approx 48.1\%$ of LEO mass).

---

## 5. Primary References

1. **Angel, R. (2006).** *Feasibility of cooling the Earth with a cloud of small spacecraft near the inner Lagrange point (L1).* PNAS, 103(46), 17184–17189.
2. **Early, J. T. (1989).** *Space-based solar shield to offset greenhouse effect.* Journal of the British Interplanetary Society, 42, 567–569.
3. **Sanchez, J.-P., & McInnes, C. R. (2015).** *Optimal sunshade configurations for space-based geoengineering near the Sun-Earth L1 point.* PLOS ONE / Acta Astronautica.
4. **Fuglesang, C., & García de Herreros, M. (2021).** *Realistic sunshade system at L1 for global temperature control.* Acta Astronautica, 186, 269–279.
5. **Myhre, G., Highwood, E. J., Shine, K. P., & Stordal, F. (1998).** *New estimates of radiative forcing due to well mixed greenhouse gases.* Geophysical Research Letters, 25(14), 2715–2718.
6. **Kopp, G., & Lean, J. L. (2011).** *A new, lower value of total solar irradiance: Evidence and climate significance.* Geophysical Research Letters, 38(1).
