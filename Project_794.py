import numpy as np
from scipy.integrate import quad
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ─────────────────────────────────────────────────────────────────────────────
# 1. PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

# Geometry [mm]
W        = 100.0      # plate width
L        = 300.0      # plate length
b        = 10.0       # weld tension-zone half-width
x_weld   = 50.0       # weld centreline position (edge = 0, centre = 50)

# Al 7075-T6 material properties
sigma_ys = 503.0      # yield / peak residual stress [MPa]
K_Ic     = 29.0       # fracture toughness [MPa√m]
E        = 71.7e3     # Young's modulus [MPa]
nu       = 0.33       # Poisson's ratio

# Crack lengths [mm]: 1 → 60 mm in 0.5 mm steps
a_array = np.arange(1.0, 60.5, 0.5)

# Single remote (mechanical) stress level [MPa]
sigma_remote = 100.0

# ─────────────────────────────────────────────────────────────────────────────
# 2. RESIDUAL STRESS PROFILE
# ─────────────────────────────────────────────────────────────────────────────

def sigma_residual(x):
    """
    Weld-induced residual stress at position x [mm] along plate width.
    Returns stress in MPa.
    Peak tensile stress at weld centre; compressive lobes either side.
    """
    xi = (x - x_weld) / b
    return sigma_ys * (1.0 - xi**2) * np.exp(-0.5 * xi**2)


# ─────────────────────────────────────────────────────────────────────────────
# 3. WEIGHT FUNCTION PARAMETERS  M1, M2, M3
# ─────────────────────────────────────────────────────────────────────────────

def compute_M_params(a):
    """
    Polynomial expressions for M1, M2, M3 as functions of a/W.
    Valid for edge crack in a finite-width plate.
    """
    r = a / W   # dimensionless ratio a/w

    M1 = (  0.0719768
          - 1.51346  * r
          - 61.1001  * r**2
          + 1554.95  * r**3
          - 14583.8  * r**4
          + 71590.7  * r**5
          - 205384.0 * r**6
          + 356469.0 * r**7
          - 368270.0 * r**8
          + 208233.0 * r**9
          -  49544.0 * r**10)

    M2 = (  0.246984
          + 6.47583  * r
          + 176.456  * r**2
          - 4058.76  * r**3
          + 37303.8  * r**4
          - 181755.0 * r**5
          + 520551.0 * r**6
          - 904370.0 * r**7
          + 936863.0 * r**8
          - 531940.0 * r**9
          + 127291.0 * r**10)

    M3 = (  0.529659
          - 22.3235  * r
          + 532.074  * r**2
          - 5479.53  * r**3
          + 28592.2  * r**4
          - 81388.6  * r**5
          + 128746.0 * r**6
          - 106246.0 * r**7
          +  35780.7 * r**8)

    return M1, M2, M3


# ─────────────────────────────────────────────────────────────────────────────
# 4. WEIGHT FUNCTION  m(x, a)
# ─────────────────────────────────────────────────────────────────────────────

def weight_function(x, a):
    """
    Weight function m(x, a) [mm^-0.5] for edge crack in finite-width plate.
    x : position along crack [mm]
    a : current crack length [mm]
    """
    if x >= a:
        return 0.0
    M1, M2, M3 = compute_M_params(a)
    u = 1.0 - x / a
    m = (2.0 / np.sqrt(2.0 * np.pi * (a - x))) * (
          1.0
        + M1 * u**0.5
        + M2 * u**1.0
        + M3 * u**1.5
    )
    return m


# ─────────────────────────────────────────────────────────────────────────────
# 5. K_MECHANICAL
# ─────────────────────────────────────────────────────────────────────────────

def compute_K_mechanical(a, sigma_remote):
    """
    K_mechanical = α · σ_remote · √(π·a)
    α from Broek Table 3.1 polynomial for an edge crack.
    a [mm], sigma_remote [MPa] → K [MPa√m]
    """
    r     = a / W
    alpha = (1.12
             - 0.231 * r
             + 10.55 * r**2
             - 21.71 * r**3
             + 30.38 * r**4)

    K_mm = alpha * sigma_remote * np.sqrt(np.pi * a)   # MPa√mm
    return K_mm / np.sqrt(1000.0)                      # MPa√m


# ─────────────────────────────────────────────────────────────────────────────
# 6. K_RESIDUAL
# ─────────────────────────────────────────────────────────────────────────────

def compute_K_residual(a):
    """
    K_residual = ∫₀ᵃ σ_residual(x) · m(x,a) dx
    Numerically integrated; result converted from MPa√mm → MPa√m.
    """
    def integrand(x):
        return sigma_residual(x) * weight_function(x, a)

    K_mm, _ = quad(integrand, 0.0, a * 0.9999, limit=300, epsabs=1e-6, epsrel=1e-6)
    return K_mm / np.sqrt(1000.0)


# ─────────────────────────────────────────────────────────────────────────────
# 7. RUN CALCULATIONS
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("  Computing K_residual for all crack lengths ...")
print("=" * 60)
K_res_array = np.array([compute_K_residual(a) for a in a_array])

K_mech_array = np.array([compute_K_mechanical(a, sigma_remote) for a in a_array])
K_total_array = K_mech_array + K_res_array

print(f"  σ_remote = {sigma_remote:5.0f} MPa  →  "
      f"K_total max = {K_total_array.max():.2f} MPa√m")
print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# 8. FIGURE 1 — Residual Stress Distribution
# ─────────────────────────────────────────────────────────────────────────────

x_plot       = np.linspace(0, W, 1000)
sig_res_plot = sigma_residual(x_plot)

fig1, ax1 = plt.subplots(figsize=(9, 5))

ax1.plot(x_plot, sig_res_plot, color='steelblue', linewidth=2.5, label='$σ_{residual}(x)$')
ax1.axhline(0, color='black', linewidth=0.8, linestyle='-')
ax1.axvline(x_weld, color='crimson', linewidth=1.4, linestyle='--',
            label='$x = 50$ mm')

ax1.fill_between(x_plot, sig_res_plot, 0,
                 where=(sig_res_plot >= 0),
                 alpha=0.20, color='red', label='Tension zone')
ax1.fill_between(x_plot, sig_res_plot, 0,
                 where=(sig_res_plot <= 0),
                 alpha=0.20, color='blue', label='Compression zone')

ax1.annotate(f'Peak = {sigma_ys:.0f} MPa',
             xy=(x_weld, sigma_ys), xytext=(x_weld + 8, sigma_ys * 0.88),
             arrowprops=dict(arrowstyle='->', color='black'),
             fontsize=10, color='black')

ax1.set_xlabel('Position $x$ across the plate [mm]', fontsize=12)
ax1.set_ylabel('$\sigma_{residual}$ [MPa]', fontsize=12)
#ax1.set_title('Weld-Induced Residual Stress Distribution\n'
              #'Al 7075-T6  |  b = 10 mm  |  W = 100 mm', fontsize=13)
ax1.legend(fontsize=10, loc='upper left')
ax1.grid(True, alpha=0.25)
ax1.set_xlim(0, W)
fig1.tight_layout()


# ─────────────────────────────────────────────────────────────────────────────
# 9. FIGURE 2 — K vs Crack Length
# ─────────────────────────────────────────────────────────────────────────────

fig2, ax2 = plt.subplots(figsize=(9, 6))

ax2.plot(a_array, K_total_array, color='crimson', linewidth=2.5,
         linestyle='-', label='$K_{total}$')
ax2.plot(a_array, K_mech_array, color='steelblue', linewidth=2.0,
         linestyle='--', label='$K_{mechanical}$')
ax2.plot(a_array, K_res_array, color='seagreen', linewidth=2.0,
         linestyle='--', label='$K_{residual}$')
ax2.axhline(K_Ic, color='black', linewidth=1.8,
            linestyle='dotted', label='$K_{{{Ic}}}$ = 29 MPa√m')

ax2.fill_between(a_array, 0, K_Ic, alpha=0.07, color='green', label='Stable Zone ($K_{total} < K_{Ic}$)')
ax2.fill_between(a_array, K_Ic, np.maximum(K_total_array.max(), K_Ic) * 1.05,
                 alpha=0.07, color='red', label='Unstable Fracture Zone ($K_{total} ≥ K_{Ic}$)')

#cross_up = np.where(np.diff(np.sign(K_total_array - K_Ic)) > 0)[0]
#cross_down = np.where(np.diff(np.sign(K_total_array - K_Ic)) < 0)[0]

# #for ci in cross_up:
#     ax2.axvline(a_array[ci], color='crimson', linewidth=1.0,
#                 linestyle=':', alpha=0.7)
# for ci in cross_down:
#     ax2.axvline(a_array[ci], color='seagreen', linewidth=1.0,
#                 linestyle=':', alpha=0.7)

ax2.set_xlabel('Crack Length a [mm]', fontsize=12)
ax2.set_ylabel('K (Stress Intensity Factor) [$\mathrm{MPa}\sqrt{\mathrm{m}}$]', fontsize=12)
#ax2.set_title(f'Mode I Stress Intensity Factor vs Crack Length\n'
#              f'Al 7075-T6 Welded Plate  |  σ_remote = {sigma_remote:.0f} MPa',
#             fontsize=12, fontweight='bold')
ax2.legend(fontsize=9, loc='upper left')
ax2.grid(True, alpha=0.25)
ax2.set_xlim(0, 62)
ax2.set_ylim(bottom=min(K_res_array.min() * 1.1, -5))

fig2.tight_layout()


# ─────────────────────────────────────────────────────────────────────────────
# 10. FIGURE 3 — Crack Behaviour Diagram
# ─────────────────────────────────────────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(11, 7))
ax3.plot(a_array, K_total_array, linewidth=2.5,
         color='darkorange', linestyle='-',
         label=r'$K_{\mathrm{total}}$')

ax3.axhline(K_Ic, color='black', linewidth=2.2, linestyle='dotted',
            label=r'$K_{\mathrm{Ic}}$ = ' + f'{K_Ic} ' + r'$\mathrm{MPa}\sqrt{\mathrm{m}}$ (Fracture Limit)')

y_max = max(K_total_array.max(), K_Ic) * 1.15
y_min = min(K_total_array.min(), 0) * 1.05

ax3.fill_between(a_array, y_min, K_Ic, alpha=0.08, color='green', label='Safe Growth Zone ($K_{total} < K_{Ic}$)')
ax3.fill_between(a_array, K_Ic, y_max, alpha=0.08, color='red', label='Unstable Fracture Zone ($K_{total} ≥ K_{Ic}$)')

ax3.text(55, K_Ic * 0.45, r'$\mathbf{SAFE\ GROWTH}$' + '\n' + r'($K_{\mathrm{total}} < K_{\mathrm{Ic}}$)',
         fontsize=11, color='darkgreen', ha='center', va='center', alpha=0.85)
ax3.text(55, K_Ic * 1.35, r'$\mathbf{UNSTABLE\ FRACTURE}$' + '\n' + r'($K_{\mathrm{total}} \geq K_{\mathrm{Ic}}$)',
         fontsize=11, color='darkred', ha='center', va='center', alpha=0.85)

cross_up = np.where(np.diff(np.sign(K_total_array - K_Ic)) > 0)[0]
cross_down = np.where(np.diff(np.sign(K_total_array - K_Ic)) < 0)[0]

if len(cross_up) > 0:
    first_up = cross_up[0]
    ax3.annotate('Pop-in\nInitiation',
                 xy=(a_array[first_up], K_Ic),
                 xytext=(a_array[first_up] - 8, K_Ic + 10),
                 arrowprops=dict(arrowstyle='->', color='crimson', lw=1.5),
                 fontsize=10, color='crimson', fontweight='bold')

if len(cross_up) > 1:
    last_up = cross_up[-1]
    ax3.annotate('Critical\nInstability',
                 xy=(a_array[last_up], K_Ic),
                 xytext=(a_array[last_up] + 2, K_Ic + 15),
                 arrowprops=dict(arrowstyle='->', color='darkred', lw=1.5),
                 fontsize=10, color='darkred', fontweight='bold')

for ci in cross_down:
    # Add vertical line to show arrested crack length precisely
    #ax3.axvline(a_array[ci], color='seagreen', linestyle=':', alpha=0.5)
    
    ax3.annotate('Crack Arrest',
                 xy=(a_array[ci], K_Ic),
                 xytext=(a_array[ci] + 2, K_Ic + 8),
                 arrowprops=dict(arrowstyle='->', color='seagreen', lw=1.5),
                 fontsize=10, color='seagreen', fontweight='bold')

ax3.set_xlabel(r'Crack Length a [mm]', fontsize=12)
ax3.set_ylabel(r'$K_{\mathrm{total}}$ [$\mathrm{MPa}\sqrt{\mathrm{m}}$]', fontsize=12)
ax3.legend(fontsize=10, loc='best', frameon=True, shadow=True)
ax3.grid(True, which='both', linestyle='dotted', alpha=0.3)
ax3.set_xlim(5, 28)
ax3.set_ylim(10, 45)

fig3.tight_layout()
plt.show()

plt.show()