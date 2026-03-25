import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Parametri
# ============================================================
r = 1
R = 8
m = 1
g = 1

d_list = [0, 0.2, 0.5, 0.9]
theta = np.linspace(-np.pi / 2, np.pi / 2, 2000)

# ============================================================
# Pomožne funkcije
# ============================================================


def IT(d):
    """Vztrajnostni moment okoli težišča (enačba 1, izražen z d, m, r)."""
    return m * (r**2 / 2 + d * r / 2 - d**2)


def phi(theta_val):
    """Kot zasuka diska (enačba 3, phi0 = 0)."""
    return (R / r - 1) * theta_val


def xT(theta_val, d):
    """x-koordinata težišča."""
    return (R - r) * np.sin(theta_val) - d * np.sin(phi(theta_val))


def yT(theta_val, d):
    """y-koordinata težišča."""
    return -(R - r) * np.cos(theta_val) - d * np.cos(phi(theta_val))


def Wp(theta_val, d):
    """Potencialna energija (enačba 4)."""
    return m * g * yT(theta_val, d)


def f_func(theta_val, d):
    """Funkcija f(theta) iz enačbe (5) in (6)."""
    return (
        0.5
        * m
        * r**2
        * (R / r - 1) ** 2
        * (3 + (d / r) * (1 - 4 * np.cos(R * theta_val / r)))
    )


def theta_dot(theta_val, E, d):
    """Kotna hitrost iz ohranitve energije (enačba 7). Vrne NaN kjer E < Wp."""
    numerator = 2 * (E - Wp(theta_val, d))
    with np.errstate(invalid="ignore", divide="ignore"):
        val = np.where(numerator >= 0, numerator / f_func(theta_val, d), np.nan)
    return np.sqrt(val)


# ============================================================
# Slika 1 — IT(d)
# ============================================================
d_plot = np.linspace(0, r, 500, endpoint=False)

fig1, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(d_plot, IT(d_plot), color="steelblue", linewidth=2)
ax1.set_xlabel(r"$d$", fontsize=13)
ax1.set_ylabel(r"$I_T$", fontsize=13)
ax1.set_title(r"Vztrajnostni moment $I_T$ v odvisnosti od odmika $d$", fontsize=13)
ax1.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("slika1.pdf")
plt.savefig("slika1.png", dpi=150)
plt.show()
print("Slika 1 shranjena.")

# ============================================================
# Slika 2 — Tir težišča r_T(theta)
# ============================================================
fig2, ax2 = plt.subplots(figsize=(7, 7))

# Valjasta posoda (polkrog, notranja stena)
theta_bowl = np.linspace(np.pi, 2 * np.pi, 600)
ax2.plot(
    R * np.cos(theta_bowl),
    R * np.sin(theta_bowl),
    "k-",
    linewidth=2.5,
    label="Valjasta posoda",
)

colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
for d, col in zip(d_list, colors):
    ax2.plot(xT(theta, d), yT(theta, d), color=col, linewidth=1.8, label=rf"$d = {d}$")

ax2.set_xlabel(r"$x$", fontsize=13)
ax2.set_ylabel(r"$y$", fontsize=13)
ax2.set_title(
    r"Tir težišča $r_T(\theta)$ za $\theta \in [-\pi/2,\, \pi/2]$", fontsize=13
)
ax2.legend(fontsize=11)
ax2.set_aspect("equal")
ax2.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("slika2.pdf")
plt.savefig("slika2.png", dpi=150)
plt.show()
print("Slika 2 shranjena.")

# ============================================================
# Slika 3 — Potencialna energija
# ============================================================
fig3, ax3 = plt.subplots(figsize=(8, 4.5))

for d, col in zip(d_list, colors):
    ax3.plot(theta, Wp(theta, d), color=col, linewidth=1.8, label=rf"$d = {d}$")

# Lokalni ekstremi za d = 0.9 (znak odvoda se zamenja)
d_ext = 0.9
dWp_dtheta = np.gradient(Wp(theta, d_ext), theta)
sign_changes = np.where(np.diff(np.sign(dWp_dtheta)))[0]
for idx in sign_changes:
    ax3.axvline(theta[idx], linestyle="--", color="gray", alpha=0.8, linewidth=1.2)

ax3.set_xlabel(r"$\theta$ [rad]", fontsize=13)
ax3.set_ylabel(r"$W_p$", fontsize=13)
ax3.set_title(r"Potencialna energija $W_p(\theta)$", fontsize=13)
ax3.legend(fontsize=11)
ax3.set_xticks([-np.pi / 2, -np.pi / 4, 0, np.pi / 4, np.pi / 2])
ax3.set_xticklabels([r"$-\pi/2$", r"$-\pi/4$", r"$0$", r"$\pi/4$", r"$\pi/2$"])
ax3.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("slika3.pdf")
plt.savefig("slika3.png", dpi=150)
plt.show()
print("Slika 3 shranjena.")

# ============================================================
# Slika 4 — Fazni portret za ΔE = 2.5
# ============================================================
delta_E = 2.5

fig4, ax4 = plt.subplots(figsize=(8, 5))

for d, col in zip(d_list, colors):
    E = Wp(0, d) + delta_E
    td = theta_dot(theta, E, d)
    # Združimo obe veji (+/-) v enotno krivuljo prek np.concatenate
    theta_full = np.concatenate([theta, theta[::-1]])
    td_full = np.concatenate([td, -td[::-1]])
    ax4.plot(theta_full, td_full, color=col, linewidth=1.8, label=rf"$d = {d}$")

ax4.axhline(0, color="k", linewidth=0.7, linestyle="-")
ax4.set_xlabel(r"$\theta$ [rad]", fontsize=13)
ax4.set_ylabel(r"$\dot{\theta}$ [rad/s]", fontsize=13)
ax4.set_title(rf"Fazni portret za $\Delta E = {delta_E}$", fontsize=13)
ax4.legend(fontsize=11)
ax4.set_xticks([-np.pi / 2, -np.pi / 4, 0, np.pi / 4, np.pi / 2])
ax4.set_xticklabels([r"$-\pi/2$", r"$-\pi/4$", r"$0$", r"$\pi/4$", r"$\pi/2$"])
ax4.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("slika4.pdf")
plt.savefig("slika4.png", dpi=150)
plt.show()
print("Slika 4 shranjena.")

# ============================================================
# Slika 5 — Fazni portreti za 16 vrednosti ΔE, 4 subploti (en na d)
# ============================================================
delta_E_vals = np.linspace(0.1, 6, 16)
cmap = plt.cm.plasma

fig5, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.flatten()

for i, d in enumerate(d_list):
    ax = axes[i]
    for j, dE in enumerate(delta_E_vals):
        E = Wp(0, d) + dE
        td = theta_dot(theta, E, d)
        col = cmap(j / (len(delta_E_vals) - 1))
        theta_full = np.concatenate([theta, theta[::-1]])
        td_full = np.concatenate([td, -td[::-1]])
        ax.plot(theta_full, td_full, color=col, linewidth=0.9)

    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_title(rf"$d = {d}$", fontsize=12)
    ax.set_xlabel(r"$\theta$ [rad]", fontsize=11)
    ax.set_ylabel(r"$\dot{\theta}$", fontsize=11)
    ax.set_xticks([-np.pi / 2, -np.pi / 4, 0, np.pi / 4, np.pi / 2])
    ax.set_xticklabels([r"$-\pi/2$", r"$-\pi/4$", r"$0$", r"$\pi/4$", r"$\pi/2$"])
    ax.grid(True, alpha=0.3)

# Barvna legenda za ΔE
sm = plt.cm.ScalarMappable(
    cmap=cmap, norm=plt.Normalize(vmin=delta_E_vals[0], vmax=delta_E_vals[-1])
)
sm.set_array([])
fig5.colorbar(sm, ax=axes, label=r"$\Delta E$", shrink=0.8, aspect=30, pad=0.04)

fig5.suptitle(
    r"Fazni portreti za $\Delta E \in [0.1,\, 6]$ (16 vrednosti)", fontsize=14
)
plt.savefig("slika5.pdf")
plt.savefig("slika5.png", dpi=150)
plt.show()
print("Slika 5 shranjena.")
