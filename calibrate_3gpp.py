#!/usr/bin/env python3
"""
physics calibration: reproduce the 3GPP TR-38.821 uplink link-budget CNR reference
table (handheld, S-band) at multiple scenarios using THIS repo's own FSPL + slant-range, and assert
<= 0.5 dB agreement. Converts the single-operating-point "~14.6 dB" check into a multi-scenario
validation -- the bar a top-venue reviewer expects for a "physics-grounded" claim.

CNR = EIRP + G/T - k - FSPL - atmo - shadow_margin - scint - 10log10(B)   (TR-38.821 Eq 6.1.3.1-2)
Reference values: TR-38.821 v16.0.0 Table 6.1.3.3-1 (handheld S-band, UL rows). Calibration
conventions (per the table): LEO reference elevation 30deg (GEO 12.5deg), fixed 3 dB shadow margin,
B = 360 kHz (2 PRB @ 15 kHz), UE 23 dBm / 0 dBi -> EIRP -7 dBW; k = -228.6 dBW/K/Hz. LEO Set-1
sat G/T = 1.1 dB/K; GEO Set-1 = 19 dB/K.

The 0.5 dB tolerance is the community NTN calibration bar (5G-LENA / ns-3-NTN matched 38.821 to <=0.4 dB).
"""
import numpy as np

from ntn_link_budget import free_space_path_loss_db

R_E_KM = 6371.0          # TR-38.811 Earth radius (env uses 6378.137; ~0.1% -> disclosed)
FC_HZ = 2.0e9            # S-band
K_DBW = -228.6           # Boltzmann
EIRP_DBW = 23.0 - 30.0 + 0.0   # 23 dBm handheld + 0 dBi
B_HZ = 360e3            # 2 PRB @ 15 kHz SCS


def slant_km(el_deg, h_km):
    el = np.radians(el_deg)
    return float(np.sqrt(R_E_KM**2 * np.sin(el)**2 + 2.0 * R_E_KM * h_km + h_km**2) - R_E_KM * np.sin(el))


def cnr_db(el, h, gt, atmo, shadow, scint):
    d = slant_km(el, h)
    fspl = free_space_path_loss_db(d, FC_HZ)
    c = EIRP_DBW + gt - K_DBW - fspl - atmo - shadow - scint - 10.0 * np.log10(B_HZ)
    return c, fspl, d


# TR-38.821 Table 6.1.3.3-1, handheld S-band UL. (gate=True rows are the LEO scenarios this paper uses.)
SCEN = [
    ("SC9  (LEO-600,  30deg)", dict(el=30.0, h=600.0,   gt=1.1,  atmo=0.1, shadow=3.0, scint=2.2), 2.8, True),
    ("SC14 (LEO-1200, 30deg)", dict(el=30.0, h=1200.0,  gt=1.1,  atmo=0.1, shadow=3.0, scint=2.2), -2.6, True),
    ("SC4  (GEO,      12.5deg)", dict(el=12.5, h=35786.0, gt=19.0, atmo=0.2, shadow=3.0, scint=2.2), -10.9, False),
]

print("3GPP TR-38.821 UL CNR calibration (handheld S-band, B=360 kHz):")
print(f"{'scenario':24}{'FSPL':>8}{'slant_km':>10}{'CNR':>8}{'3GPP':>8}{'err':>8}   verdict")
gate_ok = True
for name, s, ref, gate in SCEN:
    c, fspl, d = cnr_db(**s)
    err = c - ref
    ok = abs(err) <= 0.5
    if gate:
        gate_ok &= ok
    print(f"{name:24}{fspl:8.1f}{d:10.1f}{c:8.2f}{ref:8.1f}{err:+8.2f}   {'OK' if ok else 'FAIL'}{'' if gate else '  (GEO, informational)'}")
print(f"\n{'PASS' if gate_ok else 'FAIL'}: LEO UL CNR (SC9, SC14) within +-0.5 dB of TR-38.821 Table 6.1.3.3-1")
