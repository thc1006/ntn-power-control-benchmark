# E2SM-NTN: an E2 Service Model for Non-Terrestrial Networks

This directory contains the E2 Service Model (E2SM) design used in the paper to
expose NTN radio state and accept transmit-power / PRB control over the O-RAN E2
interface.

Stock service models do not carry what an NTN power-control xApp needs: E2SM-KPM
reports aggregate counters, and while E2SM-RC now includes a generic uplink
transmit-power control feature, it carries none of the NTN link-budget state (per-UE
SINR / BLER, satellite geometry) that a satellite power-control policy must observe. E2SM-NTN adds
(i) an indication carrying per-UE SINR / BLER / throughput / SLA margin plus
satellite geometry (elevation, slant range, Doppler), and (ii) a control message
carrying a transmit-power and PRB decision, with a compact ASN.1 PER wire
encoding.

## Contents

| File | Purpose |
|------|---------|
| `e2sm_ntn.py` | Service-model data structures + indication / control messages |
| `asn1/E2SM-NTN-v1.asn1` | The ASN.1 module (indication + control header/message) |
| `asn1_codec.py` | ASN.1 PER (un)aligned encode / decode (requires `asn1tools`) |
| `benchmark_asn1.py` | Message-size benchmark: ASN.1 PER vs JSON |
| `test_asn1_codec.py` | Codec round-trip tests |
| `E2SM-NTN-SPECIFICATION.md` | Design specification |

## Install and run

```bash
pip install asn1tools
python -m pytest test_asn1_codec.py -q   # codec round-trip tests
python benchmark_asn1.py                 # reproduce the PER-vs-JSON size comparison
```

## Scope

This is a design plus an offline encoding benchmark of the service model, not a
live xApp-to-E2 termination. The RIC-integration bridge and the live RAN-stack
wiring are intentionally out of scope for this repository, which accompanies the
paper's systems-contribution section.
