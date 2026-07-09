"""E2SM-NTN: an E2 Service Model for Non-Terrestrial Networks.

Exposes NTN link-budget state (per-UE SINR / BLER / throughput / SLA and
satellite geometry) and a transmit-power / PRB control action over the O-RAN
E2 interface, with a compact ASN.1 PER wire encoding.

Import the modules directly (this directory is used flat, not as a package):

    from e2sm_ntn import E2SM_NTN, NTNIndicationMessage, NTNControlMessage
    from asn1_codec import E2SM_NTN_ASN1_Codec

Files:
    e2sm_ntn.py             service-model structures + indication/control messages
    asn1_codec.py           ASN.1 PER (un)aligned encode/decode (requires asn1tools)
    benchmark_asn1.py       message-size benchmark (ASN.1 PER vs JSON)
    asn1/E2SM-NTN-v1.asn1   the ASN.1 module

See E2SM-NTN-SPECIFICATION.md for the design rationale.
"""

__version__ = "1.0.0"
