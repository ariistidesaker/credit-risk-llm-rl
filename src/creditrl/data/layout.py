"""Disposition des fichiers Freddie Mac (Single-Family Loan-Level Dataset).

Les fichiers n'ont pas d'en-tête et utilisent le séparateur « | ». La
disposition a évolué au fil des versions par AJOUT de colonnes en fin de ligne :
on ne lit donc que les premiers champs, stables, dont les positions (indexées
à partir de 0) sont regroupées ici.

⚠️ À VÉRIFIER contre le guide utilisateur (« File Layout ») de la version
téléchargée avant la Phase 1. Seul ce fichier est à modifier en cas d'écart :
le générateur synthétique et le lecteur utilisent les mêmes dictionnaires.
"""

from __future__ import annotations

SEPARATOR = "|"

# Sous-dossier de <paths.raw> qui contient les fichiers Freddie Mac.
RAW_DIRNAME = "freddie"

# Fichier d'origination : sample_orig_<année>.txt, une ligne par prêt.
ORIGINATION_FIELDS: dict[str, int] = {
    "credit_score": 0,
    "first_payment_date": 1,
    "first_time_homebuyer": 2,
    "maturity_date": 3,
    "msa": 4,
    "mi_pct": 5,
    "num_units": 6,
    "occupancy": 7,
    "cltv": 8,
    "dti": 9,
    "orig_upb": 10,
    "ltv": 11,
    "orig_rate": 12,
    "channel": 13,
    "ppm_flag": 14,
    "amortization_type": 15,
    "property_state": 16,
    "property_type": 17,
    "postal_code": 18,
    "loan_seq_number": 19,
    "loan_purpose": 20,
    "orig_term": 21,
    "num_borrowers": 22,
    "seller_name": 23,
    "servicer_name": 24,
}

# Fichier de performance : sample_svcg_<année>.txt, une ligne par prêt et par mois.
PERFORMANCE_FIELDS: dict[str, int] = {
    "loan_seq_number": 0,
    "period": 1,
    "current_upb": 2,
    "delinquency_status": 3,
    "loan_age": 4,
    "remaining_months": 5,
    "defect_settlement_date": 6,
    "modification_flag": 7,
    "zero_balance_code": 8,
    "zero_balance_date": 9,
    "current_rate": 10,
    "current_deferred_upb": 11,
    "ddlpi": 12,
    "mi_recoveries": 13,
    "net_sales_proceeds": 14,
    "non_mi_recoveries": 15,
    "expenses": 16,
    "legal_costs": 17,
    "maintenance_costs": 18,
    "taxes_insurance": 19,
    "misc_expenses": 20,
    "actual_loss": 21,
}

# Codes conventionnels de valeur manquante -> NaN + indicateur is_missing_<var>.
MISSING_CODES: dict[str, set[str]] = {
    "credit_score": {"9999"},
    "dti": {"999"},
    "ltv": {"999"},
    "cltv": {"999"},
    "mi_pct": {"999"},
    "num_units": {"99"},
    "num_borrowers": {"99"},
    "first_time_homebuyer": {"9"},
    "occupancy": {"9"},
    "channel": {"9"},
    "property_type": {"99"},
    "loan_purpose": {"9"},
}

# Statut de retard signalant la reprise du bien (Real estate Acquisition).
DELINQUENCY_REO = "RA"

# Codes de sortie du portefeuille (zero balance code) -> catégorie d'issue.
#   prepaid      : remboursement (anticipé ou à l'échéance), sans perte
#   default_loss : sortie avec perte -> défaut
#   censored     : cession de portefeuille / rachat -> censure (issue inconnue)
ZERO_BALANCE_CODES: dict[str, tuple[str, str]] = {
    "01": ("prepaid", "Remboursement anticipé ou à l'échéance"),
    "02": ("default_loss", "Vente à un tiers"),
    "03": ("default_loss", "Vente à perte (short sale)"),
    "06": ("censored", "Rachat (repurchase)"),
    "09": ("default_loss", "Cession du bien saisi (REO disposition)"),
    "15": ("censored", "Vente de prêt (note sale)"),
    "16": ("censored", "Vente de prêt « reperforming »"),
}


def _codes(category: str) -> frozenset[str]:
    return frozenset(code for code, (cat, _) in ZERO_BALANCE_CODES.items() if cat == category)


PREPAYMENT_CODES = _codes("prepaid")
DEFAULT_LOSS_CODES = _codes("default_loss")
CENSORING_CODES = _codes("censored")


def n_fields(layout: dict[str, int]) -> int:
    """Nombre minimal de champs qu'une ligne doit contenir pour cette disposition."""
    return max(layout.values()) + 1


def origination_filename(year: int) -> str:
    return f"sample_orig_{year}.txt"


def performance_filename(year: int) -> str:
    return f"sample_svcg_{year}.txt"
