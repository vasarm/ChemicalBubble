from dataclasses import dataclass, fields

# Attribute name -> column name in a table of solutions (one row per solution, e.g. a v_w scan)
_COLUMNS = {
    "kind": "type",
    "conservation": "conservation",
    "v_w": "v_w", "T_n": "T_n", "mu_n": "mu_n", "dV": "dV", "alpha": "alpha",
    "v_m": "v_m", "T_m": "T_m", "mu_m": "mu_m",
    "v_p": "v_p", "T_p": "T_p", "mu_p": "mu_p",
    "xi_sh": "xi_s", "v_sh": "v_s", "T_sh": "T_s", "mu_sh": "mu_s",
    "error": "Error (total)",
    "method": "method", "winding_status": "winding_status", "refine_status": "refine_status", "physical_validity": "physical_validity",
    "error_me1": "Error (ME1)", "error_me2": "Error (ME2)", "error_me3": "Error (ME3)",
}


@dataclass(frozen=True)
class Solution:
    """One solved bubble wall.

    Subscripts: `m` broken vacuum (behind the wall), `p` symmetric vacuum (ahead of the wall),
    `s` shock front, `n` nucleation (far ahead). Velocities `v_m`, `v_p` are in the wall frame.
    `kind` is "detonation", "deflagration" or "hybrid"; `conservation` is "yes" or "no"
    (number conservation). Fields that do not apply to a solution are None.
    """
    kind: str
    conservation: str
    v_w: float
    T_n: float
    dV: float
    alpha: float
    v_m: float
    T_m: float
    v_p: float
    T_p: float
    mu_n: float = None
    mu_m: float = None
    mu_p: float = None
    xi_sh: float = None
    v_sh: float = None
    T_sh: float = None
    mu_sh: float = None
    error: float = None
    error_me1: float = None
    error_me2: float = None
    error_me3: float = None
    method: str = None          # the stage that produced the numbers: "minimiser", "refine" or "root search"
    refine_status: str = None   # outcome of `refine`: "refined" or why not (see there); None if it did not run
    winding_status: str = None  # outcome of the root search (see `root_search.search_root`); None if it did not run
    physical_validity: str = None   # "physical" or why v_w is outside the range of its kind (see `physical_validity`)

    @property
    def number_conservation(self) -> bool:
        return self.conservation == "yes"

    def to_dict(self) -> dict:
        """Dictionary keyed by table column names (see `_COLUMNS`), e.g. one row of a pandas DataFrame of solutions."""
        return {column: getattr(self, name) for name, column in _COLUMNS.items()}

    @classmethod
    def from_dict(cls, row) -> "Solution":
        """Inverse of `to_dict`; extra keys (e.g. table columns like "S_prod") are ignored."""
        known = {f.name for f in fields(cls)}
        return cls(**{name: row.get(column) for name, column in _COLUMNS.items() if name in known})
