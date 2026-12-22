"""Population-register scoring from trio records and empirical CIPs.

For each proband the driver extracts relatives plus ancestral closure, forms
the GWAS or calendar-censored prediction observation set, converts records to
pinned-onset CIP bounds and scores with deterministic PA. Closure-only rows
are structural and uninformative unless explicitly requested.

When a conservative eigenvalue bound proves that no PD repair is needed,
unbounded rows are marginalised and the repair check is skipped. Required
relationships come from a dense tabular fill or bounded selected-pair
recursion; both are exact. Boundary cases retain the full pedigree and legacy
repair. Outputs include observation counts and unresolved-parent diagnostics.
See Algorithm R in ``docs/algorithm.md``.
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._validation import reject_masked, validate_binary
from ._numba import HAVE_NUMBA, _jit
from ._selected_kinship import _SelectedKinship, _covariance_reduction_is_safe
from .covariance import _id_column, _kinship_A, _PSD_CERTIFIED, _PD_CERTIFIED
from .estimate import estimate_liability_from_kinship
from .pedigree import build_parent_graph, _extract_pedigree
from .thresholds import _cip_bounds, _validate_cip_curve
from .family import _is_missing_id
from ._results import _TableExport

__all__ = ["PopulationScores", "estimate_liabilities"]

# Share of records carrying an unresolved non-null parent above which a
# register boundary stops being a plausible explanation on its own.
_UNRESOLVED_PARENT_WARN_FRACTION = 0.5
# Bound the dense fill to 18 MB when we can marginalise unobserved members.
# Compare the cost of ordering and filling m rows to *cold* requested pairs:
# on deep pedigrees a pair usually needs several uncached ancestor entries.
_DENSE_KINSHIP_MAX_MEMBERS = 1500
_DENSE_KINSHIP_LINEAR = 0.005 if HAVE_NUMBA else 0.16
_DENSE_KINSHIP_MIN_PAIR_FRACTION = 0.0002 if HAVE_NUMBA else 0.0008


@dataclass
class PopulationScores(_TableExport):
    """Aligned register scores, posterior variances and cohort diagnostics.

    Counts distinguish structural relatives, conditioned observations and
    closure-only ancestors. ``proband_state`` is prediction-only and identifies
    prevalent cases, exits and people who have yet to enter follow-up.
    ``frac_records_with_unresolved_parents`` helps distinguish a register
    boundary from a broken parent-id join.
    """

    probands: list
    est: np.ndarray
    var: np.ndarray
    n_relatives: np.ndarray
    n_conditioned: np.ndarray
    n_closure_only: np.ndarray
    degree_max: np.ndarray
    frac_records_with_unresolved_parents: float = 0.0
    proband_state: np.ndarray | None = None

    @property
    def se(self):
        """Zero Monte-Carlo error for deterministic PA, not approximation error."""
        return np.zeros_like(self.est)

    def to_dict(self):
        """Copy aligned columns, including pid, est, se, var and cohort diagnostics."""
        pids = np.empty(len(self.probands), dtype=object)
        pids[:] = self.probands       # tuple-valued ids are scalar join keys
        columns = {"pid": pids, "se": self.se}
        for name in ("est", "var", "n_relatives", "n_conditioned", "n_closure_only",
                     "degree_max", "proband_state"):
            value = getattr(self, name)
            if value is not None:
                columns[name] = np.asarray(value).copy()
        columns["frac_records_with_unresolved_parents"] = np.full(
            len(self.probands), self.frac_records_with_unresolved_parents)
        return columns


@_jit
def _dense_fill(sire, dam, order):
    """Fill directly in member order using the float64 tabular recursion."""
    n = len(order)
    a = np.empty((n, n), dtype=np.float64)
    for k in range(n):
        i = order[k]
        s, d = sire[i], dam[i]
        for q in range(k):
            j = order[q]
            x = a[s, j] if s != -1 else 0.0
            y = a[d, j] if d != -1 else 0.0
            a[i, j] = a[j, i] = 0.5 * (x + y)
        a[i, i] = 1.0 + 0.5 * a[s, d] if s != -1 and d != -1 else 1.0
    return a


def _dense_relationships(ped, rank):
    """Reuse the whole graph's parent-first order on this ancestral closure."""
    if HAVE_NUMBA:
        order = np.argsort(rank[ped.member_index])
        return _dense_fill(ped.sire_index, ped.dam_index, order)
    return _kinship_A(ped.sire_index, ped.dam_index)


def _validate_cip_inputs(n: int, *, cip_ages: ArrayLike | None,
                         cip_values: ArrayLike | None, k_pop: float | None,
                         strata: ArrayLike | None,
                         cip_by_stratum: Mapping | None
                         ) -> tuple[np.ndarray | None, tuple]:
    """Validate CIP routing and encode stratum labels in first-seen order."""
    stratified = strata is not None or cip_by_stratum is not None
    if stratified:
        if strata is None or cip_by_stratum is None:
            raise ValueError("strata and cip_by_stratum must be given together")
        if cip_ages is not None or cip_values is not None or k_pop is not None:
            raise ValueError(
                "single-CIP inputs and strata + cip_by_stratum are mutually exclusive")
        if not isinstance(cip_by_stratum, Mapping):
            raise TypeError("cip_by_stratum must be a mapping")
        try:
            aligned = (getattr(strata, "ndim", 1) == 1
                       and not isinstance(strata, (str, bytes, Mapping))
                       and len(strata) == n)
        except TypeError:
            aligned = False
        if not aligned:
            raise ValueError("strata must be one-dimensional and aligned to ids")
        # Preserve Python key identity. NumPy can stringify mixed labels or
        # interpret a sequence of tuple labels as a two-dimensional array.
        index_by_label = {}
        try:
            codes = np.fromiter((index_by_label.setdefault(label, len(index_by_label))
                                 for label in strata), dtype=np.intp, count=n)
        except TypeError:
            raise TypeError("strata labels must be hashable") from None
        # Also accept Python scalar keys produced by ndarray.tolist(), which
        # the previous implementation used for curve lookup.
        labels = tuple(label.item() if isinstance(label, np.generic) and label not in cip_by_stratum
                       else label for label in index_by_label)
        missing = [label for label in labels if label not in cip_by_stratum]
        if missing:
            raise ValueError(f"no CIP supplied for strata: {sorted(map(repr, missing))}")
        return codes, labels

    if cip_ages is None or cip_values is None:
        raise ValueError(
            "supply either cip_ages + cip_values or strata + cip_by_stratum")
    return None, ()


def _input_rounding(values):
    """Half a storage step for fractional dates supplied at reduced precision."""
    if values.dtype.kind == "f" and values.dtype.itemsize < 8:
        step = np.spacing(np.abs(values)).astype(float)
        return np.where(step < 1., .5 * step, 0.)  # coarser values are integer ticks
    return 0.


def _calendar_bounds(birth, age, rounding=0.):
    """Earliest and latest dates after allowing for float64 rounding."""
    date = birth + age
    if not np.all(np.isfinite(date)):
        raise ValueError("birth_time + age must be finite")
    # Birth, age, addition and landmark each contribute up to half a
    # floating-point step. Measure it on the largest input or sum, since
    # birth and age may nearly cancel. Never absorb a whole integer tick.
    radius = np.abs(birth)
    np.maximum(radius, age, out=radius)
    np.maximum(radius, date, out=radius)
    np.spacing(radius, out=radius)
    radius *= 2
    radius += rounding
    radius[radius >= 1] = 0.
    earliest = date - radius
    date += radius
    return earliest, date


def estimate_liabilities(
    ids: Sequence,
    father: Sequence,
    mother: Sequence,
    *,
    probands: Sequence,
    status: ArrayLike,
    age: ArrayLike,
    use: Literal["gwas", "prediction"],
    cip_ages: ArrayLike | None = None,
    cip_values: ArrayLike | None = None,
    k_pop: float | None = None,
    min_cip: float = 1e-5,
    h2: float,
    max_degree: int = 3,
    birth_time: ArrayLike | None = None,
    index_time: ArrayLike | None = None,
    age_entry: ArrayLike | None = None,
    condition_closure: bool = False,
    strata: ArrayLike | None = None,
    cip_by_stratum: Mapping | None = None,
    kinship_cache_size: int = 100_000,
) -> PopulationScores:
    """Score probands from population parent pointers and diagnosis records.

    ``father``, ``mother``, ``status`` and ``age`` align to ``ids``.
    Age is onset for cases and last follow-up for controls.
    Supply liability-scale ``h2``, unique ``probands``,
    ``max_degree`` and either one ``(cip_ages, cip_values, k_pop)`` curve or
    ``strata`` with ``cip_by_stratum``. Stratum labels are hashable keys aligned
    to ``ids`` and can be tuples such as ``(sex, birth_cohort)``.
    Incidences below ``min_cip``, even positive ones, share a threshold.
    The floor must be positive and no larger than any lifetime prevalence.

    ``use="gwas"`` includes the proband's diagnosis. ``use="prediction"``
    leaves it uninformative and requires aligned ``birth_time`` plus one
    ``index_time`` per proband. By default histories are known from birth.
    To specify delayed entry, pass the start age ``age_entry`` aligned to
    ``ids``, with ``0 <= age_entry <= age``. Before entry, a relative stays in
    the pedigree but supplies no phenotype, and a proband's state is
    ``not_yet_entered``. Entry on the landmark counts as observed. Followed
    relatives with later records are controls at ``index_time - birth_time``.
    Use common units for all times, ages and CIP knots. For date columns,
    use ``datetime64[D]`` with durations in days. Entry, diagnosis and exit
    comparisons allow for rounding in dates and ages. Supply numeric
    ages and durations, with all times below 2**53 units in magnitude.
    Prefer integer days for exact dates.
    Earlier records retain their diagnosis or last follow-up age. The pedigree
    search visits only people born before the index time, so later births
    neither count as relatives nor connect relatives. Ancestral closure is
    uninformative unless ``condition_closure=True``.

    ``kinship_cache_size`` bounds selected-pair reuse. Zero disables caching,
    warns and is usually much slower without meaningful memory savings.
    Unresolved-parent and prevalent-proband diagnostics are returned/warned;
    they do not replace cohort eligibility checks. Inference is pinned-onset
    LT-FH++ with PA; use lower-level APIs for other observation models.
    """
    if not isinstance(ids, list):
        ids = _id_column(ids, "ids")
    n = len(ids)
    probands = _id_column(probands, "probands")
    if not probands:
        raise ValueError("probands must contain at least one id")
    if any(_is_missing_id(pid) for pid in probands):
        raise ValueError("probands must not contain missing ids")
    try:
        unique = len(set(probands))
    except TypeError:
        raise ValueError("probands must be hashable") from None
    if unique != len(probands):
        raise ValueError("probands must be unique; duplicate ids would duplicate scores")
    if h2 is None:
        raise ValueError("h2 must be a numeric liability-scale heritability in (0, 1]")
    if use not in ("gwas", "prediction"):
        raise ValueError("use must be 'gwas' or 'prediction'")
    if not isinstance(condition_closure, (bool, np.bool_)):
        raise TypeError("condition_closure must be boolean")
    condition_closure = bool(condition_closure)
    if isinstance(max_degree, bool) or not isinstance(max_degree, (int, np.integer)):
        raise TypeError("max_degree must be an integer")
    if max_degree < 1:
        raise ValueError("max_degree must be at least 1")

    status_array = validate_binary(status, name="status", ndim=1)
    reject_masked(age, birth_time, index_time, age_entry,
                  context="age, birth_time, index_time or age_entry")
    reject_masked(strata, h2, min_cip, context="strata, h2 or min_cip")
    age_input = np.asarray(age)
    if age_input.dtype.kind in "Mm":
        raise ValueError("age must be numeric in the same units as the incidence grid")
    age_array = age_input.astype(float, copy=False)
    if status_array.shape != (n,) or age_array.shape != (n,):
        raise ValueError("status and age must be one-dimensional and aligned to ids")
    if not np.all(np.isfinite(age_array)) or np.any(age_array < 0.0):
        raise ValueError("age must contain only finite, nonnegative values")

    stratum_codes, stratum_labels = _validate_cip_inputs(
        n, cip_ages=cip_ages, cip_values=cip_values, k_pop=k_pop,
        strata=strata, cip_by_stratum=cip_by_stratum)
    # Validate each curve once, not once per proband: an empirical CIP can
    # carry one point per event age.
    if stratum_codes is None:
        curves = [_validate_cip_curve(cip_ages, cip_values, k_pop, min_cip)]
    else:
        curves = []
        for label in stratum_labels:
            try:
                curve = cip_by_stratum[label]
                if len(curve) != 3:
                    raise ValueError
                curve_ages, curve_values, curve_k_pop = curve
            except (TypeError, ValueError):
                raise ValueError(
                    "each cip_by_stratum value must be "
                    "(cip_ages, cip_values, k_pop)") from None
            curves.append(_validate_cip_curve(curve_ages, curve_values, curve_k_pop, min_cip))

    def bounds(member_status, member_age, member_strata):
        """Pinned-onset ``(lower, upper)`` from each row's validated CIP."""
        if member_strata is None:
            return _cip_bounds(member_status, member_age, curves[0], min_cip=min_cip)[:2]
        lower = np.empty(member_status.shape[0])
        upper = np.empty(member_status.shape[0])
        for code in set(member_strata.tolist()):
            selected = member_strata == code
            lower[selected], upper[selected] = _cip_bounds(
                member_status[selected], member_age[selected], curves[code], min_cip=min_cip)[:2]
        return lower, upper

    birth_array = None
    index_array = None
    record_time = None
    entry_time = None
    if use == "gwas":
        if birth_time is not None or index_time is not None or age_entry is not None:
            raise ValueError(
                "birth_time/index_time/age_entry are prediction inputs and must be omitted for use='gwas'")
    else:
        if birth_time is None or index_time is None:
            raise ValueError(
                "use='prediction' requires birth_time and index_time")
        birth_array = np.asarray(birth_time)
        index_array = np.asarray(index_time)
        if birth_array.dtype.kind == "M" or index_array.dtype.kind == "M":
            # A pandas timestamp may be in microseconds even when it
            # displays only the date. Never interpret a day as one such tick.
            if birth_array.dtype != "datetime64[D]" or index_array.dtype != "datetime64[D]":
                raise ValueError("birth_time and index_time must both use datetime64[D] "
                                 "with ages in days, or numeric values in a common unit")
            # NaT casts to a finite negative number.
            if np.isnat(birth_array).any() or np.isnat(index_array).any():
                raise ValueError("birth_time and index_time must not contain NaT")
        elif birth_array.dtype.kind not in "iuf" or index_array.dtype.kind not in "iuf":
            raise ValueError("birth_time and index_time must be numeric or datetime64[D] arrays")
        birth_rounding = _input_rounding(birth_array)
        index_rounding = _input_rounding(index_array)
        birth_array = birth_array.astype(float, copy=False)
        index_array = index_array.astype(float, copy=False)
        if birth_array.shape != (n,):
            raise ValueError("birth_time must be one-dimensional and aligned to ids")
        if index_array.shape != (len(probands),):
            raise ValueError("index_time must be one-dimensional and aligned to probands")
        if not np.all(np.isfinite(birth_array)) or not np.all(np.isfinite(index_array)):
            raise ValueError("birth_time and index_time must contain only finite values")
        if any(np.any(np.abs(a) >= 2**53) for a in (birth_array, index_array, age_array)):
            raise ValueError("birth_time, index_time and ages need coarser units, e.g. days")
        record_time, latest_exit = _calendar_bounds(
            birth_array, age_array, birth_rounding + _input_rounding(age_input))
        if age_entry is not None:
            entry_input = np.asarray(age_entry)
            if entry_input.dtype.kind in "Mm":
                raise ValueError("age_entry must be numeric in the same units as age")
            entry_time = entry_input.astype(float, copy=False)
            if (entry_time.shape != (n,) or not np.all(np.isfinite(entry_time))
                    or np.any(entry_time < 0) or np.any(entry_time > age_array)):
                raise ValueError("age_entry must be aligned to ids with 0 <= age_entry <= age")
            entry_time = _calendar_bounds(
                birth_array, entry_time, birth_rounding + _input_rounding(entry_input))[0]

    graph = build_parent_graph(ids, father, mother)
    if kinship_cache_size == 0:
        warnings.warn(
            "kinship_cache_size=0 disables reuse of ancestor-pair results "
            "entirely: every request recomputes its pair recursion from "
            "scratch, which measured thousands of times slower on deep "
            "pedigrees, and it saves no meaningful memory (a full default "
            "cache holds about 30 MB). This is not a memory-saving "
            "setting; raise it if that was the intent.", UserWarning,
            stacklevel=2)
    # Constructed eagerly, even when no proband takes the selected route: its
    # topological rank is also the whole-graph cycle check, which
    # must reject cyclic components no proband's pedigree reaches.
    selected_kinship = _SelectedKinship(graph, kinship_cache_size)
    pos = graph.index

    # An unlisted non-null parent is a founder here -- unavoidable at a
    # register boundary. But the same rule absorbs an id-format mismatch or a
    # failed join, which turns every family-history score into an
    # own-status-only score, so the resolution rate is surfaced instead of
    # silent. Shared missing-id markers and unlisted zero markers never count.
    frac_records_with_unresolved_parents = graph.n_unresolved_records / n if n else 0.0
    if graph.n_unresolved_parents and not any(graph.children):
        raise ValueError(
            f"no non-null father/mother reference resolved against ids "
            f"({graph.n_unresolved_parents} given, 0 matched). A register boundary cannot explain "
            "this -- within-register parent links would still resolve. Check "
            "id formats and dtypes (e.g. integer ids with string parent "
            "references can never match).")
    if frac_records_with_unresolved_parents > _UNRESOLVED_PARENT_WARN_FRACTION:
        warnings.warn(
            f"{frac_records_with_unresolved_parents:.1%} of records carry a non-null "
            "parent reference that matches no id. Parents born before "
            "registration started are expected founders, but a share this "
            "high also results from an id-format mismatch or a failed join, "
            "which silently reduces every family-history score to the "
            "proband's own status. See PopulationScores."
            "frac_records_with_unresolved_parents.", UserWarning, stacklevel=2)
    missing_probands = [proband for proband in probands if proband not in pos]
    if missing_probands:
        raise ValueError(f"probands not among ids: {missing_probands[:5]}")
    if use == "prediction":
        proband_birth = np.array([birth_array[pos[proband]] for proband in probands])
        before_birth = np.flatnonzero(index_array < proband_birth)
        if before_birth.size:
            raise ValueError(
                "index_time must not precede the corresponding proband's birth_time; "
                f"invalid positions {before_birth.tolist()}")
        # The proband's own row is left uninformative, so a proband already
        # diagnosed -- or already out of follow-up -- at the landmark is scored
        # like any other, and only the caller can exclude them. Name the state
        # instead. A case exactly at the landmark is prevalent (the driver's
        # post-index test is strict); a control whose follow-up ends exactly
        # at the landmark counts as followed.
        proband_rows = np.array([pos[proband] for proband in probands])
        proband_case = status_array[proband_rows]
        latest_index = index_array if np.isscalar(index_rounding) else index_array + index_rounding
        proband_state = np.where(
            proband_case & (record_time[proband_rows] <= latest_index), "prevalent_case",
            np.where(~proband_case & (latest_exit[proband_rows] < index_array - index_rounding),
                     "exited_before_index", "disease_free_and_followed"))
        del latest_exit
        if entry_time is not None:
            proband_state[entry_time[proband_rows] > latest_index] = "not_yet_entered"
        n_prevalent = int(np.count_nonzero(proband_state == "prevalent_case"))
        if n_prevalent:
            warnings.warn(
                f"{n_prevalent} of {len(probands)} probands were already "
                "diagnosed at or before their index_time "
                "(proband_state='prevalent_case'). They are not at-risk "
                "probands: including them in a prospective evaluation is "
                "cohort-level leakage and inflates discrimination. Restrict "
                "probands to the disease-free-and-followed cohort or treat "
                "these scores as non-prospective.",
                UserWarning, stacklevel=2)
    else:
        proband_state = None

    n_probands = len(probands)
    est = np.empty(n_probands)
    var = np.empty(n_probands)
    n_relatives = np.empty(n_probands, dtype=int)
    n_conditioned = np.empty(n_probands, dtype=int)
    n_closure_only = np.empty(n_probands, dtype=int)
    degree_max = np.empty(n_probands, dtype=int)

    if use == "gwas":            # every record enters unchanged: bounds once
        gwas_lower, gwas_upper = bounds(status_array, age_array, stratum_codes)

    for k, proband in enumerate(probands):
        # A prediction searches only people born before its landmark; later
        # births are unknown then and must not connect earlier records.
        landmark = None if index_array is None else float(index_array[k])
        ped = _extract_pedigree(graph, proband, pos[proband], max_degree, birth_array, landmark)
        m = len(ped.ids)
        member_index = ped.member_index
        if use == "prediction":
            # Integer indexing gives private copies. All relatives were
            # already born, and the proband's own bounds are discarded below.
            member_status = status_array[member_index]
            member_age = age_array[member_index]
            post_index = record_time[member_index] > latest_index[k]
            member_status[post_index] = False
            member_age[post_index] = landmark - birth_array[member_index[post_index]]
            lower, upper = bounds(member_status, member_age,
                                  None if stratum_codes is None
                                  else stratum_codes[member_index])
        else:
            lower = gwas_lower[member_index]
            upper = gwas_upper[member_index]

        uninformative = np.zeros(m, dtype=bool)
        if not condition_closure:
            uninformative |= ped.closure_only
        if use == "prediction":
            uninformative[0] = True
            if entry_time is not None:
                uninformative |= entry_time[member_index] > latest_index[k]
        lower[uninformative] = -np.inf
        upper[uninformative] = np.inf

        reduce_covariance = _covariance_reduction_is_safe(h2, m)
        if reduce_covariance:
            selected = np.flatnonzero(~uninformative)
            if uninformative[0]:
                selected = np.concatenate(([0], selected))
            n_sel = selected.size
            pairs = n_sel * (n_sel + 1) // 2
            if (m <= _DENSE_KINSHIP_MAX_MEMBERS
                    and pairs > _DENSE_KINSHIP_LINEAR * m + _DENSE_KINSHIP_MIN_PAIR_FRACTION * m * m):
                relationship = _dense_relationships(ped, selected_kinship._rank)
                if n_sel != m:
                    relationship = relationship[np.ix_(selected, selected)]
            else:
                relationship = selected_kinship.matrix(member_index[selected])
            inference_lower = lower[selected]
            inference_upper = upper[selected]
        else:
            # Repair depends on the full covariance, not only its selected
            # principal block. Preserve that behavior at h2=1 and nearby.
            relationship = _dense_relationships(ped, selected_kinship._rank)
            inference_lower, inference_upper = lower, upper
        estimate, _, posterior_var = estimate_liability_from_kinship(
            relationship, inference_lower[None, :], inference_upper[None, :], h2=h2,
            target=0, method="pearson-aitken",
            _certified_psd=(_PD_CERTIFIED if reduce_covariance
                            else _PSD_CERTIFIED))
        est[k] = estimate[0]
        var[k] = posterior_var[0]

        in_scope = ~ped.closure_only
        n_relatives[k] = int(np.count_nonzero(in_scope) - 1)
        n_conditioned[k] = int(np.count_nonzero(
            ~((lower == -np.inf) & (upper == np.inf))))
        n_closure_only[k] = int(np.count_nonzero(ped.closure_only))
        degree_max[k] = int(np.max(ped.degree[in_scope]))

    return PopulationScores(
        probands=probands,
        est=est,
        var=var,
        n_relatives=n_relatives,
        n_conditioned=n_conditioned,
        n_closure_only=n_closure_only,
        degree_max=degree_max,
        frac_records_with_unresolved_parents=frac_records_with_unresolved_parents,
        proband_state=proband_state,
    )
