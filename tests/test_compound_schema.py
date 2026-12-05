# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Schema 0.1 of CompoundPhase across its five configurations.

The snapshot checks names, dimensions, dtype kinds, units, attribute names and coded flags.
Each configuration includes at least one phase: same_support, coastal_pairs, coupling_grid,
and column_projection on common and different horizontal grids. The fixtures come from the
coupling graph tests and use xhw.build_compound_phases with mask_first.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from test_coupling import CASES, COLUMN, GRID, col_twin, grid_twin, twin_phases

import xhw

#: Frozen schema 0.1 of CompoundPhase. Variables as
#: 'name dims dtype-kind units [attribute names]' (core: same_support) and, per
#: configuration, the entries it adds to and removes from the core, and the global
#: attributes it adds.
FROZEN_CORE_VARIABLES = (
    'eligible y,x b - []',
    'lat y,x f - []',
    'lon y,x f - []',
    'n_days_both y,x i 1 [long_name units]',
    'n_days_neither y,x i 1 [long_name units]',
    'n_days_only_a y,x i 1 [long_name units]',
    'n_days_only_m y,x i 1 [long_name units]',
    'n_days_pending y,x i 1 [long_name units]',
    'n_days_unknown y,x i 1 [long_name units]',
    'parent_active_days parent i days [long_name units]',
    'parent_censored parent b - []',
    'parent_class parent i - [flag_meanings flag_values]',
    'parent_concurrent_days parent i days [long_name units]',
    'parent_container_event_id parent i - [long_name]',
    'parent_end parent M - []',
    'parent_event_id parent i - []',
    'parent_index_x parent i - []',
    'parent_index_y parent i - []',
    'parent_n_pending_days parent i - []',
    'parent_n_phases parent i - []',
    'parent_n_unknown_days parent i - []',
    'parent_qualified parent b - []',
    'parent_side parent i - [flag_meanings flag_values]',
    'parent_start parent M - []',
    'phase_duration_days phase i days [units]',
    'phase_end phase M - []',
    'phase_id time,y,x i - [long_name]',
    'phase_index_x phase i - []',
    'phase_index_y phase i - []',
    'phase_left_censored phase b - []',
    'phase_n_missing_days phase i - [long_name]',
    'phase_number phase i - []',
    'phase_right_censored phase b - []',
    'phase_start phase M - []',
    'phase_status phase i - [flag_meanings flag_values]',
    'relation_days_from_parent_start_a relation i - []',
    'relation_days_from_parent_start_m relation i - []',
    'relation_event_id_a relation i - []',
    'relation_event_id_m relation i - []',
    'relation_lag_in_window relation b - []',
    'relation_lag_start_days relation i days [long_name units]',
    'relation_lag_uncertain relation b - []',
    'relation_peak_position_a relation i - [flag_meanings flag_values]',
    'relation_peak_position_m relation i - [flag_meanings flag_values]',
    'relation_phase relation i - []',
    'relation_start_a relation M - []',
    'relation_start_m relation M - []',
    'relation_status relation i - [flag_meanings flag_values]',
    'state_a time,y,x i - [flag_meanings flag_values]',
    'state_joint time,y,x i - [flag_meanings flag_values]',
    'state_m time,y,x i - [flag_meanings flag_values]',
    'time time M - []',
)
FROZEN_CORE_ATTRS = (
    'Conventions', 'analysis_mode', 'baseline_id_a', 'baseline_id_m', 'coupling_id',
    'definition_id_a', 'definition_id_m', 'geometry_evidence', 'membership_basis',
    'min_phase_days', 'parent_fraction_basis', 'source_catalog_run_id_a',
    'source_catalog_run_id_m', 'source_mask_run_id_a', 'source_mask_run_id_m', 'window_end',
    'window_start', 'xhw_baseline_a', 'xhw_baseline_m', 'xhw_coupling', 'xhw_definition_a',
    'xhw_definition_m', 'xhw_grid_a', 'xhw_grid_m', 'xhw_provenance', 'xhw_schema',
    'xhw_schema_version',
)
FROZEN_CONFIGURATIONS = {
    'same_support': {
        "adds": (),
        "removes": (),
        "attrs": (),
    },
    'coastal_pairs': {
        "adds": (
            'eligible pair b - []', 'n_days_both pair i 1 [long_name units]',
            'n_days_neither pair i 1 [long_name units]',
            'n_days_only_a pair i 1 [long_name units]', 'n_days_only_m pair i 1 [long_name units]',
            'n_days_pending pair i 1 [long_name units]',
            'n_days_unknown pair i 1 [long_name units]', 'pair_band_hi_km pair f - []',
            'pair_band_lo_km pair f - []', 'pair_distance_km pair f - []', 'pair_id pair i - []',
            'pair_land_fraction pair f - []', 'pair_land_index_x pair i - []',
            'pair_land_index_y pair i - []', 'pair_land_lat pair f - []',
            'pair_land_lon pair f - []', 'pair_n_ties pair i - []', 'pair_sea_index_x pair i - []',
            'pair_sea_index_y pair i - []', 'pair_sea_lat pair f - []', 'pair_sea_lon pair f - []',
            'parent_index_pair parent i - []', 'parent_shared_by parent i - [long_name]',
            'phase_id time,pair i - [long_name]', 'phase_index_pair phase i - []',
            'relation_lag_start_aligned_days relation i days [long_name units]',
            'source_active_days source i days [long_name units]', 'source_censored source b - []',
            'source_concurrent_days source i days [long_name units]', 'source_end source M - []',
            'source_event_id source i - []', 'source_n_pairs source i - []',
            'source_side source i - [flag_meanings flag_values]', 'source_start source M - []',
            'state_a time,pair i - [flag_meanings flag_values]',
            'state_joint time,pair i - [flag_meanings flag_values]',
            'state_m time,pair i - [flag_meanings flag_values]',
            'time_stamp_a time M - [long_name]', 'time_stamp_m time M - [long_name]',
            'total_cell_days_both_a  i 1 [long_name units]',
            'total_cell_days_both_m  i 1 [long_name units]',
        ),
        "removes": (
            'eligible y,x b - []', 'lat y,x f - []', 'lon y,x f - []',
            'n_days_both y,x i 1 [long_name units]', 'n_days_neither y,x i 1 [long_name units]',
            'n_days_only_a y,x i 1 [long_name units]', 'n_days_only_m y,x i 1 [long_name units]',
            'n_days_pending y,x i 1 [long_name units]', 'n_days_unknown y,x i 1 [long_name units]',
            'parent_index_x parent i - []', 'parent_index_y parent i - []',
            'phase_id time,y,x i - [long_name]', 'phase_index_x phase i - []',
            'phase_index_y phase i - []', 'state_a time,y,x i - [flag_meanings flag_values]',
            'state_joint time,y,x i - [flag_meanings flag_values]',
            'state_m time,y,x i - [flag_meanings flag_values]',
        ),
        "attrs": (
            'day_definition_a', 'day_definition_m', 'day_shift_days', 'on_day_definition_mismatch',
            'pairs_band_declared', 'pairs_checksum', 'pairs_direction', 'pairs_distance',
            'pairs_earth_radius_km', 'pairs_land_dims', 'pairs_land_fraction_status',
            'pairs_max_distance_km', 'pairs_min_land_fraction', 'pairs_rule',
            'pairs_schema_version', 'pairs_sea_dims', 'pairs_tie_tolerance_km', 'pairs_ties',
            'time_matching',
        ),
    },
    'coupling_grid': {
        "adds": (
            'cell_area_km2 cell f km2 [units]', 'cell_coverage cell f 1 [units]',
            'cell_eligible_area_km2 cell f km2 [units]', 'cell_index_x cell i - []',
            'cell_index_y cell i - []', 'cell_lat cell f degrees_north [units]',
            'cell_lon cell f degrees_east [units]', 'eligible cell b - []',
            'fraction_a time,cell f 1 [long_name units]', 'n_days_both cell i 1 [long_name units]',
            'n_days_neither cell i 1 [long_name units]',
            'n_days_only_a cell i 1 [long_name units]', 'n_days_only_m cell i 1 [long_name units]',
            'n_days_pending cell i 1 [long_name units]',
            'n_days_unknown cell i 1 [long_name units]',
            'parent_area_time_denominator_km2_day parent f km2 day [long_name units]',
            'parent_area_time_numerator_km2_day parent f km2 day [long_name units]',
            'parent_fraction_area_time parent f - []', 'parent_fraction_temporal parent f - []',
            'parent_index_cell parent i - []',
            'parent_piece_area_km2 parent f km2 [long_name units]',
            'phase_id time,cell i - [long_name]', 'phase_index_cell phase i - []',
            'piece_area_km2 piece f - []', 'piece_dst_area_km2 piece f - []',
            'piece_dst_cell_measure piece f - []', 'piece_dst_coverage piece f - []',
            'piece_dst_eligible_area_km2 piece f - []', 'piece_dst_index_x piece i - []',
            'piece_dst_index_y piece i - []', 'piece_dst_lat piece f - []',
            'piece_dst_lon piece f - []', 'piece_id piece i - []', 'piece_in_domain piece i - []',
            'piece_src_area_km2 piece f - []', 'piece_src_cell_measure piece f - []',
            'piece_src_index_x piece i - []', 'piece_src_index_y piece i - []',
            'piece_src_lat piece f - []', 'piece_src_lon piece f - []',
            'relation_area_time_km2_day relation f km2 day [long_name units]',
            'relation_concurrent_days relation i days [long_name units]',
            'relation_lag_start_aligned_days relation i days [long_name units]',
            'relation_piece_area_km2 relation f km2 [long_name units]',
            'source_active_days source i days [long_name units]', 'source_censored source b - []',
            'source_concurrent_days source i days [long_name units]', 'source_end source M - []',
            'source_event_id source i - []', 'source_n_cells source i - [long_name]',
            'source_side source i - [flag_meanings flag_values]', 'source_start source M - []',
            'state_a time,cell i - [flag_meanings flag_values]',
            'state_joint time,cell i - [flag_meanings flag_values]',
            'state_m time,cell i - [flag_meanings flag_values]',
            'time_stamp_a time M - [long_name]', 'time_stamp_m time M - [long_name]',
            'total_area_days_both_binarized_km2_day  f km2 day [long_name units]',
            'total_area_days_both_exact_km2_day  f km2 day [long_name units]',
            'total_area_time_evaluable_km2_day  f km2 day [long_name units]',
            'total_area_time_not_evaluable_km2_day  f km2 day [long_name units]',
            'total_cell_days_both  i 1 [long_name units]',
        ),
        "removes": (
            'eligible y,x b - []', 'lat y,x f - []', 'lon y,x f - []',
            'n_days_both y,x i 1 [long_name units]', 'n_days_neither y,x i 1 [long_name units]',
            'n_days_only_a y,x i 1 [long_name units]', 'n_days_only_m y,x i 1 [long_name units]',
            'n_days_pending y,x i 1 [long_name units]', 'n_days_unknown y,x i 1 [long_name units]',
            'parent_index_x parent i - []', 'parent_index_y parent i - []',
            'phase_id time,y,x i - [long_name]', 'phase_index_x phase i - []',
            'phase_index_y phase i - []', 'state_a time,y,x i - [flag_meanings flag_values]',
            'state_joint time,y,x i - [flag_meanings flag_values]',
            'state_m time,y,x i - [flag_meanings flag_values]',
        ),
        "attrs": (
            'day_definition_a', 'day_definition_m', 'day_shift_days',
            'grid_binarization_threshold', 'grid_checksum', 'grid_earth_radius_km',
            'grid_min_coverage', 'grid_remapped_side', 'grid_rule', 'grid_schema_version',
            'grid_source_dims', 'grid_source_extent', 'grid_target_dims', 'grid_target_side',
            'grid_tolerance', 'on_day_definition_mismatch', 'time_matching',
        ),
    },
    'column_5a': {
        "adds": (
            'cell_area_m2 y,x f m2 [long_name units]', 'column_coverage y,x f 1 [long_name units]',
            'column_evaluated y,x b - [long_name]', 'column_n_layers y,x i - [long_name]',
            'column_thickness_m y,x f m [long_name units]',
            'column_volume_m3 y,x f m3 [long_name units]',
            'column_weighted_layer z,y,x b - [long_name]',
            'fraction_m time,y,x f 1 [long_name units]', 'lat y f - [bounds]',
            'layer_bottom_m z f m [positive units]', 'layer_top_m z f m [positive units]',
            'lon x f - [bounds]',
            'parent_area_time_denominator_m2_day parent f m2 day [long_name units]',
            'parent_area_time_numerator_m2_day parent f m2 day [long_name units]',
            'parent_fraction_area_time parent f - []', 'parent_fraction_temporal parent f - []',
            'parent_fraction_volume_time parent f - []',
            'parent_layer_index parent i - [long_name]',
            'parent_piece_area_m2 parent f m2 [long_name units]',
            'parent_piece_volume_m3 parent f m3 [long_name units]',
            'parent_source_area_m2 parent f m2 [long_name units]',
            'parent_volume_time_denominator_m3_day parent f m3 day [long_name units]',
            'parent_volume_time_numerator_m3_day parent f m3 day [long_name units]',
            'parent_voxel_volume_m3 parent f m3 [long_name units]',
            'phase_area_time_m2_day phase f m2 day [long_name units]',
            'phase_volume_time_m3_day phase f m3 day [long_name units]',
            'relation_concurrent_days relation i days [long_name units]',
            'relation_layer_index relation i - [long_name]',
            'relation_piece_area_m2 relation f m2 [long_name units]',
            'relation_piece_volume_m3 relation f m3 [long_name units]',
            'total_area_time_both_m2_day  f m2 day [long_name units]',
            'total_area_time_evaluable_m2_day  f m2 day [long_name units]',
            'total_area_time_not_evaluable_m2_day  f m2 day [long_name units]',
            'total_cell_days_both  i 1 [long_name units]',
            'total_volume_time_both_m3_day  f m3 day [long_name units]',
        ),
        "removes": (
            'lat y,x f - []', 'lon y,x f - []',
        ),
        "attrs": (
            'column_layer_bounds', 'column_min_vertical_coverage', 'column_threshold',
            'column_tolerance',
        ),
    },
    'column_5b': {
        "adds": (
            'cell_area_km2 cell f km2 [units]', 'cell_area_m2 cell f m2 [long_name units]',
            'cell_coverage cell f 1 [units]', 'cell_eligible_area_km2 cell f km2 [units]',
            'cell_index_x cell i - []', 'cell_index_y cell i - []',
            'cell_lat cell f degrees_north [units]', 'cell_lon cell f degrees_east [units]',
            'column_coverage cell f 1 [long_name units]', 'column_evaluated cell b - [long_name]',
            'column_n_layers cell i - [long_name]',
            'column_thickness_m cell f m [long_name units]',
            'column_volume_m3 cell f m3 [long_name units]',
            'column_weighted_layer z,cell b - [long_name]', 'eligible cell b - []',
            'fraction_a time,cell f 1 [long_name units]',
            'fraction_m time,cell f 1 [long_name units]', 'layer_bottom_m z f m [positive units]',
            'layer_top_m z f m [positive units]', 'n_days_both cell i 1 [long_name units]',
            'n_days_neither cell i 1 [long_name units]',
            'n_days_only_a cell i 1 [long_name units]', 'n_days_only_m cell i 1 [long_name units]',
            'n_days_pending cell i 1 [long_name units]',
            'n_days_unknown cell i 1 [long_name units]',
            'parent_area_time_denominator_km2_day parent f km2 day [long_name units]',
            'parent_area_time_numerator_km2_day parent f km2 day [long_name units]',
            'parent_fraction_area_time parent f - []', 'parent_fraction_temporal parent f - []',
            'parent_fraction_volume_time parent f - []', 'parent_index_cell parent i - []',
            'parent_layer_index parent i - [long_name]',
            'parent_piece_area_km2 parent f km2 [long_name units]',
            'parent_piece_volume_m3 parent f m3 [long_name units]',
            'parent_source_area_km2 parent f km2 [long_name units]',
            'parent_volume_time_denominator_m3_day parent f m3 day [long_name units]',
            'parent_volume_time_numerator_m3_day parent f m3 day [long_name units]',
            'parent_voxel_volume_m3 parent f m3 [long_name units]',
            'phase_area_time_km2_day phase f km2 day [long_name units]',
            'phase_id time,cell i - [long_name]', 'phase_index_cell phase i - []',
            'phase_volume_time_m3_day phase f m3 day [long_name units]',
            'piece_area_km2 piece f - []', 'piece_dst_area_km2 piece f - []',
            'piece_dst_cell_measure piece f - []', 'piece_dst_coverage piece f - []',
            'piece_dst_eligible_area_km2 piece f - []', 'piece_dst_index_x piece i - []',
            'piece_dst_index_y piece i - []', 'piece_dst_lat piece f - []',
            'piece_dst_lon piece f - []', 'piece_id piece i - []', 'piece_in_domain piece i - []',
            'piece_src_area_km2 piece f - []', 'piece_src_cell_measure piece f - []',
            'piece_src_index_x piece i - []', 'piece_src_index_y piece i - []',
            'piece_src_lat piece f - []', 'piece_src_lon piece f - []',
            'relation_concurrent_days relation i days [long_name units]',
            'relation_lag_start_aligned_days relation i days [long_name units]',
            'relation_layer_index relation i - [long_name]',
            'relation_piece_area_km2 relation f km2 [long_name units]',
            'relation_piece_volume_m3 relation f m3 [long_name units]',
            'source_active_days source i days [long_name units]', 'source_censored source b - []',
            'source_concurrent_days source i days [long_name units]', 'source_end source M - []',
            'source_event_id source i - []', 'source_n_cells source i - [long_name]',
            'source_side source i - [flag_meanings flag_values]', 'source_start source M - []',
            'state_a time,cell i - [flag_meanings flag_values]',
            'state_joint time,cell i - [flag_meanings flag_values]',
            'state_m time,cell i - [flag_meanings flag_values]',
            'time_stamp_a time M - [long_name]', 'time_stamp_m time M - [long_name]',
            'total_area_time_both_exact_km2_day  f km2 day [long_name units]',
            'total_area_time_both_km2_day  f km2 day [long_name units]',
            'total_area_time_evaluable_km2_day  f km2 day [long_name units]',
            'total_area_time_not_evaluable_km2_day  f km2 day [long_name units]',
            'total_cell_days_both  i 1 [long_name units]',
            'total_volume_time_both_m3_day  f m3 day [long_name units]',
        ),
        "removes": (
            'eligible y,x b - []', 'lat y,x f - []', 'lon y,x f - []',
            'n_days_both y,x i 1 [long_name units]', 'n_days_neither y,x i 1 [long_name units]',
            'n_days_only_a y,x i 1 [long_name units]', 'n_days_only_m y,x i 1 [long_name units]',
            'n_days_pending y,x i 1 [long_name units]', 'n_days_unknown y,x i 1 [long_name units]',
            'parent_index_x parent i - []', 'parent_index_y parent i - []',
            'phase_id time,y,x i - [long_name]', 'phase_index_x phase i - []',
            'phase_index_y phase i - []', 'state_a time,y,x i - [flag_meanings flag_values]',
            'state_joint time,y,x i - [flag_meanings flag_values]',
            'state_m time,y,x i - [flag_meanings flag_values]',
        ),
        "attrs": (
            'column_layer_bounds', 'column_min_vertical_coverage', 'column_threshold',
            'column_tolerance', 'day_shift_days', 'grid_binarization_threshold', 'grid_checksum',
            'grid_earth_radius_km', 'grid_min_coverage', 'grid_remapped_side', 'grid_rule',
            'grid_schema_version', 'grid_source_dims', 'grid_source_extent', 'grid_target_dims',
            'grid_target_side', 'grid_tolerance', 'on_day_definition_mismatch', 'time_matching',
        ),
    },
}
#: the flag attributes (codes) of every coded variable, as (name, value) pairs
FROZEN_FLAGS = {
    'parent_class': (('flag_meanings', 'stand_alone partial covered contained undetermined pending'), ('flag_values', [0, 1, 2, 3, 4, 5])),  # noqa: E501
    'parent_side': (('flag_meanings', 'atmospheric marine'), ('flag_values', [0, 1])),
    'phase_status': (('flag_meanings', 'confirmed provisional pending'), ('flag_values', [0, 1, 2])),  # noqa: E501
    'relation_peak_position_a': (('flag_meanings', 'before_anomaly_peak spans_anomaly_peak after_anomaly_peak unavailable'), ('flag_values', [0, 1, 2, 3])),  # noqa: E501
    'relation_peak_position_m': (('flag_meanings', 'before_anomaly_peak spans_anomaly_peak after_anomaly_peak unavailable'), ('flag_values', [0, 1, 2, 3])),  # noqa: E501
    'relation_status': (('flag_meanings', 'not_eligible eligible pending_uncertain_lag'), ('flag_values', [0, 1, 2])),  # noqa: E501
    'source_side': (('flag_meanings', 'atmospheric marine'), ('flag_values', [0, 1])),
    'state_a': (('flag_meanings', 'outside_domain absent present unknown candidate'), ('flag_values', [0, 1, 2, 3, 4])),  # noqa: E501
    'state_joint': (('flag_meanings', 'outside_domain neither only_a only_m both unknown pending'), ('flag_values', [0, 1, 2, 3, 4, 5, 6])),  # noqa: E501
    'state_m': (('flag_meanings', 'outside_domain absent present unknown candidate'), ('flag_values', [0, 1, 2, 3, 4])),  # noqa: E501
}


def _configurations() -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)
        return {"same_support": twin_phases(CASES["f8-membership"]),
                "coastal_pairs": twin_phases(CASES["f3"]),
                "coupling_grid": grid_twin(GRID["real-g-base"]),
                "column_5a": col_twin(COLUMN["real-c-base"]),
                "column_5b": col_twin(COLUMN["real-c5b-remapped"])}


def _signature(obj) -> tuple:
    """Variables as 'name dims dtype-kind units [attribute names]', the global attribute names
    and the values of the flag attributes of every coded variable."""
    ds = obj.to_dataset()
    variables, flags = set(), {}
    for n in ds.variables:
        a = ds[n].attrs
        variables.add(f"{n} {','.join(ds[n].dims)} {ds[n].dtype.kind} {a.get('units') or '-'} "
                      f"[{' '.join(sorted(a))}]")
        coded = sorted(k for k in a if k.startswith("flag_"))
        if coded:
            flags[n] = tuple((k, a[k] if isinstance(a[k], str) else np.asarray(a[k]).tolist())
                             for k in coded)
    return variables, set(ds.attrs), flags


@pytest.mark.parametrize("config", list(FROZEN_CONFIGURATIONS))
def test_the_schema_of_each_configuration_is_frozen(config):
    phases = _configurations()[config]
    assert isinstance(phases, xhw.CompoundPhase)
    assert phases.dataset.sizes["phase"] > 0                  # a populated result, not an empty one
    assert phases.to_dataset().attrs["xhw_schema_version"] == "0.1"
    variables, attrs, flags = _signature(phases)
    frozen = FROZEN_CONFIGURATIONS[config]
    want = (set(FROZEN_CORE_VARIABLES) | set(frozen["adds"])) - set(frozen["removes"])
    assert variables == want, (sorted(variables - want), sorted(want - variables))
    want_attrs = set(FROZEN_CORE_ATTRS) | set(frozen["attrs"])
    assert attrs == want_attrs, sorted(attrs ^ want_attrs)
    assert {n: FROZEN_FLAGS.get(n) for n in flags} == flags, sorted(
        n for n in flags if FROZEN_FLAGS.get(n) != flags[n])
