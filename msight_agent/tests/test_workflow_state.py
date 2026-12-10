"""valid_tool_names() and auto_labeling tool filtering (pure, no config.py I/O)."""
import pytest
from msight_agent.agent.state import (
    WorkflowState, AutoLabelingState, LabelingBackend, AutoLabelingPhase,
    WORKFLOW_SPECS, ALWAYS_TOOLS as ALWAYS,
)


# Helpers

def _al_state(**kwargs) -> WorkflowState:
    """WorkflowState for auto_labeling with a confirmed dataset."""
    al = AutoLabelingState(**kwargs)
    return WorkflowState(
        workflow_name="auto_labeling",
        dataset_name="test_ds",
        dataset_confirmed=True,
        auto_labeling=al,
    )


# valid_tool_names() — base routing

def test_valid_tool_names_no_workflow_selected():
    state = WorkflowState()
    result = state.valid_tool_names()
    assert result == ALWAYS | {"select_workflow"}


def test_valid_tool_names_auto_labeling_dataset_not_confirmed():
    state = WorkflowState(workflow_name="auto_labeling")
    result = state.valid_tool_names()
    assert result == ALWAYS | {"set_selected_dataset", "list_datasets"}


def test_valid_tool_names_msight_pipeline_skips_dataset_gate():
    """msight_pipeline has no dataset step."""
    state = WorkflowState(workflow_name="msight_pipeline")
    result = state.valid_tool_names()
    assert result == ALWAYS


def test_workflow_specs_registry_matches_valid_workflow_literal():
    """VALID_WORKFLOW derives from WORKFLOW_SPECS."""
    assert set(WORKFLOW_SPECS) == {"auto_labeling", "msight_pipeline"}
    for name in WORKFLOW_SPECS:
        WorkflowState(workflow_name=name)  # must not raise
    with pytest.raises(Exception):
        WorkflowState(workflow_name="bogus_workflow")


# _auto_labeling_tools — Phase-locked states

def test_auto_labeling_tools_phase_complete():
    state = _al_state(phase=AutoLabelingPhase.COMPLETE, labeling_backend=LabelingBackend.CVAT)
    assert state.valid_tool_names() == ALWAYS | {"launch_voxel51_session"}


def test_auto_labeling_tools_phase_annotating_cvat_returns_import_from_cvat():
    state = _al_state(phase=AutoLabelingPhase.ANNOTATING, labeling_backend=LabelingBackend.CVAT)
    assert state.valid_tool_names() == ALWAYS | {"import_from_cvat"}


def test_auto_labeling_tools_phase_annotating_label_studio_returns_import_from_ls():
    state = _al_state(phase=AutoLabelingPhase.ANNOTATING, labeling_backend=LabelingBackend.LABEL_STUDIO)
    assert state.valid_tool_names() == ALWAYS | {"import_from_label_studio"}


def test_auto_labeling_tools_phase_training_cvat_returns_import_from_cvat():
    state = _al_state(phase=AutoLabelingPhase.TRAINING, labeling_backend=LabelingBackend.CVAT)
    assert state.valid_tool_names() == ALWAYS | {"import_from_cvat"}


def test_auto_labeling_tools_phase_training_label_studio_returns_import_from_ls():
    state = _al_state(phase=AutoLabelingPhase.TRAINING, labeling_backend=LabelingBackend.LABEL_STUDIO)
    assert state.valid_tool_names() == ALWAYS | {"import_from_label_studio"}


# _auto_labeling_tools — Backend-selection gate (al=None / no path yet)

def test_auto_labeling_tools_al_substate_none_awaiting_backend():
    """With al=None (not yet initialized), should ask for backend detection."""
    state = WorkflowState(
        workflow_name="auto_labeling",
        dataset_name="test_ds",
        dataset_confirmed=True,
        auto_labeling=None,
    )
    result = state.valid_tool_names()
    assert result == ALWAYS | {"set_selected_dataset", "get_labeling_backend", "set_labeling_backend"}


def test_auto_labeling_tools_no_path_backend_empty_awaiting_backend():
    state = _al_state(labeling_path="", labeling_backend="")
    result = state.valid_tool_names()
    assert result == ALWAYS | {"set_selected_dataset", "get_labeling_backend", "set_labeling_backend"}


def test_auto_labeling_tools_no_path_backend_confirmed_cvat():
    """Backend confirmed as CVAT but path not chosen — show path-selection tools."""
    state = _al_state(labeling_path="", labeling_backend=LabelingBackend.CVAT)
    result = state.valid_tool_names()
    assert result == ALWAYS | {"set_selected_dataset", "set_labeling_path", "set_labeling_backend"}


def test_auto_labeling_tools_no_path_backend_confirmed_label_studio():
    state = _al_state(labeling_path="", labeling_backend=LabelingBackend.LABEL_STUDIO)
    result = state.valid_tool_names()
    assert result == ALWAYS | {"set_selected_dataset", "set_labeling_path", "set_labeling_backend"}


# _auto_labeling_tools — Manual path (CVAT)

def test_auto_labeling_tools_manual_cvat_no_classes_no_task():
    state = _al_state(
        labeling_path="manual", labeling_backend=LabelingBackend.CVAT,
        manual_classes=[], cvat_task_ids=[],
    )
    result = state.valid_tool_names()
    assert result == ALWAYS | {"set_selected_dataset", "export_to_cvat", "set_labeling_backend", "set_labeling_path"}


def test_auto_labeling_tools_manual_cvat_classes_set_export_not_confirmed():
    state = _al_state(
        labeling_path="manual", labeling_backend=LabelingBackend.CVAT,
        manual_classes=["cat", "dog"], export_confirmed=False,
    )
    result = state.valid_tool_names()
    assert result == ALWAYS | {"confirm_export", "set_selected_dataset", "set_labeling_backend", "set_labeling_path"}


def test_auto_labeling_tools_manual_cvat_task_exported():
    state = _al_state(
        labeling_path="manual", labeling_backend=LabelingBackend.CVAT,
        cvat_task_ids=[42],
    )
    result = state.valid_tool_names()
    assert result == ALWAYS | {"import_from_cvat"}


def test_auto_labeling_tools_manual_cvat_labels_imported():
    state = _al_state(
        labeling_path="manual", labeling_backend=LabelingBackend.CVAT,
        labels_imported=True,
    )
    result = state.valid_tool_names()
    assert result == ALWAYS | {"launch_voxel51_session"}


# _auto_labeling_tools — Manual path (Label Studio)

def test_auto_labeling_tools_manual_ls_no_classes_no_tasks():
    state = _al_state(
        labeling_path="manual", labeling_backend=LabelingBackend.LABEL_STUDIO,
        manual_classes=[], ls_task_ids=[],
    )
    result = state.valid_tool_names()
    assert result == ALWAYS | {"set_selected_dataset", "export_to_label_studio", "set_labeling_backend", "set_labeling_path"}


def test_auto_labeling_tools_manual_ls_classes_set_export_not_confirmed():
    state = _al_state(
        labeling_path="manual", labeling_backend=LabelingBackend.LABEL_STUDIO,
        manual_classes=["cat"], ls_task_ids=[], export_confirmed=False,
    )
    result = state.valid_tool_names()
    assert result == ALWAYS | {"confirm_export", "set_selected_dataset", "set_labeling_backend", "set_labeling_path"}


def test_auto_labeling_tools_manual_ls_tasks_exported():
    state = _al_state(
        labeling_path="manual", labeling_backend=LabelingBackend.LABEL_STUDIO,
        ls_task_ids=[101, 102],
    )
    result = state.valid_tool_names()
    assert result == ALWAYS | {"import_from_label_studio"}


def test_auto_labeling_tools_manual_ls_labels_imported():
    state = _al_state(
        labeling_path="manual", labeling_backend=LabelingBackend.LABEL_STUDIO,
        labels_imported=True,
    )
    result = state.valid_tool_names()
    assert result == ALWAYS | {"launch_voxel51_session"}


# _auto_labeling_tools — Auto path

def test_auto_labeling_tools_auto_path_models_listed_true_both_config_tools_visible():
    """Both configure tools are visible once models_listed=True."""
    state = _al_state(
        labeling_path="auto", labeling_backend=LabelingBackend.CVAT,
        models_listed=True, model_configured=False, auto_labeling_complete=False,
    )
    result = state.valid_tool_names()
    assert "configure_auto_labeling" in result
    assert "set_auto_labeling_hyperparams" in result
    assert "list_model_sources_and_models" in result
    assert "run_auto_labeling" in result


def test_auto_labeling_tools_auto_path_not_complete_includes_list_and_set_dataset():
    state = _al_state(
        labeling_path="auto", labeling_backend=LabelingBackend.CVAT,
        auto_labeling_complete=False,
    )
    result = state.valid_tool_names()
    assert "list_model_sources_and_models" in result
    assert "set_selected_dataset" in result
    assert "set_labeling_backend" in result
    assert "set_labeling_path" in result


def test_auto_labeling_tools_auto_path_run_awaiting_confirmation_shows_confirm_run():
    state = _al_state(
        labeling_path="auto", labeling_backend=LabelingBackend.CVAT,
        auto_labeling_complete=False,
        run_awaiting_confirmation=True, run_confirmed=False,
    )
    result = state.valid_tool_names()
    assert "confirm_run" in result
    assert "run_auto_labeling" not in result


def test_auto_labeling_tools_auto_path_not_awaiting_shows_run_auto_labeling():
    state = _al_state(
        labeling_path="auto", labeling_backend=LabelingBackend.CVAT,
        auto_labeling_complete=False,
        run_awaiting_confirmation=False,
    )
    result = state.valid_tool_names()
    assert "run_auto_labeling" in result
    assert "confirm_run" not in result


def test_auto_labeling_tools_auto_path_complete_labels_imported():
    state = _al_state(
        labeling_path="auto", labeling_backend=LabelingBackend.CVAT,
        auto_labeling_complete=True, labels_imported=True,
    )
    result = state.valid_tool_names()
    assert result == ALWAYS | {"launch_voxel51_session"}


def test_auto_labeling_tools_auto_path_complete_not_imported_cvat():
    state = _al_state(
        labeling_path="auto", labeling_backend=LabelingBackend.CVAT,
        auto_labeling_complete=True, labels_imported=False, cvat_task_ids=[7],
    )
    result = state.valid_tool_names()
    assert result == ALWAYS | {"import_from_cvat"}


def test_auto_labeling_tools_auto_path_complete_not_imported_ls():
    state = _al_state(
        labeling_path="auto", labeling_backend=LabelingBackend.LABEL_STUDIO,
        auto_labeling_complete=True, labels_imported=False, ls_task_ids=[7],
    )
    result = state.valid_tool_names()
    assert result == ALWAYS | {"import_from_label_studio"}


def test_auto_labeling_tools_run_done_export_failed_offers_retry_not_import():
    state = _al_state(
        labeling_path="auto", labeling_backend=LabelingBackend.CVAT,
        auto_labeling_complete=True, labels_imported=False,
    )
    assert state.valid_tool_names() == ALWAYS | {"export_to_cvat", "set_labeling_backend", "run_auto_labeling"}


def test_load_sees_a_rewrite_within_the_same_second(tmp_path, monkeypatch):
    """Two same-size writes in one second: a module reload would serve the cached first one."""
    import os
    from msight_agent.agent import state as state_mod
    cfg = tmp_path / "config.py"
    monkeypatch.setattr(state_mod, "CONFIG_PATH", cfg)
    cfg.write_text("WORKFLOW_STATE = {}\n")
    state_mod.WorkflowState(workflow_name="msight_pipeline", turns_since_reset=0).save()
    first = os.stat(cfg).st_mtime
    state_mod.WorkflowState(workflow_name="msight_pipeline", turns_since_reset=1).save()
    os.utime(cfg, (first, first))   # same second, same size: what defeated the bytecode check
    assert state_mod.WorkflowState.load().turns_since_reset == 1
