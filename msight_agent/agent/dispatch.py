import json
import logging

from fastmcp import Client

from msight_agent.agent.guards import block_hint, confirmation_question, destructive_allowed
from msight_agent.agent.routing import (
    Sentinels, HardStop, Injection, FallThrough, ToolRouting, WRITE_TOOLS,
    error_text, format_reply, tool_status, unwrap_tool_output, TOOL_STATUS_MESSAGES,
)
from msight_agent.auto_labeling.handlers import AutoLabelingHandlers, user_texts
from msight_agent.msight.handlers import MsightPipelineHandlers
from msight_agent.agent.state import (
    WorkflowState, AutoLabelingPhase, WORKFLOW_SPECS, validate_tool_input,
)
from msight_agent.shared.mcp_connection import MCPCallInterrupted, MCPUnavailable
from msight_agent.shared.progress_relay import clear_active_progress_cb, set_active_progress_cb


class ChatPipeline(AutoLabelingHandlers, MsightPipelineHandlers):
    """
    Everything between the HTTP endpoint and the MCP tools.

    Invariant: _dispatch appends every tool result to `messages` immediately,
    so no tool_call_id is ever left without a result. Workflow-specific
    handlers live in the msight/ and auto_labeling/ handler mixins.
    """

    def __init__(self, mcp_client: Client, llm):
        self.mcp_client = mcp_client
        self.llm = llm

        self.state: WorkflowState = WorkflowState()

        # MCP tools write these directly to WORKFLOWS in config.py, not to WorkflowState.
        self.auto_labeling_cache = {
            "mode": ["inference"],
            "epochs": 10,
            "early_stop_patience": 5,
            "early_stop_threshold": 0,
            "learning_rate": 5e-5,
            "weight_decay": 0.0001,
            "max_grad_norm": 0.01,
        }
        self._progress_cb = None  # async (event_type: str, data: dict) -> None
        self._user_texts: list[str] = []  # set by run(); read by the provenance guards
        self._last_assistant_text = ""  # the reply the current user message answers
        # Lets Demo start inject a fallback intro if send_intro was skipped.
        self._intro_sent_this_turn = False
        # Any WRITE_TOOLS success this turn drops send_reply's source tag.
        self.write_succeeded_this_turn = False

    def _set_flag_if_ok(
        self,
        result: str,
        error_sentinels: list[str],
        state_setter,
    ) -> "HardStop | None":
        """Run `state_setter` and save state unless `result` contains an error sentinel (then HardStop)."""
        if error_sentinels and any(s in result for s in error_sentinels):
            err = error_text(result)
            return HardStop(err)
        state_setter()
        self.state.save()
        return None

    async def _call_tool_with_progress(self, mcp_client, tool_name: str, args: dict):
        """call_tool with the tool's ctx.log() lines relayed to this turn's stream."""
        if self._progress_cb:
            set_active_progress_cb(self._progress_cb)
        try:
            return await mcp_client.call_tool(tool_name, args)
        finally:
            if self._progress_cb:
                clear_active_progress_cb()

    async def _emit_raw_logs(self, result: str, fn_args: dict, progress_cb) -> None:
        """Stream get_msight_logs output to the frontend verbatim before the summary."""
        try:
            parsed = json.loads(result)
        except (json.JSONDecodeError, TypeError):
            return
        if parsed.get("status") != "ok" or not parsed.get("logs"):
            return
        await progress_cb("raw_logs", {
            "service": fn_args.get("service") or "all services",
            "text": parsed["logs"],
        })

    async def run(self, tool_calls: list, messages: list, progress_cb=None) -> tuple[list, str | None]:
        """Process all tool calls for one request. Reloads WorkflowState from config.py each call."""
        self.state = WorkflowState.load()
        self._progress_cb = progress_cb
        self._user_texts = user_texts(messages)
        self._last_assistant_text = next(
            (m.get("content") or "" for m in reversed(messages)
             if m.get("role") == "assistant" and isinstance(m.get("content"), str) and m.get("content")), "")

        # Sync caches from WORKFLOWS so displayed values reflect prior-request changes.
        try:
            import config.config as _cfg
            _wf = _cfg.WORKFLOWS
            al_wf = _wf.get("auto_labeling", {})
            for k in ("mode", "epochs", "early_stop_patience", "early_stop_threshold",
                      "learning_rate", "weight_decay", "max_grad_norm"):
                if k in al_wf:
                    self.auto_labeling_cache[k] = al_wf[k]
        except Exception:
            pass

        tool_results = []
        all_routings: list[list[ToolRouting]] = []
        logging.warning(
            f"[PIPELINE] Processing {len(tool_calls)} tool call(s): "
            f"{[c.function.name for c in tool_calls]}"
        )

        mcp_client = self.mcp_client
        for call in tool_calls:
            fn_name = call.function.name

            try:
                fn_args = json.loads(call.function.arguments)
            except json.JSONDecodeError:
                fn_args = {}

            ok, err, fn_args = validate_tool_input(fn_name, fn_args)
            if not ok:
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": fn_name,
                    "content": err,
                })
                tool_results.append({
                    "tool_call_id": call.id,
                    "name": fn_name,
                    "fn_args": fn_args,
                    "result": err,
                    "failed": True,
                })
                all_routings.append([FallThrough()])
                logging.warning(f"[PIPELINE] Tool input validation failed for {fn_name}: {err}")
                continue

            result, routings, failed = await self._dispatch(
                fn_name, fn_args, call, mcp_client, messages, progress_cb
            )
            if fn_name == "get_msight_logs" and progress_cb:
                await self._emit_raw_logs(result, fn_args, progress_cb)
            call_failed = failed or tool_status(result) == "error"
            if fn_name in WRITE_TOOLS and not call_failed:
                self.write_succeeded_this_turn = True
            tool_results.append({
                "tool_call_id": call.id,
                "name": fn_name,
                "fn_args": fn_args,
                "result": result,
                "failed": call_failed,
            })
            all_routings.append(routings)

        # Workflow reset wipes dataset_confirmed; re-apply if both fired in the same batch.
        workflow_reset_this_batch = any(
            r["name"] in ("select_workflow", "switch_workflow")
            for r in tool_results
        )
        dataset_set_this_batch = next(
            (r for r in tool_results if r["name"] == "set_selected_dataset"), None
        )
        if (
            workflow_reset_this_batch
            and dataset_set_this_batch
            and Sentinels.DATASET_NOT_FOUND not in unwrap_tool_output(
                dataset_set_this_batch.get("result", "")
            )
        ):
            dataset_name = dataset_set_this_batch.get("fn_args", {}).get("dataset_name", "")
            if dataset_name and not self.state.dataset_confirmed:
                logging.warning(
                    f"[PIPELINE] Re-applying dataset confirmation for '{dataset_name}' "
                    f"after workflow reset in same batch"
                )
                self.state.dataset_name = dataset_name
                self.state.dataset_confirmed = True
                self.state.save()

        early_reply = self._orchestrate(all_routings, messages)
        return tool_results, early_reply

    async def _dispatch(
        self, fn_name, fn_args, call, mcp_client, messages, progress_cb=None
    ) -> tuple[str, list[ToolRouting], bool]:
        """Execute one tool call and append its result; returns whether it raised."""
        if progress_cb and fn_name not in ("send_reply", "send_intro"):
            status = TOOL_STATUS_MESSAGES.get(fn_name, f"Running {fn_name.replace('_', ' ')}...")
            await progress_cb("status", {"message": status})

        failed = False
        current = self._user_texts[-1] if self._user_texts else ""
        if not destructive_allowed(fn_name, fn_args, current, self._last_assistant_text):
            logging.warning(f"[PIPELINE] {fn_name}({fn_args}) BLOCKED — the user didn't ask for it")
            question = confirmation_question(fn_name, fn_args)
            result = json.dumps({"status": "error", "message": f"Not run: the user didn't ask for {fn_name}."})
            routings = [Injection(
                f"{fn_name} was blocked: the user's current message doesn't ask for it, and destructive "
                f"actions are never a way to recover from another tool's error. Do NOT call it again this "
                f"turn. If it would help, ask the user to confirm first, naming exactly what happens -- "
                f"e.g. \"{question}\" -- and only call it after they agree." + block_hint(fn_name, fn_args, current)
            )]
            messages.append({"role": "tool", "tool_call_id": call.id, "name": fn_name, "content": result})
            return result, routings, False

        try:
            handlers = self._build_dispatch_table(fn_name, fn_args, mcp_client, messages, progress_cb)
            handler = handlers.get(fn_name)
            if handler is not None:
                result, routings = await handler()
            else:
                logging.warning(f"[PIPELINE] Calling MCP tool: {fn_name} with args: {fn_args}")
                result = unwrap_tool_output(await mcp_client.call_tool(fn_name, fn_args))
                routings = [FallThrough()]

        except MCPUnavailable:
            logging.warning(f"[PIPELINE] {fn_name}: MCP server unreachable")
            result = json.dumps({"status": "error", "message": "The MSight backend (MCP server) isn't reachable."})
            routings = [HardStop(
                "I can't reach the MSight backend right now (the MCP server on port 8000), so I "
                "couldn't do that. Please check that mcp_server is running, then try again."
            )]
            failed = True
        except MCPCallInterrupted:
            logging.warning(f"[PIPELINE] {fn_name}: connection dropped mid-call (reconnected)")
            result = json.dumps({"status": "error", "message": (
                f"The connection to the MSight backend dropped while {fn_name} was running, so it may "
                f"or may not have completed. The connection is back.")})
            routings = [Injection(
                f"{fn_name} was interrupted by a dropped connection and may have partly run. Do NOT "
                f"repeat it blindly: call get_msight_status first to see what actually happened, "
                f"then tell the user."
            )]
            failed = True
        except Exception as e:
            # Some transport errors have an empty message; never hand the model a blank result.
            err_str = str(e) or type(e).__name__
            if "WORKFLOW_STATE" in err_str or "WorkflowState" in err_str or "config.py" in err_str:
                logging.warning(f"[PIPELINE] State save failed in {fn_name}: {e}")
                result = f"STATE_SAVE_ERROR: {err_str}"
                routings = [HardStop(
                    "Failed to save session state. Please try your last action again. "
                    "If the problem persists, try restarting the server."
                )]
            else:
                logging.warning(f"[PIPELINE] Exception in {fn_name}: {e}")
                result = err_str
                routings = [FallThrough()]
                failed = True

        messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "name": fn_name,
            "content": result,
        })
        return result, routings, failed

    def _build_dispatch_table(self, fn_name, fn_args, mcp_client, messages, progress_cb):
        """Tool name -> zero-arg async handler for this call. Register new tools here."""
        return {
            "send_reply": lambda: self._handle_send_reply(fn_args),
            "send_intro": lambda: self._handle_send_intro(fn_args, progress_cb),
            "confirm_export": lambda: self._handle_confirm_export(),
            "confirm_run": lambda: self._handle_confirm_run(),
            "select_msight_mode": lambda: self._handle_select_msight_mode(fn_args),
            "select_workflow": lambda: self._handle_select_or_switch_workflow(fn_name, fn_args, mcp_client),
            "switch_workflow": lambda: self._handle_select_or_switch_workflow(fn_name, fn_args, mcp_client),
            "set_selected_dataset": lambda: self._handle_set_selected_dataset(fn_args, mcp_client),
            "list_model_sources_and_models": lambda: self._handle_list_model_sources_and_models(
                fn_args, mcp_client
            ),
            "configure_auto_labeling": lambda: self._handle_configure_auto_labeling_gated(fn_args, mcp_client),
            "set_auto_labeling_hyperparams": lambda: self._handle_set_auto_labeling_hyperparams(
                fn_args, mcp_client
            ),
            "set_msight_localization_config": lambda: self._handle_set_msight_localization_config(
                fn_args, mcp_client
            ),
            "export_to_cvat": lambda: self._handle_export_to_cvat(fn_args, mcp_client),
            "run_auto_labeling": lambda: self._dispatch_run_auto_labeling(fn_args, mcp_client, progress_cb),
            "import_from_cvat": lambda: self._handle_import_from_cvat(fn_args, mcp_client),
            "get_labeling_backend": lambda: self._handle_get_labeling_backend(fn_args, mcp_client),
            "set_labeling_path": lambda: self._handle_set_labeling_path(fn_args),
            "set_labeling_backend": lambda: self._handle_set_labeling_backend(fn_args, mcp_client),
            "export_to_label_studio": lambda: self._handle_export_to_label_studio(fn_args, mcp_client),
            "import_from_label_studio": lambda: self._handle_import_from_label_studio(fn_args, mcp_client),
            "launch_voxel51_session": lambda: self._handle_launch_voxel51(fn_args, mcp_client),
            "reset_workflow_state": lambda: self._handle_reset_workflow_state(mcp_client),
            "start_msight_pipeline": lambda: self._handle_start_msight_pipeline(fn_args, mcp_client),
            "stop_msight_pipeline": lambda: self._handle_stop_msight_pipeline(fn_args, mcp_client),
            "start_msight_recording": lambda: self._handle_msight_record_archive(fn_name, fn_args, mcp_client),
            "start_msight_archiving": lambda: self._handle_msight_record_archive(fn_name, fn_args, mcp_client),
            "stop_msight_recording": lambda: self._handle_msight_record_archive(fn_name, fn_args, mcp_client),
            "stop_msight_archiving": lambda: self._handle_msight_record_archive(fn_name, fn_args, mcp_client),
        }

    async def _handle_send_reply(self, fn_args: dict) -> tuple[str, list[ToolRouting]]:
        source = None if self.write_succeeded_this_turn else fn_args.get("source")
        return format_reply(fn_args.get("message", ""), source), [FallThrough()]

    async def _handle_select_or_switch_workflow(
        self, fn_name: str, fn_args: dict, mcp_client
    ) -> tuple[str, list[ToolRouting]]:
        """Reset state for the target workflow, then call the MCP tool."""
        workflow_name = fn_args.get("workflow_name", "")

        if fn_name == "switch_workflow" and workflow_name:
            al = self.state.auto_labeling
            spec = WORKFLOW_SPECS.get(workflow_name)
            same_workflow = workflow_name == self.state.workflow_name

            # Same workflow, dataset not confirmed yet: avoid a dataset-list loop.
            dataset_list_loop = (
                same_workflow and spec is not None and spec.requires_dataset
                and not self.state.dataset_confirmed
            )
            # Re-selecting an active non-dataset workflow is a no-op, not a reset.
            same_workflow_no_restart_path = (
                same_workflow and spec is not None and not spec.requires_dataset
            )

            if dataset_list_loop:
                logging.warning(
                    f"[PIPELINE] switch_workflow: '{workflow_name}' already active "
                    f"with no dataset confirmed — no-op to prevent loop"
                )
                result = (
                    f"SWITCH_NOOP: Workflow '{workflow_name}' is already active "
                    f"and awaiting dataset selection. "
                    f"Call set_selected_dataset with the user's dataset name."
                )
                return result, [Injection(
                    f"The workflow '{workflow_name}' is already active and no dataset "
                    f"has been confirmed yet. If the user provided a dataset name, call "
                    f"set_selected_dataset(dataset_name=<name>) immediately. "
                    f"Do NOT call switch_workflow again."
                )]

            if same_workflow_no_restart_path:
                logging.warning(
                    f"[PIPELINE] switch_workflow: '{workflow_name}' already active "
                    f"and has no dataset step — no-op instead of resetting"
                )
                result = f"SWITCH_NOOP: Workflow '{workflow_name}' is already active."
                return result, [Injection(
                    f"The workflow '{workflow_name}' is already active. switch_workflow "
                    f"and reset_workflow_state must NOT be called just to continue within "
                    f"it — respond via send_reply using that workflow's own guidance and "
                    f"tools instead."
                )]

            locked = al and al.phase in (AutoLabelingPhase.ANNOTATING, AutoLabelingPhase.TRAINING)
            if locked and not fn_args.get("confirm_restart"):
                action = "annotation export" if al.phase == AutoLabelingPhase.ANNOTATING else "auto-labeling run"
                logging.warning(
                    f"[PIPELINE] switch_workflow blocked: phase={al.phase!r}"
                )
                result = (
                    f"SWITCH_LOCKED: Cannot reconfigure mid-{action}. "
                    f"Parameters are locked until the import step completes. "
                    f"If the user explicitly wants to discard all progress and restart "
                    f"from scratch, confirm with them first, then call switch_workflow "
                    f"again with confirm_restart=true."
                )
                # The reply becomes an assistant turn in the browser's history, so it must
                # name no tool (it read as a standing order and fired turns later) and must
                # not be a yes/no question (a bare "yes" would discard everything).
                return result, [HardStop(
                    f"The workflow is locked while the {action} is in progress, so I "
                    f"cannot change its settings until the labels are imported. If you "
                    f"would rather discard all progress and start over from scratch, "
                    f"tell me and I will confirm with you first."
                )]

            logging.warning(f"[PIPELINE] switch_workflow full-reset: '{workflow_name}'")

        calibration_note = ""
        if workflow_name:
            self.state = self.state.reset_for_workflow(workflow_name)
            calibration_note = self._maybe_reset_msight_calibration(workflow_name)
        else:
            # Keeps the conversation's history budget, like reset_for_workflow.
            self.state = WorkflowState(turns_since_reset=self.state.turns_since_reset)
            self.state.save()
        result = unwrap_tool_output(await mcp_client.call_tool(fn_name, fn_args)) + calibration_note
        return result, [await self._post_workflow_select_routing(workflow_name)]

    async def _post_workflow_select_routing(self, workflow_name: str) -> ToolRouting:
        """After workflow selection: list datasets if required, else fall through."""
        spec = WORKFLOW_SPECS.get(workflow_name)
        if spec and not spec.requires_dataset:
            return FallThrough()
        return HardStop(await self._fetch_and_return_dataset_list())

    async def _handle_send_intro(self, fn_args: dict, progress_cb) -> tuple[str, list[ToolRouting]]:
        """Emit an "intro" SSE message without ending the turn (unlike send_reply)."""
        message = fn_args.get("message", "")
        if progress_cb:
            await progress_cb("intro", {"message": message})
        self._intro_sent_this_turn = True
        return message, [FallThrough()]

    async def _handle_confirm_run(self) -> tuple[str, list[ToolRouting]]:
        """Route confirm_run to the active workflow's handler."""
        if self.state.workflow_name == "msight_pipeline":
            return await self._handle_confirm_msight_run()
        return await self._handle_confirm_auto_labeling_run()

    async def _handle_reset_workflow_state(self, mcp_client) -> tuple[str, list[ToolRouting]]:
        result = unwrap_tool_output(await mcp_client.call_tool("reset_workflow_state", {}))
        self.state = WorkflowState()
        self.state.save()
        logging.warning("[PIPELINE] reset_workflow_state: local state cleared and saved")
        # Resetting the chat session doesn't stop anything; say so rather than leave it silent.
        reply = result
        if running := await self._running_msight_nodes():
            reply += (f"\n\nNote: the MSight pipeline nodes are still running ({', '.join(running)}). "
                      f"Say \"stop the pipeline\" or \"remove all the nodes\" if you want them stopped.")
        return result, [HardStop(reply)]

    async def _running_msight_nodes(self) -> list[str]:
        try:
            from msight_agent.msight.runtime.control_plane import get_control_plane
            from msight_agent.msight.runtime.paths import get_msight_path
            if get_msight_path()[1]:
                return []
            return await get_control_plane().live_node_names()
        except Exception as e:
            logging.warning(f"[PIPELINE] Could not list running MSight nodes: {e}")
            return []

    def _orchestrate(self, all_routings: list[list], messages: list) -> str | None:
        """Two-pass: inject all context first, then return last HardStop."""
        if self.state.dataset_confirmed and self.state.dataset_name:
            messages.append({
                "role": "system",
                "content": f"CURRENT_DATASET: {self.state.dataset_name}",
            })

        for routings in all_routings:
            for item in routings:
                if isinstance(item, Injection):
                    messages.append({"role": "system", "content": item.message})

        last_stop: str | None = None
        for routings in all_routings:
            for item in routings:
                if isinstance(item, HardStop):
                    last_stop = item.reply
        return last_stop

    async def _fetch_and_return_dataset_list(self) -> str:
        """Fetch and format the dataset list for display after a workflow switch."""
        try:
            raw = unwrap_tool_output(await self.mcp_client.call_tool("list_datasets", {}))
        except Exception as e:
            return f"Workflow switched. Could not fetch datasets: {e}"
        try:
            datasets = json.loads(raw)
            if isinstance(datasets, list):
                raw = "\n".join(f"{i + 1}. {name}" for i, name in enumerate(datasets))
        except Exception:
            pass
        return (
            f"Here are the available datasets:\n\n{raw}\n\n"
            "Which dataset would you like to use? If you'd like to use your own "
            "dataset, please use the **data ingestion window** on the right to "
            "upload it first (supported formats: raw images, videos, COCO, YOLO, "
            "CVAT-xml)."
        )
