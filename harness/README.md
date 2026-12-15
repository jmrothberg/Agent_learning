# Harness files

These shortcuts point to the live source. Start from the repository root with `.venv/bin/python chat.py`.

| Task | Files |
|---|---|
| Chat commands and help | [chat.py](../chat.py), [tui_help.py](../tui_help.py) |
| Planning, retries and snapshots | [agent.py](../agent.py), [agent_stream.py](../agent_stream.py), [durable_files.py](../durable_files.py) |
| Model connection and streaming | [backend.py](../backend.py), [ollama_io.py](../ollama_io.py) |
| Media scheduling | [agent_assets.py](../agent_assets.py), [gpu_status.py](../gpu_status.py) |
| Browser and board evaluation | [tools.py](../tools.py), [campaign_review.py](../campaign_review.py), [p800.py](../p800.py) |
| Game tool selection and evidence | [game_guidance.py](../game_guidance.py), [studio_workflow.py](../studio_workflow.py) |
| Interactive progress and recovery | [session_progress.py](../session_progress.py) |
| Streaming and recovery tests | [test_repetition.py](../tests/test_repetition.py), [test_mlx_stall_activity.py](../tests/test_mlx_stall_activity.py), [test_durable_session.py](../tests/test_durable_session.py) |

See [Recover saved work](../README.md#recover-saved-work) for the commands to use after an interruption.
