"""New test suite dialog shared by Game room and Agent_learning."""
from pathlib import Path

from rich.text import Text
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Select, SelectionList

import backend
from prompt_library import effective_prompt, load_prompt_library


class SuitePicker(ModalScreen):
    BINDINGS = [("escape", "cancel", "Cancel")]
    DEFAULT_CSS = """
    SuitePicker { align: center middle; }
    SuitePicker #suite { width: 96%; max-width: 100; height: 96%; padding: 0 2; background: $surface; border: round $accent; }
    SuitePicker #suite-title { text-style: bold; color: $accent; }
    SuitePicker Horizontal { height: 3; align-vertical: middle; }
    SuitePicker #suite-mode { width: 20; }
    SuitePicker Select { width: 1fr; }
    SuitePicker SelectionList { height: 1fr; }
    SuitePicker Button { margin-right: 1; min-width: 10; }
    SuitePicker #suite-count { width: 1fr; }
    """

    def __init__(self, listing, live, chosen=None):
        super().__init__()
        self.listing = listing
        self.rows = load_prompt_library()
        self.available = []
        self.models = []
        self.initial = 0
        for i, (provider, model) in enumerate(listing):
            running = provider == "mlx" and model in live
            label = f"{Path(model).name} · {provider.upper()}"
            if provider == "mlx" and backend.mlx_cluster_endpoint(model):
                label += " · M5" if backend.mlx_m5_only(model) else " · Two Macs"
            if running:
                label += " ● running"
            if model == chosen or (running and not chosen):
                self.initial = i
            self.models.append((Text(label), i))

    def compose(self):
        with Vertical(id="suite"):
            yield Label("New test suite    ·    Six games per batch    ·    Up to three corrections", id="suite-title")
            with Horizontal():
                yield Select(self.models, value=self.initial, allow_blank=False, id="suite-model")
                yield Select([("800png", "p800"), ("Regular HTML", "regular")],
                             value="p800", allow_blank=False, id="suite-mode")
            with Horizontal():
                yield Button("All", id="suite-all")
                yield Button("Clear", id="suite-clear")
                yield Label(id="suite-count")
            yield SelectionList(id="suite-games")
            with Horizontal():
                yield Button("Start suite", variant="success", id="suite-start")
                yield Button("Cancel", id="suite-cancel")
                yield Label("↑ ↓ move    Space select    Tab next")

    def on_mount(self):
        self.show_games()
        self.query_one("#suite-model").focus()

    def on_select_changed(self, event):
        if event.select.id == "suite-mode":
            self.show_games()

    def show_games(self):
        games = self.query_one(SelectionList)
        mode = self.query_one("#suite-mode", Select).value
        selected = set(games.selected)
        select_all = len(selected) == len(self.available)
        self.available = [r for r in self.rows if effective_prompt(r, p800_mode=mode == "p800")]
        games.clear_options()
        games.add_options([
            (Text(f"{r['n']:2}   {r['title']}"), r["n"], select_all or r["n"] in selected)
            for r in self.available
        ])
        games.highlighted = 0 if self.available else None
        self.update_count()

    def update_count(self):
        count = len(self.query_one(SelectionList).selected)
        self.query_one("#suite-count", Label).update(f"{count} of {len(self.available)} games")
        self.query_one("#suite-start", Button).disabled = not count

    def on_selection_list_selected_changed(self):
        self.update_count()

    def action_cancel(self):
        self.dismiss(None)

    def on_button_pressed(self, event):
        event.stop()
        games = self.query_one(SelectionList)
        if event.button.id == "suite-start":
            selected = set(games.selected)
            provider, model = self.listing[self.query_one("#suite-model", Select).value]
            self.dismiss((provider, model, self.query_one("#suite-mode", Select).value,
                          [r for r in self.available if r["n"] in selected]))
        elif event.button.id == "suite-cancel":
            self.action_cancel()
        else:
            games.select_all() if event.button.id == "suite-all" else games.deselect_all()
            games.focus()
