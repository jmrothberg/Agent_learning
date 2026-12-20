import asyncio
from unittest.mock import patch

import chat


def test_popup_paste_replaces_selection_once_and_restores_focus():
    async def run():
        app = chat.CodingBoxApp()
        with patch.object(chat.CodingBoxApp, "on_mount"), patch.object(
            app, "_read_system_clipboard_text", return_value="hello\nworld"
        ) as read:
            async with app.run_test(size=(100, 32)) as pilot:
                inp = app.query_one("#user-input")
                inp.value = "original"
                inp.action_select_all()
                await pilot.click(inp, offset=(5, 1), button=3)
                await pilot.pause()
                await pilot.click("#context-menu-list", offset=(4, 2))
                await pilot.pause()
                assert inp.value == "hello world"
                assert app.focused is inp
                assert app._context_menu is None
                read.assert_called_once()

    asyncio.run(run())
