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


def test_dropped_folder_then_prompt_and_feedback(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import document_refs

    folder = tmp_path / "Level  plans"
    folder.mkdir()
    (folder / "rules.md").write_text("Gather three shells.")
    more = tmp_path / "Act Two.txt"
    more.write_text("Meet the diver.")
    async def run():
        app = chat.CodingBoxApp()
        async def begin(goal):
            assert goal == "Build a reef game"
            app.agent = SimpleNamespace(add_user_feedback=Mock(), _pending_feedback=[])
            app._use_documents()
        with patch.object(chat.CodingBoxApp, "on_mount"), patch.object(app, "_start_session", begin), \
             patch.object(app, "_update_status"), patch.object(app, "_save_progress"), patch.object(app, "_log"):
            async with app.run_test(size=(100, 32)) as pilot:
                inp = app.query_one("#user-input")
                inp.focus()
                inp.paste_flattened_text(str(folder).replace(" ", "\\ ") + " ")
                await pilot.press("enter")
                assert app._pending_documents and app.agent is None
                inp.value = "Build a reef game"
                await pilot.press("enter")
                assert "Gather three shells" in document_refs.preview(app.agent)
                assert not app._pending_documents
                app._session_done = False
                inp.value = f"Use '{more}' for the final act"
                await pilot.press("enter")
                app.agent.add_user_feedback.assert_called_once_with('Use attachment "Act Two.txt" for the final act')
                assert "Meet the diver" in document_refs.preview(app.agent)
                inp.value = "/docs clear"
                await pilot.press("enter")
                assert not document_refs.files(app.agent)
                app.agent = None
    asyncio.run(run())


def test_shell_paths_and_scoped_documents(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import document_refs as docs
    import pytest
    folder = tmp_path / "Rules & maps"
    folder.mkdir()
    child = folder / "levels"
    child.mkdir()
    file = child / "Act One.md"
    file.write_text("a" * 6800 + "end")
    (folder / ".env").write_text("hidden")
    (folder / "credentials.json").write_text("secret")
    (folder / "link.md").symlink_to(file)
    (folder / ".git").mkdir()
    (folder / ".git/log.txt").write_text("ignored")
    monkeypatch.setenv("HOME", str(tmp_path))
    for token in (str(folder), str(folder).replace(" ", "\\ ").replace("&", "\\&"),
                  folder.as_uri(), f'"{folder}"', "'~/Rules & maps'"):
        assert docs.split_paths(f"/new Use {token} please") == ('/new Use attachment "Rules & maps" please', [folder])
    assert docs.split_paths(f"{file.as_uri()} '{folder}'") == ("", [file, folder])
    paths = docs.collect([folder], {})
    assert list(paths) == ["Rules & maps/levels/Act One.md"]
    agent = SimpleNamespace(_document_paths=paths)
    name = docs.read(agent)["files"][0]
    first = docs.read(agent, file=name)
    rest = docs.read(agent, file=name, offset=first["next_offset"])
    assert first["text"] + rest["text"] == file.read_text()
    with pytest.raises(ValueError):
        docs.read(agent, file="../rules.txt")
    file.unlink()
    file.symlink_to(folder / "credentials.json")
    with pytest.raises(ValueError):
        docs.read(agent, file=name)


def test_word_document_and_pdf(tmp_path):
    from docx import Document
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    import document_refs as docs
    word = tmp_path / "design.docx"
    doc = Document()
    doc.add_paragraph("One player")
    doc.add_table(rows=1, cols=1).cell(0,0).text = "Three gates"
    doc.save(word)
    assert docs.extract(word) == "One player\nThree gates"
    pdf = tmp_path / "rules.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 20 220 Td (Win the race) Tj ET")
    page[NameObject("/Contents")] = content
    writer.write(pdf)
    assert "Win the race" in docs.extract(pdf)


def test_textedit_and_libreoffice_attachments(tmp_path):
    from zipfile import ZipFile
    import document_refs as docs
    rtf = tmp_path / "Draft.rtf"
    rtf.write_text(r"{\rtf1\ansi Golden gate}")
    assert "Golden gate" in docs.extract(rtf)
    odt = tmp_path / "Story.odt"
    with ZipFile(odt, "w") as archive:
        archive.writestr("content.xml", '<text:p xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">Sea <text:span>captain</text:span></text:p>')
    assert docs.extract(odt) == "Sea captain"
