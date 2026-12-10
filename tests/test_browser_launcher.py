import json

from scripts import browser_launcher as launcher


def test_republish_from_another_checkout_preserves_the_catalog(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "memory").mkdir(parents=True)
    (repo / "memory/prompt_library.jsonl").write_text('{"n":1,"name":"runner","title":"Runner"}\n')
    (repo / "goodgame/800png").mkdir(parents=True)
    (repo / "goodgame/browser-reviews.json").write_text(json.dumps({"revision": {"status": "green", "note": "All controls passed."}}))
    monkeypatch.setattr(launcher, "ROOT", repo)
    games = tmp_path / "pages/games"
    games.mkdir(parents=True)
    for folder in ("regular", "800png"):
        (games.parent / folder).mkdir()
        (games.parent / folder / "index.html").write_text("<p>Collection</p>")
    games.joinpath("index.html").write_text('<h1>Play Coding Box games</h1><li><a href="old/game.html">Old Runner</a></li>')
    regular = launcher.entry("yellow", "Controls unconfirmed.", "old/game.html")
    p800 = launcher.entry("green", "All controls passed.", "p800-saved/runner/revision.html", "revision")
    games.joinpath("launcher.json").write_text(json.dumps([dict(n=1, regular=regular, p800=p800)]))
    assert launcher.stage_launcher(games) == 1
    first = games.joinpath("launcher.json").read_bytes()
    assert launcher.stage_launcher(games) == 1
    assert games.joinpath("launcher.json").read_bytes() == first
    row, = json.loads(first)
    assert row["regular"]["label"] == "Old Runner" and row["p800"] == p800
    assert 'data-start="2"' in (games.parent / "800png/index.html").read_text()
    assert 'data-start="1"' in (games.parent / "regular/index.html").read_text()
    assert (games.parent / "800png/storage.html").read_text() == "<p>Collection</p>"


def test_green_regular_rating_requires_matching_game_bytes(tmp_path):
    folder = tmp_path / "games/round"
    (folder / "traces").mkdir(parents=True)
    snap = folder / "snapshots/game__run_001/iter_01.html"
    snap.parent.mkdir(parents=True)
    game = folder / "game.best.html"
    game.write_text("first build")
    snap.write_text("first build")
    report = dict(kind="iter_summary", ok=True, iteration=1, probes_total=2, probes_passed=2, action_frame_captured=True)
    (folder / "traces/game__run_001.jsonl").write_text(json.dumps(report) + "\n")
    first = launcher.regular_result("round/game.best.html", tmp_path, None)
    assert first["status"] == "yellow"
    rows = [{"regular": first}]
    reviews = {first["revision"]: {"status": "green", "note": "Turning revealed the side corridor."}}
    launcher.apply_player_reviews(rows, reviews)
    assert first["status"] == "green"
    game.write_text("different build")
    rows[0]["regular"] = launcher.regular_result("round/game.best.html", tmp_path, first)
    launcher.apply_player_reviews(rows, reviews)
    assert rows[0]["regular"]["status"] == "yellow"


def test_flat_scene_keeps_its_own_link_and_offers_the_reviewed_alternative():
    weak = launcher.entry("green", "All inputs passed.", "flat.html", "flat-revision")
    solid = launcher.entry("yellow", "Startup verified.", "corridor.html", "corridor-revision")
    rows = [dict(n=1, title="First campaign", p800=weak), dict(n=2, title="Second campaign", p800=solid)]
    reviews = {"flat-revision": dict(status="yellow", note="The side walls stay fixed.", alternative=2)}
    launcher.apply_player_reviews(rows, reviews)
    assert weak["href"] == "flat.html" and weak["status"] == "yellow"
    assert weak["alternative"] == {"title": "Second campaign", "href": "corridor.html"}
    weak.update(revision="new-revision", status="green")
    launcher.apply_player_reviews(rows, reviews)
    assert weak["status"] == "yellow" and "alternative" not in weak
