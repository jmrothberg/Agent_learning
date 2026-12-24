"""Publish the tested site and refresh Agent_learning's existing games directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

game = Path(__file__).resolve().parent
sys.path.insert(0, str(game.parents[2] / 'scripts'))
from submit_game import Publication, ROOT, publish_pages, render_launcher

if __name__ == '__main__':
    item = dict(id='jmrs-colossal-cave', title="JMR's colossal cave", number=68, kind='regular', entry='index.html')
    with TemporaryDirectory() as temp:
        pages = Publication(ROOT, 'gh-pages', Path(temp) / 'pages')
        url = publish_pages(pages, item, game / 'site')
        catalog = pages.folder / 'games'
        rows = json.loads((catalog / 'launcher.json').read_text())
        row = next(r for r in rows if r.get('slug') == item['id'])
        row['regular'].update(status='green', note='Open Adventure 1.12 in 3D. Optional local AI dialogue.')
        render_launcher(catalog, rows)
        pages.commit("Publish " + item['title'], 'games/index.html', 'games/launcher.json',
                     'regular/index.html', '800png/index.html')
        print(url, flush=True)
        pages.push()
        print(pages.revision)
