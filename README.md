# Coding Box

Coding Box turns written requests into playable HTML games. It writes the game, checks it in Chromium, and applies your corrections. It supports local MLX and Ollama models and configured cloud backends.

## Run it

```sh
./scripts/setup.sh
.venv/bin/python chat.py
```

Run setup once to install the Python environment and Chromium. Open `chat.py`, use `/list` and `/model` to pick a model, then enter a game idea or choose a canned prompt with `/games`. WAIT mode lets you review each pass. Generated games and traces go into the local `games/` folder.

### Build targets

| Command | Output |
| --- | --- |
| `/media on` | Browser game with any generated media beside it |
| `/640` | Single 640×480 HTML file for JMR V1 |
| `/640png` | JMR V1 HTML file with numbered `STEM-N.png` sprite sheets |

Choose the target before starting a game. Use `/help 640` for details and verify hardware builds on the JMR V1.

### Two-Mac models

Choose **GLM-5.3-MLX-8bit** or **DeepSeek-V4.1-Flash-1017-Lossless** from the same picker. The main Mac runs chat and Chromium and starts the worker over SSH. Both Macs calculate each response together over Thunderbolt RDMA. Each has a local copy of the weights. The first request can take longer while they load.

The [two-Mac guide](scripts/GLM_CLUSTER.md) explains the cable settings, private local configuration, startup, and how to shut it off or reset it.

## Repository map

| Location | Contents |
| --- | --- |
| [chat.py](chat.py), [coder.py](coder.py) | Interactive terminal app and command-line runner |
| [agent.py](agent.py), [backend.py](backend.py), [tools.py](tools.py) | Game-building loop, model routing, and Chromium checks |
| [scripts/](scripts/), [tests/](tests/), [eval/](eval/) | Setup and maintenance, automated checks, and model evaluations |
| [memory/](memory/) | Canned prompts, reusable game guidance, and starter templates |
| [goodgame/](goodgame/), [converted_640/](converted_640/) | Playable samples and examples for JMR V1 |
| [training/](training/) | Optional fine-tuning tools, datasets, and checkpoint guidance |
| [_asset_cache/](_asset_cache/), [_sound_cache/](_sound_cache/) | Reusable images and sounds |
| [traces/](traces/) | Selected debugging logs |

See the [development guide](DEV.md) and [testing guide](TEST.md) for contributor commands.
