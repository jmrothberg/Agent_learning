# P800 compiler and KU5P compatibility

Use the [matching FPGA release](https://github.com/jmrothberg/JMR-JS-CSS-FPGA-COMPUTER/blob/main/README.md) with bitstream `0365efa5…` and resident Toolbox `8e0e8657`. Keep an existing matching bitstream. A game-only update needs the program and its associated files.

| Build path | Source to author |
|---|---|
| Agent_learning `/800png` or FPGA host F8 **Host file** | Ordinary inline scripts with all eight native typed arrays, numeric helpers, exceptions and HyperRAM allocations. The [language guide](../p800_runtime/P800.md#javascript-by-script-block) lists exact names, budget limits and examples. |
| Optional `data-ku5p-logic` block | Use `"use ku5p 1";` for spread, destructuring, methods, `Set` and collection callbacks. This frontend accepts six packed types. Use ordinary code for native views, `set`, `Int8Array` and `Float64Array`. |
| Finder **Compile** on microSD | Supports ordinary native math and a narrower source subset. The staged Finder compiler can omit raw exception instructions. Compile games using `try` / `catch` on the host. See the [Finder feature chart](https://github.com/jmrothberg/JMR-JS-CSS-FPGA-COMPUTER/blob/main/JAVASCRIPT_ADDITIONS.md). |

The two host compilers are separate copies. Both accept direct calls such as `Math.sin(angle)`, `Math.atan2(y,x)` and `Math.hypot(dx,dy)`. The FPGA host compiler can combine multiple arguments using the hardware norm. The bundled Agent_learning compiler can emit helper code for multi-input norms and some versioned math. Recompile the verified uppercase HTML and assets with the FPGA release tools when installing on the board.

Hardware allocation supports records wider than 64 fields, more than 960 live objects and `new Array(n)` for up to 65,535 elements within the shared heap. Use reusable typed buffers for dense grids. Preserve the requested gameplay and inspect actual compiler or model diagnostics before restructuring a game.

Run `.venv/bin/python -m pytest tests/test_p800.py -q` in Agent_learning. In the FPGA project run `.venv/bin/python tests/check_native_js_cpu.py` and `.venv/bin/python tests/check_math_dispatch.py` with the simulator built. Verify the same revision in the model and Chrome before exporting. Record physical play separately.

## Historical patch for FPGA revision 66c0074 only

The [five-file patch](FPGA_COMPILER.patch) carries the [original compiler fixes](https://github.com/jmrothberg/Agent_learning/commit/2b7256ae942069f1fbe4dbe8718bb9f0639d110d) for that revision only. It does not update Finder or the microSD.

These commands assume the repositories are siblings. Start in `Agent_learning` on `main`. Save any local FPGA edits first. Run each step only if the previous one succeeds.

```sh
patch_file="$PWD/docs/FPGA_COMPILER.patch"
cd ../JMR-JS-CSS-FPGA-COMPUTER
git status --short --branch
test "$(git rev-parse HEAD)" = 66c00743df6af4a2b0fce7ebd90494fd0e17e9d0
git apply --check "$patch_file"
git apply "$patch_file"
git diff --check
git diff --stat -- functional_model
```

The patch was checked against [FPGA main at 66c0074](https://github.com/jmrothberg/JMR-JS-CSS-FPGA-COMPUTER/commit/66c00743df6af4a2b0fce7ebd90494fd0e17e9d0). If the forward check fails, run `git apply --reverse --check "$patch_file"`. A successful reverse check means the changes are already present. If both checks fail, merge the affected sections manually. Preserve newer FPGA changes and avoid replacing the whole directory.

### Verification for the historical patch

With the FPGA project's Python environment active and Chrome installed, run `python3 tests/check_p800_native_media.py`. It compares the Chrome preview with the board software model and checks audio and timing. Then recompile affected games and check the same revision in both environments.

| Files | What to verify |
| --- | --- |
| `canvas_source.py`, `media_canvas.js` | HSL palette colors and gradient stops remain visible. Translucent RGBA highlights leave text readable. Computed RGB tables used only for drawing avoid filling the 2,048-name table with intermediate strings. |
| `game_source.py`, `modern_source.py`, `modern_runtime.js` | Ordinary and versioned scripts use packed storage for signed and unsigned 32-bit integer arrays. Check values beyond index 63, negative values, copying and fill. Float32 values must retain fractions. |

The focused regression cases live in [Agent_learning's P800 tests](../tests/test_p800.py). Review the five-file diff, then commit it in the FPGA repository. The patch leaves RTL, board files and game sources untouched.
