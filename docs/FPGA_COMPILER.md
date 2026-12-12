# Update the FPGA project's P800 compiler

The current `main` branches of Agent_learning and [JMR-JS-CSS-FPGA-COMPUTER](https://github.com/jmrothberg/JMR-JS-CSS-FPGA-COMPUTER) include the shared P800 compiler fixes. Update both with `git pull --ff-only origin main` in each clean checkout. **Do not apply the old patch on current main.** The browser preview and hardware installation tools are specific to each project.

Use the FPGA project's [matched disk and bitstream](https://github.com/jmrothberg/JMR-JS-CSS-FPGA-COMPUTER/blob/main/README.md) and [Finder feature chart](https://github.com/jmrothberg/JMR-JS-CSS-FPGA-COMPUTER/blob/main/JAVASCRIPT_ADDITIONS.md). The standalone card compiler is separate from the compiler bundled with Agent_learning.

**No new bitstream is required for these fixes.** The compiler uses existing memory and drawing operations. Recompile games to use the fixes. An existing exported preview or board package keeps its original compiled behavior.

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

## Verify before committing

With the FPGA project's Python environment active and Chrome installed, run `python3 tests/check_p800_native_media.py`. It compares the Chrome preview with the board software model and checks audio and timing. Then recompile affected games and check the same revision in both environments.

| Files | What to verify |
| --- | --- |
| `canvas_source.py`, `media_canvas.js` | HSL palette colors and gradient stops remain visible. Translucent RGBA highlights leave text readable. Computed RGB tables used only for drawing avoid filling the 2,048-name table with intermediate strings. |
| `game_source.py`, `modern_source.py`, `modern_runtime.js` | Ordinary and versioned scripts use packed storage for signed and unsigned 32-bit integer arrays. Check values beyond index 63, negative values, copying and fill. Float32 values must retain fractions. |

The focused regression cases live in [Agent_learning's P800 tests](../tests/test_p800.py). Review the five-file diff, then commit it in the FPGA repository. The patch leaves RTL, board files and game sources untouched.
