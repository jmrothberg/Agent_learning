# Tidal

A small browser physics playground. Tap to push the spheres, drag to rotate the view and pinch or scroll to zoom.

## Play and edit

Open dist/index.html in a modern WebGL 2 browser if you received the built page. For the source package, install Node.js 22.14+ with npm. Run the following in this folder.

```sh
npm ci
npm run dev
```

Visit http://127.0.0.1:5173 and refresh after changes. Edit src/main.js for behavior or index.html for the interface.

## Bring in Blender art

Export a self-contained, uncompressed GLB with its textures to assets/model.glb. Create assets/ if absent. The starter centers it, scales it to the display and plays the first animation. The fixed cylinder collider is a placeholder. Design custom colliders for gameplay. See asset statistics with npm run inspect -- assets/model.glb.

## Share

Run npm run build. Send dist/index.html to play, or dist/source.zip for the editable project. The build replaces these two files. The ZIP includes the named top-level build files and supported files in src/ and assets/. Keep confidential or unlicensed material out of these folders. Blender source files and node_modules are excluded.

Import additional PNG, GLB, audio or video files from JavaScript as URLs to embed them. Hard-coded network paths still need a network connection. Styles for this starter go inside index.html. Third-party notices are in NOTICES.txt.
