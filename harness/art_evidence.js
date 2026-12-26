// Review-only browser instrumentation. Never change game textures or render state.
(() => {
    if (window.__artEvidence || window.top !== window) return;
    const loaded = new Set(), failed = new Set(), drawn = new Set();
    const containers = new WeakMap(), watched = new WeakSet();
    let pack, packed;
    function nameOf(src) {
        if (!src || typeof src !== 'string') return;
        if (src.startsWith('data:')) {
            if (pack !== window.CODING_BOX_TEXTURES) {
                pack = window.CODING_BOX_TEXTURES;
                packed = new Map(Object.entries(pack || {}).map(([key, url]) => [url, key]));
            }
            return packed?.get(src);
        }
        const match = src.match(/(?:^|\/)([^/?#]+)\.png(?:[?#]|$)/i);
        return match && decodeURIComponent(match[1]);
    }
    function visible(node) {
        if (!node?.isConnected || node.hidden) return false;
        const box = node.getBoundingClientRect();
        if (box.width <= 1 || box.height <= 1 || box.right <= 0 || box.bottom <= 0 ||
            box.top >= innerHeight || box.left >= innerWidth) return false;
        return node.checkVisibility ? node.checkVisibility({opacityProperty:true, visibilityProperty:true})
            : getComputedStyle(node).visibility !== 'hidden';
    }
    function sources(image) {
        const prior = containers.get(image);
        if (prior) return prior;
        const name = nameOf(image?.currentSrc || image?.src);
        if (name && image.complete && image.naturalWidth) return [name];
        return [];
    }
    function paint(canvas, names) {
        for (const name of names) {
            loaded.add(name);
            if (drawn.has(name)) continue;
            if (visible(canvas)) drawn.add(name);
            else {
                if (!containers.has(canvas)) containers.set(canvas, new Set());
                containers.get(canvas).add(name);
            }
        }
    }
    function imageEvent(event) {
        try {
            const img = event.target;
            if (!(img instanceof HTMLImageElement)) return;
            const name = nameOf(img.currentSrc || img.src);
            if (name) (event.type === 'load' && img.naturalWidth ? loaded : failed).add(name);
        } catch {}
    }
    // Detached Image objects don't bubble events to the document.
    document.addEventListener('load', imageEvent, true);
    document.addEventListener('error', imageEvent, true);
    const proto = HTMLImageElement.prototype;
    const src = Object.getOwnPropertyDescriptor(proto, 'src');
    if (src?.configurable && src.set) Object.defineProperty(proto, 'src', {
        ...src, set(value) {
            if (!watched.has(this)) {
                watched.add(this);
                this.addEventListener('load', imageEvent);
                this.addEventListener('error', imageEvent);
            }
            src.set.call(this, value);
        }
    });
    window.__artEvidence = () => {
        for (const img of document.images) {
            try { if (visible(img)) paint(img, sources(img)); } catch {}
        }
        return {loaded:[...loaded], failed:[...failed], drawn:[...drawn]};
    };
    window.__artPaint = (canvas, image) => {
        const names = typeof image === 'string' ? [nameOf(image)].filter(Boolean) : sources(image);
        if (names.length || names.size) paint(canvas, names);
    };
    if (window.createImageBitmap) {
        const create = window.createImageBitmap;
        window.createImageBitmap = function(image, ...args) {
            const result = create.call(this, image, ...args);
            result.then(bitmap => {
                try { containers.set(bitmap, new Set(sources(image))); } catch {}
            }, () => {});
            return result;
        };
    }

    // A texture upload alone isn't a draw. Match the active program's 2D
    // sampler units to textures at submission, without changing GL bindings.
    const contexts = new WeakMap();
    function state(gl) {
        if (!contexts.has(gl)) contexts.set(gl, {
            unit:0, bound:new Map(), textures:new WeakMap(), pending:new Set(),
            samplers:new WeakMap(), program:null
        });
        return contexts.get(gl);
    }
    function observe(proto, method, after) {
        const original = proto[method];
        if (!original) return;
        proto[method] = function(...args) {
            const result = original.apply(this, args);
            try { after(this, state(this), args); } catch {}
            return result;
        };
    }
    for (const Context of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) {
        if (!Context) continue;
        const p = Context.prototype;
        observe(p, 'activeTexture', (gl, s, [unit]) => s.unit = unit - gl.TEXTURE0);
        observe(p, 'bindTexture', (gl, s, [target, texture]) => {
            if (target === gl.TEXTURE_2D) s.bound.set(s.unit, texture);
        });
        observe(p, 'useProgram', (gl, s, [program]) => s.program = program);
        observe(p, 'linkProgram', (gl, s, [program]) => s.samplers.delete(program));
        for (const method of ['texImage2D', 'texSubImage2D']) {
            observe(p, method, (gl, s, args) => {
                if (args[0] !== gl.TEXTURE_2D || args[1] !== 0) return;
                const texture = s.bound.get(s.unit);
                if (!texture) return;
                if (method === 'texImage2D') s.textures.delete(texture);
                const names = new Set(sources(args.at(-1)));
                if (!names.size) return;
                s.textures.set(texture, names);
                for (const name of names) {
                    loaded.add(name);
                    if (!drawn.has(name)) s.pending.add(name);
                }
            });
        }
        for (const method of ['drawArrays','drawElements','drawArraysInstanced','drawElementsInstanced']) {
            observe(p, method, (gl, s, args) => {
                if (!s.pending.size || !s.program || !(args[method.startsWith('drawArrays') ? 2 : 1] > 0)
                    || (method.endsWith('Instanced') && !args.at(-1))) return;
                // Skip uniform queries unless an unobserved PNG is bound.
                let candidate = false;
                for (const texture of s.bound.values()) {
                    const names = s.textures.get(texture);
                    if (names) for (const name of names) if (s.pending.has(name)) candidate = true;
                    if (candidate) break;
                }
                if (!candidate) return;
                if (!s.samplers.has(s.program)) {
                    const locations = [];
                    const count = gl.getProgramParameter(s.program, gl.ACTIVE_UNIFORMS);
                    for (let i=0; i<count; i++) {
                        const uniform = gl.getActiveUniform(s.program, i);
                        if (uniform?.type !== gl.SAMPLER_2D) continue;
                        for (let j=0; j<uniform.size; j++) {
                            const loc = gl.getUniformLocation(s.program, uniform.name.replace(/\[0\]$/, '['+j+']'));
                            if (loc) locations.push(loc);
                        }
                    }
                    s.samplers.set(s.program, locations);
                }
                for (const loc of s.samplers.get(s.program)) {
                    const names = s.textures.get(s.bound.get(gl.getUniform(s.program, loc)));
                    if (!names) continue;
                    paint(gl.canvas, names);
                    for (const name of names) if (drawn.has(name)) s.pending.delete(name);
                }
            });
        }
    }
})();
